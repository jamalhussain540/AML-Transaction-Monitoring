"""Step 4: rules baseline vs gradient boosting, compared at the SAME number of alerts.

The question a bank actually asks: "my analysts can review N alerts. Which system puts
more real laundering in front of them?"  So every comparison below is recall/precision at
a fixed alert volume, not accuracy (accuracy is useless here: 99.9% of transactions are clean).

Run:  python 04_rules_vs_model.py --features features.parquet --out results

Order of events (nothing from the test period is used before the final scoring):
  1. Rules baseline: thresholds tuned on TRAIN only.
  2. XGBoost: trained on TRAIN, early-stopped on VALIDATION.
  3. Both scored once on TEST.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="features.parquet")
parser.add_argument("--out", default="results")
parser.add_argument("--neg-frac", type=float, default=0.10,
                    help="share of normal training rows kept (all laundering rows are kept)")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(7)

df = pd.read_parquet(args.features).sort_values("txn_id").reset_index(drop=True)   # fixed row order = repeatable results
feat_cols = [c for c in df.columns if c.startswith("f_")]
for c in feat_cols:
    df[c] = df[c].astype("float32")
print(f"{len(df):,} rows, {len(feat_cols)} features")

# BURN-IN: the first day (Sep 1) is dropped from TRAINING only. Features need up to 24 hours of
# history, and on day 1 every account looks brand new. Validation and test are untouched.
train = df[(df.split == "train") & (df.ts >= pd.Timestamp("2022-09-02"))]
val = df[df.split == "val"]
test = df[df.split == "test"]
# "main window": the test days with normal transaction volume (Sep 9-10). Sep 11-18 hold only
# ~1,100 transactions, over half of them laundering, which is an artifact of how the data was made.
main_mask = (test.ts < pd.Timestamp("2022-09-11")).to_numpy()
windows = {"full_test": np.ones(len(test), dtype=bool), "main_window_sep9_10": main_mask}
y_test = test.is_laundering.to_numpy()


# ----------------------------------------------------------------------------------------
# Helper: recall and precision if analysts review the K highest-scored transactions
# ----------------------------------------------------------------------------------------
def at_k(scores, y, k):
    k = int(min(max(k, 1), len(y)))
    top = np.argpartition(-scores, k - 1)[:k]
    caught = y[top].sum()
    return caught / y.sum(), caught / k


# ----------------------------------------------------------------------------------------
# 1. RULES BASELINE  (what a simple monitoring system looks like)
#    Alert if ANY rule fires. Thresholds are tuned on train to fit an alert budget.
# ----------------------------------------------------------------------------------------
INF = np.inf
rule_grid = {
    "velocity":   ("f_src_out_cnt_24h",        ">=", [3, 8, 20, 50, 150, INF]),   # many payments sent in 24h
    "fan_out":    ("f_src_out_distinct_24h",   ">=", [3, 8, 20, 50, INF]),        # many different receivers
    "fan_in":     ("f_dst_in_distinct_24h",    ">=", [3, 8, 20, 50, INF]),        # receiver gets money from many
    "big_amount": ("f_src_amt_ratio_24h",      ">=", [3, 10, 50, 200, INF]),      # large vs the account's last 24h
    "pass_thru":  ("f_src_mins_since_last_in", "<=", [5, 30, 120, 720, -1]),      # money in, then out fast
    "dormant":    ("f_src_gap_min",            ">=", [60, 240, 720, 1440, INF]),  # sudden activity after quiet
}


def fire(frame, name, thr):
    col, op, _ = rule_grid[name]
    v = frame[col].to_numpy()
    with np.errstate(invalid="ignore"):
        # a missing value (account with no history) compares as False, so the rule does not fire
        return (v >= thr) if op == ">=" else (v <= thr)


t0 = time.time()
# Grid search on a TRAIN sample: all laundering rows plus 10% of normal rows (each stands for 10).
# This keeps 18,750 threshold combinations fast. Alert rate is estimated with those weights.
gs = pd.concat([train[train.is_laundering == 1],
                train[train.is_laundering == 0].sample(frac=0.10, random_state=11)])
gs_y = gs.is_laundering.to_numpy()
gs_w = np.where(gs_y == 1, 1.0, 10.0)
train_fires = {n: {thr: fire(gs, n, thr) for thr in rule_grid[n][2]} for n in rule_grid}
combos = []
for thr_tuple in itertools.product(*[rule_grid[n][2] for n in rule_grid]):
    alerts = np.zeros(len(gs), dtype=bool)
    for n, thr in zip(rule_grid, thr_tuple):
        alerts |= train_fires[n][thr]
    combos.append((thr_tuple, (gs_w * alerts).sum() / len(train), gs_y[alerts].sum() / gs_y.sum()))
combos = pd.DataFrame(combos, columns=["thresholds", "train_alert_rate", "train_recall"])
print(f"rules grid search: {len(combos):,} threshold combinations in {time.time() - t0:.0f}s")

budgets = [0.0005, 0.001, 0.0025, 0.005, 0.01]     # share of transactions alerted
rule_choice = {}
for b in budgets:
    ok = combos[combos.train_alert_rate <= b]
    best = ok.sort_values(["train_recall", "train_alert_rate"], ascending=[False, True]).iloc[0]
    rule_choice[b] = best.thresholds


def rules_alert(frame, thr_tuple):
    alerts = np.zeros(len(frame), dtype=bool)
    for n, thr in zip(rule_grid, thr_tuple):
        alerts |= fire(frame, n, thr)
    return alerts


# ----------------------------------------------------------------------------------------
# 2. GRADIENT BOOSTING  (XGBoost)
# ----------------------------------------------------------------------------------------
params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
              max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=5, reg_lambda=1.0, n_estimators=800, early_stopping_rounds=40,
              n_jobs=2, random_state=7)


def fit_model(cols, label):
    pos = train[train.is_laundering == 1]
    neg = train[train.is_laundering == 0].sample(frac=args.neg_frac, random_state=7)
    fit_df = pd.concat([pos, neg])
    t = time.time()
    m = xgb.XGBClassifier(**params)
    m.fit(fit_df[cols], fit_df.is_laundering, eval_set=[(val[cols], val.is_laundering)], verbose=False)
    print(f"[{label}] trained on {len(fit_df):,} rows, {m.best_iteration + 1} trees, "
          f"best validation PR-AUC {m.best_score:.3f}, {time.time() - t:.0f}s")
    return m


full_cols = feat_cols
txn_cols = [c for c in feat_cols if not c.startswith(("f_src_", "f_dst_", "f_pair_"))]   # no account history
model_full = fit_model(full_cols, "full model       ")
model_txn = fit_model(txn_cols, "transaction-only ")
test_full = model_full.predict_proba(test[full_cols])[:, 1]
test_txn = model_txn.predict_proba(test[txn_cols])[:, 1]
val_full = model_full.predict_proba(val[full_cols])[:, 1]

# ----------------------------------------------------------------------------------------
# 3. SCORE ON TEST AND COMPARE AT FIXED ALERT VOLUME
# ----------------------------------------------------------------------------------------
rows = []
summary = []
for wname, mask in windows.items():
    y = y_test[mask]
    n = int(mask.sum())
    summary.append(dict(window=wname, transactions=n, illicit=int(y.sum()),
                        illicit_pct=round(100 * y.mean(), 4),
                        pr_auc_full_model=round(average_precision_score(y, test_full[mask]), 4),
                        pr_auc_transaction_only=round(average_precision_score(y, test_txn[mask]), 4),
                        roc_auc_full_model=round(roc_auc_score(y, test_full[mask]), 4)))
    for b in budgets:
        thr_tuple = rule_choice[b]
        r_alerts = rules_alert(test[mask], thr_tuple)
        a = int(r_alerts.sum())
        r_recall = y[r_alerts].sum() / y.sum()
        r_prec = y[r_alerts].mean() if a else np.nan
        k_budget = int(round(b * n))
        m_rec_eq, m_prec_eq = at_k(test_full[mask], y, a) if a else (np.nan, np.nan)
        m_rec_b, m_prec_b = at_k(test_full[mask], y, k_budget)
        t_rec_b, t_prec_b = at_k(test_txn[mask], y, k_budget)
        rows.append(dict(
            window=wname, budget_pct_of_txns=100 * b, alerts_at_budget=k_budget,
            rules_thresholds="|".join(f"{nm}:{t}" for nm, t in zip(rule_grid, thr_tuple)),
            rules_alerts_actual=a, rules_recall=r_recall, rules_precision=r_prec,
            model_recall_same_alerts_as_rules=m_rec_eq, model_precision_same_alerts_as_rules=m_prec_eq,
            model_recall_at_budget=m_rec_b, model_precision_at_budget=m_prec_b,
            txn_only_recall_at_budget=t_rec_b, txn_only_precision_at_budget=t_prec_b))

cap = pd.DataFrame(rows)
summ = pd.DataFrame(summary)
cap.to_csv(os.path.join(args.out, "capacity_comparison.csv"), index=False)
summ.to_csv(os.path.join(args.out, "model_summary.csv"), index=False)

pd.set_option("display.width", 220)
print("\n=== Test summary")
print(summ.to_string(index=False))
show = cap[["window", "budget_pct_of_txns", "alerts_at_budget", "rules_alerts_actual", "rules_recall",
            "rules_precision", "model_recall_same_alerts_as_rules", "model_precision_same_alerts_as_rules",
            "model_recall_at_budget", "model_precision_at_budget", "txn_only_recall_at_budget"]].round(3)
print("\n=== Rules vs model (same number of alerts) and model vs transaction-only model (same budget)")
print(show.to_string(index=False))

# ----------------------------------------------------------------------------------------
# 4. SAVE what later steps need
# ----------------------------------------------------------------------------------------
model_full.save_model(os.path.join(args.out, "xgb_full.json"))
pred = test[["txn_id", "ts", "day", "src", "dst", "from_bank", "to_bank", "amount_paid",
             "payment_currency", "payment_format", "is_laundering"]].copy()
pred["score_model"] = test_full
pred["score_txn_only"] = test_txn
pred["main_window"] = main_mask
pred.to_parquet(os.path.join(args.out, "test_predictions.parquet"))
pd.DataFrame({"txn_id": val.txn_id.to_numpy(), "score_model": val_full}).to_parquet(
    os.path.join(args.out, "val_predictions.parquet"))

gain = model_full.get_booster().get_score(importance_type="total_gain")
imp = pd.DataFrame({"feature": full_cols, "gain": [gain.get(c, 0.0) for c in full_cols]})
imp = imp.sort_values("gain", ascending=False)
imp["gain_share_pct"] = 100 * imp.gain / imp.gain.sum()
imp.to_csv(os.path.join(args.out, "feature_importance.csv"), index=False)
print("\n=== Top features by gain share (%)")
print(imp.head(12)[["feature", "gain_share_pct"]].round(1).to_string(index=False))

json.dump(dict(params=params, features=full_cols, txn_only_features=txn_cols, neg_frac=args.neg_frac,
               burn_in="2022-09-01 excluded from training", train_rows=int(len(train)), val_rows=int(len(val)), test_rows=int(len(test)),
               best_iteration=int(model_full.best_iteration) + 1,
               rule_thresholds={str(b): [str(x) for x in rule_choice[b]] for b in budgets},
               rule_names=list(rule_grid)),
          open(os.path.join(args.out, "model_meta.json"), "w"), indent=2)
print("\nsaved results to", args.out)
