"""Step 5: explain the alerts (SHAP reason codes) and monitor drift (PSI).

Run:  python 05_explain_and_monitor.py --features features.parquet --results results

SHAP answers "why did the model score THIS transaction high?" by splitting the score into
one contribution per feature. We keep the top 3 features that pushed the score UP and turn
them into plain-English reason codes an investigator can read.

PSI (Population Stability Index) answers "has the data the model sees changed since training?"
Rule of thumb used in model monitoring: PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.
"""
import argparse
import os

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="features.parquet")
parser.add_argument("--results", default="results")
parser.add_argument("--alerts", type=int, default=2160, help="size of the alert queue (0.25%% of the test period)")
args = parser.parse_args()

model = xgb.XGBClassifier()
model.load_model(os.path.join(args.results, "xgb_full.json"))
cols = list(model.get_booster().feature_names)

pred = pd.read_parquet(os.path.join(args.results, "test_predictions.parquet"))
feat = pd.read_parquet(args.features, columns=["txn_id", "split", "ts"] + cols)

# ---------------------------------------------------------------------------------------
# 1. Alert queue = the top-scored transactions in the test period
# ---------------------------------------------------------------------------------------
queue = pred.sort_values("score_model", ascending=False).head(args.alerts).reset_index(drop=True)
queue["rank"] = np.arange(1, len(queue) + 1)
X = queue[["txn_id"]].merge(feat.drop(columns=["split", "ts"]), on="txn_id", how="left")[cols].astype("float32")

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X)                    # one contribution per feature per alert (log-odds)
print("SHAP computed for", len(X), "alerts")

# ---------------------------------------------------------------------------------------
# 2. Plain-English reason codes
# ---------------------------------------------------------------------------------------
FMT = {"f_fmt_ach": "ACH", "f_fmt_cheque": "cheque", "f_fmt_credit_card": "credit card", "f_fmt_cash": "cash",
       "f_fmt_reinvestment": "reinvestment", "f_fmt_wire": "wire", "f_fmt_bitcoin": "bitcoin"}


BINARY = set(FMT) | {"f_round_100", "f_cross_bank", "f_self_transfer", "f_cross_currency", "f_is_usd"}


def n0(v):
    return f"{v:,.0f}"


def reason_text(feat_name, v, row):
    """Turn (feature, value) into one sentence. Every number in the sentence is a value we computed."""
    missing = pd.isna(v)
    t = {
        "f_src_gap_min": lambda: ("the sender's account had been inactive for at least 1,440 minutes" if v >= 1440
                                  else f"the sender's previous account activity was {n0(v)} minutes earlier"),
        "f_dst_gap_min": lambda: ("the receiver's account had been inactive for at least 1,440 minutes" if v >= 1440
                                  else f"the receiver's previous account activity was {n0(v)} minutes earlier"),
        "f_pair_cnt_24h": lambda: ("the sender had not paid this receiver in the prior 24 hours" if v == 0
                                   else f"the sender paid this receiver {n0(v)} times in the prior 24 hours"),
        "f_src_amt_ratio_24h": lambda: ("the sender made no other outgoing payments in the prior 24 hours" if missing
                                        else f"the amount is {v:,.1f} times the sender's average outgoing payment over the prior 24 hours"),
        "f_dst_amt_ratio_24h": lambda: ("the receiver got no other incoming payments in the prior 24 hours" if missing
                                        else f"the amount is {v:,.1f} times the receiver's average incoming payment over the prior 24 hours"),
        "f_src_out_distinct_24h": lambda: f"the sender paid {n0(v)} different accounts in the prior 24 hours",
        "f_src_out_cnt_24h": lambda: f"the sender made {n0(v)} payments in the prior 24 hours",
        "f_src_in_cnt_24h": lambda: f"the sender received {n0(v)} payments in the prior 24 hours",
        "f_src_in_distinct_24h": lambda: f"the sender received money from {n0(v)} different accounts in the prior 24 hours",
        "f_dst_in_cnt_24h": lambda: f"the receiver got {n0(v)} payments in the prior 24 hours",
        "f_dst_in_distinct_24h": lambda: f"the receiver got money from {n0(v)} different accounts in the prior 24 hours",
        "f_dst_out_cnt_24h": lambda: f"the receiver sent {n0(v)} payments in the prior 24 hours",
        "f_dst_out_distinct_24h": lambda: f"the receiver paid {n0(v)} different accounts in the prior 24 hours",
        "f_src_mins_since_last_in": lambda: ("the sender had not received money in the prior 24 hours" if v >= 1440
                                             else f"the sender last received money {n0(v)} minutes earlier"),
        "f_dst_mins_since_last_out": lambda: ("the receiver had not sent money in the prior 24 hours" if v >= 1440
                                              else f"the receiver last sent money {n0(v)} minutes earlier"),
        "f_log_amount": lambda: f"the payment amount is {row.amount_paid:,.2f} {row.payment_currency}",
        "f_round_100": lambda: "the amount is a round multiple of 100" if v == 1 else "the amount is not a round number",
        "f_cross_bank": lambda: "the payment goes to a different bank" if v == 1 else "the payment stays within one bank",
        "f_self_transfer": lambda: "the sender and receiver are the same account" if v == 1 else "the sender and receiver are different accounts",
        "f_cross_currency": lambda: "the payment converts between currencies" if v == 1 else "the payment does not convert currencies",
        "f_is_usd": lambda: "the payment is in US dollars" if v == 1 else "the payment is not in US dollars",
        "f_hour": lambda: f"the payment was sent at hour {n0(v)} of the day",
    }
    if feat_name in FMT:
        return f"the payment format is {FMT[feat_name]}" if v == 1 else f"the payment format is not {FMT[feat_name]}"
    return t.get(feat_name, lambda: f"{feat_name} is {v}")()


records = []
for i, row in enumerate(queue.itertuples()):
    contrib = sv[i]
    # the 3 features pushing the score up the most, skipping yes/no flags whose value is "no":
    # "the payment is not a cheque" is true but is not a useful reason for an investigator.
    top = [idx for idx in np.argsort(-contrib)
           if not (cols[idx] in BINARY and X.iloc[i, idx] == 0)][:3]
    rec = dict(rank=row.rank, txn_id=row.txn_id)
    for j, idx in enumerate(top, start=1):
        name, val = cols[idx], X.iloc[i, idx]
        rec[f"reason_{j}_feature"] = name
        rec[f"reason_{j}_value"] = None if pd.isna(val) else float(val)
        rec[f"reason_{j}_text"] = reason_text(name, val, row)
        rec[f"reason_{j}_shap"] = float(contrib[idx])
    records.append(rec)
reasons = pd.DataFrame(records)
alerts = queue.merge(reasons, on=["rank", "txn_id"])
alerts.to_csv(os.path.join(args.results, "alert_queue.csv"), index=False)
print("saved alert_queue.csv with", len(alerts), "alerts. Precision of the queue:",
      round(alerts.is_laundering.mean(), 3), "| laundering caught:", int(alerts.is_laundering.sum()))

# global importance by mean |SHAP| across the queue
imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
    "mean_abs_shap", ascending=False)
imp.to_csv(os.path.join(args.results, "shap_importance.csv"), index=False)
print("\nTop features by mean |SHAP| inside the alert queue")
print(imp.head(8).round(3).to_string(index=False))

# ---------------------------------------------------------------------------------------
# 3. Drift monitoring with PSI: train period vs validation and test periods
# ---------------------------------------------------------------------------------------


def psi(base, other, bins=10):
    base, other = pd.Series(base), pd.Series(other)
    if base.nunique(dropna=True) <= 12:                      # few distinct values: use each value as a bucket
        cats = sorted(base.dropna().unique())
        def bucket(s):
            return pd.Series(np.where(s.isna(), "missing", s.astype(object)), index=s.index).astype(str)
        b_all, o_all = bucket(base), bucket(other)
    else:                                                    # otherwise decile buckets from the training data
        edges = np.unique(np.nanquantile(base, np.linspace(0, 1, bins + 1)[1:-1]))
        def bucket(s):
            out = np.digitize(s.to_numpy(dtype=float), edges).astype(str)
            return pd.Series(np.where(s.isna(), "missing", out), index=s.index)
        b_all, o_all = bucket(base), bucket(other)
    p = b_all.value_counts(normalize=True)
    q = o_all.value_counts(normalize=True)
    idx = p.index.union(q.index)
    p, q = p.reindex(idx).fillna(0) + 1e-6, q.reindex(idx).fillna(0) + 1e-6
    return float(((q - p) * np.log(q / p)).sum())


train_f = feat[(feat.split == "train") & (feat.ts >= pd.Timestamp("2022-09-02"))]   # same burn-in as training
rows = []
for c in cols:
    rows.append(dict(feature=c,
                     psi_val=psi(train_f[c], feat.loc[feat.split == "val", c]),
                     psi_test=psi(train_f[c], feat.loc[feat.split == "test", c])))
psi_df = pd.DataFrame(rows).sort_values("psi_test", ascending=False)
psi_df["status_test"] = np.where(psi_df.psi_test > 0.25, "major shift",
                                 np.where(psi_df.psi_test > 0.10, "moderate shift", "stable"))
psi_df.to_csv(os.path.join(args.results, "psi_drift.csv"), index=False)
print("\nPSI, train vs test (top 10)")
print(psi_df.head(10).round(3).to_string(index=False))
print("\nfeatures by status:", psi_df.status_test.value_counts().to_dict())
