"""Step 7: build the files for the Tableau (or Power BI) dashboard, plus one preview chart.

Run:  python 07_export_for_dashboard.py --features features.parquet --results results

Everything the dashboard needs is a flat CSV, so Tableau can connect to it directly.
The CSV files are laid out so a Tableau or Power BI dashboard can be built from them.
"""
import argparse
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="features.parquet")
parser.add_argument("--results", default="results")
args = parser.parse_args()
R = args.results
D = os.path.join(R, "dashboard")
os.makedirs(D, exist_ok=True)

pred = pd.read_parquet(os.path.join(R, "test_predictions.parquet"))
cap = pd.read_csv(os.path.join(R, "capacity_comparison.csv"))
alerts = pd.read_csv(os.path.join(R, "alert_queue.csv"), dtype={"from_bank": str, "to_bank": str, "src": str, "dst": str})

# ---------------------------------------------------------------------------------------
# 1. Capacity curve: recall and precision at many alert budgets (long format for Tableau)
# ---------------------------------------------------------------------------------------
budgets_pct = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.50, 2.00]
rows = []
for wname, mask in {"full_test": np.ones(len(pred), bool), "main_window_sep9_10": pred.main_window.to_numpy()}.items():
    sub = pred[mask]
    y = sub.is_laundering.to_numpy()
    for system, col in [("XGBoost model", "score_model"), ("Transaction-only model", "score_txn_only")]:
        order = np.argsort(-sub[col].to_numpy())
        cum = np.cumsum(y[order])
        for b in budgets_pct:
            k = max(1, int(round(b / 100 * len(sub))))
            rows.append(dict(system=system, window=wname, alerts=k, alerts_pct_of_txns=b,
                             recall_pct=100 * cum[k - 1] / y.sum(), precision_pct=100 * cum[k - 1] / k))
    for r in cap[(cap.window == wname) & (cap.rules_alerts_actual > 0)].itertuples():
        rows.append(dict(system="Threshold rules", window=wname, alerts=int(r.rules_alerts_actual),
                         alerts_pct_of_txns=100 * r.rules_alerts_actual / len(sub),
                         recall_pct=100 * r.rules_recall, precision_pct=100 * r.rules_precision))
curve = pd.DataFrame(rows)
curve.to_csv(os.path.join(D, "capacity_curve.csv"), index=False)

# ---------------------------------------------------------------------------------------
# 2. Alert queue with reason codes and (when available) the checked narrative
# ---------------------------------------------------------------------------------------
q = alerts.copy()
q["outcome"] = np.where(q.is_laundering == 1, "Laundering", "Legitimate")
narr_path = os.path.join(R, "narratives.csv")
if os.path.exists(narr_path):
    n = pd.read_csv(narr_path)[["txn_id", "final_note", "note_used"]].rename(columns={"final_note": "case_note"})
    q = q.merge(n, on="txn_id", how="left")
keep = ["rank", "txn_id", "ts", "day", "src", "dst", "from_bank", "to_bank", "amount_paid", "payment_currency",
        "payment_format", "score_model", "outcome", "reason_1_text", "reason_2_text", "reason_3_text"]
keep += [c for c in ["case_note", "note_used"] if c in q.columns]
q[keep].to_csv(os.path.join(D, "alert_queue.csv"), index=False)

# ---------------------------------------------------------------------------------------
# 3. Daily summary for the test period
# ---------------------------------------------------------------------------------------
pred["in_queue"] = pred.txn_id.isin(alerts.txn_id)
daily = pred.groupby("day").agg(transactions=("txn_id", "size"), laundering=("is_laundering", "sum"),
                                alerts=("in_queue", "sum")).reset_index()
daily["laundering_caught"] = pred[pred.in_queue].groupby("day").is_laundering.sum().reindex(daily.day).fillna(0).to_numpy()
daily["laundering_missed"] = daily.laundering - daily.laundering_caught
daily.to_csv(os.path.join(D, "daily_summary.csv"), index=False)

# ---------------------------------------------------------------------------------------
# 4. Why simple rules struggle: each rule on its own, on the test period
# ---------------------------------------------------------------------------------------
rule_cols = {"velocity": ("f_src_out_cnt_24h", ">=", [3, 8, 20, 50, 150]),
             "fan_out": ("f_src_out_distinct_24h", ">=", [3, 8, 20, 50]),
             "fan_in": ("f_dst_in_distinct_24h", ">=", [3, 8, 20, 50]),
             "big_amount": ("f_src_amt_ratio_24h", ">=", [3, 10, 50, 200]),
             "pass_through": ("f_src_mins_since_last_in", "<=", [5, 30, 120, 720]),
             "dormant": ("f_src_gap_min", ">=", [60, 240, 720, 1440])}
feat = pd.read_parquet(args.features, columns=["txn_id", "split"] + sorted({v[0] for v in rule_cols.values()}))
test = feat[feat.split == "test"]
y = test.merge(pred[["txn_id", "is_laundering"]], on="txn_id").is_laundering.to_numpy()
rows = []
for rule, (col, op, thrs) in rule_cols.items():
    v = test[col].to_numpy()
    for t in thrs:
        fired = (v >= t) if op == ">=" else (v <= t)
        n_alerts = int(fired.sum())
        rows.append(dict(rule=rule, feature=col, condition=f"{op} {t}", test_alerts=n_alerts,
                         alert_rate_pct=100 * n_alerts / len(test),
                         recall_pct=100 * y[fired].sum() / y.sum(),
                         precision_pct=100 * y[fired].mean() if n_alerts else np.nan))
pd.DataFrame(rows).to_csv(os.path.join(D, "rule_diagnostics.csv"), index=False)

for f in ["psi_drift.csv", "shap_importance.csv", "model_summary.csv", "capacity_comparison.csv", "feature_importance.csv"]:
    shutil.copy(os.path.join(R, f), os.path.join(D, f))

# ---------------------------------------------------------------------------------------
# 5. Preview chart (the real dashboard is yours to build in Tableau)
# ---------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
colors = {"XGBoost model": "#1f4e79", "Transaction-only model": "#9aa5b1", "Threshold rules": "#c0504d"}
for ax, (w, title) in zip(axes, [("main_window_sep9_10", "Test days Sep 9-10 (normal volume)"),
                                 ("full_test", "Full test period Sep 9-18")]):
    for system, c in colors.items():
        d = curve[(curve.window == w) & (curve.system == system)].sort_values("alerts_pct_of_txns")
        ax.plot(d.alerts_pct_of_txns, d.recall_pct, marker="o", ms=4, lw=2, color=c, label=system)
    ax.set_xscale("log")
    ax.set_xticks([0.02, 0.05, 0.1, 0.25, 0.5, 1, 2])
    ax.set_xticklabels(["0.02%", "0.05%", "0.1%", "0.25%", "0.5%", "1%", "2%"])
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Alerts reviewed, as % of all transactions")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Laundering transactions caught (%)")
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("Share of laundering caught for a fixed analyst workload (test period, never seen in training)", fontsize=12)
fig.tight_layout()
os.makedirs(os.path.join(R, "figures"), exist_ok=True)
fig.savefig(os.path.join(R, "figures", "capacity_curve.png"), dpi=130)
print("wrote dashboard files:", sorted(os.listdir(D)))
print(curve[(curve.window == "main_window_sep9_10")].round(1).to_string(index=False))
