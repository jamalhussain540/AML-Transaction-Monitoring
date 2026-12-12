"""Step 8: which KINDS of laundering scheme does the model catch and which does it miss?

IBM's Patterns file lists every laundering scheme in the data (fan-out, cycle, gather-scatter, ...).
It contains the answers, so it is NEVER used for training. We use it only now, after the model is
fixed, to look at results by scheme type.

Two numbers per scheme type:
  * transaction recall: share of the scheme's transactions that landed inside the alert queue
  * scheme detection:   share of schemes where AT LEAST ONE transaction was alerted. This is how a
                        bank works in practice: one alert opens a case, and the investigator then
                        follows the account network and finds the rest.

Run:  python 08_pattern_eval.py --patterns HI-Small_Patterns.txt --results results
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

BEGIN = re.compile(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)")
COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amount_received", "receiving_currency",
        "amount_paid", "payment_currency", "payment_format", "is_laundering"]


def parse_patterns(path):
    rows, attempt, kind = [], 0, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = BEGIN.match(line)
            if m:
                attempt += 1
                kind = m.group(1)
            elif line.startswith("END LAUNDERING ATTEMPT"):
                kind = None
            elif kind and line:
                parts = line.split(",")
                if len(parts) == 11:
                    rows.append([attempt, kind] + parts)
    df = pd.DataFrame(rows, columns=["attempt", "scheme"] + COLS)
    df["ts"] = pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M")
    df["src"] = df.from_bank + "_" + df.from_acct
    df["dst"] = df.to_bank + "_" + df.to_acct
    df["amount_paid"] = df.amount_paid.astype(float)
    return df[["attempt", "scheme", "ts", "src", "dst", "amount_paid", "payment_format"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patterns", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--budget-pct", type=float, default=0.25, help="alert queue size, %% of test transactions")
    args = parser.parse_args()

    pat = parse_patterns(args.patterns)
    pred = pd.read_parquet(os.path.join(args.results, "test_predictions.parquet"))
    k = int(round(args.budget_pct / 100 * len(pred)))
    cutoff = np.sort(pred.score_model.to_numpy())[::-1][k - 1]
    pred["alerted"] = pred.score_model >= cutoff
    print(f"{len(pat):,} scheme transactions parsed across {pat.attempt.nunique():,} schemes")
    print(f"alert queue = top {k:,} test transactions ({args.budget_pct}%), score cutoff {cutoff:.4f}")

    key = ["ts", "src", "dst", "amount_paid", "payment_format"]
    lookup = pred[pred.is_laundering == 1].drop_duplicates(key)[key + ["alerted"]]
    m = pat.merge(lookup, on=key, how="inner")
    in_test_window = pat.ts >= pred.ts.min()
    print(f"scheme transactions inside the test period: {in_test_window.sum():,}; matched to predictions: {len(m):,}")

    by_txn = m.groupby("scheme").agg(transactions=("alerted", "size"), alerted=("alerted", "sum"))
    by_txn["txn_recall_pct"] = 100 * by_txn.alerted / by_txn.transactions
    by_attempt = m.groupby(["scheme", "attempt"]).alerted.max().groupby("scheme").agg(["size", "sum"])
    by_attempt.columns = ["schemes", "schemes_detected"]
    by_attempt["scheme_detection_pct"] = 100 * by_attempt.schemes_detected / by_attempt.schemes
    out = by_txn.join(by_attempt).reset_index().sort_values("transactions", ascending=False)
    out.to_csv(os.path.join(args.results, "scheme_results.csv"), index=False)
    os.makedirs(os.path.join(args.results, "dashboard"), exist_ok=True)
    out.to_csv(os.path.join(args.results, "dashboard", "scheme_results.csv"), index=False)
    print(out.round(1).to_string(index=False))
