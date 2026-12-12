"""Step 3: prove the SQL features use only the past.

We take random transactions and recompute some features a second, independent way, in
plain Python straight from the raw rows ("count what this account did in the 24 hours
before this transaction"). If SQL and Python agree, the window functions do what we think.
We also print basic data-quality checks on the feature table.

Run:  python 03_check_features.py --db aml.duckdb
"""
import argparse
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="aml.duckdb")
parser.add_argument("--n", type=int, default=3000)
args = parser.parse_args()
con = duckdb.connect(args.db, read_only=True)

# 1) random transactions that are not self-transfers (see the note at the bottom)
sample = con.execute(f"""
    SELECT f.txn_id, f.ts, f.src, f.dst, t.amount_paid, t.amount_received,
           f_src_out_cnt_24h, f_src_out_distinct_24h, f_src_in_cnt_24h, f_src_in_distinct_24h,
           f_dst_in_cnt_24h, f_dst_out_cnt_24h, f_pair_cnt_24h, f_src_gap_min, f_dst_gap_min,
           f_src_mins_since_last_in, f_dst_mins_since_last_out, f_src_amt_ratio_24h, f_dst_amt_ratio_24h
    FROM features f JOIN trans t USING (txn_id) WHERE f_self_transfer = 0
    ORDER BY hash(f.txn_id) LIMIT {args.n}""").df()      # a fixed "random-looking" sample: same rows every run

# 2) every raw row that touches a sampled account
accts = pd.DataFrame({"a": sorted(set(sample.src) | set(sample.dst))})
con.register("accts", accts)
raw = con.execute("""
    SELECT txn_id, epoch(ts) / 60 AS minute, src, dst, amount_paid, amount_received FROM trans
    WHERE src IN (SELECT a FROM accts) OR dst IN (SELECT a FROM accts)""").df()
raw["minute"] = raw.minute.astype("int64")
raw["key"] = raw.minute * 10_000_000 + raw.txn_id          # orders rows by (time, txn_id)

# 3) per-account sorted lookups: what the account SENT and what it RECEIVED
sent, received = defaultdict(list), defaultdict(list)
for row in raw.itertuples():
    sent[row.src].append((row.key, row.minute, row.dst, row.amount_paid))
    received[row.dst].append((row.key, row.minute, row.src, row.amount_received))


def to_arrays(d):
    out = {}
    for acct, rows in d.items():
        rows.sort()
        out[acct] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
                     [r[2] for r in rows], np.array([r[3] for r in rows]))
    return out


sent, received = to_arrays(sent), to_arrays(received)
EMPTY = (np.array([], dtype="int64"), np.array([], dtype="int64"), [], np.array([]))


def window(table, acct, minute):
    """rows in [minute-1440, minute-1]  (24 hours, up to but NOT including the current minute)"""
    keys, minutes, others, amts = table.get(acct, EMPTY)
    lo = np.searchsorted(minutes, minute - 1440, side="left")
    hi = np.searchsorted(minutes, minute - 1, side="right")
    return others[lo:hi], amts[lo:hi]


def last_before(table, acct, key):
    """minute of the latest event strictly before (time, txn_id) = key, or None"""
    keys, minutes, _, _ = table.get(acct, EMPTY)
    i = int(np.searchsorted(keys, key, side="left")) - 1
    return int(minutes[i]) if i >= 0 else None


def capped_minutes_since(minute, prev):
    return 1440 if prev is None else min(minute - prev, 1440)


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    return (not pd.isna(a)) and (not pd.isna(b)) and abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))


mismatch = defaultdict(int)
for r in sample.itertuples():
    minute = int(pd.Timestamp(r.ts).timestamp() // 60)
    key = minute * 10_000_000 + int(r.txn_id)
    (out_s, out_s_amt), (in_s, _) = window(sent, r.src, minute), window(received, r.src, minute)
    (in_d, in_d_amt), (out_d, _) = window(received, r.dst, minute), window(sent, r.dst, minute)
    pair_cnt = sum(1 for o in out_s if o == r.dst)
    prev_any_src = max([m for m in (last_before(sent, r.src, key), last_before(received, r.src, key)) if m is not None], default=None)
    prev_any_dst = max([m for m in (last_before(sent, r.dst, key), last_before(received, r.dst, key)) if m is not None], default=None)
    checks = {
        "src_out_cnt": (len(out_s), r.f_src_out_cnt_24h),
        "src_out_distinct": (len(set(out_s)), r.f_src_out_distinct_24h),
        "src_in_cnt": (len(in_s), r.f_src_in_cnt_24h),
        "src_in_distinct": (len(set(in_s)), r.f_src_in_distinct_24h),
        "dst_in_cnt": (len(in_d), r.f_dst_in_cnt_24h),
        "dst_out_cnt": (len(out_d), r.f_dst_out_cnt_24h),
        "pair_cnt_24h": (pair_cnt, r.f_pair_cnt_24h),
        "src_gap_min": (capped_minutes_since(minute, prev_any_src), r.f_src_gap_min),
        "dst_gap_min": (capped_minutes_since(minute, prev_any_dst), r.f_dst_gap_min),
        "src_mins_since_last_in": (capped_minutes_since(minute, last_before(received, r.src, key)), r.f_src_mins_since_last_in),
        "dst_mins_since_last_out": (capped_minutes_since(minute, last_before(sent, r.dst, key)), r.f_dst_mins_since_last_out),
        "src_amt_ratio_24h": (r.amount_paid / out_s_amt.mean() if len(out_s_amt) and out_s_amt.mean() else np.nan, r.f_src_amt_ratio_24h),
        "dst_amt_ratio_24h": (r.amount_received / in_d_amt.mean() if len(in_d_amt) and in_d_amt.mean() else np.nan, r.f_dst_amt_ratio_24h),
    }
    for name, (python_val, sql_val) in checks.items():
        if not same(python_val, sql_val):
            mismatch[name] += 1

print(f"Recomputed {len(sample)} random transactions in Python and compared with the SQL features")
for name in ["src_out_cnt", "src_out_distinct", "src_in_cnt", "src_in_distinct", "dst_in_cnt", "dst_out_cnt",
             "pair_cnt_24h", "src_gap_min", "dst_gap_min", "src_mins_since_last_in", "dst_mins_since_last_out",
             "src_amt_ratio_24h", "dst_amt_ratio_24h"]:
    print(f"  {name:<24} mismatches: {mismatch[name]}")

print("\nData quality on the feature table:")
print(con.execute("""
    SELECT count(*) AS rows,
           count(DISTINCT txn_id) AS distinct_txn_ids,
           sum(CASE WHEN f_src_out_cnt_24h IS NULL THEN 1 ELSE 0 END) AS null_src_out_cnt,
           sum(CASE WHEN f_src_amt_ratio_24h IS NULL THEN 1 ELSE 0 END) AS senders_with_no_payment_in_prior_24h
    FROM features""").df().to_string(index=False))

print("\nSelf-transfers: the 'in' and 'out' event of one such transaction share a timestamp, so the gap and")
print("last-in/out features of a self-transfer can see its own twin event. How many are there, and are any laundering?")
print(con.execute("""
    SELECT split, count(*) AS self_transfers, sum(is_laundering) AS illicit
    FROM features WHERE f_self_transfer = 1 GROUP BY split ORDER BY min(ts)""").df().to_string(index=False))
