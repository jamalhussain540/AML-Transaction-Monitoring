-- Step 2: feature engineering in SQL (DuckDB).
--
-- VERSION 2 NOTE: version 1 also used cumulative features (account age, total prior events, all-time
-- pair count). The PSI drift check showed these changed enormously between the train and test periods
-- (PSI above 8), because the data starts empty on Sep 1 and every account's history simply grows with
-- time. They measured "how long has the dataset been running", not risk. Version 2 keeps only
-- windowed or capped features that mean the same thing on day 2 and on day 10.
--
-- THE ONE RULE: a feature for a transaction may only use what the bank could already
-- see BEFORE that transaction. Otherwise the model "cheats" and the results mean nothing.
--   * 24-hour features look at the 24 hours up to, but NOT including, the current minute.
--   * "all history" features use ROWS ... 1 PRECEDING, so they never include the row itself.

-- ---------------------------------------------------------------------------
-- 2a. One row per account per transaction, from that account's point of view.
--     Every transaction creates two events: an 'out' for the sender, an 'in' for the receiver.
--     This lets one window function see an account's whole history (sends AND receives).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE events AS
SELECT txn_id, ts, src AS acct, 'out' AS dir, dst AS other, amount_paid     AS amt FROM trans
UNION ALL
SELECT txn_id, ts, dst AS acct, 'in'  AS dir, src AS other, amount_received AS amt FROM trans;

-- ---------------------------------------------------------------------------
-- 2b. Behaviour of each account in the window before each event.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE event_feats AS
SELECT
    txn_id, dir,
    -- velocity and fan-out / fan-in over the previous 24 hours
    count(*)               FILTER (WHERE dir = 'out') OVER w24  AS out_cnt_24h,
    count(*)               FILTER (WHERE dir = 'in')  OVER w24  AS in_cnt_24h,
    count(DISTINCT other)  FILTER (WHERE dir = 'out') OVER w24  AS out_distinct_24h,
    count(DISTINCT other)  FILTER (WHERE dir = 'in')  OVER w24  AS in_distinct_24h,
    -- how recently was this account active?  Capped at 24 hours (1,440 minutes): beyond that it is
    -- simply "quiet for a day or more". Capping keeps the feature comparable between the first
    -- days of the data (everyone looks new) and the later days.
    least(coalesce(date_diff('minute', lag(ts) OVER wfull, ts), 1440), 1440)                           AS gap_min,
    -- pass-through: how recently did money come in / go out of this account? (same 24h cap)
    least(coalesce(date_diff('minute', max(ts) FILTER (WHERE dir = 'in')  OVER wall, ts), 1440), 1440) AS mins_since_last_in,
    least(coalesce(date_diff('minute', max(ts) FILTER (WHERE dir = 'out') OVER wall, ts), 1440), 1440) AS mins_since_last_out,
    -- is this amount unusual for the account? ratio to its own average over the previous 24 hours
    CASE WHEN dir = 'out'
         THEN amt / nullif(avg(amt) FILTER (WHERE dir = 'out') OVER w24, 0)
         ELSE amt / nullif(avg(amt) FILTER (WHERE dir = 'in')  OVER w24, 0) END AS amt_ratio_24h
FROM events
WINDOW
    w24   AS (PARTITION BY acct ORDER BY ts
              RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 minute' PRECEDING),
    wall  AS (PARTITION BY acct ORDER BY ts, txn_id
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
    wfull AS (PARTITION BY acct ORDER BY ts, txn_id);

-- ---------------------------------------------------------------------------
-- 2c. Has this sender paid this same receiver in the last 24 hours?
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE pair_feats AS
SELECT txn_id,
       count(*) OVER (PARTITION BY src, dst ORDER BY ts
                      RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 minute' PRECEDING) AS pair_cnt_24h
FROM trans;

-- ---------------------------------------------------------------------------
-- 2d. Final table: one row per transaction, label, split, and all model features (f_*).
--
-- TIME SPLIT (never a random split; a bank scores FUTURE transactions):
--   train = Sep 1-6, validation = Sep 7-8, test = Sep 9 onward.
-- Absolute date is NOT a feature: late-dataset rows are mostly laundering in this
-- synthetic data, and a model that learned "late date = illicit" would learn nothing real.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE features AS
SELECT
    t.txn_id, t.ts, CAST(t.ts AS DATE) AS day, t.src, t.dst,
    t.from_bank, t.to_bank, t.amount_paid, t.payment_currency, t.payment_format,
    t.is_laundering,
    CASE WHEN t.ts <  TIMESTAMP '2022-09-07' THEN 'train'
         WHEN t.ts <  TIMESTAMP '2022-09-09' THEN 'val'
         ELSE 'test' END AS split,

    -- transaction itself
    ln(1 + t.amount_paid)                                   AS f_log_amount,
    CAST(t.amount_paid % 100 = 0 AS INTEGER)                AS f_round_100,
    CAST(t.from_bank <> t.to_bank AS INTEGER)               AS f_cross_bank,
    CAST(t.src = t.dst AS INTEGER)                          AS f_self_transfer,
    CAST(t.receiving_currency <> t.payment_currency AS INTEGER) AS f_cross_currency,
    CAST(t.payment_currency = 'US Dollar' AS INTEGER)       AS f_is_usd,
    hour(t.ts)                                              AS f_hour,
    CAST(t.payment_format = 'ACH' AS INTEGER)               AS f_fmt_ach,
    CAST(t.payment_format = 'Cheque' AS INTEGER)            AS f_fmt_cheque,
    CAST(t.payment_format = 'Credit Card' AS INTEGER)       AS f_fmt_credit_card,
    CAST(t.payment_format = 'Cash' AS INTEGER)              AS f_fmt_cash,
    CAST(t.payment_format = 'Reinvestment' AS INTEGER)      AS f_fmt_reinvestment,
    CAST(t.payment_format = 'Wire' AS INTEGER)              AS f_fmt_wire,
    CAST(t.payment_format = 'Bitcoin' AS INTEGER)           AS f_fmt_bitcoin,
    p.pair_cnt_24h                                          AS f_pair_cnt_24h,

    -- the sender's recent behaviour
    s.out_cnt_24h        AS f_src_out_cnt_24h,
    s.out_distinct_24h   AS f_src_out_distinct_24h,
    s.in_cnt_24h         AS f_src_in_cnt_24h,
    s.in_distinct_24h    AS f_src_in_distinct_24h,
    s.gap_min            AS f_src_gap_min,
    s.mins_since_last_in AS f_src_mins_since_last_in,
    s.amt_ratio_24h      AS f_src_amt_ratio_24h,

    -- the receiver's recent behaviour
    d.in_cnt_24h         AS f_dst_in_cnt_24h,
    d.in_distinct_24h    AS f_dst_in_distinct_24h,
    d.out_cnt_24h        AS f_dst_out_cnt_24h,
    d.out_distinct_24h   AS f_dst_out_distinct_24h,
    d.gap_min            AS f_dst_gap_min,
    d.mins_since_last_out AS f_dst_mins_since_last_out,
    d.amt_ratio_24h      AS f_dst_amt_ratio_24h
FROM trans t
JOIN event_feats s ON s.txn_id = t.txn_id AND s.dir = 'out'
JOIN event_feats d ON d.txn_id = t.txn_id AND d.dir = 'in'
JOIN pair_feats  p ON p.txn_id = t.txn_id;
