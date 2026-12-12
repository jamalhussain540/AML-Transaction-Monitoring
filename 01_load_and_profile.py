"""Step 1: load the IBM AML (HI-Small) files into DuckDB and profile them.

Run:  python 01_load_and_profile.py --trans HI-Small_Trans.csv --accounts HI-Small_accounts.csv

Why DuckDB: the transactions file has about 5 million rows. DuckDB runs SQL on a file
like this on a normal laptop, with no server to set up.
"""
import argparse
import os
import duckdb

parser = argparse.ArgumentParser()
parser.add_argument("--trans", required=True)
parser.add_argument("--accounts", required=True)
parser.add_argument("--db", default="aml.duckdb")
args = parser.parse_args()

if os.path.exists(args.db):
    os.remove(args.db)
con = duckdb.connect(args.db)

# The raw file has two columns both called "Account" (sender and receiver), so we
# give every column an explicit name instead of trusting the header.
con.execute(f"""
CREATE TABLE trans AS
SELECT
    row_number() OVER ()                      AS txn_id,       -- original file order
    ts,
    from_bank, from_acct, to_bank, to_acct,
    amount_received, receiving_currency,
    amount_paid, payment_currency,
    payment_format,
    is_laundering,
    from_bank || '_' || from_acct             AS src,          -- account key = bank + account
    to_bank   || '_' || to_acct               AS dst
FROM read_csv('{args.trans}',
    header = true,
    names = ['ts','from_bank','from_acct','to_bank','to_acct',
             'amount_received','receiving_currency','amount_paid','payment_currency',
             'payment_format','is_laundering'],
    types = {{'ts':'TIMESTAMP','from_bank':'VARCHAR','from_acct':'VARCHAR',
              'to_bank':'VARCHAR','to_acct':'VARCHAR',
              'amount_received':'DOUBLE','receiving_currency':'VARCHAR',
              'amount_paid':'DOUBLE','payment_currency':'VARCHAR',
              'payment_format':'VARCHAR','is_laundering':'INTEGER'}},
    timestampformat = '%Y/%m/%d %H:%M')
""")

con.execute(f"""
CREATE TABLE accounts AS
SELECT * FROM read_csv('{args.accounts}', header = true, all_varchar = true)
""")


def show(title, sql):
    print(f"\n=== {title}")
    print(con.execute(sql).df().to_string(index=False))


show("Row counts and illicit rate", """
SELECT count(*) AS transactions,
       sum(is_laundering) AS illicit,
       round(100.0 * sum(is_laundering) / count(*), 4) AS illicit_pct,
       min(ts) AS first_ts, max(ts) AS last_ts,
       count(DISTINCT src) AS sending_accounts,
       count(DISTINCT dst) AS receiving_accounts
FROM trans""")

show("Transactions and illicit by day", """
SELECT CAST(ts AS DATE) AS day, count(*) AS txns, sum(is_laundering) AS illicit,
       round(100.0 * sum(is_laundering) / count(*), 3) AS illicit_pct
FROM trans GROUP BY 1 ORDER BY 1""")

show("Payment format", """
SELECT payment_format, count(*) AS txns, sum(is_laundering) AS illicit,
       round(100.0 * sum(is_laundering) / count(*), 3) AS illicit_pct
FROM trans GROUP BY 1 ORDER BY 2 DESC""")

show("Cross-bank and cross-currency vs illicit rate", """
SELECT (from_bank <> to_bank) AS cross_bank,
       (receiving_currency <> payment_currency) AS cross_currency,
       count(*) AS txns, sum(is_laundering) AS illicit,
       round(100.0 * sum(is_laundering) / count(*), 3) AS illicit_pct
FROM trans GROUP BY 1, 2 ORDER BY 1, 2""")

show("Sanity checks", """
SELECT sum(CASE WHEN src = dst THEN 1 ELSE 0 END) AS self_transfers,
       sum(CASE WHEN amount_paid <= 0 THEN 1 ELSE 0 END) AS nonpositive_amounts,
       sum(CASE WHEN ts IS NULL THEN 1 ELSE 0 END) AS null_ts,
       count(DISTINCT payment_currency) AS currencies
FROM trans""")

show("Accounts file", "SELECT count(*) AS rows, count(DISTINCT \"Account Number\") AS distinct_accounts FROM accounts")
print("\nAccounts columns:", [r[0] for r in con.execute("DESCRIBE accounts").fetchall()])
con.close()
