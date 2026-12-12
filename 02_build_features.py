"""Step 2: run 02_features.sql, then save the feature table as a parquet file for modelling.

Run:  python 02_build_features.py --db aml.duckdb --out features.parquet
"""
import argparse
import time
import duckdb

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="aml.duckdb")
parser.add_argument("--sql", default="02_features.sql")
parser.add_argument("--out", default="features.parquet")
parser.add_argument("--memory", default="5GB", help="DuckDB memory limit; lower it on a small laptop")
args = parser.parse_args()

con = duckdb.connect(args.db)
con.execute(f"PRAGMA memory_limit='{args.memory}'")
con.execute("PRAGMA temp_directory='duckdb_tmp'")

sql = open(args.sql, encoding="utf-8").read()
# each statement in the .sql file ends with a semicolon at the end of a line;
# split there and run the CREATE TABLE statements one by one, timing each
statements = [s.strip() for s in sql.split(";\n")]
statements = [s for s in statements if "CREATE" in s]
for stmt in statements:
    name = stmt.split("TABLE")[1].split("AS")[0].strip()
    t0 = time.time()
    con.execute(stmt)
    print(f"built {name:<14} in {time.time() - t0:6.1f}s", flush=True)

print(con.execute("""
    SELECT split, count(*) AS txns, sum(is_laundering) AS illicit,
           round(100.0 * sum(is_laundering) / count(*), 4) AS illicit_pct,
           min(day) AS first_day, max(day) AS last_day
    FROM features GROUP BY split ORDER BY min(ts)""").df().to_string(index=False))

# sorted by txn_id so every run feeds the model the rows in the same order (otherwise results shift slightly)
con.execute(f"COPY (SELECT * FROM features ORDER BY txn_id) TO '{args.out}' (FORMAT PARQUET)")
print("saved", args.out)
con.close()
