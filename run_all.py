"""Run the whole AML project, start to finish, with one command.

    python run_all.py                 # everything except the live Claude API step
    python run_all.py --claude        # also draft case notes with the Claude API (needs ANTHROPIC_API_KEY)

Put the Kaggle files in the data/ folder first:
    data/HI-Small_Trans.csv
    data/HI-Small_accounts.csv
    data/HI-Small_Patterns.txt        (optional; adds the results-by-scheme step)

Expect about 10 minutes on a normal laptop. Intermediate files go to work/, results go to results/.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
parser = argparse.ArgumentParser()
parser.add_argument("--claude", action="store_true", help="draft notes with the Claude API (your key stays on your computer)")
parser.add_argument("--memory", default="5GB", help="DuckDB memory limit")
args = parser.parse_args()

for f in ["data/HI-Small_Trans.csv", "data/HI-Small_accounts.csv"]:
    if not os.path.exists(f):
        sys.exit(f"Missing {f}. Download it from Kaggle and put it in the data/ folder.")
os.makedirs("work", exist_ok=True)
os.makedirs("results", exist_ok=True)

steps = [
    ("1  load and profile the data", ["01_load_and_profile.py", "--trans", "data/HI-Small_Trans.csv",
                                      "--accounts", "data/HI-Small_accounts.csv", "--db", "work/aml.duckdb"]),
    ("2  build SQL features", ["02_build_features.py", "--db", "work/aml.duckdb", "--sql", "02_features.sql",
                               "--out", "work/features.parquet", "--memory", args.memory]),
    ("3  check features use only the past", ["03_check_features.py", "--db", "work/aml.duckdb"]),
    ("4  rules vs model", ["04_rules_vs_model.py", "--features", "work/features.parquet", "--out", "results"]),
    ("5  SHAP reasons and drift check", ["05_explain_and_monitor.py", "--features", "work/features.parquet",
                                         "--results", "results"]),
    ("6a test the narrative checker", ["06_narratives.py", "--selftest", "--alerts", "results/alert_queue.csv"]),
    ("6b case notes (template, no AI)", ["06_narratives.py", "--mode", "template", "--n", "100",
                                         "--alerts", "results/alert_queue.csv", "--out", "results/narratives.csv"]),
]
if args.claude:
    steps.append(("6c case notes drafted by Claude", ["06_narratives.py", "--mode", "claude", "--n", "100",
                                                     "--alerts", "results/alert_queue.csv",
                                                     "--out", "results/narratives_claude.csv"]))
steps.append(("7  dashboard files and chart", ["07_export_for_dashboard.py", "--features", "work/features.parquet",
                                              "--results", "results"]))
if os.path.exists("data/HI-Small_Patterns.txt"):
    steps.append(("8  results by laundering scheme", ["08_pattern_eval.py", "--patterns", "data/HI-Small_Patterns.txt",
                                                     "--results", "results"]))

for name, cmd in steps:
    print(f"\n{'=' * 90}\nSTEP {name}\n{'=' * 90}", flush=True)
    t0 = time.time()
    result = subprocess.run([sys.executable] + cmd, text=True, capture_output=True)
    print(result.stdout[-6000:], flush=True)
    if result.returncode != 0:
        print(result.stderr[-3000:])
        sys.exit(f"STEP {name} failed")
    print(f"(done in {time.time() - t0:.0f}s)")
print("\nAll steps finished. Results are in the results/ folder.")
