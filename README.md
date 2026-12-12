# AML transaction monitoring and alert prioritization

A bank cannot review every transaction. This project ranks transactions so analysts see the most suspicious ones first, then compares systems at the same number of alerts:

1. simple threshold rules, the kind many monitoring systems start with,
2. a model that sees only the transaction itself,
3. an XGBoost model that also sees each account's recent behavior, computed in SQL (DuckDB).

It adds SHAP reason codes for each alert, a drift check (PSI), and a step that drafts case notes with the Claude API and rejects any note containing numbers that are not in the source facts.

**Built with Claude.** I used Claude (Anthropic) as a coding partner to build this. I ran the full pipeline on my own computer on Dec 12, 2026, and the numbers below come from that run.

## Data

IBM's synthetic AML benchmark, `HI-Small`: 5,078,345 transactions over 18 days in September 2022, with complete laundering labels. It is synthetic, so no real customer data is involved, and results on a real bank's data would differ. The data is not stored in this repo. Download it from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (the dataset is described in the [IBM AML-Data repo](https://github.com/IBM/AML-Data)).

## Results

Test days Sep 9-10, which the model never saw in training or tuning. Both models review the same number of alerts:

| Alerts reviewed | % of transactions | XGBoost: laundering caught | XGBoost: precision | Transaction-only model: caught |
|---|---|---|---|---|
| 431 | 0.05% | 33.6% | 74.5% | 5.2% |
| 863 | 0.10% | 42.9% | 47.5% | 7.9% |
| 2,157 | 0.25% | 50.2% | 22.3% | 15.3% |
| 4,314 | 0.50% | 57.1% | 12.7% | 22.6% |

- Account behavior carries most of the signal. At 0.25% of transactions reviewed, XGBoost catches 50.2% of laundering against 15.3% for the transaction-only model.
- PR-AUC on Sep 9-10 is 0.408 for XGBoost and 0.035 for the transaction-only model.
- All 29 features have a PSI under 0.10 between train and test. The largest is 0.047.
- A plain-Python recheck of 13 features on 3,000 random transactions matched the SQL with 0 mismatches.

Read [MODEL_CARD.md](MODEL_CARD.md) before quoting any number. It covers the time split, what changed from version 1, and the limits. The main limits are that the data is synthetic and that the rules baseline is simple.

The live Claude step for case notes (`--claude`) has not been run, so no pass rate is reported. The checker itself was tested on 8 hand-made cases.

## Run it yourself

Needs Python 3.10 or newer.

1. `pip install -r requirements.txt`
2. Put these files from Kaggle in the `data/` folder:
   - `HI-Small_Trans.csv`
   - `HI-Small_accounts.csv`
   - `HI-Small_Patterns.txt` (optional, adds results by laundering scheme)
3. `python run_all.py` (about 10 minutes). If DuckDB runs out of memory, try `python run_all.py --memory 3GB`.
4. Optional, for AI-drafted case notes: set `ANTHROPIC_API_KEY` in your terminal, then `python run_all.py --claude`. Keep the key in your environment and never put it in a file or commit it.

Small differences from the numbers above are normal on a different computer or with different package versions.

## What each script does

| Script | What it does |
|---|---|
| `01_load_and_profile.py` | Loads the CSVs into DuckDB and prints a profile of the data |
| `02_features.sql`, `02_build_features.py` | Builds all model features in SQL, using only information available before each transaction |
| `03_check_features.py` | Recomputes features a second way in plain Python to check they use only the past |
| `04_rules_vs_model.py` | Rules baseline, XGBoost, and a transaction-only model, compared at the same alert volume |
| `05_explain_and_monitor.py` | SHAP reason codes for each alert and a PSI drift check |
| `06_narratives.py` | Case notes plus the automatic number check (also has a self-test) |
| `07_export_for_dashboard.py` | Flat CSV files for Tableau or Power BI, plus a preview chart |
| `08_pattern_eval.py` | Results by laundering scheme type (needs the Patterns file; not yet run) |

## License

MIT, see [LICENSE](LICENSE). The IBM data is not included and keeps its own terms.
