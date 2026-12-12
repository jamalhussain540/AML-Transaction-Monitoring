# Model card: AML alert prioritization (v2)

## 1. What this is
A system that scores bank transactions so analysts review the riskiest first. It was built and tested on IBM's synthetic AML benchmark (`HI-Small`). It is a learning and portfolio project, not a production system. Built with Claude (Anthropic) as a coding partner. I ran the pipeline on my own computer on Dec 12, 2026, and the numbers below come from that run unless marked "first build run", which means an earlier run that I have not re-checked.

## 2. Data
- 5,078,345 transactions in total over 18 days (Sep 1-18, 2022). 5,177 are laundering (0.102%). The data is synthetic and the labels are complete.
- Split by time, never at random, because a bank scores future transactions:

| Period | Days | Transactions | Laundering | Laundering rate |
|---|---|---|---|---|
| Train | Sep 2-6 (Sep 1 dropped as burn-in) | 2,134,000 | 2,208 | 0.103% |
| Validation | Sep 7-8 | 965,524 | 1,036 | 0.107% |
| Test | Sep 9-18 | 863,900 | 1,611 | 0.186% |

- **Burn-in:** features need up to 24 hours of history, so on Sep 1 every account looks new. Sep 1 is excluded from training only.
- **Test windows:** I report two. `Sep 9-10` has normal volume (862,792 transactions, 956 laundering). `Sep 11-18` holds only 1,108 transactions and 655 of them are laundering (mostly the tail ends of laundering schemes that finish late). That mix is an artifact of how the data was generated, so it flatters any model. **The Sep 9-10 numbers are the headline.**
- The laundering rate rises from train to test, so precision is not comparable across periods. Recall and rank-based measures are.

## 3. Features (29 total)
Every feature uses only information available before the transaction:
- **The transaction:** amount, round-number flag, cross-bank, self-transfer, currency conversion, USD flag, hour, payment format.
- **The sender's last 24 hours:** payments sent, distinct receivers, payments received, distinct senders, minutes since last activity and since money last arrived, amount versus the account's own 24-hour average.
- **The receiver's last 24 hours:** the same measures from the receiving side.
- **The pair:** payments from this sender to this receiver in the last 24 hours.

Left out on purpose: calendar date, account and bank IDs, currency identity, and any cumulative history (see section 7).

`03_check_features.py` recomputes the features in plain Python for 3,000 random transactions (13 feature checks each) and compares them with the SQL: 0 mismatches.

## 4. Systems compared
1. **Threshold rules:** six rules (velocity, fan-out, fan-in, large amount, rapid pass-through, dormancy), alert if any fires. Thresholds are tuned on train only, to fit an alert budget. At every budget the search kept at most the fan-in rule (and nothing at the smallest budgets), because every other rule fires on too many normal transactions to fit a small alert budget.
2. **Transaction-only model:** XGBoost on the 14 transaction features, with no account history.
3. **XGBoost model:** all 29 features. Trained on all laundering rows plus a 10% sample of normal rows from train (215,387 rows), stopped early on validation PR-AUC (247 trees on the Dec 12, 2026 run; an earlier run on a different setup stopped at 66). Scored once on test.

## 5. Results (test period, never used for training or tuning)
Test days Sep 9-10, comparing systems at the **same number of alerts**:

| Alerts reviewed | % of all transactions | XGBoost: laundering caught | XGBoost: precision | Transaction-only model: caught |
|---|---|---|---|---|
| 431 | 0.05% | 33.6% | 74.5% | 5.2% |
| 863 | 0.10% | 42.9% | 47.5% | 7.9% |
| 2,157 | 0.25% | 50.2% | 22.3% | 15.3% |
| 4,314 | 0.50% | 57.1% | 12.7% | 22.6% |

- **Threshold rules** (same period; first build run): 1,521 alerts caught under 0.1%; 4,836 alerts caught 0.4%; 9,554 alerts caught 3.3%. See the limits below before reading too much into that.
- **PR-AUC** (Sep 9-10): XGBoost 0.408, transaction-only 0.035. Full test period: XGBoost 0.551 on the first run (not re-checked after the rerun). A model with no skill would score about the laundering rate (0.001-0.002).
- **What the history features add:** at 0.25% of transactions reviewed, the XGBoost model catches 50.2% versus 15.3% for the transaction-only model. Account behaviour carries most of the signal.
- **Run-to-run noise:** before the row order was fixed, three runs of the same code gave Sep 9-10 PR-AUC between 0.405 and 0.414, and early stopping landed anywhere from 66 to 222 trees. The pipeline now sorts the rows, but a rerun on a different computer with different package versions still moved the results slightly: early stopping landed at 247 trees (66 on the first run), Sep 9-10 PR-AUC was 0.408 (0.409), and recall at 0.25% reviewed was 50.2% (50.3%). Differences of that size are noise. The numbers in this card are from the Dec 12, 2026 run.

## 6. Explanations and case notes
- **Reason codes:** SHAP splits each score into one contribution per feature. The top three features pushing a score up become plain-English reasons. The biggest drivers across the alert queue: ACH payment format, how quickly the sender passes money on, whether sender and receiver are the same account, the payment amount.
- **Case notes:** the Claude API drafts a short note from the facts only (IDs, amount, reason codes). `validate()` rejects any note containing a number, account ID or time phrase not in the facts, a spelled-out number, or a conclusion such as "confirmed" or "criminal". A rejected draft gets one retry, then falls back to a plain template, so unchecked AI text never reaches an investigator.
- **Tested:** 8 hand-made test cases (7 bad notes, 1 good) all behave as expected, including a catch found and fixed during testing (a converted time unit slipped through because the digit appeared elsewhere in the facts).
- **Template notes:** 100 of 100 pass the check, as they should.
- **Live Claude pass rate: not measured.** The live Claude step (`python run_all.py --claude`) has not been run, so no pass rate is reported.

## 7. Monitoring and what changed from version 1
- **Drift:** PSI compares each feature's distribution in train versus test. Today all 29 of 29 features score under 0.10 (largest: 0.047).
- **Version 1** also used cumulative features (account age, total prior transactions, all-time pair count). Its PSI check (first build run, not re-run on my computer) found 12 features above 0.25 (largest 8.5), because the data starts empty on Sep 1 and histories simply grow with time. Those features measured how long the data had been running, not risk. Version 2 uses 24-hour windows and capped gaps.
- **Disclosure:** in the first build run, version 1 scored a higher PR-AUC on Sep 9-10 (0.533 versus about 0.41). Version 1's test results were seen before the drift was diagnosed. The change was made because of the drift evidence, not the scores, and the version 2 test numbers come from a single scoring run. Version 2 is the one to trust.
- **In production:** track PSI weekly, track alert precision from investigator outcomes, and retrain if PSI passes 0.25 or precision falls well below its launch level.

## 8. Limits (read these before quoting any number)
- **Synthetic data.** The laundering behaviour comes from IBM's generator. Payment format "ACH" is the strongest signal here (87% of laundering is ACH) because of how the generator works, not because ACH is a real red flag. Results on real bank data would differ.
- **The rules baseline is simple.** Real monitoring systems have many more rules, tuned for years. Money received and sent within 5 minutes catches 50% of laundering on its own, but would alert on 7.2% of all transactions (62,112 alerts; first build run). The comparison shows that useful signals must be combined; it does not prove rules are bad.
- **Amounts are not converted between currencies.** The data has 15 currencies and no exchange rates, so amount features compare an account only against its own history.
- **No network features.** The model scores one transaction at a time. Following money through connected accounts (cycles, fan-out then fan-in) is the obvious next step.
- **Labels arrive instantly.** In a real bank, confirmed outcomes come days or weeks later.
- **The checker verifies numbers, not meaning.** A note can pass and still be misleading. A human reviewer stays in the loop.
- **Scores are for ranking.** They were trained on a sample of normal rows, so they are not calibrated probabilities.
- **No fairness review is possible.** The data holds no customer attributes.

## 9. Results by laundering scheme
Not yet run. It needs `HI-Small_Patterns.txt` in the `data/` folder (`08_pattern_eval.py`).
