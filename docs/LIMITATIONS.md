# Known limitations and unfinished work
0. **Added after the first review, not yet run on your machine with a real LLM:** the SQL analyst (`planning/sql_analyst.py`), LLM narration (`reporting/narrate.py`), the DuckDB exact audit (`engine/duck_audit.py`) and the UI fix panel were written in an environment where pydantic, sqlglot, duckdb and Streamlit could not be installed. The pure-pandas parts (cleanops, fixes, quality, narration verifier) were executed and tested on 10 real tables; the rest are compiled and covered by new tests (`test_sql_analyst.py`) that you must run: `pytest -q`.
0b. **Fix engine limits.** Fixes are proposed only for what the audit detects; imputation/capping are proposed for columns that are already numeric, so after a conversion fix run the audit again (the UI does this when you press *Analyse the cleaned data*). Suffix letters (k/M/B) are read as multipliers only when the column uses them and are labelled `review`. Day/month order is only trusted when a value proves it.
0c. **SQL analyst limits.** SQLite dialect only; dates must be parsed to the `__date` twin first; the independent validator re-runs the same SQL, so it checks execution and sampling, not whether the SQL means what the question meant. Read the shown query.
1. **E3 not run** (no LLM reachable). No A/B/C numbers exist; nothing here shows validation improves LLM-agent answers.
2. **Google Play dataset not obtained** (Kaggle blocked). `scripts/fetch_datasets.py googleplay` is untested. E2 used Palmer Penguins + InfiAgent-DABench tables.
3. LLM planning path is tested only with a labelled test double (`StubLLM`), never with a real model.
4. E1 uses developer-written plans (oracle planner): it measures tools, not an agent. E1 covers only 29 simple summary-stat/correlation questions.
5. E2 injectors and validators share an author: results are optimistic and cover designed fault classes only. Layer-D causal/overclaim checks are lexical heuristics; paraphrases can evade them (one miss observed).
6. Held-out split was used for debugging after run 1 (defects fixed afterwards); post-fix rerun is therefore NOT held-out.
7. Supports 13 ops only (OLS linear regression added; no logistic regression/ML), no multiple tables joins beyond guarded SELECT.
8. Statistical assumptions of independence/linearity cannot be verified and are reported as such.
9. UI: verified by headless launch + screenshot and integration tests; no browser-click end-to-end test. Real-data end-to-end runs live in tests/integration (marker realdata).
10. Literature matrix has UNVERIFIED cells (see file). Paper draft makes no novelty claim.

## "Any dataset, any size" - what is and is not true
* Formats: CSV/TSV/TXT, .xlsx, JSON/JSON-lines, Parquet, SQLite. Not supported: legacy .xls, multi-sheet joins, nested JSON beyond flattening, images/text corpora.
* Files over 100 MB / 2M rows are rejected unless sampling is enabled; with sampling the analysis covers a random sample (default 500k rows) and the report says so. Estimates from a sample carry sampling error that DataPilot does not quantify. Excel/JSON/Parquet are loaded fully into memory before sampling, so they are bounded by RAM (100 MB file limit applies).
* Streamlit uploads are limited by the file-size limit; use the CLI for larger files.
* The audit uses fixed rules (documented thresholds). It can miss problems (e.g. semantic errors only domain knowledge reveals) and `heuristic` items can be false alarms; on 52 real tables it was spot-checked, not validated against ground truth.
* "Proper answers" are only as good as the plan: without an LLM only manual plans run, and the LLM planning path has not been evaluated with a real model (E3 harness `experiments/run_e3.py` is written and plumbing-tested with a test double, never run with a model).

## DuckDB full-data engine - limits
* Full-data operations: describe, value_counts, group_aggregate, Pearson correlation, Welch t-test, one-way ANOVA, outlier_count. All other operations (Spearman/Kendall, Mann-Whitney, Kruskal, chi-square, regression, charts, sql_query) and any plan with cleaning rules use the 500k-row sample; results are marked engine=sample and the report says so.
* Normality (Shapiro-Wilk) and Levene-based diagnostics use deterministic samples of <= 5000 values; the validator does not recheck them. Row filtering shares one SQL builder between tool and validator (not independently recomputed).
* The data-quality audit and profile run on the sample, not on all rows; rare problems can be missed and counts are sample counts.
* DuckDB types only BIGINT/DOUBLE/VARCHAR for CSV (matching pandas' text-dates behaviour); malformed CSV rows cannot be skipped in this engine; Excel/JSON are not supported by it.
* Speed: parsing a CSV once costs minutes at tens of millions of rows (cached afterwards). The worker's wall-clock limit (exec_timeout_s, 120 s) can be hit on slow disks. Tested up to 30M rows / 887 MB only; 'any size' beyond that is untested. Postgres/Supabase connector not built.
