# Build status (verified)
Blockers: B1 no LLM reachable (E3 blocked); B2 Kaggle blocked (Google Play unavailable); B3 some paper hosts unreachable (literature cells UNVERIFIED).
Done and tested: ingestion, profiling, cleaning, plan schema/validator, executor+worker isolation, SQL guard, validation layers A-D, claim/report generation, SQLite store, state machine, CLI, Streamlit UI, E1, E2.
Last full run: `pytest -q` -> 194 tests passed (Python 3.12.3). Added after delivery 1: linear_regression op (independent numpy recompute in layer B, VIF/residual diagnostics in layer C, template claims), Holm-adjusted p-values in the multiplicity finding. Dev E2 rerun after these changes: 0/27 clean FAIL, 457/457 detected (regression check only; regression op has no injected-fault coverage yet).
UI verified: Streamlit launched headless and rendered a registered real dataset, its profile and the "model not reachable" notice with no exceptions (docs/img/ui_screenshot.png). Analyze/Results flows are covered by integration tests, not browser clicks.
Added in delivery 3: data-quality audit (`datapilot/quality.py`, CLI `audit`, UI), large-file sampling (disclosed in the report, reproducible, 3M rows/133 MB in ~24 s), Excel/JSON/Parquet loaders, E3 harness (`experiments/run_e3.py`, plumbing-tested with a labelled test double only).
Added in delivery 4: DuckDB full-data engine (engine/duck.py, duck_ops.py, validation/duck_checks.py), Parquet cache, UI/CLI engine switch; 211 tests pass.
Not done: E3, Google Play E2E, real-LLM planning test. See LIMITATIONS.md.
