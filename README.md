# DataPilot

Tool-augmented LLM agent prototype for autonomous EDA, statistical reasoning and **evidence-verified** reports.
Research question: does a dedicated validation stage improve correctness, reliability and evidential support versus direct prompting (A) and a tool-using agent without validation (B)? C = full DataPilot.

> **Status (update):** the fix engine, SQL analyst, verified LLM narration and exact whole-file audit were added after a review; see "Fixing the data and asking open questions" and `docs/LIMITATIONS.md` item 0 for what has and has not been run. E1/E2 (tool accuracy, validator fault injection) are measured on real data. **E3 (A/B/C with an LLM) is NOT run** — no language model was reachable in the build environment. The research question is therefore still unanswered. See `docs/BENCHMARK_REPORT.md`, `docs/LIMITATIONS.md`.

## Setup (Python 3.12)
Linux/macOS:
```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
```
Windows (PowerShell):
```
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install -e . --no-deps
```
Real data: `python scripts/fetch_datasets.py penguins dabench` (Google Play needs Kaggle credentials; untested here). Provenance + SHA-256: `data/real/provenance.json`.

Optional LLM: install Ollama, `ollama pull qwen2.5:7b-instruct`, copy `.env.example` to env vars. Check with `python -m datapilot.cli llm-status`. Without a model the app says so and offers manual plans only — it never fabricates a plan or result.

## Run
```
streamlit run app/ui.py
python -m datapilot.cli profile  --data data/real/penguins/penguins.csv
python -m datapilot.cli run-plan --data data/real/penguins/penguins.csv --plan docs/example_plan_penguins.json
python -m datapilot.cli ask      --data data/real/penguins/penguins.csv --question "..." [--no-validation]   # needs LLM
python -m datapilot.cli rerun    --run-dir <run dir>        # reproduce + diff
```
## Any dataset, any size, and what is wrong with it
* Formats: CSV/TSV/TXT, Excel (.xlsx), JSON / JSON-lines, Parquet, SQLite.
* **Data-quality audit** (finds problems, changes nothing): `python -m datapilot.cli audit --data FILE [--json out.json]` or the UI's *Data & profile* tab. Checks: missing values, empty rows/columns, duplicate rows/columns, placeholders ("N/A", "undefined"), sentinel codes (-1, 999), numbers/dates stored as text, mixed types, case/whitespace/typo category variants, outliers, implausible values (heuristic), constant/ID-like columns, skew, class imbalance. Each issue has a count, example rows and is labelled `observed` or `heuristic`.
* **Large files:** by default files over 100 MB or 2M rows are rejected. Add `--sample-large` (CLI) / tick the sidebar box (UI) to analyse a reproducible uniform random sample (500k rows; files up to 20 GB are streamed). Every report then states that results describe the sample. Measured: a 3M-row, 133 MB CSV runs the full pipeline in ~24 s. Limits are in `datapilot/config.py`.

### Full-data engine for files of any size (DuckDB)
`python -m datapilot.cli run-plan --data BIG.csv --engine duckdb --plan plan.json` (also `--engine auto`, and the UI sidebar *Engine*). CSV/TSV/Parquet are scanned in place (first load converts a CSV once into a Parquet cache under `data/cache/duck`); describe, value_counts, group_aggregate, Pearson correlation, Welch t-test, one-way ANOVA and outlier_count are computed over **all rows** and independently re-checked by the validator with DuckDB's own functions. Everything else (rank tests, chi-square, regression, charts, SQL, any plan with cleaning rules) runs on a deterministic random sample (500k rows) and is labelled `engine=sample` in the evidence and report. Measured: 30M rows / 887 MB, 5 operations + validation + report in ~81 s (cached) on the build container. Equivalence with pandas: 222 comparisons on the 52 real tables + penguins, 0 mismatches.

## Fixing the data and asking open questions

* **Fix the issues the audit finds.** In *Data & profile* tick the fixes you want (`safe` ones are pre-ticked; `review` ones rest on an assumption
  or remove information) and press *Apply*. You get a cleaned copy, a log of what each fix changed, a standalone `*_cleaning.py` script that
  reproduces it with pandas alone, and a button to analyse the cleaned data. CLI: `python -m datapilot.cli clean --data file.csv --list`, then
  `--apply safe|all|<ids> --out cleaned.parquet --script clean.py`. Every parameter (which words are placeholders, how numbers/dates are written,
  which spelling wins, where the outlier fences are) is inferred from the data; nothing is keyed to a column name.
* **Ask anything in plain language.** Questions that fit a template (ranking, comparison, correlation, ...) use the fixed, fully-checked planner.
  Everything else (trends over time, percentages, several filters, top-N per group, derived measures) is answered by read-only SQL that the LLM
  writes, DataPilot guards (one SELECT, whitelisted functions, row/time limits), test-runs on a sample and, if it fails, sends back once with the
  database error. Text columns holding numbers or dates are given parsed twins (`<col>__num`, `<col>__date`) automatically.
  `DATAPILOT_PLANNER=auto|intent|sql|freeform` (default `auto`).
* **Answers are written by the LLM but verified.** After validation the model rewrites the computed results as a short answer; the text is kept only
  if every number and citation in it matches a stored result (`datapilot/reporting/narrate.py`). Results that fail independent re-computation are
  withheld, not shown with a warning. Set `DATAPILOT_NARRATE=0` to turn the written answer off. Privacy: the model receives aggregate result
  tables (at most 12 rows each), never the raw table; with a hosted model these leave your machine.
* Run folders under `data/runs/` contain absolute local paths and result tables: do not publish them (`.gitignore` excludes `data/`).


## Tests
```
pytest -q                       # everything
pytest -q tests/unit tests/integration tests/evaluation
```
## Experiments (no LLM needed)
```
python -m experiments.run_dabench_oracle
python -m experiments.run_validator_eval --split dev|heldout [--tag _x]
python -m experiments.run_e3 --trials 3      # arms A/B/C; needs Ollama; exits with code 3 and writes nothing if no model is reachable
```
Results: `experiments/results/`. Protocol: `docs/EVALUATION_PROTOCOL.md`.

## Layout
`datapilot/` ingestion, profiling, cleaning, planning (LLM + plan validator), tools (allowlisted ops, isolated worker, SQL guard), validation (layers A–D), reporting (claims, evidence, report), storage (SQLite), workflow (state machine), cli · `app/ui.py` Streamlit · `experiments/` · `tests/` · `docs/`.
