# Architecture

```
 CSV/SQLite ──ingestion──▶ profile ──▶ Planning agent (LLM, optional) ─▶ Plan (pydantic, allowlisted ops)
                                              │ plan validator (schema, columns, op params)
                                              ▼
                       Executor (deterministic, NOT an LLM)  ── worker subprocess: timeout, RLIMIT_AS, no sockets
                       cleaning rules → derived cols; ops registry (12) ; SQL guard (read-only)
                                              ▼
                                       ExecutionRecord (result IDs, dataset/plan/cleaning hashes)
                                              ▼
                  Validation agent: A execution/schema/range · B independent recompute + integrity
                                    C statistical suitability · D claim-to-evidence  → PASS/WARN/FAIL
                                              │ FAIL (LLM plans only, max 1 repair) ──▶ back to Planning
                                              ▼
              Report: template claims (no LLM text) → layer D verifies → Markdown/HTML; failing claims withheld
                                              ▼
                              SQLite RunStore (runs, events) · reproduce()
```
States: CREATED→PROFILED→PLANNING→{NEEDS_CLARIFICATION|UNSUPPORTED|LLM_UNAVAILABLE|PLAN_FAILED|EXECUTING}→VALIDATING→REPAIRING→REPORTING→DONE/FAILED; illegal transitions raise.
Ops (13): describe, value_counts, group_aggregate, correlation, ttest_welch, mann_whitney, anova_oneway, kruskal, chi2_independence, linear_regression, outlier_count, chart, sql_query.
Three agents: Profiling (deterministic profile), Planning (LLM-backed), Validation (deterministic checks).
