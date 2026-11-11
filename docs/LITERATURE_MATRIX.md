# Literature matrix

Status legend: **V** = verified from the primary source (arXiv/medRxiv abstract page or the official GitHub README fetched during this build); **U** = UNVERIFIED (source unreachable here, or not read in full). Only what was read is stated. **No novelty claim is made.**

| | InfiAgent-DABench | DS-Agent | Survey (2025, LLM agents for data science) | ChatDA / TableMage |
|---|---|---|---|---|
| Type | Benchmark + agent framework (DAAgent) | Agent (case-based reasoning) | Survey | Agent (ChatDA) on a Python package (TableMage); npj AI 2026, medRxiv 2025 |
| Architecture | Question + CSV -> agent writes/executes code -> closed-form answers (V) | LLM agent retrieving Kaggle "insight" cases; development + deployment stages, built on MLAgentBench (V, README) | Taxonomy only | LLM agent calling package tools for exploration/regression/ML benchmarking (V, README/abstract) |
| Tools vs arbitrary code | Code execution (V) | Generates and edits scripts (V, README) | n/a | Tool-wielding (fixed tool set) (V, title/abstract) |
| Verification | Answer-key matching of formatted answers (V) | Task metrics of generated solutions (V) | Discusses reliability (U, not read in full) | U (full text not reachable) |
| Statistical checks | Not a stated focus (U) | Not a stated focus (U) | U | U |
| Evidence traceability | No claim-to-result IDs (U) | U | U | U |
| Benchmark | 257 dev questions / 52 tables used here (V, repo data). Paper's 603/124 headline counts could not be reconciled with the dev split (**U**) | 30 tasks, 3 modalities (V, README) | n/a | DataAnalysisQA + ML benchmark (V, TableMage-Analysis README) |
| Reported results | Not reproduced here (U) | Not reproduced here (U) | n/a | Not reproduced here (U) |
| Limits | Closed-form answers only (U) | Needs GPT-class LLM keys (V, README) | n/a | Clinical tabular focus (V) |

## What DataPilot does differently (design facts, not novelty claims)
* Separate, deterministic validation stage with four layers (execution, independent recomputation, statistical suitability, claim-to-evidence) and PASS/WARN/FAIL.
* Allowlisted executor: no LLM-generated Python; claim text is template-generated and then independently verified.
* Result IDs link every number in a report to a stored result.
Whether these differ from unread parts of the above work is **unverified**. DataPilot's value vs. no-validation baselines is **not measured** (E3 blocked).
