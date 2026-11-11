# Evaluation protocol (pre-registered before any result was produced)

Research question: does a dedicated validation stage improve correctness, reliability and evidential support of LLM-assisted
data analysis versus (A) direct prompting and (B) a tool-using workflow without validation?

**Status of what can be measured in this build environment**

| Experiment | Can run here? | Why |
|---|---|---|
| E1 tool accuracy vs official DABench answer key (developer-authored plans) | YES | no LLM needed |
| E2 validator fault-injection + false-positive rate on real data | YES | no LLM needed |
| E3 arms A/B/C (direct LLM vs tools-no-validation vs full DataPilot) | **NO — BLOCKED** | no language model reachable (Ollama/HuggingFace blocked by egress policy). No numbers are reported for E3; it must not be inferred from E1/E2. |

E1 and E2 do **not** answer the research question. E1 checks the deterministic tools; E2 checks that the validator detects the
fault classes it was designed for. Neither measures an LLM agent.

## E1 — tool accuracy against a trusted answer key
* Data/answer key: InfiAgent-DABench public dev split (`data/real/dabench`), labels `common_answers` as published.
* **Inclusion rule (fixed before running):** questions with concept exactly `["Summary Statistics"]` or `["Correlation Analysis"]`, level `easy`,
  asking directly for mean / SD / median / min / max / Pearson r of named column(s), answerable by one `describe` or `correlation` step with no
  filters or cleaning, and whose constraints do not require preprocessing (e.g. outlier pruning) or a population SD. Excluded by this rule on reading
  the questions: id 18 (outlier pruning), id 129 (population SD). Selection was made from question text and column names only, not from outcomes.
* Plans are written by the developer (an "oracle planner"). This measures the **tools**, not any agent.
* Scoring: a labelled value with `d` decimals matches if `|computed − label| ≤ 0.5·10^−d`. Denominator = number of labelled values in included questions.
  A question is correct only if all its labelled values match. SD uses the sample SD (ddof=1, the tool's documented definition); mismatches are
  reported as found, then analysed — never re-scored.
* Also recorded: validator outcome on each real run (FAIL on a correct run is a false positive).

## E2 — validator detection and false positives
* Data: Palmer Penguins + every DABench table that loads. Split fixed in advance: tables sorted by file name; **even index = dev** (may be used for
  debugging validators), **odd index = held-out** (run once after the code is frozen; numbers reported from this run). Penguins is dev.
* Plans: rule-based generator `experiments/autoplan.py` (not an LLM), executed by the real isolated executor.
* **Clean control:** unmodified executions with status `ok`. False positive = a clean execution whose validation contains any FAIL. Executions with
  step errors are excluded from the control and counted separately. WARN rate on clean runs is reported separately (WARNs are legitimate caveats, not errors).
* **Injected faults:** each injector in `experiments/faults.py` applied once per dataset where applicable (inapplicable = not in denominator, counted).
  Categories follow the specification: wrong denominator, incorrect column reference, inconsistent output, missing-value mistake, inappropriate
  statistical test, unsupported causal claim, unsupported report number, mismatched chart label (+ provenance tampering).
* **Detection:** validation overall = FAIL and a FAIL finding in one of the layers the injector declares. Inappropriate-method cases (real executions
  of poor method choices) count as detected if layer C emits at least the declared severity.
* Metrics: detection rate = detected / applicable per injector and category; false-positive rate = clean-with-FAIL / clean; Wilson 95% intervals.
* **Known optimism:** injectors and validators were written by the same developer, so E2 measures coverage of *designed* fault classes. It says nothing
  about errors the designer did not anticipate, and layer-D lexical checks (causal wording) are heuristics that paraphrases can evade.

## E3 — arms A/B/C (blocked; design only)
A = direct prompting with schema + a bounded sample of rows, no execution; B = same model, plan → execute → report, validation disabled
(`--no-validation`); C = full workflow. Same model, prompts, seed and budgets for B and C; A is not a computational-fair baseline (it cannot compute
over the full table) and is reported as such. Metrics: answer accuracy vs key (tolerance rule of E1), execution success, statistical-method rubric,
claim support / unsupported-claim rate, task completion, reproducibility (rerun), latency, repeated trials with confidence intervals.
Run with `python -m datapilot.cli ask ... [--no-validation]` once a model is available; no harness results exist yet.
