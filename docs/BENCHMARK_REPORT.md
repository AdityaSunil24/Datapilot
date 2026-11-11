# Benchmark report (measured results only)

Commands: `python -m experiments.run_dabench_oracle`; `python -m experiments.run_validator_eval --split dev|heldout [--tag]`. Raw rows and summaries: `experiments/results/`.

## E1 — tool accuracy vs InfiAgent-DABench answer key (oracle plans, 29 easy questions)
42/43 labelled values match (97.7%, Wilson 95% [0.879, 0.996]); 28/29 questions fully correct; 0 correct values flagged FAIL by the validator. The single miss was a typo in my oracle plan, reported as found. Measures the deterministic tools only, not an LLM agent.

## E2 — validator fault injection (rule-based plans, no LLM; real data)
| Run | Clean runs | Clean with FAIL | Detected / injected |
|---|---|---|---|
| dev, run 1 | 27 | 1 | 457/457 |
| dev, after fixes | 27 | 0 (WARN 22) | 457/457 |
| **held-out, run 1 (frozen code)** | 25 (1 dataset excluded: partial execution) | 1 (4%, Wilson [0.007, 0.195]) | 420/421 (99.8%, [0.987, 0.9996]) |
| held-out, post-fix (**not held-out**) | 25 | 0 (WARN 15) (Wilson [0, 0.133]) | 421/421 |

Failure analysis (held-out run 1): (a) one clean false positive — independent recomputation of skew on `DES=+2006261.csv` disagreed at ~1e-11 absolute scale for a near-zero value; fixed by a moment-specific tolerance. (b) one missed injected causal claim on `estimated_numbers.csv` (lexical heuristic), fixed after viewing it.
**Disclosure:** the held-out split was used to find and fix those two defects, so the post-fix held-out row is a regression check, not an unbiased estimate. The honest held-out numbers are the run-1 row.
**Optimism:** injectors and validators were written by the same developer; E2 shows coverage of designed fault classes, not of unanticipated errors. WARN on 15/25 clean held-out runs is by design (legitimate caveats, e.g. multiplicity, normality).

## E3 — arms A/B/C: **NOT RUN** (no LLM reachable). No numbers. Do not infer from E1/E2.
