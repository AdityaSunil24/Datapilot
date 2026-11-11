# DataPilot: an allowlisted, validation-gated agent for evidence-linked data analysis (draft — incomplete)

**Abstract.** We describe a prototype that separates planning (an optional LLM emitting a typed JSON plan) from deterministic execution and a four-layer validation stage (execution/schema, independent recomputation, statistical suitability, claim-to-evidence). We report tool accuracy against the InfiAgent-DABench key on 29 simple questions (42/43 values, 97.7%) and validator behaviour under injected faults on real tables (frozen held-out run: 420/421 detected, 1/25 clean false positive). We did **not** evaluate an LLM agent; whether validation improves LLM-agent correctness (arms A/B/C) is untested.

**1 Introduction / Related work.** See `LITERATURE_MATRIX.md`; no novelty claim is made, and several comparisons are unverified.
**2 System.** See `ARCHITECTURE.md`, `SECURITY.md`.
**3 Evaluation.** Protocol pre-registered in `EVALUATION_PROTOCOL.md`; results in `BENCHMARK_REPORT.md` (E1, E2). E2 is optimistic (shared authorship of injectors and validators) and the held-out split was reused after fixes (disclosed).
**4 Limitations.** `LIMITATIONS.md`.
**5 Future work.** Run E3 with a local model across repeated trials with confidence intervals; add independently authored fault sets; obtain the Google Play dataset.
