"""E3: arms A/B/C on the 29 E1 questions with a REAL language model (Ollama). See docs/EVALUATION_PROTOCOL.md.

  A  direct prompting: schema + first 20 rows + question; no execution
  B  planner + executor + report, validation disabled   (claims are still scored post hoc by the same validator)
  C  full DataPilot

Scoring ("value-present" rule, identical for all arms): a labelled value is hit if ANY number in the arm's output
matches it under the E1 tolerance rule. This is lenient (a coincidental number can match) and is reported as such.
For C only numbers from results that did not FAIL validation count (a failed result is withheld from the user).

Exits with code 3 and writes nothing if no model is reachable - it never produces placeholder results.
    python -m experiments.run_e3 --trials 3 --out experiments/results/e3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from datapilot.config import default_settings
from datapilot.ingestion import load_csv
from datapilot.planning.llm import OllamaClient
from datapilot.reporting.claims import generate_claims
from datapilot.storage.run_store import RunStore
from datapilot.validation.validator import validate
from datapilot.workflow.pipeline import Pipeline
from experiments.run_dabench_oracle import D, SPEC
from experiments.scoring import matches, wilson

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def extract_numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def result_numbers(rec, exclude_failed: set[str] = frozenset()) -> list[float]:
    from datapilot.reporting.evidence import iter_numeric_values
    nums: list[float] = []
    for r in rec.results:
        if r.status == "ok" and r.result_id not in exclude_failed:
            nums.extend(iter_numeric_values(r))
    return nums


def score(numbers: list[float], labels: dict[str, str]) -> dict:
    hits = {k: any(matches(x, v) for x in numbers) for k, v in labels.items()}
    return {"hits": hits, "n_hit": sum(hits.values()), "n_labels": len(labels), "all_correct": all(hits.values())}


def arm_a_prompt(ds, q: dict) -> str:
    cols = ", ".join(f"{c} ({t})" for c, t in ds.df.dtypes.astype(str).items())
    head = ds.df.head(20).to_csv(index=False)
    return (f"You are given a table with {len(ds.df)} rows. Columns: {cols}.\nFirst 20 rows:\n{head}\n"
            f"Question: {q['question']}\nConstraints: {q['constraints']}\nAnswer format: {q['format']}\n"
            "You cannot run code. Give your best final answer in the requested format.")


def main(out: Path, trials: int, arms: str, llm=None, only: set[int] | None = None) -> int:
    settings = default_settings()
    llm = llm or OllamaClient(settings.llm)
    st = llm.status() if hasattr(llm, "status") else {"reachable": True, "model_available": True}
    if not (st["reachable"] and st["model_available"]):
        print(f"BLOCKED: no usable language model ({st}). No results were produced.", file=sys.stderr)
        return 3
    questions = {j["id"]: j for j in map(json.loads, (D / "da-dev-questions.jsonl").open(encoding="utf-8"))}
    labels = {j["id"]: dict(j["common_answers"]) for j in map(json.loads, (D / "da-dev-labels.jsonl").open(encoding="utf-8"))}
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for qid, (fname, answers) in SPEC.items():
        if only and qid not in only:
            continue
        q, want = questions[qid], {k: labels[qid][k] for k in answers if k in labels[qid]}
        ds = load_csv(D / "tables" / fname)
        for trial in range(trials):
            for arm in arms:
                t0 = time.monotonic()
                row = {"qid": qid, "trial": trial, "arm": arm, "model": getattr(getattr(llm, "config", settings.llm), "model", settings.llm.model)}
                try:
                    if arm == "A":
                        resp = llm.chat([{"role": "user", "content": arm_a_prompt(ds, q)}], purpose="arm_a")
                        nums = extract_numbers(resp.text if hasattr(resp, "text") else str(resp))
                        row.update(executed=False, outcome="direct_answer")
                    else:
                        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Windows keeps SQLite/DuckDB files locked at cleanup
                            s = dataclasses.replace(settings, data_dir=Path(tmp))
                            res = Pipeline(s, RunStore(Path(tmp) / "r.db"), llm).run(ds, f"{q['question']} {q['constraints']}", validation_enabled=(arm == "C"))
                            row.update(outcome=res.outcome, executed=bool(res.record and res.record.status == "ok"))
                            failed, n_claims, n_fail = set(), 0, 0
                            if res.record is not None:
                                vr = res.validation or validate(res.plan, res.record, ds, generate_claims(res.record), Path(tmp))
                                failed = {f.result_id for f in vr.findings if f.severity == "FAIL" and f.result_id}
                                claims = generate_claims(res.record)
                                n_claims = len(claims)
                                n_fail = len({f.evidence.get("claim_id") for f in vr.findings if f.layer == "D" and f.severity == "FAIL"})
                            row.update(validation_overall=(vr.overall if res.record is not None else None), n_claims=n_claims, n_claims_failing=n_fail)
                            nums = result_numbers(res.record, failed if arm == "C" else set()) if res.record else []
                except Exception as e:  # recorded, never hidden
                    row.update(error=f"{type(e).__name__}: {str(e)[:200]}", executed=False)
                    nums = []
                row.update(score(nums, want), latency_s=round(time.monotonic() - t0, 2))
                rows.append(row)
                (out.with_suffix(".jsonl")).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    summ = {"model": settings.llm.model, "trials": trials, "scoring": "value-present (lenient), see module docstring", "arms": {}}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        nl = sum(r["n_labels"] for r in rs)
        nh = sum(r["n_hit"] for r in rs)
        qa = sum(r["all_correct"] for r in rs)
        summ["arms"][arm] = {"runs": len(rs), "value_hit_rate": nh / nl if nl else None, "value_wilson95": wilson(nh, nl),
                             "question_all_correct": qa / len(rs) if rs else None, "question_wilson95": wilson(qa, len(rs)),
                             "executed_ok": sum(bool(r.get("executed")) for r in rs), "errors": sum("error" in r for r in rs),
                             "claims": sum(r.get("n_claims", 0) for r in rs), "claims_failing": sum(r.get("n_claims_failing", 0) for r in rs),
                             "median_latency_s": sorted(r["latency_s"] for r in rs)[len(rs) // 2] if rs else None}
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--arms", default="ABC")
    ap.add_argument("--out", default="experiments/results/e3")
    a = ap.parse_args()
    sys.exit(main(Path(a.out), a.trials, a.arms))
