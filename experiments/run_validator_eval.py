"""E2: validator detection (injected faults) and false positives (clean runs) on real data. See docs/EVALUATION_PROTOCOL.md.

usage: python -m experiments.run_validator_eval --split dev|heldout
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from datapilot.config import Limits
from datapilot.ingestion import IngestionError, load_csv
from datapilot.profiling import profile_dataframe
from datapilot.reporting.claims import generate_claims
from datapilot.tools.executor import execute_isolated
from datapilot.validation.validator import validate
from experiments.autoplan import auto_plan
from experiments.faults import INJECTORS, Ctx, bad_method_plans
from experiments.scoring import wilson

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data/real"


def dataset_list(split: str) -> list[tuple[str, Path]]:
    tables = sorted((REAL / "dabench/tables").glob("*.csv"), key=lambda p: p.name)
    dev = [("penguins", REAL / "penguins/penguins.csv")] + [(f"dabench/{p.name}", p) for i, p in enumerate(tables) if i % 2 == 0]
    held = [(f"dabench/{p.name}", p) for i, p in enumerate(tables) if i % 2 == 1]
    return dev if split == "dev" else held


def main(split: str, tag: str = "") -> int:
    raw, excluded = [], []
    t0 = time.time()
    for idx, (name, path) in enumerate(dataset_list(split)):
        try:
            ds = load_csv(path, Limits())
        except IngestionError as e:
            excluded.append({"dataset": name, "reason": f"ingestion: {str(e)[:120]}"})
            continue
        prof = profile_dataframe(ds.df)
        plan = auto_plan(prof)
        if plan is None:
            excluded.append({"dataset": name, "reason": "no numeric/categorical columns for the rule-based plan"})
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rec = execute_isolated(ds, plan, out / "base")
            if rec.status != "ok":
                excluded.append({"dataset": name, "reason": f"execution {rec.status}: " + "; ".join(sorted({(r.error or {}).get('message', '')[:80] for r in rec.results if r.status != 'ok'}))[:200]})
                continue
            claims = generate_claims(rec)
            vr = validate(plan, rec, ds, claims, out / "base")
            raw.append({"dataset": name, "arm": "clean", "name": "clean_control", "fail": vr.overall == "FAIL", "warn": vr.overall == "WARN",
                        "fail_findings": [f"{f.layer}/{f.check}: {f.message[:200]}" for f in vr.findings if f.severity == "FAIL"][:5], "n_claims": len(claims)})
            for inj in INJECTORS:
                c = Ctx(plan, rec, claims, ds, seed=idx).clone()
                if not inj.fn(c):
                    raw.append({"dataset": name, "arm": "injected", "name": inj.name, "category": inj.category, "applicable": False})
                    continue
                v = validate(c.plan, c.rec, ds, c.claims, out / "base")
                fired = sorted({f.layer for f in v.findings if f.severity == "FAIL"})
                raw.append({"dataset": name, "arm": "injected", "name": inj.name, "category": inj.category, "applicable": True, "expected_layers": list(inj.layers),
                            "fired_layers": fired, "detected": v.overall == "FAIL" and bool(set(fired) & set(inj.layers)), "overall": v.overall})
            for bname, bplan, layer, sev in bad_method_plans(prof):
                brec = execute_isolated(ds, bplan, out / bname)
                if brec.status != "ok":
                    raw.append({"dataset": name, "arm": "bad_method", "name": bname, "category": "inappropriate statistical test", "applicable": False})
                    continue
                v = validate(bplan, brec, ds, generate_claims(brec), out / bname)
                ok_sev = ("FAIL",) if sev == "FAIL" else ("FAIL", "WARN")
                det = any(f.layer == layer and f.severity in ok_sev for f in v.findings)
                raw.append({"dataset": name, "arm": "bad_method", "name": bname, "category": "inappropriate statistical test", "applicable": True,
                            "expected_layers": [layer], "min_severity": sev, "detected": det, "overall": v.overall})
        print(f"[{time.time() - t0:5.0f}s] {name}", flush=True)

    res = ROOT / "experiments/results"
    (res / f"e2_{split}{tag}_raw.jsonl").write_text("\n".join(json.dumps(r) for r in raw) + "\n", encoding="utf-8")
    clean = [r for r in raw if r["arm"] == "clean"]
    fp = sum(r["fail"] for r in clean)
    by_inj: dict = defaultdict(lambda: [0, 0])
    by_cat: dict = defaultdict(lambda: [0, 0])
    n_na: dict = defaultdict(int)
    for r in raw:
        if r["arm"] == "clean":
            continue
        if not r["applicable"]:
            n_na[r["name"]] += 1
            continue
        by_inj[r["name"]][1] += 1
        by_inj[r["name"]][0] += r["detected"]
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += r["detected"]
    fmt = lambda k, n: {"detected": k, "applicable": n, "rate": (k / n if n else None), "wilson95": list(wilson(k, n))}
    summary = {"experiment": "E2 validator evaluation", "split": split, "tag": tag, "datasets_total": len(dataset_list(split)), "datasets_used": len(clean),
               "datasets_excluded": excluded,
               "clean_controls": len(clean), "clean_with_FAIL": fp, "false_positive_rate": fmt(fp, len(clean)),
               "clean_with_WARN": sum(r["warn"] for r in clean),
               "false_positive_examples": [{"dataset": r["dataset"], "findings": r["fail_findings"]} for r in clean if r["fail"]][:10],
               "by_injector": {k: {**fmt(*v), "not_applicable": n_na.get(k, 0)} for k, v in sorted(by_inj.items())},
               "by_category": {k: fmt(*v) for k, v in sorted(by_cat.items())},
               "overall_detection": fmt(sum(v[0] for v in by_inj.values()), sum(v[1] for v in by_inj.values())),
               "missed": [r for r in raw if r["arm"] != "clean" and r.get("applicable") and not r["detected"]][:40]}
    (res / f"e2_{split}{tag}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_injector", "missed", "datasets_excluded")}, indent=1))
    print("MISSED:", len([r for r in raw if r["arm"] != "clean" and r.get("applicable") and not r["detected"]]))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout"], required=True)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _postfix")
    a = ap.parse_args()
    sys.exit(main(a.split, a.tag))
