"""Command line entry point: python -m datapilot.cli <command>.

  profile  --data FILE [--table T]                     deterministic profile (no LLM)
  run-plan --data FILE --plan plan.json [--no-validation]   execute a hand-written plan (no LLM)
  ask      --data FILE --question "..."                needs a running Ollama model
  rerun    --run-dir DIR                               re-execute a stored plan and diff the results
  llm-status                                           check the configured model server
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import default_settings
from .ingestion import IngestionError, load_dataset
from .planning.llm import make_client
from .planning.schemas import Plan
from .profiling import profile_dataframe
from .storage.run_store import RunStore
from .workflow.pipeline import Pipeline, reproduce


def _load(a, settings):
    try:
        return load_dataset(a.data, table=getattr(a, "table", None), limits=settings.limits, allow_bad_lines=getattr(a, "allow_bad_lines", False), allow_sampling=getattr(a, "sample_large", False), engine=getattr(a, "engine", "pandas"), cache_dir=settings.data_dir / "cache" / "duck")
    except IngestionError as e:
        print(f"ingestion error: {e}", file=sys.stderr)
        raise SystemExit(2)


def _pipeline(settings, llm):
    return Pipeline(settings, RunStore(settings.data_dir / "runs.db"), llm)


def _print_result(r) -> int:
    print(f"run {r.run_id}: state={r.state.value} outcome={r.outcome}")
    if r.message:
        print(f"  {r.message}")
    if r.validation:
        print(f"  validation: {r.validation.overall}")
    if r.report:
        print(f"  report: {r.report.html_path}")
    return 0 if r.outcome in ("validated_pass", "validated_warn", "unvalidated") else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="datapilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("profile", "run-plan", "ask"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--table")
        p.add_argument("--engine", choices=["pandas", "duckdb", "auto"], default="pandas",
                       help="duckdb: scan CSV/Parquet of any size in place and compute over ALL rows (auto = duckdb only for files over the size limit)")
        p.add_argument("--sample-large", action="store_true", help="files over the size/row limits: analyse a reproducible random sample (disclosed in the report)")
        p.add_argument("--allow-bad-lines", action="store_true", help="skip malformed CSV rows (counted and reported)")
        if name == "run-plan":
            p.add_argument("--plan", required=True)
            p.add_argument("--no-validation", action="store_true")
        if name == "ask":
            p.add_argument("--question", required=True)
            p.add_argument("--no-validation", action="store_true")
    pa = sub.add_parser("audit", help="data-quality audit: what is wrong with this dataset")
    pa.add_argument("--data", required=True)
    pa.add_argument("--table")
    pa.add_argument("--sample-large", action="store_true")
    pa.add_argument("--engine", choices=["pandas", "duckdb", "auto"], default="pandas")
    pa.add_argument("--allow-bad-lines", action="store_true")
    pa.add_argument("--json", help="also write the audit as JSON to this path")
    pc = sub.add_parser("clean", help="apply data-quality fixes; writes the cleaned dataset and a standalone, reproducible pandas script")
    pc.add_argument("--data", required=True)
    pc.add_argument("--table")
    pc.add_argument("--sample-large", action="store_true")
    pc.add_argument("--engine", choices=["pandas", "duckdb", "auto"], default="pandas")
    pc.add_argument("--allow-bad-lines", action="store_true")
    pc.add_argument("--apply", default="safe", help="'safe' (default: fixes that lose no information), 'all', or comma-separated fix ids (see --list)")
    pc.add_argument("--list", action="store_true", help="only list the proposed fixes and exit")
    pc.add_argument("--out", help="cleaned dataset path (.csv or .parquet)")
    pc.add_argument("--script", help="also write the standalone cleaning script here")
    p = sub.add_parser("rerun")
    p.add_argument("--run-dir", required=True)
    sub.add_parser("llm-status")
    a = ap.parse_args(argv)
    settings = default_settings()

    if a.cmd == "llm-status":
        st = make_client(settings.llm).status()
        print(json.dumps({"config": settings.llm.public_dict(), **st}, indent=1))
        return 0 if st["reachable"] and st["model_available"] else 1
    if a.cmd == "rerun":
        out = reproduce(Path(a.run_dir), settings)
        print(json.dumps(out, indent=1))
        return 0 if out["reproducible"] else 1
    ds = _load(a, settings)
    if a.cmd == "audit":
        from .quality import audit_dataframe
        rep = audit_dataframe(ds.df, ds.report.warnings, ds.report.sampled)
        print(rep.to_markdown())
        if getattr(ds, "duck", None) is not None:
            from .engine.duck_audit import exact_stats
            ex = exact_stats(ds.duck)
            print(f"\n## Exact whole-file counts (all {ex['n_rows']:,} rows scanned)\n- fully duplicated rows: {ex['n_duplicate_rows']:,}")
            for c, v in ex["columns"].items():
                if v["missing"]:
                    print(f"- {c}: {v['missing']:,} missing ({v['pct_missing']:.2f}%)")
        if a.json:
            Path(a.json).write_text(rep.model_dump_json(indent=1), encoding="utf-8")
        return 0
    if a.cmd == "clean":
        from .fixes import apply_fixes, build_script, default_selection, propose_fixes, save_cleaned
        from .quality import audit_dataframe
        fixes = propose_fixes(ds.df, audit_dataframe(ds.df, ds.report.warnings, ds.report.sampled))
        if a.list or not a.out:
            for f in fixes:
                print(f"[{f.risk:6}] {f.fix_id}: {f.title}  ({f.impact})")
            if not a.list:
                print("\nGive --out to write the cleaned dataset; --apply safe|all|<ids>.")
            return 0
        known = {f.fix_id for f in fixes}
        chosen = set(default_selection(fixes)) if a.apply == "safe" else known if a.apply == "all" else {x.strip() for x in a.apply.split(",") if x.strip()}
        if chosen - known:
            print("unknown fix id(s): " + ", ".join(sorted(chosen - known)), file=sys.stderr)
            return 2
        res = apply_fixes(ds.df, fixes, chosen)
        save_cleaned(res.df, a.out)
        print(res.to_markdown())
        if a.script:
            Path(a.script).write_text(build_script(res.applied, ds.report.filename), encoding="utf-8")
            print(f"\nscript written to {a.script}")
        return 0
    if a.cmd == "profile":
        print(profile_dataframe(ds.df).model_dump_json(indent=1))
        return 0
    if a.cmd == "run-plan":
        plan = Plan.model_validate_json(Path(a.plan).read_text(encoding="utf-8"))
        return _print_result(_pipeline(settings, None).run(ds, "", plan=plan, validation_enabled=not a.no_validation))
    llm = make_client(settings.llm)
    return _print_result(_pipeline(settings, llm).run(ds, a.question, validation_enabled=not a.no_validation))


if __name__ == "__main__":
    sys.exit(main())
