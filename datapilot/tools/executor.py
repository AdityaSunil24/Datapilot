"""Plan execution: in-process core (used by the worker and tests) and isolated subprocess runner."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

import pandas as pd
from pydantic import ValidationError

from .. import EXECUTOR_VERSION
from ..cleaning import CleaningError, apply_cleaning
from ..config import Limits
from ..ingestion import Dataset, open_sqlite_readonly
from ..planning.schemas import Plan, plan_hash
from . import registry as R
from ..engine.duck import DuckError
from ..engine.duck_ops import RUNNERS as DUCK_RUNNERS
from ..engine.duck_ops import supports as duck_supports
from .ops import OPS, OpContext, OpError, apply_filters
from .results import ExecutionRecord, StepResult, jsonable
from .sql_tools import SqlRejected, memory_db_from_df

audit = logging.getLogger("datapilot.audit")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def fingerprint_df(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([[str(c), str(t)] for c, t in df.dtypes.items()]).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:24]


def result_id_for(idx: int, op: str, params: dict, filters: list, dataset_sha: str, cleaning_json: str) -> str:
    blob = json.dumps([op, params, filters, dataset_sha, cleaning_json], sort_keys=True, default=str)
    return f"R{idx}-{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


def run_plan_core(
    ds: Dataset, plan: Plan, out_dir: Path, seed: int = 0, limits: Limits | None = None,
    partial_cb: Callable[[ExecutionRecord], None] | None = None,
) -> ExecutionRecord:
    limits = limits or Limits()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rec = ExecutionRecord(
        status="ok", dataset_sha256=ds.report.sha256, plan_hash=plan_hash(plan), seed=seed,
        executor_version=EXECUTOR_VERSION, n_rows_source=len(ds.df), started_at=_now(),
        sample_info=({"n_rows_total": ds.report.n_rows_total, "n_rows_sampled": len(ds.df), "seed": ds.report.sample_seed, **({"engine": "duckdb"} if ds.duck is not None else {})} if ds.report.sampled else None),
    )
    cleaning_json = json.dumps([r.model_dump(mode="json") for r in plan.cleaning], sort_keys=True)
    try:
        cleaned, effects = apply_cleaning(ds.df, list(plan.cleaning))
    except CleaningError as e:
        rec.status, rec.error = "error", f"cleaning failed: {e}"
        rec.finished_at, rec.elapsed_s = _now(), time.monotonic() - t0
        return rec
    rec.cleaning_effects = effects
    rec.n_rows_cleaned = len(cleaned)
    rec.cleaned_fingerprint = fingerprint_df(cleaned)

    con = None
    duck = getattr(ds, "duck", None)
    allowed_tables: set[str] = set()
    try:
        if any(s.op == "sql_query" for s in plan.steps):
            if ds.kind == "csv":
                con, allowed_tables = memory_db_from_df(cleaned), {"data"}
            else:
                con, allowed_tables = open_sqlite_readonly(ds.path), set(ds.extra.get("all_tables", []))
        for idx, step in enumerate(plan.steps, 1):
            spec = R.REGISTRY.get(step.op)
            ts = time.monotonic()
            base = dict(step_id=step.step_id, op=step.op, params=step.params,
                        method_class=spec.method_class if spec else "unknown")
            rid = result_id_for(idx, step.op, step.params, [f.model_dump(mode="json") for f in step.filters],
                                ds.report.sha256, cleaning_json)
            if spec is None:
                res = StepResult(result_id=rid, status="error", error={"type": "UnsupportedOperation",
                                 "message": f"operation {step.op!r} is not in the allowlist"}, **base)
                rec.results.append(res)
                continue
            try:
                params = spec.params_model.model_validate(step.params)
                if step.op == "sql_query" and step.filters:
                    raise OpError("filters are not applied to sql_query steps; put conditions in the SQL WHERE clause")
                if duck is not None and not plan.cleaning and duck_supports(step.op, params):
                    try:
                        out, n_after = DUCK_RUNNERS[step.op](duck, params, step.filters, seed)
                        applied = duck.applied_filters(step.filters)
                    except DuckError as e:
                        raise OpError(str(e)) from e
                    if n_after == 0:
                        raise OpError("no rows remain after applying filters")
                    engine, n_in = "duckdb", duck.n_rows
                else:
                    df_f, applied = (cleaned, []) if step.op == "sql_query" else apply_filters(cleaned, step.filters)
                    ctx = OpContext(df=df_f, result_id=rid, out_dir=out_dir, seed=seed, sql_con=con,
                                    sql_allowed_tables=allowed_tables, sql_timeout_s=limits.sql_timeout_s,
                                    n_rows_after_filter=len(df_f))
                    if len(df_f) == 0 and step.op != "sql_query":
                        raise OpError("no rows remain after applying filters")
                    out = OPS[step.op](ctx, params)
                    n_after, n_in = len(df_f), len(cleaned)
                    engine = "sample" if (duck is not None and ds.report.sampled) else "pandas"
                    if engine == "sample":
                        out.warnings.append(f"computed on a random sample of {len(ds.df)} of {ds.report.n_rows_total} rows: this operation/option has no full-data implementation")
                res = StepResult(
                    result_id=rid, status="ok", filters=applied, n_rows_input=n_in, engine=engine,
                    n_rows_after_filter=n_after, n_used=out.n_used, n_dropped_missing=out.n_dropped_missing,
                    values=jsonable(out.values), tables=jsonable(out.tables),
                    assumptions=[a.model_copy(update={"evidence": jsonable(a.evidence)}) for a in out.assumptions],
                    warnings=list(out.warnings), chart=out.chart, **base)
            except ValidationError as e:
                res = StepResult(result_id=rid, status="error", error={"type": "InvalidParameters",
                                 "message": str(e.errors()[0]["msg"])[:300] + f" (at {list(e.errors()[0]['loc'])})"}, **base)
            except (OpError, SqlRejected) as e:
                res = StepResult(result_id=rid, status="error", error={"type": type(e).__name__, "message": str(e)[:400]}, **base)
            except Exception as e:  # unexpected tool failure: recorded, never turned into a fake result
                audit.error("step %s (%s) crashed: %s", step.step_id, step.op, traceback.format_exc(limit=3))
                res = StepResult(result_id=rid, status="error", error={"type": type(e).__name__, "message": str(e)[:300]}, **base)
            res.elapsed_s = round(time.monotonic() - ts, 4)
            rec.results.append(res)
            rec.status = "partial" if any(r.status == "error" for r in rec.results) else "ok"
            if partial_cb:
                rec.elapsed_s = time.monotonic() - t0
                partial_cb(rec)
    finally:
        if con is not None:
            con.close()
    n_err = sum(r.status == "error" for r in rec.results)
    rec.status = "ok" if n_err == 0 else ("error" if n_err == len(rec.results) else "partial")
    rec.finished_at, rec.elapsed_s = _now(), round(time.monotonic() - t0, 4)
    return rec


def _worker_env(out_dir: Path) -> dict:
    keep = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL") if k in os.environ}
    pkg_root = str(Path(__file__).resolve().parents[2])
    keep.update({"PYTHONPATH": pkg_root, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(out_dir / ".mpl"),
                 "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    return keep  # deliberately excludes API keys / credentials / HTTPS_PROXY etc.


def execute_isolated(ds: Dataset, plan: Plan, out_dir: Path, seed: int = 0, limits: Limits | None = None) -> ExecutionRecord:
    """Run the plan in a separate worker process with a wall-clock timeout and resource limits.

    Isolation is process-level only (separate address space, scrubbed environment, rlimit on POSIX).
    It is NOT a security sandbox; see docs/SECURITY.md.
    """
    limits = limits or Limits()
    out_dir.mkdir(parents=True, exist_ok=True)
    from ..mode import is_cie3
    if is_cie3():
        # CIE3: run in the main process. No worker subprocess, no memory limit, no socket blocking, no hard timeout.
        import matplotlib
        matplotlib.use("Agg")  # headless charts inside the Streamlit process
        rec = run_plan_core(ds, plan, out_dir, seed=seed, limits=limits)
        (out_dir / "execution.json").write_text(rec.model_dump_json(), encoding="utf-8")
        return rec
    job = {
        "dataset": {"path": str(ds.path), "kind": ds.kind, "table": ds.table, "sha256": ds.report.sha256,
                    "allow_bad_lines": ds.report.skipped_bad_lines > 0,
                    "sampling": {"seed": ds.report.sample_seed} if (ds.report.sampled and ds.report.engine == "pandas") else None,
                    "engine": ds.report.engine,
                    "cache_dir": str(Path(ds.duck._cache_dir)) if ds.duck is not None and getattr(ds.duck, "_cache_dir", None) else None},
        "plan": plan.model_dump(mode="json"), "out_dir": str(out_dir), "seed": seed,
        "limits": {"max_file_mb": limits.max_file_mb, "max_rows": limits.max_rows, "max_cols": limits.max_cols,
                   "sql_timeout_s": limits.sql_timeout_s, "sample_rows": limits.sample_rows, "max_sample_file_gb": limits.max_sample_file_gb, "worker_memory_mb": limits.worker_memory_mb},
    }
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    final, partial = out_dir / "execution.json", out_dir / "execution.partial.json"
    for p in (final, partial):
        p.unlink(missing_ok=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-m", "datapilot.tools.worker", str(job_path)], cwd=out_dir, env=_worker_env(out_dir),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        _, err = proc.communicate(timeout=limits.exec_timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        audit.warning("worker timed out after %ss", limits.exec_timeout_s)
        rec = _read_record(partial) or ExecutionRecord(status="timeout", dataset_sha256=ds.report.sha256,
                                                       plan_hash=plan_hash(plan), seed=seed, executor_version=EXECUTOR_VERSION)
        rec.status, rec.error = "timeout", f"execution exceeded the {limits.exec_timeout_s}s limit and was terminated"
        rec.elapsed_s = round(time.monotonic() - t0, 3)
        return rec
    rec = _read_record(final)
    if rec is None:
        audit.error("worker failed rc=%s stderr=%s", proc.returncode, (err or "")[-500:])
        rec = _read_record(partial) or ExecutionRecord(status="error", dataset_sha256=ds.report.sha256,
                                                       plan_hash=plan_hash(plan), seed=seed, executor_version=EXECUTOR_VERSION)
        rec.status = "error"
        rec.error = f"worker process failed (exit {proc.returncode}): {(err or '').strip()[-300:]}"
    return rec


def _read_record(p: Path) -> ExecutionRecord | None:
    try:
        return ExecutionRecord.model_validate_json(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValidationError, ValueError):
        return None
