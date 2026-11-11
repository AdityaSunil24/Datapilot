"""Worker entry point: python -m datapilot.tools.worker <job.json>

Runs inside a separate process started by executor.execute_isolated. Applies best-effort hardening
(address-space rlimit where supported, sockets disabled), reloads the dataset from disk, verifies its
SHA-256 against the job, runs the plan and writes execution.json atomically.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _harden(mem_mb: int, skip_address_space: bool = False) -> None:
    """RLIMIT_AS is skipped for the DuckDB engine: it reserves far more virtual address space than it uses; its own
    memory_limit (= worker_memory_mb) bounds memory instead and larger-than-memory operators spill to a private temp dir."""
    try:
        if skip_address_space:
            raise ImportError
        import resource  # POSIX only

        lim = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass  # not available on Windows; documented limitation
    import socket

    def _blocked(*a, **k):
        raise OSError("network access is disabled in the DataPilot worker")

    socket.socket = _blocked  # best-effort; not a security boundary


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    lim = job["limits"]
    from ..config import Limits
    from ..ingestion import load_dataset
    from ..planning.schemas import Plan
    from .executor import run_plan_core

    _harden(int(lim.get("worker_memory_mb", 3072)), skip_address_space=(job["dataset"].get("engine") == "duckdb"))
    limits = Limits(max_file_mb=lim["max_file_mb"], max_rows=lim["max_rows"], max_cols=lim["max_cols"],
                    sql_timeout_s=lim["sql_timeout_s"], sample_rows=lim.get("sample_rows", 500_000),
                    max_sample_file_gb=lim.get("max_sample_file_gb", 20))
    d = job["dataset"]
    ds = load_dataset(d["path"], table=d.get("table"), limits=limits, allow_bad_lines=d.get("allow_bad_lines", False),
                      allow_sampling=bool(d.get("sampling")), sample_seed=(d.get("sampling") or {}).get("seed", 0),
                      engine=d.get("engine") or "pandas", cache_dir=d.get("cache_dir"))
    if ds.report.sha256 != d["sha256"]:
        print("dataset hash mismatch: file changed since it was loaded", file=sys.stderr)
        return 3
    plan = Plan.model_validate(job["plan"])
    rec = run_plan_core(
        ds, plan, out_dir, seed=job["seed"], limits=limits,
        partial_cb=lambda r: _atomic_write(out_dir / "execution.partial.json", r.model_dump_json()))
    _atomic_write(out_dir / "execution.json", rec.model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
