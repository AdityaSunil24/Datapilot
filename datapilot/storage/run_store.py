"""SQLite run history. Stores metadata and file references, never credentials and never raw dataset rows.

Large artefacts (plan, execution record, validation report, report files) live in the run directory; the
database holds the identifiers, hashes, outcomes and paths needed to find and reproduce a run.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  finished_at TEXT,
  state TEXT NOT NULL,
  outcome TEXT,
  dataset_name TEXT, dataset_sha256 TEXT, dataset_path TEXT, source_kind TEXT, table_name TEXT,
  question TEXT,
  plan_source TEXT,
  plan_hash TEXT, plan_json TEXT,
  validation_enabled INTEGER NOT NULL DEFAULT 1,
  validation_overall TEXT,
  config_json TEXT, versions_json TEXT, llm_calls_json TEXT,
  seed INTEGER, attempts INTEGER DEFAULT 0,
  run_dir TEXT, report_md TEXT, report_html TEXT,
  error TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  ts TEXT NOT NULL, state TEXT NOT NULL, message TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_run ON events(run_id);
"""

_JSON_COLS = {"plan_json", "config_json", "versions_json", "llm_calls_json"}
_COLS = {"finished_at", "state", "outcome", "dataset_name", "dataset_sha256", "dataset_path", "source_kind", "table_name",
         "question", "plan_source", "plan_hash", "plan_json", "validation_enabled", "validation_overall", "config_json",
         "versions_json", "llm_calls_json", "seed", "attempts", "run_dir", "report_md", "report_html", "error"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class RunStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    def create_run(self, run_id: str, **fields: Any) -> None:
        self._write(run_id, fields, create=True)

    def update(self, run_id: str, **fields: Any) -> None:
        self._write(run_id, fields, create=False)

    def _write(self, run_id: str, fields: dict, create: bool) -> None:
        bad = set(fields) - _COLS
        if bad:
            raise KeyError(f"unknown run columns: {sorted(bad)}")
        vals = {k: (json.dumps(v, default=str, sort_keys=True) if k in _JSON_COLS and v is not None and not isinstance(v, str) else v)
                for k, v in fields.items()}
        with self._lock, self._conn() as c:
            if create:
                vals.setdefault("state", "CREATED")
                cols = ["run_id", "created_at"] + list(vals)
                c.execute(f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [run_id, now()] + list(vals.values()))
            elif vals:
                c.execute(f"UPDATE runs SET {','.join(k + '=?' for k in vals)} WHERE run_id=?", list(vals.values()) + [run_id])

    def event(self, run_id: str, state: str, message: str = "") -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO events (run_id, ts, state, message) VALUES (?,?,?,?)", (run_id, now(), state, message[:500]))

    def get(self, run_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return self._decode(r) if r else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [self._decode(r) for r in rows]

    def events(self, run_id: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT ts, state, message FROM events WHERE run_id=? ORDER BY id", (run_id,))]

    def delete_run(self, run_id: str, delete_files: bool = True) -> bool:
        row = self.get(run_id)
        if row is None:
            return False
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
        if delete_files and row.get("run_dir"):
            shutil.rmtree(row["run_dir"], ignore_errors=True)
        return True

    @staticmethod
    def _decode(r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in _JSON_COLS:
            if d.get(k):
                try:
                    d[k] = json.loads(d[k])
                except ValueError:
                    pass
        return d
