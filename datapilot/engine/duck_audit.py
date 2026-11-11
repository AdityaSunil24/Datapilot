"""Exact, whole-file data-quality counts for datasets scanned with the DuckDB engine.

The audit and profile run on a random sample (`limits.sample_rows`) when a file is very large, so rare problems can be
missed and counts are estimates. These queries scan EVERY row (out-of-core, in place) and return exact numbers for the
checks that are cheap and unambiguous in SQL: row count, missing cells per column, fully duplicated rows, value range.
"""
from __future__ import annotations

from .duck import DuckSource, q

MAX_COLS = 300


def exact_stats(duck: DuckSource) -> dict:
    """{'n_rows', 'n_duplicate_rows', 'columns': {name: {'missing', 'pct_missing', 'min', 'max'}}, 'truncated_columns'}."""
    cols = [c for c in duck.types if c != "__rid"]
    use = cols[:MAX_COLS]
    n = duck.n_rows
    parts = []
    for i, c in enumerate(use):
        parts.append(f"count(*) - count({q(c)}) AS m{i}")
        if duck.is_numeric(c):
            parts.append(f"min({q(c)}) AS lo{i}")
            parts.append(f"max({q(c)}) AS hi{i}")
    row = duck.one(f"SELECT {', '.join(parts)} FROM data") if parts else ()
    out: dict[str, dict] = {}
    k = 0
    for i, c in enumerate(use):
        miss = int(row[k])
        k += 1
        d = {"missing": miss, "pct_missing": round(100.0 * miss / n, 4) if n else 0.0, "min": None, "max": None}
        if duck.is_numeric(c):
            d["min"], d["max"] = row[k], row[k + 1]
            k += 2
        out[c] = d
    exclude = " EXCLUDE (__rid)" if getattr(duck, "has_rid", False) else ""
    distinct = int(duck.one(f"SELECT count(*) FROM (SELECT DISTINCT *{exclude} FROM data)")[0])
    return {"n_rows": n, "n_duplicate_rows": max(0, n - distinct), "columns": out, "truncated_columns": max(0, len(cols) - len(use))}
