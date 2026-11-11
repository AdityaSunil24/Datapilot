"""DuckDB full-data engine: read-only access to files far larger than memory.

DuckDB scans the CSV/Parquet file in place (no full load into pandas). The connection is locked down after the
view is created: external file access is limited to the one dataset path and the configuration is frozen.
Column typing deliberately mirrors pandas' view of the data: only BIGINT / DOUBLE / VARCHAR are inferred for CSV
(no dates, no booleans), and the pandas default NA tokens are read as missing.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import duckdb

PANDAS_NA = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
             "NULL", "NaN", "None", "n/a", "nan", "null"]
_NUMERIC = re.compile(r"^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|FLOAT|DOUBLE|DECIMAL)")
SEED_DEFAULT = 0


class DuckError(Exception):
    """User-facing engine failure (translated to OpError / IngestionError by the callers)."""


def q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class DuckSource:
    """One dataset file exposed as the read-only view `data`."""

    def __init__(self, path: str | Path, kind: str, delimiter: str | None = None, encoding: str | None = None, names: list[str] | None = None,
                 memory_mb: int = 3072, threads: int = 4,
                 cache_dir: str | Path | None = None, cache_key: str | None = None):
        self.path = str(Path(path).resolve())
        self.kind = kind
        self._lock = threading.Lock()
        self._tmp = tempfile.mkdtemp(prefix="datapilot_duck_")  # spill directory for out-of-core operators
        self.con = duckdb.connect(":memory:")
        self.con.execute(f"SET memory_limit='{int(memory_mb)}MB'")
        self.con.execute(f"SET threads={int(threads)}")
        self.con.execute(f"SET temp_directory={_lit(self._tmp)}")
        self.read_path = self.path
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        if kind == "parquet":
            src = f"read_parquet({_lit(self.path)})"
        else:
            enc = {"utf-8-sig": "utf-8", "latin-1": "latin-1", "utf-8": "utf-8"}.get(encoding or "utf-8", "utf-8")
            nm = f"names=[{', '.join(_lit(n) for n in names)}], " if names else ""
            csv_src = (f"read_csv({_lit(self.path)}, header=true, delim={_lit(delimiter or ',')}, encoding={_lit(enc)}, {nm}"
                       f"nullstr=[{', '.join(_lit(t) for t in PANDAS_NA)}], auto_type_candidates=['BIGINT','DOUBLE','VARCHAR'], "
                       "sample_size=-1, ignore_errors=false)")
            if cache_dir is not None and cache_key:
                # Parse the CSV once into a columnar Parquet cache (content-addressed); every later query/load reads the cache.
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                cache = cdir / f"{cache_key}.parquet"
                if not cache.exists():
                    tmp = cdir / f"{cache_key}.{os.getpid()}.tmp.parquet"
                    boot = duckdb.connect(":memory:")
                    try:
                        boot.execute(f"SET memory_limit='{int(memory_mb)}MB'")
                        boot.execute(f"SET threads={int(threads)}")
                        boot.execute(f"SET temp_directory={_lit(self._tmp)}")
                        boot.execute(f"COPY (SELECT * FROM {csv_src}) TO {_lit(str(tmp))} (FORMAT parquet, COMPRESSION zstd)")
                    except duckdb.Error as e:
                        tmp.unlink(missing_ok=True)
                        raise DuckError(f"DuckDB cannot read this file: {str(e)[:300]}") from e
                    finally:
                        boot.close()
                    os.replace(tmp, cache)
                self.read_path = str(cache)
                src = f"read_parquet({_lit(self.read_path)})"
            else:
                src = csv_src
        self.has_rid = False
        if src.startswith("read_parquet(") and "file_row_number" not in (names or []):
            # stable row position of the Parquet file: a deterministic, window-free key for sampling
            src = f"(SELECT * EXCLUDE (file_row_number), file_row_number AS __rid FROM {src[:-1]}, file_row_number=true))"
            self.has_rid = True
        try:
            self.con.execute(f"CREATE VIEW data AS SELECT * FROM {src}")
            desc = self.con.execute("DESCRIBE data").fetchall()
            self.con.execute("SELECT 1 FROM data LIMIT 1").fetchall()  # forces the scan to validate the whole sniffed schema early
        except duckdb.Error as e:
            raise DuckError(f"DuckDB cannot read this file: {str(e)[:300]}") from e
        self.types: dict[str, str] = {r[0]: r[1] for r in desc if r[0] != "__rid" or not self.has_rid}
        # lock the connection down: only this file may be read, nothing can be written or reconfigured
        self.con.execute(f"SET allowed_paths=[{_lit(self.read_path)}]")
        self.con.execute(f"SET allowed_directories=[{_lit(self._tmp)}]")
        self.con.execute("SET enable_external_access=false")
        self.con.execute("SET lock_configuration=true")
        self._n: int | None = None

    # ---------------------------------------------------------------- basics
    def close(self) -> None:
        try:
            self.con.close()
        except Exception:
            pass
        shutil.rmtree(getattr(self, "_tmp", ""), ignore_errors=True)

    def fetch(self, sql: str, params: list | None = None) -> list[tuple]:
        with self._lock:
            try:
                return self.con.execute(sql, params or []).fetchall()
            except duckdb.Error as e:
                raise DuckError(f"engine query failed: {str(e)[:300]}") from e

    def one(self, sql: str, params: list | None = None) -> tuple:
        return self.fetch(sql, params)[0]

    @property
    def n_rows(self) -> int:
        if self._n is None:
            self._n = int(self.one("SELECT count(*) FROM data")[0])
        return self._n

    def is_numeric(self, col: str) -> bool:
        return bool(_NUMERIC.match(self.types.get(col, "")))

    def need(self, *cols: str) -> None:
        for c in cols:
            if c is not None and c not in self.types:
                raise DuckError(f"unknown column {c!r}")

    def need_numeric(self, col: str) -> None:
        self.need(col)
        if not self.is_numeric(col):
            raise DuckError(f"column {col!r} is not numeric (type {self.types[col]}); add a to_numeric cleaning rule if it holds numbers as text")

    def num(self, col: str) -> str:
        return f"CAST({q(col)} AS DOUBLE)"

    # ---------------------------------------------------------------- filters (same semantics as ops.apply_filters)
    def where(self, filters) -> tuple[str, list]:
        conds: list[str] = []
        params: list = []
        for f in filters:
            self.need(f.column)
            c = q(f.column)
            if f.op == "is_null":
                conds.append(f"{c} IS NULL")
                continue
            if f.op == "not_null":
                conds.append(f"{c} IS NOT NULL")
                continue
            if f.op in ("in", "not_in"):
                if not isinstance(f.value, list) or not f.value:
                    raise DuckError(f"filter on {f.column!r}: '{f.op}' needs a non-empty list value")
                vals = f.value
            else:
                if isinstance(f.value, (list, dict)) or f.value is None:
                    raise DuckError(f"filter on {f.column!r}: '{f.op}' needs a scalar value")
                vals = [f.value]
            if self.is_numeric(f.column):
                try:
                    nv = [float(v) for v in vals]
                except (TypeError, ValueError) as e:
                    raise DuckError(f"filter on numeric column {f.column!r} needs numeric value(s)") from e
                lhs = self.num(f.column)
                if f.op in ("in", "not_in"):
                    conds.append(f"{lhs} {'NOT ' if f.op == 'not_in' else ''}IN ({', '.join('?' for _ in nv)}) AND {c} IS NOT NULL")
                    params += nv
                else:
                    sym = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}[f.op]
                    conds.append(f"{lhs} {sym} ?")
                    params.append(nv[0])
            else:
                if f.op in ("gt", "ge", "lt", "le"):
                    raise DuckError(f"filter on non-numeric column {f.column!r} supports only eq/ne/in/not_in/is_null/not_null")
                sv = [str(v) for v in vals]
                lhs = f"CAST({c} AS VARCHAR)"
                if f.op in ("in", "not_in"):
                    conds.append(f"{lhs} {'NOT ' if f.op == 'not_in' else ''}IN ({', '.join('?' for _ in sv)})")
                    params += sv
                else:
                    conds.append(f"{lhs} {'=' if f.op == 'eq' else '<>'} ?")
                    params.append(sv[0])
        return (" AND ".join(f"({x})" for x in conds) or "TRUE"), params

    def filtered(self, filters) -> tuple[str, list]:
        """('(SELECT * FROM data WHERE ...) AS f', params)"""
        w, p = self.where(filters)
        return f"(SELECT * FROM data WHERE {w}) AS f", p

    def applied_filters(self, filters) -> list[dict]:
        out, before = [], self.n_rows
        for i, f in enumerate(filters):
            w, p = self.where(filters[: i + 1])
            after = int(self.one(f"SELECT count(*) FROM data WHERE {w}", p)[0])
            out.append({"column": f.column, "op": f.op, "value": f.value, "rows_before": before, "rows_after": after})
            before = after
        return out

    # ---------------------------------------------------------------- sampling (deterministic: hash of the row position)
    def sample_df(self, n: int, seed: int = SEED_DEFAULT):
        """Uniform random sample of n rows as a pandas frame, in file order. Deterministic for a given file/seed."""
        with self._lock:
            try:
                if self.has_rid:
                    sql = (f"SELECT * EXCLUDE (__rid) FROM (SELECT * FROM data ORDER BY hash(__rid + {int(seed)}) LIMIT {int(n)}) ORDER BY __rid")
                    sql = f"SELECT * EXCLUDE (__rid) FROM (SELECT * FROM data ORDER BY hash(__rid + {int(seed)}) LIMIT {int(n)}) ORDER BY __rid"
                else:
                    sql = (f"SELECT * EXCLUDE (__rn) FROM (SELECT *, row_number() OVER () AS __rn FROM data) "
                           f"QUALIFY row_number() OVER (ORDER BY hash(__rn + {int(seed)})) <= {int(n)} ORDER BY __rn")
                return self.con.execute(sql).df()
            except duckdb.Error as e:
                raise DuckError(f"engine sampling failed: {str(e)[:300]}") from e

    def sample_values(self, sql_from: str, params: list, expr: str, n: int = 5000, seed: int = SEED_DEFAULT, extra_where: str = "TRUE",
                      extra_params: list | None = None):
        """Deterministic sample (<= n values) of a numeric expression for row-level diagnostics (e.g. Shapiro-Wilk)."""
        import numpy as np
        if self.has_rid:
            sql = (f"SELECT v FROM (SELECT {expr} AS v, __rid FROM {sql_from} WHERE {extra_where}) WHERE v IS NOT NULL "
                   f"ORDER BY hash(__rid + {int(seed)}) LIMIT {int(n)}")
        else:
            sql = (f"SELECT v FROM (SELECT {expr} AS v, row_number() OVER () AS rn FROM {sql_from} WHERE {extra_where}) WHERE v IS NOT NULL "
                   f"ORDER BY hash(rn + {int(seed)}) LIMIT {int(n)}")
        rows = self.fetch(sql, list(params) + list(extra_params or []))
        return np.array([r[0] for r in rows], dtype=float)
