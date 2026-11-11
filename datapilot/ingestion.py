"""Real-data ingestion for CSV and SQLite with validation and explicit, recorded decisions.

Nothing is silently dropped: malformed rows raise IngestionError unless the caller opts in to
skipping them, in which case the count and first examples are recorded in the LoadReport.
"""
from __future__ import annotations

from typing import Any

import csv
import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from .config import Limits

SQLITE_MAGIC = b"SQLite format 3\x00"
DEFAULT_DUCK_CACHE = Path(os.environ.get("DATAPILOT_DATA_DIR", "data")) / "cache" / "duck"
CSV_EXTENSIONS = {".csv", ".tsv", ".txt"}
SQLITE_EXTENSIONS = {".sqlite", ".sqlite3", ".db"}
OTHER_EXTENSIONS = {".xlsx", ".xlsm", ".json", ".jsonl", ".ndjson", ".parquet"}


class IngestionError(Exception):
    """User-facing ingestion failure with an actionable message."""


class LoadReport(BaseModel):
    filename: str
    kind: str  # 'csv' | 'sqlite'
    path: str
    size_bytes: int
    sha256: str
    table: str | None = None
    encoding: str | None = None
    delimiter: str | None = None
    n_rows: int
    n_cols: int
    skipped_bad_lines: int = 0
    bad_line_examples: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    engine: str = "pandas"  # 'duckdb': file scanned in place by the SQL engine; df is a random sample used for profiling/diagnostics
    sampled: bool = False  # True: df is a uniform random sample of the file, NOT all rows
    n_rows_total: int | None = None  # rows in the whole file when sampled
    sample_seed: int = 0
    na_handling: str = "pandas default NA tokens (empty, NA, N/A, NaN, null, ...) are read as missing"


@dataclass
class Dataset:
    df: pd.DataFrame
    report: LoadReport
    path: Path
    kind: str
    table: str | None = None
    extra: dict = field(default_factory=dict)
    duck: Any = None  # DuckSource when report.engine == 'duckdb'


def sanitize_filename(name: str) -> str:
    """Keep a safe basename only (no directories, no control characters)."""
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    if not base or base in {".", ".."}:
        raise IngestionError("file name is empty or invalid after sanitisation")
    return base[:120]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def resolve_safe_path(path: str | Path, allowed_roots: list[Path] | None = None) -> Path:
    """Resolve to a regular file; reject symlink escapes and paths outside allowed roots when given."""
    p = Path(path)
    if not p.exists():
        raise IngestionError(f"file not found: {p.name}")
    rp = p.resolve()
    if not rp.is_file():
        raise IngestionError(f"not a regular file: {p.name}")
    if allowed_roots is not None:
        roots = [r.resolve() for r in allowed_roots]
        if not any(rp == r or r in rp.parents for r in roots):
            raise IngestionError("path is outside the permitted data directories")
    return rp


def _check_size(path: Path, limits: Limits, allow_sampling: bool = False) -> int:
    size = path.stat().st_size
    if size == 0:
        raise IngestionError("file is empty")
    if size > limits.max_file_mb * 1024 * 1024:
        if not allow_sampling:
            raise IngestionError(f"file is {size / 1e6:.1f} MB; limit is {limits.max_file_mb} MB. "
                                 "Enable 'analyse a random sample of large files' to analyse a reproducible sample instead")
        if size > limits.max_sample_file_gb * 1024**3:
            raise IngestionError(f"file is {size / 1e9:.1f} GB; even sampling is limited to {limits.max_sample_file_gb} GB")
    return size


def _sample_csv(p: Path, kwargs: dict, limits: Limits, seed: int) -> tuple[pd.DataFrame, int]:
    """Uniform random sample (without replacement) of limits.sample_rows records, streamed in chunks.

    Pass 1 counts records; pass 2 keeps the chosen record positions as text; the sample is then re-parsed
    once so every column gets the dtype pandas would infer for the sample as a whole. Deterministic for a
    given file, seed and limits (the worker and reruns reproduce the same rows)."""
    import io

    import numpy as np
    kw = {k: v for k, v in kwargs.items() if k != "nrows"}
    total = 0
    for ch in pd.read_csv(p, chunksize=250_000, dtype=str, **kw):
        total += len(ch)
    if total == 0:
        raise IngestionError("CSV has a header but no data rows")
    k = min(total, limits.sample_rows)
    keep = np.sort(np.random.default_rng(seed).choice(total, size=k, replace=False))
    parts, off, j = [], 0, 0
    for ch in pd.read_csv(p, chunksize=250_000, dtype=str, **kw):
        hi = off + len(ch)
        j2 = np.searchsorted(keep, hi)
        if j2 > j:
            parts.append(ch.iloc[keep[j:j2] - off])
        j, off = j2, hi
    buf = io.StringIO()
    pd.concat(parts).to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf), total


def _detect_encoding(raw: bytes) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", warnings
    try:
        raw.decode("utf-8")
        return "utf-8", warnings
    except UnicodeDecodeError as e:
        # A multibyte character may be cut by the sampling boundary; that is not evidence of non-UTF-8.
        if e.start >= len(raw) - 3 and len(raw) >= 65536:
            return "utf-8", warnings
        warnings.append(
            "file is not valid UTF-8; decoded as latin-1 (an assumption - verify special characters)"
        )
        return "latin-1", warnings


def _sniff_delimiter(sample: str, suffix: str) -> str:
    if suffix == ".tsv":
        return "\t"
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def load_csv(
    path: str | Path,
    limits: Limits | None = None,
    allow_bad_lines: bool = False,
    allowed_roots: list[Path] | None = None,
    allow_sampling: bool = False,
    sample_seed: int = 0,
) -> Dataset:
    limits = limits or Limits()
    p = resolve_safe_path(path, allowed_roots)
    if p.suffix.lower() not in CSV_EXTENSIONS:
        raise IngestionError(f"unsupported file type {p.suffix!r}; expected one of {sorted(CSV_EXTENSIONS)}")
    if p.read_bytes()[:16].startswith(SQLITE_MAGIC):
        raise IngestionError("file content is a SQLite database, not CSV")
    size = _check_size(p, limits, allow_sampling)
    digest = sha256_file(p)
    with open(p, "rb") as f:
        head = f.read(65536)
    if b"\x00" in head:
        raise IngestionError("file contains NUL bytes; it does not look like a text CSV")
    enc, warnings = _detect_encoding(head if len(head) < 65536 else _full_or_head(p))
    sample = head.decode(enc, errors="replace")
    delim = _sniff_delimiter(sample, p.suffix.lower())

    bad: list[str] = []

    def _on_bad(row: list[str]):
        bad.append(delim.join(row)[:80])
        return None

    pre_sample = allow_sampling and size > limits.max_file_mb * 1024 * 1024
    kwargs = dict(sep=delim, encoding=enc, nrows=1000 if pre_sample else limits.max_rows + 1)
    sampled, n_total = False, None
    try:
        if allow_bad_lines:
            df = pd.read_csv(p, engine="python", on_bad_lines=_on_bad, **kwargs)
        else:
            df = pd.read_csv(p, on_bad_lines="error", **kwargs)
    except pd.errors.EmptyDataError as e:
        raise IngestionError("CSV has no columns/header") from e
    except pd.errors.ParserError as e:
        raise IngestionError(
            f"malformed CSV: {str(e)[:200]}. Fix the file or re-load with 'skip malformed rows' enabled "
            "(skipped rows will be counted and reported)."
        ) from e
    except UnicodeDecodeError as e:
        raise IngestionError(f"cannot decode file as {enc}: {e}") from e
    if size > limits.max_file_mb * 1024 * 1024 or len(df) > limits.max_rows:
        if not allow_sampling:
            raise IngestionError(f"file has more than {limits.max_rows} rows (limit). "
                                 "Enable 'analyse a random sample of large files' to analyse a reproducible sample instead")
        skw = dict(kwargs)
        if allow_bad_lines:
            skw.update(engine="python", on_bad_lines=_on_bad)
        else:
            skw.update(on_bad_lines="error")
        bad.clear()
        try:
            df, n_total = _sample_csv(p, skw, limits, sample_seed)
            del bad[len(bad) // 2:]  # both passes report the same malformed rows
        except pd.errors.ParserError as e:
            raise IngestionError(f"malformed CSV while sampling: {str(e)[:200]}") from e
        sampled = True
        warnings.append(f"LARGE FILE: analysing a uniform random sample of {len(df)} of {n_total} rows (seed {sample_seed}); "
                        "all statistics describe the sample, not the whole file")
    if df.shape[1] > limits.max_cols:
        raise IngestionError(f"file has {df.shape[1]} columns; limit is {limits.max_cols}")
    if df.shape[1] == 1 and delim == "," and df.shape[0] > 0 and any(d in str(df.columns[0]) for d in ";\t|"):
        warnings.append("only one column was parsed but the header contains other delimiters; check the delimiter")
    if len(df) == 0:
        raise IngestionError("CSV has a header but no data rows")
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        warnings.append(f"{len(unnamed)} column(s) have no header name (pandas 'Unnamed:' columns): {unnamed[:5]}")
    mangled = [c for c in df.columns if re.search(r"\.\d+$", str(c)) and str(c).rsplit(".", 1)[0] in df.columns]
    if mangled:
        warnings.append(f"duplicate header names were renamed by the parser: {mangled[:5]}")
    if bad:
        warnings.append(f"{len(bad)} malformed row(s) skipped by explicit user choice")
    rep = LoadReport(
        filename=p.name, kind="csv", path=str(p), size_bytes=size, sha256=digest, encoding=enc, delimiter=delim,
        n_rows=len(df), n_cols=df.shape[1], skipped_bad_lines=len(bad), bad_line_examples=bad[:5],
        warnings=warnings, sampled=sampled, n_rows_total=n_total, sample_seed=sample_seed,
    )
    return Dataset(df=df, report=rep, path=p, kind="csv")


def _full_or_head(p: Path) -> bytes:
    # For encoding detection read up to 8 MB; enough to catch non-UTF-8 bytes in typical files.
    with open(p, "rb") as f:
        return f.read(8 * 1024 * 1024)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def open_sqlite_readonly(path: Path) -> sqlite3.Connection:
    """Open a database strictly read-only. Raises IngestionError for non-SQLite files."""
    with open(path, "rb") as f:
        if f.read(16) != SQLITE_MAGIC:
            raise IngestionError("not a SQLite database (bad header)")
    uri = f"file:{path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.execute("PRAGMA query_only = ON")
    return con


def sqlite_tables(path: str | Path, limits: Limits | None = None, allowed_roots: list[Path] | None = None) -> list[dict]:
    limits = limits or Limits()
    p = resolve_safe_path(path, allowed_roots)
    _check_size(p, limits)
    con = open_sqlite_readonly(p)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        out = []
        for n in names:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({_quote_ident(n)})")]
            cnt = con.execute(f"SELECT COUNT(*) FROM {_quote_ident(n)}").fetchone()[0]
            out.append({"table": n, "n_rows": int(cnt), "columns": cols})
        return out
    except sqlite3.DatabaseError as e:
        raise IngestionError(f"invalid or corrupt SQLite database: {e}") from e
    finally:
        con.close()


def load_sqlite_table(
    path: str | Path, table: str, limits: Limits | None = None, allowed_roots: list[Path] | None = None
) -> Dataset:
    limits = limits or Limits()
    p = resolve_safe_path(path, allowed_roots)
    size = _check_size(p, limits)
    tables = {t["table"]: t for t in sqlite_tables(p, limits, allowed_roots)}
    if table not in tables:
        raise IngestionError(f"table {table!r} not found; available: {sorted(tables)}")
    if tables[table]["n_rows"] == 0:
        raise IngestionError(f"table {table!r} has no rows")
    if tables[table]["n_rows"] > limits.max_rows:
        raise IngestionError(f"table {table!r} has more than {limits.max_rows} rows (limit)")
    if len(tables[table]["columns"]) > limits.max_cols:
        raise IngestionError(f"table {table!r} has more than {limits.max_cols} columns (limit)")
    con = open_sqlite_readonly(p)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {_quote_ident(table)}", con)
    finally:
        con.close()
    rep = LoadReport(
        filename=p.name, kind="sqlite", path=str(p), size_bytes=size, sha256=sha256_file(p), table=table,
        n_rows=len(df), n_cols=df.shape[1],
        na_handling="SQL NULL read as missing; empty strings are NOT converted to missing",
    )
    return Dataset(df=df, report=rep, path=p, kind="sqlite", table=table, extra={"all_tables": sorted(tables)})


def load_table_file(path: str | Path, limits: Limits | None = None, allowed_roots: list[Path] | None = None,
                    sheet: str | None = None, allow_sampling: bool = False, sample_seed: int = 0) -> Dataset:
    """Excel (.xlsx, first sheet or `sheet`), JSON / JSON-lines (records), Parquet. Loaded fully in memory, so the file-size
    limit applies; with allow_sampling a uniform random sample of limits.sample_rows rows is kept for tables over the row limit."""
    limits = limits or Limits()
    p = resolve_safe_path(path, allowed_roots)
    ext = p.suffix.lower()
    size = _check_size(p, Limits(**{**limits.__dict__, "max_file_mb": limits.max_file_mb}), False)
    digest = sha256_file(p)
    warnings: list[str] = []
    try:
        if ext in (".xlsx", ".xlsm"):
            names = pd.ExcelFile(p, engine="openpyxl").sheet_names
            sheet = sheet or names[0]
            if sheet not in names:
                raise IngestionError(f"sheet {sheet!r} not found; sheets: {names}")
            df = pd.read_excel(p, sheet_name=sheet, engine="openpyxl")
            if len(names) > 1:
                warnings.append(f"workbook has {len(names)} sheets {names}; analysing {sheet!r}")
        elif ext in (".jsonl", ".ndjson"):
            df = pd.read_json(p, lines=True)
        elif ext == ".json":
            try:
                df = pd.read_json(p)
            except ValueError:
                df = pd.json_normalize(__import__("json").loads(p.read_text(encoding="utf-8")))
                warnings.append("nested JSON flattened with json_normalize")
        elif ext == ".parquet":
            df = pd.read_parquet(p)
        else:
            raise IngestionError(f"unsupported file type {ext!r}")
    except IngestionError:
        raise
    except Exception as e:  # parser-specific exceptions (openpyxl, pyarrow, json) -> one actionable error
        raise IngestionError(f"cannot read {p.name} as {ext[1:]}: {type(e).__name__}: {str(e)[:200]}") from e
    if df.shape[1] > limits.max_cols:
        raise IngestionError(f"file has {df.shape[1]} columns; limit is {limits.max_cols}")
    if len(df) == 0:
        raise IngestionError("table has no rows")
    sampled, n_total = False, None
    if len(df) > limits.max_rows or (allow_sampling and len(df) > limits.sample_rows):
        if not allow_sampling:
            raise IngestionError(f"table has more than {limits.max_rows} rows (limit). Enable 'analyse a random sample of large files' to analyse a sample instead")
        n_total = len(df)
        df = df.sample(n=min(limits.sample_rows, len(df)), random_state=sample_seed).sort_index().reset_index(drop=True)
        sampled = True
        warnings.append(f"LARGE FILE: analysing a uniform random sample of {len(df)} of {n_total} rows (seed {sample_seed}); all statistics describe the sample, not the whole file")
    df.columns = [str(c) for c in df.columns]
    rep = LoadReport(filename=p.name, kind=ext[1:], path=str(p), size_bytes=size, sha256=digest, table=sheet if ext in (".xlsx", ".xlsm") else None,
                     n_rows=len(df), n_cols=df.shape[1], warnings=warnings, sampled=sampled, n_rows_total=n_total, sample_seed=sample_seed)
    return Dataset(df=df, report=rep, path=p, kind="csv", table=rep.table)


def load_duck(path: str | Path, limits: Limits | None = None, allowed_roots: list[Path] | None = None, sample_seed: int = 0,
              cache_dir: Path | None = None) -> Dataset:
    """Scan a CSV/TSV/Parquet file in place with DuckDB (any size up to limits.max_sample_file_gb). `df` is a deterministic random
    sample (limits.sample_rows) used for profiling, plan checks and operations that have no SQL implementation."""
    from .engine.duck import DuckError, DuckSource
    limits = limits or Limits()
    p = resolve_safe_path(path, allowed_roots)
    ext = p.suffix.lower()
    if ext not in CSV_EXTENSIONS and ext != ".parquet":
        raise IngestionError(f"the DuckDB engine reads CSV/TSV/TXT and Parquet files, not {ext!r}")
    size = _check_size(p, limits, True)
    digest = sha256_file(p)
    enc = delim = None
    warnings: list[str] = []
    if ext != ".parquet":
        if p.read_bytes()[:16].startswith(SQLITE_MAGIC):
            raise IngestionError("file content is a SQLite database, not CSV")
        with open(p, "rb") as fh:
            head = fh.read(65536)
        if b"\x00" in head:
            raise IngestionError("file contains NUL bytes; it does not look like a text CSV")
        enc, warnings = _detect_encoding(head if len(head) < 65536 else _full_or_head(p))
        delim = _sniff_delimiter(head.decode(enc, errors="replace"), ext)
    try:
        names = None
        if ext != ".parquet":  # use exactly the column names pandas would produce (blank -> 'Unnamed: N', padding kept, duplicates mangled)
            try:
                names = [str(c) for c in pd.read_csv(p, sep=delim, encoding=enc, nrows=0).columns]
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
                raise IngestionError(f"cannot read the CSV header: {str(e)[:200]}") from e
        key = hashlib.sha256(f"{digest}|{delim}|{enc}|{names}|v1".encode()).hexdigest()[:32]
        duck = DuckSource(p, "parquet" if ext == ".parquet" else "csv", delim, enc, names, memory_mb=limits.worker_memory_mb,
                          cache_dir=cache_dir or DEFAULT_DUCK_CACHE, cache_key=key)
        total = duck.n_rows
        if total == 0:
            raise IngestionError("table has no rows")
        df = duck.sample_df(min(total, limits.sample_rows), sample_seed)
    except DuckError as e:
        raise IngestionError(f"{e}. Malformed rows cannot be skipped by the DuckDB engine; fix the file or use the pandas engine") from e
    if df.shape[1] > limits.max_cols:
        raise IngestionError(f"file has {df.shape[1]} columns; limit is {limits.max_cols}")
    sampled = total > len(df)
    warnings.append(f"FULL-DATA ENGINE (DuckDB): {total} rows are scanned in place" + (
        f"; a deterministic random sample of {len(df)} rows is used for profiling, plan checks and operations without a SQL implementation (marked engine=sample)" if sampled else ""))
    rep = LoadReport(filename=p.name, kind="parquet" if ext == ".parquet" else "csv", path=str(p), size_bytes=size, sha256=digest, encoding=enc,
                     delimiter=delim, n_rows=len(df), n_cols=df.shape[1], warnings=warnings, engine="duckdb", sampled=sampled,
                     n_rows_total=total, sample_seed=sample_seed)
    return Dataset(df=df, report=rep, path=p, kind="csv", duck=duck)


def load_dataset(path: str | Path, table: str | None = None, limits: Limits | None = None,
                 allow_bad_lines: bool = False, allowed_roots: list[Path] | None = None,
                 allow_sampling: bool = False, sample_seed: int = 0, engine: str = "pandas", cache_dir: Path | None = None) -> Dataset:
    """Dispatch on file extension, verifying content type. engine: 'pandas' | 'duckdb' | 'auto' (duckdb only for files over the size limit)."""
    p = Path(path)
    ext = p.suffix.lower()
    if engine not in ("pandas", "duckdb", "auto"):
        raise IngestionError(f"unknown engine {engine!r}")
    if engine != "pandas" and (ext in CSV_EXTENSIONS or ext == ".parquet"):
        limits_ = limits or Limits()
        if engine == "duckdb" or p.stat().st_size > limits_.max_file_mb * 1024 * 1024:
            return load_duck(p, limits_, allowed_roots, sample_seed, cache_dir)
    if ext in SQLITE_EXTENSIONS:
        if not table:
            tabs = sqlite_tables(p, limits, allowed_roots)
            if len(tabs) == 1:
                table = tabs[0]["table"]
            else:
                raise IngestionError(f"database has {len(tabs)} tables; select one: {[t['table'] for t in tabs]}")
        return load_sqlite_table(p, table, limits, allowed_roots)
    if ext in CSV_EXTENSIONS:
        return load_csv(p, limits, allow_bad_lines, allowed_roots, allow_sampling, sample_seed)
    if ext in OTHER_EXTENSIONS:
        ds = load_table_file(p, limits, allowed_roots, table, allow_sampling, sample_seed)
        if engine != "pandas":
            ds.report.warnings.append(f"the DuckDB engine reads only CSV/TSV/TXT and Parquet; {ext} was loaded with pandas (no full-data engine)")
        return ds
    raise IngestionError(f"unsupported file type {ext!r}; supported: CSV/TSV/TXT, Excel (.xlsx), JSON/JSON-lines, Parquet and SQLite ({sorted(SQLITE_EXTENSIONS)})")


def save_upload(data: bytes, filename: str, uploads_dir: Path, limits: Limits | None = None) -> Path:
    """Store an uploaded file under a content-addressed directory with a sanitised name."""
    limits = limits or Limits()
    if len(data) == 0:
        raise IngestionError("uploaded file is empty")
    if len(data) > limits.max_file_mb * 1024 * 1024:
        raise IngestionError(f"upload is {len(data) / 1e6:.1f} MB; limit is {limits.max_file_mb} MB")
    name = sanitize_filename(filename)
    digest = hashlib.sha256(data).hexdigest()
    d = uploads_dir / digest[:16]
    d.mkdir(parents=True, exist_ok=True)
    out = d / name
    out.write_bytes(data)
    return out
