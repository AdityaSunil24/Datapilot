"""Strict read-only SQL: sqlglot structural validation + SQLite authorizer + timeout + row cap."""
from __future__ import annotations

import sqlite3
import time
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp


class SqlRejected(ValueError):
    """The query is not a permitted read-only SELECT."""


# Functions that sqlglot does not model as typed expressions (parsed as Anonymous) and that we permit.
ALLOWED_ANON_FUNCS = {
    "strftime", "date", "datetime", "time", "julianday", "ifnull", "iif", "instr", "typeof", "total",
    "group_concat", "trim", "ltrim", "rtrim", "replace",
}
# Function names the SQLite authorizer will accept at run time (lower-case).
AUTH_FUNCS = ALLOWED_ANON_FUNCS | {
    "count", "sum", "avg", "min", "max", "abs", "round", "lower", "upper", "length", "substr", "substring",
    "coalesce", "nullif", "like", "glob", "cast", "max", "min", "likelihood", "unlikely", "likely",
    # window functions and pure math/format helpers (no side effects, no file or network access)
    "row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile", "lag", "lead", "first_value", "last_value", "nth_value",
    "sqrt", "pow", "power", "ln", "log", "log10", "log2", "exp", "floor", "ceil", "ceiling", "sign", "mod",
}
FORBIDDEN_NODES = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command", "Pragma", "Attach", "Detach", "Set",
        "Transaction", "Commit", "Rollback", "Use", "Merge", "Into", "Copy", "Describe", "Analyze", "Kill",
        "LoadData", "TruncateTable", "AlterTable", "Grant",
    ) if hasattr(exp, n)
)
_SETOP = tuple(t for t in (getattr(exp, "SetOperation", None), getattr(exp, "Union", None)) if t is not None)


def validate_select(query: str, allowed_tables: set[str]) -> exp.Expression:
    q = query.strip()
    if not q:
        raise SqlRejected("empty query")
    if "\x00" in q:
        raise SqlRejected("NUL byte in query")
    try:
        stmts = [s for s in sqlglot.parse(q, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError as e:
        raise SqlRejected(f"could not parse SQL: {str(e)[:200]}") from e
    if len(stmts) != 1:
        raise SqlRejected("exactly one statement is allowed")
    root = stmts[0]
    if not isinstance(root, (exp.Select,) + _SETOP):
        raise SqlRejected(f"only SELECT statements are allowed (got {type(root).__name__})")
    cte_names = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    for node in root.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SqlRejected(f"forbidden construct: {type(node).__name__}")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier):
                raise SqlRejected("table-valued functions are not allowed")
            if node.args.get("db") or node.args.get("catalog"):
                raise SqlRejected("schema/database-qualified tables are not allowed")
            name = node.name.lower()
            if name.startswith("sqlite_"):
                raise SqlRejected("access to SQLite internal tables is not allowed")
            if name not in allowed and name not in cte_names:
                raise SqlRejected(f"unknown table {node.name!r}; allowed: {sorted(allowed_tables)}")
        if isinstance(node, exp.Anonymous):
            if node.name.lower() not in ALLOWED_ANON_FUNCS:
                raise SqlRejected(f"function {node.name!r} is not allowed")
        if isinstance(node, exp.Placeholder) or isinstance(node, exp.Parameter):
            raise SqlRejected("parameters/placeholders are not allowed")
    if root.find(exp.Into):
        raise SqlRejected("SELECT ... INTO is not allowed")
    return root


def unknown_columns(query: str, known: set[str]) -> list[str]:
    """Column names a query uses that are neither real columns nor aliases/CTEs it defines itself.

    SQLite quietly treats a double-quoted name that is not a column as a TEXT LITERAL (SUM("revenue") returns 0 instead of an
    error), so a model that misspells or invents a column would get a plausible, wrong answer. This check turns that into an error.
    """
    try:
        tree = sqlglot.parse_one(query, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return []  # syntax problems are reported by validate_select
    known_l = {k.lower() for k in known}
    local: set[str] = set()
    for kind in (exp.Alias, exp.CTE, exp.TableAlias, exp.Subquery):
        for node in tree.find_all(kind):
            if node.alias:
                local.add(node.alias.lower())
    for ta in tree.find_all(exp.TableAlias):
        local.update(str(c.name).lower() for c in (ta.args.get("columns") or []))
    return sorted({c.name for c in tree.find_all(exp.Column) if c.name and c.name.lower() not in known_l and c.name.lower() not in local})


def _authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK if (arg2 or "").lower() in AUTH_FUNCS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def memory_db_from_df(df: pd.DataFrame, table: str = "data") -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    safe = df.copy()
    for c in safe.columns:
        if str(safe[c].dtype) in ("string", "str") or safe[c].dtype == object:
            safe[c] = safe[c].astype(object).where(safe[c].notna(), None)
    safe.to_sql(table, con, index=False)
    con.execute("PRAGMA query_only = ON")
    return con


def run_select(con: sqlite3.Connection, query: str, allowed_tables: set[str], max_rows: int = 200,
               timeout_s: float = 20.0) -> dict:
    """Validate and execute. Returns {'columns', 'rows', 'truncated', 'canonical_sql'}."""
    root = validate_select(query, allowed_tables)
    canonical = root.sql(dialect="sqlite")
    con.set_authorizer(_authorizer)
    deadline = time.monotonic() + timeout_s

    def _tick() -> int:
        return 1 if time.monotonic() > deadline else 0

    con.set_progress_handler(_tick, 10000)
    try:
        cur = con.execute(canonical)
        cols = [d[0] for d in cur.description or []]
        raw = cur.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            raise SqlRejected(f"query exceeded the {timeout_s}s time limit") from e
        raise SqlRejected(f"query failed: {str(e)[:200]}") from e
    except sqlite3.DatabaseError as e:
        raise SqlRejected(f"query rejected by database: {str(e)[:200]}") from e
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)
    truncated = len(raw) > max_rows
    rows = []
    for r in raw[:max_rows]:
        rows.append({c: _jsonable(v) for c, v in zip(cols, r)})
    return {"columns": cols, "rows": rows, "truncated": truncated, "canonical_sql": canonical}


def _jsonable(v: Any) -> Any:
    if isinstance(v, (bytes, bytearray)):
        return f"<blob {len(v)} bytes>"
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v
