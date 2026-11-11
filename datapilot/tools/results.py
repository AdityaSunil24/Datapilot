"""Typed execution results. Every analytical number lives here and is addressable by (result_id, path)."""
from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..cleaning import CleaningEffect


class AssumptionCheck(BaseModel):
    name: str
    status: Literal["met", "violated", "not_checked", "info"]
    detail: str
    evidence: dict = Field(default_factory=dict)


class ChartInfo(BaseModel):
    kind: str
    path: str | None = None
    title: str
    x_label: str | None = None
    y_label: str | None = None
    plotted: dict = Field(default_factory=dict)


class StepResult(BaseModel):
    result_id: str
    step_id: str
    op: str
    method_class: str
    status: Literal["ok", "error"]
    params: dict = Field(default_factory=dict)
    filters: list[dict] = Field(default_factory=list)
    n_rows_input: int = 0
    n_rows_after_filter: int = 0
    n_used: int | None = None
    n_dropped_missing: int | None = None
    values: dict[str, Any] = Field(default_factory=dict)
    tables: dict[str, list[dict]] = Field(default_factory=dict)
    assumptions: list[AssumptionCheck] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    chart: ChartInfo | None = None
    engine: Literal["pandas", "duckdb", "sample"] = "pandas"  # duckdb = computed over all rows by the SQL engine; sample = on the random sample
    elapsed_s: float = 0.0
    error: dict | None = None  # {"type": ..., "message": ...}


class ExecutionRecord(BaseModel):
    status: Literal["ok", "partial", "error", "timeout"]
    dataset_sha256: str
    plan_hash: str
    seed: int
    executor_version: str
    cleaned_fingerprint: str | None = None
    n_rows_source: int = 0
    sample_info: dict | None = None  # set when the dataset is a random sample of a larger file
    n_rows_cleaned: int = 0
    cleaning_effects: list[CleaningEffect] = Field(default_factory=list)
    results: list[StepResult] = Field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    elapsed_s: float = 0.0
    error: str | None = None

    def result(self, result_id: str) -> StepResult | None:
        return next((r for r in self.results if r.result_id == result_id), None)


def jsonable(v: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-safe Python; NaN -> None; +-inf raises (a tool bug)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        if math.isnan(f):
            return None
        if math.isinf(f):
            raise ValueError("non-finite (inf) value produced by a tool")
        return f
    if v is None or isinstance(v, (str, bool, int)):
        return v
    try:
        import pandas as pd

        if v is pd.NA or v is pd.NaT:
            return None
    except Exception:  # pragma: no cover
        pass
    return str(v)


_TOKEN = re.compile(r"\[(\d+)\]|([^.\[\]]+)")


def resolve_path(result: StepResult, path: str) -> Any:
    """Resolve 'values.mean1', 'tables.groups[0].mean', 'assumptions[1].status' against a result."""
    cur: Any = result
    for m in _TOKEN.finditer(path):
        idx, key = m.group(1), m.group(2)
        if idx is not None:
            cur = cur[int(idx)]
        elif isinstance(cur, BaseModel):
            cur = getattr(cur, key)
        elif isinstance(cur, dict):
            cur = cur[key]
        else:
            raise KeyError(path)
    return cur
