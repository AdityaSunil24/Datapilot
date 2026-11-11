"""Deterministic dataset profiling (Profiling Agent core).

All values are computed by code. `facts` are observations; `warnings` are heuristics and are
labelled as such. The LLM is never needed to produce a profile.
"""
from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import PROFILER_VERSION
from .cleaning import parse_numeric_text
from .cleanops import infer_date_format, infer_numeric_format

ColType = Literal["numeric", "boolean", "datetime", "categorical", "text", "constant", "empty"]


class ColumnProfile(BaseModel):
    name: str
    pandas_dtype: str
    inferred_type: ColType
    n_missing: int
    pct_missing: float
    n_unique: int
    top_values: list[tuple[str, int]] = Field(default_factory=list)  # aggregate counts, truncated strings
    numeric: dict[str, float] | None = None
    n_iqr_outliers: int | None = None  # heuristic (Tukey 1.5*IQR)
    text_patterns: list[tuple[str, int]] = Field(default_factory=list)  # digit-shape patterns of text values
    numeric_parse_fraction: float | None = None  # share of non-missing text values parseable as numbers (currency, separators, k/M/B, unit)
    numeric_format: dict | None = None  # how those numbers are written: {decimal, multipliers, unit, ambiguous}; used to build a to_numeric rule
    date_parse_fraction: float | None = None  # share of sampled text values that parse as dates (only computed for text-like columns)
    date_format: dict | None = None  # {dayfirst, ambiguous}: day/month order the values prove (or fail to prove)

    def effective_type(self) -> str:
        """What the column CONTAINS, whatever its storage type says: dates and numbers kept as text count as dates and numbers."""
        if self.inferred_type == "numeric":
            return "numeric"
        if self.date_parse_fraction is not None and self.date_parse_fraction >= DATE_TEXT_MIN:
            return "datetime"
        if self.numeric_parse_fraction is not None and self.numeric_parse_fraction >= HEUR.numeric_text_fraction:
            return "numeric"
        return self.inferred_type

    def stored_as_text(self) -> bool:
        return self.inferred_type in ("text", "categorical") and self.effective_type() in ("datetime", "numeric")


class ProfileWarning(BaseModel):
    code: str
    severity: Literal["info", "warn"]
    column: str | None = None
    message: str
    evidence: dict = Field(default_factory=dict)
    kind: Literal["heuristic", "observed"] = "heuristic"


class DatasetProfile(BaseModel):
    profiler_version: str = PROFILER_VERSION
    n_rows: int
    n_cols: int
    n_duplicate_rows: int
    columns: list[ColumnProfile]
    warnings: list[ProfileWarning]
    facts: dict = Field(default_factory=dict)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)


_CAT_MAX_UNIQUE = 50
_CAT_MAX_FRAC = 0.5
DATE_TEXT_MIN = 0.9  # share of values that must parse as dates for a text column to count as a date column


def _shape(v: str) -> str:
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", v))[:30]


def _infer_type(s: pd.Series, n_unique: int, n_non_missing: int) -> ColType:
    if n_non_missing == 0:
        return "empty"
    if n_unique <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if n_unique <= _CAT_MAX_UNIQUE or n_unique / max(n_non_missing, 1) <= 0.05:
        return "categorical"
    return "text"


from .config import HEUR  # noqa: E402


def isolated_extremes(x: pd.Series) -> list[tuple[str, float, float]]:
    """Values cut off from the rest of a numeric column: ('max'|'min', value, nearest other value) when the gap to the
    next distinct value exceeds 3*IQR and only a handful of rows sit there. Heuristic for data-entry / shifted-column errors."""
    v = pd.to_numeric(x, errors="coerce").dropna()
    if len(v) < HEUR.isolated_min_rows:
        return []
    q1, q3 = float(v.quantile(0.25)), float(v.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return []
    u = sorted(v.unique())
    out = []
    spread_hi = (u[-2] - u[0]) if len(u) > 1 else 0.0   # spread of the values without the top one
    spread_lo = (u[-1] - u[1]) if len(u) > 1 else 0.0   # spread of the values without the bottom one
    if len(u) > 1 and u[-1] - u[-2] > max(HEUR.isolated_gap_iqr * iqr, HEUR.isolated_gap_spread * spread_hi) and int((v == u[-1]).sum()) <= max(3, HEUR.isolated_max_share * len(v)):
        out.append(("max", float(u[-1]), float(u[-2])))
    if len(u) > 1 and u[1] - u[0] > max(HEUR.isolated_gap_iqr * iqr, HEUR.isolated_gap_spread * spread_lo) and int((v == u[0]).sum()) <= max(3, HEUR.isolated_max_share * len(v)):
        out.append(("min", float(u[0]), float(u[1])))
    return out


def profile_dataframe(df: pd.DataFrame, max_top: int = 5) -> DatasetProfile:
    n = len(df)
    warnings: list[ProfileWarning] = []
    cols: list[ColumnProfile] = []
    for name in df.columns:
        s = df[name]
        nn = int(s.notna().sum())
        n_missing = n - nn
        nuniq = int(s.nunique(dropna=True))
        itype = _infer_type(s, nuniq, nn)
        cp = ColumnProfile(
            name=str(name), pandas_dtype=str(s.dtype), inferred_type=itype, n_missing=n_missing,
            pct_missing=round(100 * n_missing / n, 4) if n else 0.0, n_unique=nuniq,
        )
        if itype in ("categorical", "text", "boolean", "constant") and nn:
            vc = s.astype("string").str.slice(0, 50).value_counts().head(max_top)
            cp.top_values = [(str(k), int(v)) for k, v in vc.items()]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and nn:
            x = s.dropna().astype(float)
            q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
            cp.numeric = {
                "min": float(x.min()), "q1": float(q1), "median": float(med), "q3": float(q3), "max": float(x.max()),
                "mean": float(x.mean()), "std": float(x.std(ddof=1)) if nn > 1 else float("nan"),
            }
            if nn > 1 and (q3 - q1) > 0:
                lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
                cp.n_iqr_outliers = int(((x < lo) | (x > hi)).sum())
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            txt = s.dropna().astype("string")
            if len(txt):
                pats = txt.map(_shape).value_counts().head(5)
                cp.text_patterns = [(str(k), int(v)) for k, v in pats.items()]
                parsed, _ = parse_numeric_text(s, strip_chars=",$+%")
                cp.numeric_parse_fraction = round(float(parsed.notna().sum()) / len(txt), 4)
                if itype != "numeric" and cp.numeric_parse_fraction < 1.0:
                    fmt = infer_numeric_format(s)
                    if fmt and fmt["frac"] > cp.numeric_parse_fraction + 1e-9:
                        cp.numeric_parse_fraction = round(fmt["frac"], 4)
                        cp.numeric_format = {k: fmt[k] for k in ("decimal", "multipliers", "unit", "ambiguous")}
        if itype in ("categorical", "text") and nn >= 3 and (cp.numeric_parse_fraction or 0.0) < 0.5:
            sample = s.dropna().astype("string").str.strip()
            sample = sample[sample != ""]
            sample = sample.sample(min(len(sample), 1000), random_state=0) if len(sample) else sample
            # real dates have digits and some length; this keeps month-name or word columns ('March', 'Everyone') out
            if len(sample) >= 3 and float(sample.str.contains(r"\d", regex=True).mean()) >= 0.9 and float(sample.str.len().median()) >= 6:
                dfmt = infer_date_format(sample)
                if dfmt:
                    cp.date_parse_fraction = round(float(dfmt["parsed_frac"]), 4)
                    cp.date_format = {"dayfirst": bool(dfmt["dayfirst"]), "ambiguous": bool(dfmt["ambiguous"])}
        cols.append(cp)
        if cp.date_parse_fraction is not None and cp.date_parse_fraction >= DATE_TEXT_MIN:
            warnings.append(ProfileWarning(
                code="DATE_AS_TEXT", severity="warn", column=cp.name, kind="heuristic",
                message=f"{cp.date_parse_fraction * 100:.1f}% of values are dates, but the column is stored as text; DataPilot treats it as a date column "
                        "(questions about its year, month or trend work) and the fix panel can convert it"
                        + ("; the day/month order is ambiguous in the data, month-first is assumed" if cp.date_format and cp.date_format["ambiguous"] else "")))

        # ---- warnings (heuristics) ----
        if n and cp.pct_missing >= 20:
            warnings.append(ProfileWarning(
                code="HIGH_MISSING", severity="warn", column=cp.name, kind="observed",
                message=f"{cp.pct_missing:.1f}% of values are missing", evidence={"n_missing": n_missing, "n_rows": n}))
        if itype == "constant":
            warnings.append(ProfileWarning(code="CONSTANT_COLUMN", severity="info", column=cp.name, kind="observed",
                                           message="column has a single distinct non-missing value"))
        if cp.n_iqr_outliers and n and cp.n_iqr_outliers / n > 0.01:
            warnings.append(ProfileWarning(
                code="OUTLIERS_IQR", severity="info", column=cp.name,
                message=f"{cp.n_iqr_outliers} values fall outside 1.5*IQR fences (heuristic; not necessarily errors)",
                evidence={"n": cp.n_iqr_outliers}))
        if itype == "numeric":
            for side, val, other in isolated_extremes(s):
                warnings.append(ProfileWarning(
                    code="ISOLATED_EXTREME", severity="warn", column=cp.name,
                    message=f"{side} value {val:g} is far from every other value (next {'lower' if side == 'max' else 'higher'} value is {other:g}); "
                            "it may be a data error (such as a shifted or mistyped row) or a genuine extreme; check it, because rankings and means can be dominated by it",
                    evidence={"side": side, "value": val, "nearest_other": other}))
        if cp.numeric_parse_fraction is not None and cp.numeric_parse_fraction >= HEUR.numeric_text_fraction and itype != "numeric":
            warnings.append(ProfileWarning(
                code="NUMERIC_AS_TEXT", severity="warn", column=cp.name,
                message=f"{cp.numeric_parse_fraction * 100:.1f}% of text values parse as numbers (thousand separators, currency, k/M/B suffix or one unit allowed); "
                        "a cleaning rule may be needed",
                evidence={"top_patterns": cp.text_patterns[:5]}))
        elif cp.numeric_parse_fraction is not None and 0.2 <= cp.numeric_parse_fraction < 0.8 and itype != "numeric":
            warnings.append(ProfileWarning(
                code="MIXED_NUMERIC_TEXT", severity="info", column=cp.name,
                message=f"{cp.numeric_parse_fraction * 100:.1f}% of text values look numeric; mixed content",
                evidence={"top_patterns": cp.text_patterns[:5]}))
        if itype == "text" and nn:
            txt = s.dropna().astype("string")
            if (txt != txt.str.strip()).any():
                warnings.append(ProfileWarning(code="WHITESPACE_PADDED", severity="info", column=cp.name,
                                               message="some text values have leading/trailing whitespace"))
        if itype == "categorical" and nn and s.dtype != bool:
            txt = s.dropna().astype("string")
            norm = txt.str.strip().str.lower()
            if norm.nunique() < txt.nunique():
                warnings.append(ProfileWarning(
                    code="CASE_VARIANT_CATEGORIES", severity="warn", column=cp.name,
                    message="categories differ only by case/whitespace",
                    evidence={"n_raw": int(txt.nunique()), "n_normalised": int(norm.nunique())}))

    n_dup = int(df.duplicated().sum()) if n else 0
    if n_dup:
        warnings.append(ProfileWarning(code="DUPLICATE_ROWS", severity="warn", kind="observed",
                                       message=f"{n_dup} fully duplicated rows", evidence={"n_duplicate_rows": n_dup}))
    return DatasetProfile(
        n_rows=n, n_cols=int(df.shape[1]), n_duplicate_rows=n_dup, columns=cols, warnings=warnings,
        facts={"total_missing_cells": int(df.isna().sum().sum()), "memory_bytes": int(df.memory_usage(deep=True).sum())},
    )


def column_type_map(profile: DatasetProfile) -> dict[str, ColType]:
    return {c.name: c.inferred_type for c in profile.columns}


def compact_profile_for_llm(profile: DatasetProfile, max_cols: int = 60) -> dict:
    """Bounded, aggregate-only view of the profile for prompting (no full data is ever sent)."""
    cols = []
    for c in profile.columns[:max_cols]:
        d = {"name": c.name, "type": c.effective_type(), "dtype": c.pandas_dtype, "missing_pct": round(c.pct_missing, 2),
             "n_unique": c.n_unique}
        if c.stored_as_text():
            d["stored_as"] = "text"  # the planner must know the content kind (date/number) AND that a parsed twin column is needed
            if c.effective_type() == "datetime" and c.top_values:
                d["date_examples"] = [v[0][:30] for v in c.top_values[:2]]
        if c.numeric:
            d["numeric"] = {k: round(v, 4) for k, v in c.numeric.items() if k in ("min", "median", "max", "mean")}
        if c.top_values:
            d["top_values"] = [[v[:30], k] for v, k in c.top_values[:5]]
        if c.text_patterns and c.numeric_parse_fraction is not None and c.numeric_parse_fraction > 0.2:
            d["text_patterns"] = [[p, k] for p, k in c.text_patterns[:4]]
            d["numeric_parse_fraction"] = c.numeric_parse_fraction
        cols.append(d)
    return {
        "n_rows": profile.n_rows, "n_cols": profile.n_cols, "n_duplicate_rows": profile.n_duplicate_rows,
        "columns": cols, "truncated_columns": max(0, profile.n_cols - max_cols),
        "warnings": [{"code": w.code, "column": w.column, "message": w.message[:160]} for w in profile.warnings[:30]],
    }
