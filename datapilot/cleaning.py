"""Versioned, typed cleaning rules. Source data is never mutated: derived columns are added.

Every rule returns a CleaningEffect so the effect of each decision is recorded and reportable.
"""
from __future__ import annotations

import re
from typing import Annotated, Literal, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from . import CLEANING_RULES_VERSION
from .cleanops import to_date, to_number


class CleaningError(ValueError):
    pass


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToNumeric(_Rule):
    """Parse a text column to numbers into a NEW column (default '<column>__num').

    strip_chars: literal characters removed before parsing (e.g. ",+$%"). suffix_multipliers maps a
    case-sensitive literal suffix to a multiplier (e.g. {"M": 1.0, "k": 0.001} converts to MB).
    Values that are not parseable become missing and are counted and sampled in the effect record.
    """

    rule: Literal["to_numeric"] = "to_numeric"
    column: str
    output_column: str | None = None
    strip_chars: str = Field(default="", max_length=20)
    suffix_multipliers: dict[str, float] = Field(default_factory=dict)
    na_tokens: list[str] = Field(default_factory=list, max_length=50)
    # smart=True: format-aware parser (currency symbol, thousand separators, decimal comma, trailing +/%, k/M/B suffixes and one
    # dominant unit). Anything that does not fit the stated convention becomes missing; it is never guessed.
    smart: bool = False
    decimal: Literal[".", ","] = "."
    unit: str | None = Field(default=None, max_length=3)


class ReplaceWithNA(_Rule):
    """Replace listed literal values by missing in a NEW column (default '<column>__clean')."""

    rule: Literal["replace_with_na"] = "replace_with_na"
    column: str
    values: list[str] = Field(min_length=1, max_length=50)
    output_column: str | None = None


class NormalizeText(_Rule):
    """Strip whitespace and/or lowercase text into a NEW column (default '<column>__norm')."""

    rule: Literal["normalize_text"] = "normalize_text"
    column: str
    strip: bool = True
    lowercase: bool = False
    output_column: str | None = None


class ParseDate(_Rule):
    """Parse date text into a NEW column (default '<column>__date') holding ISO text (YYYY-MM-DD, with time when present),
    which SQLite date functions (strftime, date, julianday) can use. Unparseable values become missing and are counted."""

    rule: Literal["parse_date"] = "parse_date"
    column: str
    output_column: str | None = None
    dayfirst: bool = False


class DropDuplicates(_Rule):
    """Remove duplicate rows (keep first). subset=None means all columns."""

    rule: Literal["drop_duplicates"] = "drop_duplicates"
    subset: list[str] | None = None


CleaningRule = Annotated[Union[ToNumeric, ReplaceWithNA, NormalizeText, ParseDate, DropDuplicates], Field(discriminator="rule")]


class CleaningEffect(BaseModel):
    rule: str
    column: str | None = None
    output_column: str | None = None
    rows_before: int
    rows_after: int
    n_non_missing_before: int | None = None
    n_converted: int | None = None
    n_new_missing: int | None = None
    n_failed_parse: int | None = None
    failed_examples: dict[str, int] = Field(default_factory=dict)
    note: str = ""
    rules_version: str = CLEANING_RULES_VERSION


def default_output_name(rule: _Rule) -> str | None:
    if isinstance(rule, ToNumeric):
        return rule.output_column or f"{rule.column}__num"
    if isinstance(rule, ReplaceWithNA):
        return rule.output_column or f"{rule.column}__clean"
    if isinstance(rule, NormalizeText):
        return rule.output_column or f"{rule.column}__norm"
    if isinstance(rule, ParseDate):
        return rule.output_column or f"{rule.column}__date"
    return None


def numeric_rule_for(column: str, fmt: dict | None = None) -> ToNumeric:
    """The to_numeric rule that matches how this column's numbers are actually written (fmt = ColumnProfile.numeric_format)."""
    if fmt:
        return ToNumeric(column=column, smart=True, decimal=fmt.get("decimal") or ".", suffix_multipliers=dict(fmt.get("multipliers") or {}),
                         unit=fmt.get("unit"))
    return ToNumeric(column=column, strip_chars=",$+%")


_NUM_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")


def parse_numeric_text(
    s: pd.Series,
    strip_chars: str = "",
    suffix_multipliers: dict[str, float] | None = None,
    na_tokens: list[str] | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Vectorised, regex-free-of-user-input parsing. Returns (float series, failed token counts)."""
    suffix_multipliers = suffix_multipliers or {}
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    txt = s.astype("string")
    present = txt.notna()
    txt = txt.str.strip()
    if na_tokens:
        present &= ~txt.isin(na_tokens)
    for ch in strip_chars:
        txt = txt.str.replace(ch, "", regex=False)
    txt = txt.str.strip()
    present &= txt.notna() & (txt != "")
    mult = pd.Series(1.0, index=s.index, dtype="float64")
    body = txt.copy()
    for suf in sorted(suffix_multipliers, key=len, reverse=True):
        if not suf:
            continue
        m = present & body.str.endswith(suf, na=False)
        body = body.where(~m, body.str.slice(0, -len(suf)))
        mult = mult.where(~m, suffix_multipliers[suf])
    valid_shape = present & body.str.fullmatch(_NUM_RE.pattern, na=False)
    out.loc[valid_shape] = pd.to_numeric(body[valid_shape], errors="coerce") * mult[valid_shape]
    failed = present & ~valid_shape
    failed_counts: dict[str, int] = {}
    if failed.any():
        vc = s[failed].astype("string").str.slice(0, 40).value_counts().head(10)
        failed_counts = {str(k): int(v) for k, v in vc.items()}
    return out, failed_counts


def _require(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise CleaningError(f"cleaning rule references unknown column {col!r}")


def apply_cleaning(df: pd.DataFrame, rules: list[_Rule]) -> tuple[pd.DataFrame, list[CleaningEffect]]:
    """Apply rules in order to a copy of df. Raises CleaningError for invalid rules."""
    work = df.copy()
    effects: list[CleaningEffect] = []
    for rule in rules:
        n0 = len(work)
        if isinstance(rule, ToNumeric):
            _require(work, rule.column)
            outc = default_output_name(rule)
            if outc in work.columns and outc != rule.column:
                raise CleaningError(f"output column {outc!r} already exists")
            if outc == rule.column:
                raise CleaningError("cleaning must not overwrite the source column; choose another output_column")
            before = work[rule.column]
            if rule.smart:
                parsed = to_number(before, rule.decimal, rule.suffix_multipliers, rule.unit)
                bad = before[parsed.isna() & before.notna() & (before.astype("string").str.strip() != "")]
                failed = {str(k)[:40]: int(v) for k, v in bad.astype("string").str.slice(0, 40).value_counts().head(10).items()}
            else:
                parsed, failed = parse_numeric_text(before, rule.strip_chars, rule.suffix_multipliers, rule.na_tokens)
            work[outc] = parsed
            nonmiss = int(before.notna().sum())
            effects.append(
                CleaningEffect(
                    rule=rule.rule, column=rule.column, output_column=outc, rows_before=n0, rows_after=n0,
                    n_non_missing_before=nonmiss, n_converted=int(parsed.notna().sum()),
                    n_new_missing=nonmiss - int(parsed.notna().sum()), n_failed_parse=int(sum(failed.values())),
                    failed_examples=failed,
                    note="unparseable values became missing in the derived column; source column unchanged",
                )
            )
        elif isinstance(rule, ReplaceWithNA):
            _require(work, rule.column)
            outc = default_output_name(rule)
            if outc in work.columns:
                raise CleaningError(f"output column {outc!r} already exists")
            before = work[rule.column]
            mask = before.astype("string").isin(rule.values)
            work[outc] = before.mask(mask)
            effects.append(
                CleaningEffect(
                    rule=rule.rule, column=rule.column, output_column=outc, rows_before=n0, rows_after=n0,
                    n_non_missing_before=int(before.notna().sum()), n_converted=int(mask.sum()),
                    n_new_missing=int(mask.sum()), note="listed literal values set to missing in derived column",
                )
            )
        elif isinstance(rule, NormalizeText):
            _require(work, rule.column)
            outc = default_output_name(rule)
            if outc in work.columns:
                raise CleaningError(f"output column {outc!r} already exists")
            before = work[rule.column].astype("string")
            after = before
            if rule.strip:
                after = after.str.strip()
            if rule.lowercase:
                after = after.str.lower()
            changed = int((before.fillna("<NA>") != after.fillna("<NA>")).sum())
            work[outc] = after
            effects.append(
                CleaningEffect(
                    rule=rule.rule, column=rule.column, output_column=outc, rows_before=n0, rows_after=n0,
                    n_non_missing_before=int(before.notna().sum()), n_converted=changed,
                    note="text normalised into derived column",
                )
            )
        elif isinstance(rule, ParseDate):
            _require(work, rule.column)
            outc = default_output_name(rule)
            if outc in work.columns:
                raise CleaningError(f"output column {outc!r} already exists")
            before = work[rule.column]
            dates = to_date(before, rule.dayfirst)
            has_time = bool((dates.dropna() != dates.dropna().dt.normalize()).any())
            work[outc] = dates.dt.strftime("%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d").astype("string")
            nonmiss = int(before.notna().sum())
            effects.append(
                CleaningEffect(
                    rule=rule.rule, column=rule.column, output_column=outc, rows_before=n0, rows_after=n0,
                    n_non_missing_before=nonmiss, n_converted=int(dates.notna().sum()), n_new_missing=nonmiss - int(dates.notna().sum()),
                    n_failed_parse=nonmiss - int(dates.notna().sum()),
                    note=f"dates parsed ({'day' if rule.dayfirst else 'month'} first when ambiguous) into an ISO text column; source column unchanged",
                )
            )
        elif isinstance(rule, DropDuplicates):
            if rule.subset:
                for c in rule.subset:
                    _require(work, c)
            work = work.drop_duplicates(subset=rule.subset, keep="first")
            effects.append(
                CleaningEffect(
                    rule=rule.rule, rows_before=n0, rows_after=len(work),
                    note=f"removed {n0 - len(work)} duplicate rows (keep first)",
                )
            )
        else:  # pragma: no cover - discriminated union prevents this
            raise CleaningError(f"unknown cleaning rule {type(rule).__name__}")
    return work, effects


def derived_columns(rules: list[_Rule]) -> dict[str, str]:
    """Map derived column name -> kind ('numeric'|'text') for plan-time schema checks."""
    out: dict[str, str] = {}
    for r in rules:
        name = default_output_name(r)
        if name is None:
            continue
        out[name] = "numeric" if isinstance(r, ToNumeric) else "same"
    return out
