"""Claims, evidence references and number matching shared by the report builder and the validator."""
from __future__ import annotations

import math
import re
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

from ..tools.results import StepResult, resolve_path


class NumberRef(BaseModel):
    text: str  # the exact token as it appears in the claim text, e.g. "3862.27" or "45.2%"
    result_id: str  # a StepResult id, or "EXEC" for values on the execution record (row counts, cleaning effects)
    path: str  # e.g. "values.mean1" or "tables.groups[0].mean"
    # "eq": token is the value rounded to the token's precision. "lt"/"gt": the claim states a bound
    # (e.g. "p < 0.001") and the computed value must satisfy it.
    relation: Literal["eq", "lt", "gt"] = "eq"
    absolute: bool = False  # the claim quotes |value| (e.g. "|r| = 0.87"); the stored value may be negative


class Claim(BaseModel):
    claim_id: str
    kind: Literal["observation", "interpretation", "limitation", "inconclusive"]
    text: str
    result_ids: list[str] = Field(default_factory=list)
    numbers: list[NumberRef] = Field(default_factory=list)
    section: str = ""


_ID_PATTERNS = [
    re.compile(r"\bR\d+-[0-9a-f]{8}\b"),  # result ids
    re.compile(r"\b[sC]\d{1,3}\b"),  # step / claim ids
    re.compile(r"\b\d{1,3}\s?%\s*(?:CI|confidence)", re.I),  # "95% CI" label, not a result
    re.compile(r"\balpha\s*=\s*0?\.05\b", re.I),
]
_NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


_QUOTED = re.compile(r"`[^`]*`")


def strip_ids(text: str) -> str:
    """Blank out identifiers, labels and backtick-quoted names with spaces of equal length (positions are preserved)."""
    for p in [_QUOTED] + _ID_PATTERNS:
        text = p.sub(lambda m: " " * len(m.group(0)), text)
    return text


def extract_numbers(text: str) -> list[str]:
    """Quantitative tokens in a claim, excluding identifiers and the '95% CI' label."""
    return [t for t, _ in number_tokens(text)]


_BOUND = re.compile(r"(<=|>=|<|>|≤|≥|&lt;|&gt;)\s*$")


def number_tokens(text: str) -> list[tuple[str, str]]:
    """(token, relation) pairs; relation is 'lt'/'gt' when the token is the operand of a < / > comparison."""
    clean = strip_ids(text)
    out = []
    for m in _NUM.finditer(clean):
        b = _BOUND.search(clean[: m.start()])
        rel = "eq"
        if b:
            rel = "lt" if b.group(1) in ("<", "<=", "≤", "&lt;") else "gt"
        out.append((m.group(0), rel))
    return out


def _to_float(token: str) -> float:
    return float(token.replace(",", "").replace("−", "-").rstrip("%"))


def decimals_of(token: str) -> int:
    t = token.replace(",", "").rstrip("%")
    if "e" in t.lower():
        t = re.split(r"[eE]", t)[0]
    return len(t.split(".")[1]) if "." in t else 0


def _tolerance(token: str) -> float:
    """Half a unit in the token's last printed digit. Scientific tokens scale with their exponent."""
    t = token.replace(",", "").rstrip("%")
    d = decimals_of(token)
    if "e" in t.lower():
        exp = int(re.split(r"[eE]", t)[1])
        return 0.5 * 10 ** (exp - d)
    return 0.5 * 10 ** (-d)


def number_matches(value: Any, token: str) -> bool:
    """True if `token` is `value` rounded to the token's own precision (or percent form of it)."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        v = float(value) if not isinstance(value, str) else float(value.replace(",", ""))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(v):
        return False
    t = _to_float(token)
    tol = _tolerance(token)
    cands = [v] + ([v * 100] if token.endswith("%") else [])
    return any(abs(c - t) <= tol * (1 + 1e-9) + 1e-12 * abs(c) for c in cands)


def bound_holds(value: Any, token: str, relation: str) -> bool:
    """True if value < token (relation 'lt') or value > token (relation 'gt'). Percent tokens compare on the percent scale."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(v):
        return False
    t = _to_float(token)
    if token.endswith("%"):
        v *= 100
    return v < t if relation == "lt" else v > t


def iter_numeric_values(result: StepResult) -> Iterator[float]:
    """Every numeric value that a claim about this result may legitimately quote."""
    def walk(o: Any):
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            yield float(o)
        elif isinstance(o, str):
            try:
                yield float(o)
            except ValueError:
                return
        elif isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                yield from walk(v)

    yield from walk(result.values)
    yield from walk(result.tables)
    for a in result.assumptions:
        yield from walk(a.evidence)
    for x in (result.n_rows_input, result.n_rows_after_filter, result.n_used, result.n_dropped_missing):
        if x is not None:
            yield float(x)
    if result.chart:
        yield from walk(result.chart.plotted)


def resolve_ref(results: dict[str, StepResult], ref: NumberRef) -> tuple[bool, Any, str]:
    r = results.get(ref.result_id)
    if r is None:
        return False, None, f"unknown result id {ref.result_id}"
    if r.status != "ok":
        return False, None, f"result {ref.result_id} failed and cannot support claims"
    try:
        return True, resolve_path(r, ref.path), ""
    except (KeyError, IndexError, AttributeError, TypeError):
        return False, None, f"path {ref.path!r} does not exist in {ref.result_id}"
