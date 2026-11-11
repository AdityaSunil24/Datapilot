"""Pure pandas/numpy cleaning helpers with NO dependency on the rest of DataPilot.

Everything here is inferred from the data itself (no column names, no dataset-specific rules). The exported
cleaning script embeds this file's source verbatim, so the script you download runs exactly the same code
that produced the cleaned dataset in the app.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Suffix letters read as multipliers ONLY when the data uses them (e.g. 19M, 201k, 2.5B). Reported as an assumption.
SI_MULTIPLIERS = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "G": 1e9, "T": 1e12}
_CURRENCY = "$€£¥₹"
_PLAIN_SUFFIXES = ("", "+", "%")
_NUM = {
    ".": r"(?:\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)",
    ",": r"(?:\d{1,3}(?:[.\s]\d{3})+(?:,\d+)?|\d+(?:,\d+)?|,\d+)",
}
_RX: dict[str, re.Pattern] = {}


def _rx(decimal: str) -> re.Pattern:
    """sign, currency symbol, number, short suffix (letters, % or +) - four capture groups."""
    if decimal not in _RX:
        _RX[decimal] = re.compile(rf"^\s*([-+]?)\s*([{_CURRENCY}]?)\s*({_NUM[decimal]})\s*([A-Za-z%+]{{0,3}})\s*$")
    return _RX[decimal]


def _text(s: pd.Series) -> pd.Series:
    t = s.dropna().astype("string").str.strip()
    return t[t != ""]


def infer_numeric_format(s: pd.Series, max_sample: int = 20000) -> dict | None:
    """Describe how numbers are written in a text column, or None for an empty column.

    Returns {frac, decimal, multipliers, unit, ambiguous, failed, n}: `frac` is the share of non-empty values that parse
    under the chosen convention (thousand separators, currency symbol, trailing + or %, k/M/B suffix, one dominant
    unit), `failed` the most common values that do not.
    """
    txt = _text(s)
    if len(txt) == 0:
        return None
    if len(txt) > max_sample:
        txt = txt.sample(max_sample, random_state=0)
    best = None
    for decimal in (".", ","):
        ext = txt.str.extract(_rx(decimal))
        frac = float(ext[2].notna().mean())
        if best is None or frac > best[0] + 1e-9:
            best = (frac, decimal, ext)
    frac, decimal, ext = best
    ok = ext[2].notna()
    suf = ext.loc[ok, 3].fillna("")
    counts = suf.value_counts()
    # a suffix letter only counts as a multiplier when the column really uses it (a lone '3.0M' in a column of plain
    # integers is a damaged cell, not a convention)
    support = max(3, int(0.01 * int(ok.sum())))
    mult = {k: SI_MULTIPLIERS[k] for k in counts.index if k in SI_MULTIPLIERS and int(counts[k]) >= support}
    other = counts[[k for k in counts.index if k not in _PLAIN_SUFFIXES and k not in mult]]
    unit = None
    if len(other):
        suffixed = int(counts[[k for k in counts.index if k != "" and k not in ("+", "%")]].sum())
        if suffixed and other.iloc[0] / suffixed >= 0.9 and int(other.iloc[0]) >= support:
            unit = str(other.index[0])
    allowed = set(_PLAIN_SUFFIXES) | set(mult) | ({unit} if unit else set())
    parses = ok & ext[3].fillna("").isin(allowed)
    frac = float(parses.mean())
    failed = txt[~parses.reindex(txt.index, fill_value=False)].str.slice(0, 40).value_counts().head(5)
    return {"frac": frac, "decimal": decimal, "multipliers": mult, "unit": unit, "ambiguous": bool(mult or unit),
            "failed": {str(k): int(v) for k, v in failed.items()}, "n": int(len(txt))}


def to_number(s: pd.Series, decimal: str = ".", multipliers: dict | None = None, unit: str | None = None) -> pd.Series:
    """Parse text to float64. Anything that does not fit the stated convention becomes NaN (never guessed)."""
    multipliers = multipliers or {}
    ext = s.astype("string").str.strip().str.extract(_rx(decimal))
    sign, num, suf = ext[0], ext[2], ext[3].fillna("")
    allowed = set(_PLAIN_SUFFIXES) | set(multipliers) | ({unit} if unit else set())
    ok = num.notna() & suf.isin(allowed)
    clean = num.str.replace(r"\s", "", regex=True)
    clean = clean.str.replace(",", "", regex=False) if decimal == "." else clean.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    val = pd.to_numeric(clean.where(ok), errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    factor = np.ones(len(s), dtype="float64")
    for k, mult in multipliers.items():
        factor[(suf == k).to_numpy(dtype=bool, na_value=False)] = mult
    val = val * factor
    val = np.where((sign == "-").to_numpy(dtype=bool, na_value=False), -val, val)
    return pd.Series(val, index=s.index, dtype="float64")


_DATE_LEAD = re.compile(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})")


def to_date(s: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse mixed date text to datetime64 (timezone-aware strings are converted to UTC, then made naive)."""
    out = pd.to_datetime(s.astype("string").str.strip(), errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
    return out.dt.tz_localize(None)


def infer_date_format(s: pd.Series, max_sample: int = 2000) -> dict | None:
    """{parsed_frac, dayfirst, ambiguous}. A day/month order is only trusted when some value proves it (a 13+ in one slot)."""
    txt = _text(s)
    if len(txt) == 0:
        return None
    if len(txt) > max_sample:
        txt = txt.sample(max_sample, random_state=0)
    lead = txt.str.extract(_DATE_LEAD)[[0, 1]].apply(pd.to_numeric, errors="coerce")
    first, second = int((lead[0] > 12).sum()), int((lead[1] > 12).sum())
    has_slash_dates = float(lead[0].notna().mean()) >= 0.2  # a stray '1.0.19' in a column of written-out dates is not a date convention
    dayfirst = first > 0 and second == 0
    ambiguous = has_slash_dates and ((first > 0 and second > 0) or (first == 0 and second == 0))
    return {"parsed_frac": float(to_date(txt, dayfirst).notna().mean()), "dayfirst": bool(dayfirst), "ambiguous": bool(ambiguous)}


def variant_map(s: pd.Series) -> dict[str, str]:
    """For text values that differ only by case / surrounding or repeated spaces, map each variant to the most
    frequent spelling. Returns {raw_value: canonical_value} for the values that would change."""
    txt = s.dropna().astype("string")
    if len(txt) == 0:
        return {}
    counts = txt.value_counts()
    key = pd.Series({str(v): re.sub(r"\s+", " ", str(v).strip().lower()) for v in counts.index})
    out: dict[str, str] = {}
    for _, members in key.groupby(key):
        if len(members) < 2 and str(members.index[0]) == str(members.index[0]).strip():
            continue
        best = max(members.index, key=lambda v: (int(counts[v]), str(v).strip() == str(v)))
        canon = re.sub(r"\s+", " ", str(best).strip())
        for v in members.index:
            if str(v) != canon:
                out[str(v)] = canon
    return out
