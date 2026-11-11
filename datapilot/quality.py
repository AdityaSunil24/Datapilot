"""Data-quality audit: finds what is wrong with a dataset, with counts and example rows.

Every count is computed by code from the loaded table. Each issue is labelled `observed` (a fact about the
data, e.g. 12 duplicate rows) or `heuristic` (a rule of thumb that may be wrong for a given dataset, e.g.
'negative value in a column called age'). Nothing is modified; suggestions point to existing cleaning rules.
Row numbers are 0-based positions in the loaded table (a random sample when the file was sampled).
"""
from __future__ import annotations

import difflib
import re
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .cleaning import parse_numeric_text
from .cleanops import infer_date_format, infer_numeric_format, to_date, to_number

Sev = Literal["high", "medium", "low", "info"]
_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}

PLACEHOLDERS = {"n/a", "na", "none", "null", "nil", "-", "--", "?", "??", "unknown", "missing", "undefined", "nan", "tbd",
                "not available", "#n/a", "blank", ".", "not specified", "unspecified", "no data", "xxx"}
SENTINELS = [-1, -9, -99, -999, -9999, -99999, 99, 999, 9999, 99999]
NONNEG_NAME = re.compile(r"(^|_|\b)(age|count|qty|quantity|price|cost|amount|salary|income|height|weight|area|size|distance|"
                         r"duration|population|revenue|sales|length|width|volume|mass|speed|days?|hours?)(_|\b|$)", re.I)
PCT_NAME = re.compile(r"(percent|pct|%)", re.I)
ID_NAME = re.compile(r"(^|_|\b)(id|key|uuid|guid|code|number|no)(_|\b|$)", re.I)
AGE_NAME = re.compile(r"(^|_|\b)age(_|\b|$)", re.I)


class Issue(BaseModel):
    code: str
    severity: Sev
    kind: Literal["observed", "heuristic"]
    column: str | None = None
    message: str
    n_affected: int | None = None
    pct_affected: float | None = None
    examples: list[Any] = Field(default_factory=list)
    suggestion: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)  # machine-readable facts the fix engine reuses (never shown as prose)


class AuditReport(BaseModel):
    n_rows: int
    n_cols: int
    sampled: bool = False
    issues: list[Issue]

    def counts(self) -> dict[str, int]:
        out = {k: 0 for k in _ORDER}
        for i in self.issues:
            out[i.severity] += 1
        return out

    def to_markdown(self) -> str:
        c = self.counts()
        lines = ["# Data quality audit", "",
                 f"{self.n_rows} rows x {self.n_cols} columns" + (" (random sample of a larger file)" if self.sampled else "") +
                 f" - {c['high']} high, {c['medium']} medium, {c['low']} low, {c['info']} info.",
                 "Counts are computed from the data. `heuristic` issues are rules of thumb and may be false alarms.", ""]
        if not self.issues:
            lines.append("No issues were detected by the implemented checks (this does not prove the data are clean).")
        for i in self.issues:
            col = f" `{i.column}`" if i.column else ""
            n = f" ({i.n_affected}" + (f", {i.pct_affected:.1f}%" if i.pct_affected is not None else "") + ")" if i.n_affected is not None else ""
            lines.append(f"- **[{i.severity.upper()}] {i.code}**{col}{n} [{i.kind}]: {i.message}")
            if i.examples:
                lines.append(f"  - examples: {i.examples[:5]}")
            if i.suggestion:
                lines.append(f"  - suggestion: {i.suggestion}")
        return "\n".join(lines)


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def _ex(df: pd.Series, mask: pd.Series, k: int = 5) -> list[dict]:
    idx = np.flatnonzero(mask.to_numpy())[:k]
    return [{"row": int(i), "value": (None if pd.isna(df.iloc[i]) else str(df.iloc[i])[:40])} for i in idx]


def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


_PLAIN_NUM = r"[-+]?[$€£¥₹]?\d[\d,]*\.?\d*[%+]?|[-+]?\.\d+"


def misaligned_rows(df: pd.DataFrame, min_votes: int = 3, max_cols: int = 300) -> np.ndarray:
    """Positions of rows that look shifted or corrupted (typically a broken CSV line whose cells slid one column over).

    Generic rule, no column names involved: in a text column that is (almost) entirely number-like, or entirely not
    number-like, a value of the OTHER kind is rare and suspicious. A row is flagged when it has such a rare, wrong-kind
    value in at least `min_votes` different columns at once: one odd cell is ordinary, several in one row is damage.
    """
    n, p = df.shape
    if n < 50 or p < 4 or p > max_cols:
        return np.array([], dtype=int)
    votes = np.zeros(n, dtype=np.int32)
    for c in df.columns:
        s = df[c]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        txt = s.astype("string").str.strip()
        present = txt.notna().to_numpy(dtype=bool)
        nn = int(present.sum())
        if nn < 50:
            continue
        isnum = txt.str.fullmatch(_PLAIN_NUM).fillna(False).to_numpy(dtype=bool)
        share = float(isnum.sum()) / nn
        if share >= 0.97:
            minority = present & ~isnum
        elif share <= 0.03:
            minority = isnum
        else:
            continue
        k = int(minority.sum())
        if 0 < k <= max(3, 0.005 * nn):
            votes += minority.astype(np.int32)
    return np.flatnonzero(votes >= min_votes)


def audit_dataframe(df: pd.DataFrame, load_warnings: list[str] | None = None, sampled: bool = False,
                    max_numeric_for_corr: int = 60) -> AuditReport:
    n, p = df.shape
    I: list[Issue] = []

    def add(code, sev, kind, msg, column=None, k=None, ex=None, fix=None, detail=None):
        I.append(Issue(code=code, severity=sev, kind=kind, column=column, message=msg, n_affected=k,
                       pct_affected=_pct(k, n) if k is not None and n else None, examples=ex or [], suggestion=fix, detail=detail or {}))

    for w in load_warnings or []:
        add("LOAD_WARNING", "high" if "LARGE FILE" not in w else "info", "observed", w)
    if n < 30:
        add("SMALL_SAMPLE", "medium", "observed", f"only {n} rows; most statistical tests will be unreliable", k=n)

    # ---- column names ------------------------------------------------------------------------
    names = [str(c) for c in df.columns]
    bad_names = [c for c in names if c != c.strip() or c == "" or c.startswith("Unnamed:")]
    if bad_names:
        add("BAD_COLUMN_NAMES", "medium", "observed", f"{len(bad_names)} column name(s) are blank, padded or unnamed: {bad_names[:5]}")
    lower: dict[str, list[str]] = {}
    for c in names:
        lower.setdefault(re.sub(r"[\s_]+", "", c.lower()), []).append(c)
    dups = [v for v in lower.values() if len(v) > 1]
    if dups:
        add("SIMILAR_COLUMN_NAMES", "low", "heuristic", f"column names differ only by case/spacing: {dups[:5]}")

    # ---- row-level ----------------------------------------------------------------------------
    if n and p:
        miss_frac = df.isna().mean(axis=1)
        k_empty = int((miss_frac == 1.0).sum())
        if k_empty:
            add("EMPTY_ROWS", "medium", "observed", "rows with every value missing", k=k_empty,
                ex=[int(i) for i in np.flatnonzero((miss_frac == 1.0).to_numpy())[:5]], fix="Remove these rows (auto-fix available).")
        k_sparse = int(((miss_frac > 0.5) & (miss_frac < 1.0)).sum())
        if k_sparse:
            add("SPARSE_ROWS", "medium", "observed", "rows with more than half of their values missing", k=k_sparse,
                ex=[int(i) for i in np.flatnonzero(((miss_frac > 0.5) & (miss_frac < 1.0)).to_numpy())[:5]])
        try:
            dupmask = df.duplicated(keep="first")
            k_dup = int(dupmask.sum())
        except TypeError:
            k_dup = 0
        if k_dup:
            add("DUPLICATE_ROWS", "high" if _pct(k_dup, n) >= 5 else "medium", "observed",
                "rows identical to an earlier row in every column",
                k=k_dup, ex=[int(i) for i in np.flatnonzero(dupmask.to_numpy())[:5]],
                fix="Remove the repeated rows (auto-fix available, review first: two identical rows can be genuine, e.g. two identical purchases).")

        mis = misaligned_rows(df)
        if len(mis):
            add("MISALIGNED_ROWS", "high", "heuristic",
                f"{len(mis)} row(s) look shifted or corrupted: several of their cells hold a different kind of value than the rest of their column "
                "(e.g. text inside a number column), which usually means the line was broken or its cells slid sideways. They also make whole columns look 'mixed' or 'text'",
                k=len(mis), ex=[int(i) for i in mis[:5]], fix="Check these rows, then remove them (auto-fix available, review).",
                detail={"rows": [int(i) for i in mis[:2000]]})

    # ---- column-level ------------------------------------------------------------------------------
    today = pd.Timestamp(datetime.now().date())
    numeric_cols: list[str] = []
    for col in df.columns:
        s = df[col]
        name = str(col)
        nn = int(s.notna().sum())
        n_miss = n - nn
        if n and nn == 0:
            add("EMPTY_COLUMN", "high", "observed", "column has no values", name, n_miss, fix="Drop the column (auto-fix available).")
            continue
        if n and n_miss:
            pm = _pct(n_miss, n)
            sev = "high" if pm >= 50 else "medium" if pm >= 20 else "low" if pm >= 5 else None
            if sev:
                add("MISSING_VALUES", sev, "observed", f"{pm}% of values are missing; analyses on this column use complete cases only",
                    name, n_miss)
        try:
            vc = s.value_counts(dropna=True)
        except TypeError:
            continue
        nu = len(vc)
        if nu == 1:
            add("CONSTANT_COLUMN", "low", "observed", f"every non-missing value is {str(vc.index[0])[:30]!r}; carries no information", name, nn)
        elif nu > 1 and nn >= 100 and vc.iloc[0] / nn >= 0.99:
            add("NEAR_CONSTANT_COLUMN", "low", "observed", f"{_pct(int(vc.iloc[0]), nn)}% of values are {str(vc.index[0])[:30]!r}", name, nn - int(vc.iloc[0]))

        is_text = s.dtype == object or pd.api.types.is_string_dtype(s)
        if _is_num(s):
            numeric_cols.append(name)
            x = s.astype(float)
            xv = x.dropna()
            ninf = int(np.isinf(xv.to_numpy()).sum())
            if ninf:
                add("INFINITE_VALUES", "high", "observed", "contains +/-infinity", name, ninf)
                xv = xv[np.isfinite(xv)]
            if len(xv) >= 8:
                q1, q3 = xv.quantile(0.25), xv.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    far = (x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)
                    k = int(far.sum())
                    if k:
                        add("EXTREME_OUTLIERS", "medium" if _pct(k, n) >= 1 else "low", "heuristic",
                            f"values beyond 3 x IQR from the quartiles (fences {q1 - 3 * iqr:.4g} .. {q3 + 3 * iqr:.4g}); may be errors or true extremes",
                            name, k, ex=_ex(s, far), fix="Inspect these rows; outliers are never removed automatically. Optionally cap them at the fences (auto-fix available, review).")
                sk = float(xv.skew()) if len(xv) > 2 else 0.0
                if abs(sk) > 3 and iqr > 0:
                    add("HIGHLY_SKEWED", "low", "observed", f"skewness {sk:.2f}; means/Pearson r/t-tests are sensitive here", name,
                        fix="prefer medians, spearman, mann_whitney or kruskal")
                # sentinel numbers: frequent special codes sitting outside the bulk of the distribution
                for sv in SENTINELS:
                    ksv = int((xv == sv).sum())
                    if ksv >= max(5, 0.005 * len(xv)):
                        rest = xv[xv != sv]
                        if len(rest) >= 8:
                            r1, r3 = rest.quantile(0.25), rest.quantile(0.75)
                            ri = r3 - r1
                            outside = sv < r1 - 3 * ri or sv > r3 + 3 * ri if ri > 0 else sv != rest.median()
                            margin = 0.05 * float(rest.max() - rest.min())  # a code just inside/at the edge of a real range (99 in 0..98) is data
                            beyond = sv > rest.max() + margin or sv < rest.min() - margin
                            neg_code = sv < 0 and float(rest.min()) >= 0  # -1/-999 in a column that is otherwise never negative
                            if outside or beyond or neg_code:
                                add("SENTINEL_VALUE", "medium", "heuristic",
                                    f"{ksv} occurrences of {sv}, far outside the rest of the values; may be a 'missing' code",
                                    name, ksv, ex=_ex(s, x == sv),
                                    fix=f"If {sv} means 'missing' in this column, turn it into a real missing value (auto-fix available, review).", detail={"value": sv})
                # impossible values by column name (heuristic)
                if NONNEG_NAME.search(name):
                    neg = x < 0
                    k = int(neg.sum())
                    if k:
                        add("NEGATIVE_VALUES", "medium", "heuristic", f"negative values in a column named like a non-negative quantity", name, k,
                            ex=_ex(s, neg))
                if AGE_NAME.search(name):
                    k = int((x > 120).sum())
                    if k:
                        add("IMPLAUSIBLE_AGE", "high", "heuristic", "ages above 120", name, k, ex=_ex(s, x > 120))
                if PCT_NAME.search(name):
                    bad = (x < 0) | (x > 100)
                    k = int(bad.sum())
                    if k:
                        add("PERCENT_OUT_OF_RANGE", "medium", "heuristic", "values outside 0..100 in a percentage-named column", name, k, ex=_ex(s, bad))
            if nu >= 2 and nn >= 20 and nu / nn > 0.98 and (pd.api.types.is_integer_dtype(s) or ID_NAME.search(name)):
                add("ID_LIKE_COLUMN", "info", "heuristic", "almost every value is unique; likely an identifier, not a variable to analyse", name)
        elif is_text and nn:
            txt = s.dropna().astype("string")
            low = txt.str.strip().str.lower()
            ph = low.isin(PLACEHOLDERS)
            k = int(ph.sum())
            if k:
                kk = ph.reindex(s.index, fill_value=False)
                add("PLACEHOLDER_VALUES", "high" if _pct(k, n) >= 5 else "medium", "observed",
                    f"text placeholders standing in for missing data ({sorted(set(low[ph]))[:5]}) are not treated as missing", name, k,
                    ex=_ex(s, kk), fix="Turn these placeholders into real missing values (auto-fix available).", detail={"tokens": sorted(set(low[ph]))})
            blank = (txt.str.strip() == "")
            if int(blank.sum()):
                add("BLANK_STRINGS", "medium", "observed", "empty / whitespace-only strings (not counted as missing)", name, int(blank.sum()))
            padded = int((txt != txt.str.strip()).sum()) - int(blank.sum())
            if padded > 0:
                add("WHITESPACE_PADDED", "low", "observed", "leading/trailing whitespace splits otherwise equal values", name, padded,
                    fix="Trim the surrounding spaces (auto-fix available).")
            parsed, _ = parse_numeric_text(s, strip_chars=",$+%")
            nfmt = infer_numeric_format(s)
            if nfmt and nfmt["frac"] > float(parsed.notna().sum()) / len(txt) + 1e-9:
                parsed = to_number(s, nfmt["decimal"], nfmt["multipliers"], nfmt["unit"])
            else:
                nfmt = None
            frac = float(parsed.notna().sum()) / len(txt)
            if frac >= 0.8:
                bad = s.notna() & parsed.isna() & ~s.astype("string").str.strip().str.lower().isin(PLACEHOLDERS).fillna(False)
                how = ""
                if nfmt and nfmt["multipliers"]:
                    how = f" Suffix letters {sorted(nfmt['multipliers'])} are read as multipliers (e.g. 19M = 19,000,000): confirm that is what they mean."
                elif nfmt and nfmt["unit"]:
                    how = f" The unit {nfmt['unit']!r} is stripped."
                gone = {str(k): int(v) for k, v in s[bad].astype("string").str.slice(0, 30).value_counts().head(3).items()} if bad.any() else {}
                add("NUMERIC_AS_TEXT", "high", "observed",
                    f"{frac * 100:.1f}% of values are numbers stored as text; numeric operations will reject this column." + how
                    + (f" Values that cannot be read as numbers (would become missing): {gone}." if gone else ""),
                    name, int(parsed.notna().sum()), ex=_ex(s, bad) if bad.any() else [],
                    detail={"format": nfmt and {k: nfmt[k] for k in ("decimal", "multipliers", "unit", "ambiguous")}, "failed": gone},
                    fix="Convert to numbers (auto-fix available); values that cannot be read as numbers become missing and are listed.")
            elif 0.2 <= frac < 0.8:
                add("MIXED_NUMERIC_AND_TEXT", "medium", "observed", f"{frac * 100:.1f}% of values look numeric and the rest do not", name,
                    int(parsed.notna().sum()), ex=_ex(s, parsed.isna() & s.notna()))
            # dates stored as text
            if frac < 0.5 and nu > 3:
                sample = txt.sample(min(len(txt), 500), random_state=0)
                dfmt = infer_date_format(sample) or {"parsed_frac": 0.0, "dayfirst": False, "ambiguous": False}
                dfrac = float(dfmt["parsed_frac"])
                if dfrac >= 0.8 and sample.str.contains(r"(?<!\d)(?:1[89]|20)\d{2}(?!\d)|\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b").mean() > 0.8 and sample.str.len().mean() >= 6:
                    full = to_date(txt, bool(dfmt["dayfirst"]))
                    add("DATE_AS_TEXT", "medium", "heuristic", f"{dfrac * 100:.0f}% of sampled values parse as dates but the column is text"
                        + (" (day/month order is ambiguous in the data: month-first assumed, please confirm)" if dfmt["ambiguous"] else ""),
                        name, int(full.notna().sum()), fix="Parse into real dates before any time-based analysis (auto-fix available).", detail={"dayfirst": bool(dfmt["dayfirst"]), "ambiguous": bool(dfmt["ambiguous"])})
                    fut = full > today
                    if int(fut.sum()):
                        add("FUTURE_DATES", "medium", "heuristic", "dates later than today", name, int(fut.sum()),
                            ex=_ex(txt, fut.reindex(txt.index, fill_value=False)))
                    old = full < pd.Timestamp("1900-01-01")
                    if int(old.sum()):
                        add("IMPLAUSIBLE_OLD_DATES", "medium", "heuristic", "dates before 1900", name, int(old.sum()))
                    shapes = txt.map(lambda v: re.sub(r"\d", "9", v)[:20]).value_counts()
                    if len(shapes) > 1 and shapes.iloc[1] / len(txt) >= 0.05:
                        add("MIXED_DATE_FORMATS", "medium", "observed", f"several date layouts: {dict(shapes.head(4))}", name)
            # categorical consistency
            if nu <= 300 and nu >= 2:
                norm = low.str.replace(r"\s+", " ", regex=True)
                grp = pd.DataFrame({"raw": txt.to_numpy(), "norm": norm.to_numpy()}).groupby("norm")["raw"].nunique()
                multi = grp[grp > 1]
                if len(multi):
                    ex = {k: sorted(txt[norm == k].unique())[:4] for k in list(multi.index)[:4]}
                    add("CASE_OR_SPACING_VARIANTS", "medium", "observed", f"{len(multi)} category group(s) differ only by case/spacing: {ex}", name,
                        int(txt.isin(sum((list(txt[norm == k].unique()) for k in multi.index), [])).sum()),
                        fix="Merge the spelling variants into the most common spelling (auto-fix available).")
                vals = [str(v) for v in vc.index]
                if len(vals) <= 150 and nu / nn <= 0.5:
                    pairs = []
                    cnt = {str(k): int(v) for k, v in vc.items()}
                    byl = sorted(vals, key=lambda v: -cnt[v])
                    for i, a in enumerate(byl):
                        for b in byl[i + 1:]:
                            if a.lower() == b.lower() or abs(len(a) - len(b)) > 2 or len(a) < 4:
                                continue
                            if cnt[a] >= 5 * cnt[b] and not re.search(r"\d", a + b) and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.9:
                                pairs.append((a, cnt[a], b, cnt[b]))
                        if len(pairs) >= 20:
                            break
                    if pairs:
                        add("NEAR_DUPLICATE_CATEGORIES", "medium", "heuristic",
                            f"{len(pairs)} pair(s) of very similar labels (possible typos): " + "; ".join(f"{a!r}({ca}) ~ {b!r}({cb})" for a, ca, b, cb in pairs[:4]),
                            name, sum(min(ca, cb) for _, ca, _, cb in pairs),
                            fix="Merge the rare spelling into the common one if they are the same thing (auto-fix available, review: similar is not always identical).",
                            detail={"pairs": [[a, b] for a, _, b, _ in pairs]})
                top = vc / nn
                rare = int((vc[top < 0.005]).sum()) if nu > 5 else 0
                nrare = int((top < 0.005).sum()) if nu > 5 else 0
                if nrare >= 3 and rare:
                    add("RARE_CATEGORIES", "low", "observed", f"{nrare} categories each cover < 0.5% of rows (combined {_pct(rare, nn)}%); group tests on them are unstable", name, rare)
                if 2 <= nu <= 10 and top.iloc[-1] < 0.05 and nn >= 100:
                    add("CLASS_IMBALANCE", "info", "observed", f"smallest category {str(top.index[-1])[:30]!r} is only {top.iloc[-1] * 100:.1f}% of rows", name, int(vc.iloc[-1]))
            elif nu > 300 and nn >= 100 and nu / nn > 0.9:
                add("HIGH_CARDINALITY_TEXT", "info", "observed", f"{nu} distinct values in {nn}; free text or an identifier, not a grouping variable", name)
            # inconsistent formats in short code-like strings
            if nu > 5 and txt.str.len().mean() <= 25 and frac < 0.5:
                shapes = txt.map(lambda v: re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", v))[:20]).value_counts()
                if len(shapes) >= 2 and shapes.iloc[0] / len(txt) < 0.9 and shapes.iloc[1] / len(txt) >= 0.05 and len(shapes) <= 12 and nu / nn > 0.3:
                    add("INCONSISTENT_FORMATS", "low", "heuristic", f"values follow several layouts: {dict(shapes.head(4))}", name)
        elif pd.api.types.is_datetime64_any_dtype(s):
            sd = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            fut = sd > today
            if int(fut.sum()):
                add("FUTURE_DATES", "medium", "heuristic", "dates later than today", name, int(fut.sum()), ex=_ex(s, fut))

    # ---- cross-column ----------------------------------------------------------------------------------
    if 2 <= p <= 300 and n:
        try:
            h = {c: pd.util.hash_pandas_object(df[c], index=False).sum() for c in df.columns}
        except TypeError:
            h = {}
        seen: dict[Any, str] = {}
        for c, hv in h.items():
            if hv in seen and df[c].equals(df[seen[hv]]):
                add("DUPLICATE_COLUMN", "medium", "observed", f"identical to column {seen[hv]!r}", str(c), n, fix="Drop the repeated column (auto-fix available).")
            else:
                seen[hv] = c
    nc = [c for c in numeric_cols if df[c].nunique() > 1][:max_numeric_for_corr]
    if len(nc) >= 2 and n >= 10:
        cm = df[nc].astype(float).corr().abs()
        flagged = 0
        for i in range(len(nc)):
            for j in range(i + 1, len(nc)):
                v = cm.iloc[i, j]
                if v > 0.999 and not df[nc[i]].equals(df[nc[j]]) and flagged < 10:
                    flagged += 1
                    add("NEAR_DUPLICATE_COLUMNS", "low", "observed", f"|r| = {v:.4f} with {nc[j]!r}: one is probably a rescaled copy; do not use both as predictors", nc[i])
    I.sort(key=lambda i: (_ORDER[i.severity], i.code, i.column or ""))
    return AuditReport(n_rows=n, n_cols=p, sampled=sampled, issues=I)
