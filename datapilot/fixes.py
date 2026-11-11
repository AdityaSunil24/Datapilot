"""Data-quality FIXES: turn audit findings into concrete actions, apply the ones the user picks, export the result.

Design rules (so it works on any dataset):
* Nothing here knows a column name or a dataset. Every parameter (which tokens are placeholders, how numbers are written,
  which spelling is canonical, where the outlier fences are, which day/month order a date column uses) is read from the data.
* Each fix is labelled `safe` (loses no information: trimming, parsing, dropping an all-empty column, ...) or `review`
  (rests on an assumption or removes information: dropping duplicates, imputing, capping, merging similar spellings ...).
  Only `safe` fixes are pre-selected.
* The source data is never modified. `apply_fixes` returns a new table plus a log of what each fix changed, and
  `build_script` writes a standalone pandas script (embedding `cleanops.py`) that reproduces the same result.
"""
from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from . import cleanops
from .cleanops import infer_date_format, infer_numeric_format, to_date, to_number, variant_map

if TYPE_CHECKING:  # pragma: no cover
    from .quality import AuditReport

SAFE, REVIEW = "safe", "review"
# Order in which fixes run. Rows/columns first (so later steps see a tidy frame), text clean-up before conversion,
# conversion before clipping/imputing, de-duplication after values are normalised, renaming last (fixes use original names).
RANK = {"drop_rows": 0, "drop_columns": 1, "strip_whitespace": 2, "blank_to_na": 3, "placeholders_to_na": 4, "sentinel_to_na": 5,
        "range_to_na": 6, "merge_categories": 7, "to_numeric": 8, "to_date": 9, "replace_inf": 10, "clip": 11, "impute": 12,
        "drop_duplicates": 13, "rename_columns": 14}
MISSING_DROP_PCT = 60.0   # a column this empty is proposed for dropping instead of imputing
IMPUTE_MAX_PCT = 60.0
CATEGORICAL_IMPUTE_MAX_UNIQUE = 50


@dataclass
class Fix:
    fix_id: str
    action: str
    column: str | None
    title: str
    why: str
    risk: str
    params: dict[str, Any]
    issue_code: str
    impact: str = ""

    def as_dict(self) -> dict:
        return {"fix_id": self.fix_id, "action": self.action, "column": self.column, "title": self.title, "why": self.why,
                "risk": self.risk, "params": self.params, "issue_code": self.issue_code, "impact": self.impact}


@dataclass
class CleanResult:
    df: pd.DataFrame
    log: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    applied: list[Fix] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = ["# Cleaning log", "", f"Result: {len(self.df)} rows x {self.df.shape[1]} columns.", ""]
        for e in self.log:
            lines.append(f"- **{e['title']}** - {e['note']}")
        for s in self.skipped:
            lines.append(f"- skipped: {s}")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ column-level actions
def _strip(s: pd.Series) -> pd.Series:
    if s.dtype != object and pd.api.types.is_string_dtype(s):
        return s.str.strip()
    return s.map(lambda v: v.strip() if isinstance(v, str) else v)


def _text_lower(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def _apply_col(s: pd.Series, fix: Fix) -> tuple[pd.Series, dict]:
    """Apply one column-scoped fix to a Series. Returns (new series, stats)."""
    a, p = fix.action, fix.params
    n_before = int(s.notna().sum())
    if a == "strip_whitespace":
        out = _strip(s)
        changed = int(((s.astype("string") != out.astype("string")) & s.notna()).sum())
        return out, {"changed": changed}
    if a == "blank_to_na":
        m = (s.astype("string").str.strip() == "").fillna(False).to_numpy(dtype=bool)
        return s.mask(m), {"to_missing": int(m.sum())}
    if a == "placeholders_to_na":
        m = _text_lower(s).isin(list(p["tokens"])).fillna(False).to_numpy(dtype=bool)
        return s.mask(m), {"to_missing": int(m.sum())}
    if a == "sentinel_to_na":
        m = (pd.to_numeric(s, errors="coerce").isin(list(p["values"]))).fillna(False).to_numpy(dtype=bool)
        return s.mask(m), {"to_missing": int(m.sum())}
    if a == "range_to_na":
        x = pd.to_numeric(s, errors="coerce")
        m = np.zeros(len(s), dtype=bool)
        if p.get("lower") is not None:
            m |= (x < p["lower"]).fillna(False).to_numpy(dtype=bool)
        if p.get("upper") is not None:
            m |= (x > p["upper"]).fillna(False).to_numpy(dtype=bool)
        return s.mask(m), {"to_missing": int(m.sum())}
    if a == "merge_categories":
        mapping = dict(p["mapping"])
        out = s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
        return out, {"changed": int(sum(1 for v in s.dropna() if isinstance(v, str) and v in mapping))}
    if a == "to_numeric":
        out = to_number(s, p.get("decimal", "."), p.get("multipliers") or {}, p.get("unit"))
        return out, {"converted": int(out.notna().sum()), "to_missing": n_before - int(out.notna().sum())}
    if a == "to_date":
        out = to_date(s, bool(p.get("dayfirst")))
        return out, {"converted": int(out.notna().sum()), "to_missing": n_before - int(out.notna().sum())}
    if a == "replace_inf":
        x = pd.to_numeric(s, errors="coerce")
        m = np.isinf(x.to_numpy(dtype="float64", na_value=np.nan))
        return s.mask(m), {"to_missing": int(m.sum())}
    if a == "clip":
        x = pd.to_numeric(s, errors="coerce")
        lo, hi = p.get("lower"), p.get("upper")
        below = int((x < lo).sum()) if lo is not None else 0
        above = int((x > hi).sum()) if hi is not None else 0
        return x.clip(lower=lo, upper=hi), {"changed": below + above}
    if a == "impute":
        strategy = p["strategy"]
        if strategy == "median":
            fill = float(pd.to_numeric(s, errors="coerce").median())
        elif strategy == "mode":
            mode = s.mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else None
        else:
            fill = p.get("value")
        if fill is None or (isinstance(fill, float) and np.isnan(fill)):
            return s, {"filled": 0, "fill_value": None}
        miss = int(s.isna().sum())
        if strategy == "constant":
            out = s.astype("object").fillna(fill) if not pd.api.types.is_numeric_dtype(s) else s.fillna(fill)
        else:
            out = s.fillna(fill)
        return out, {"filled": miss, "fill_value": fill if not isinstance(fill, (np.floating, np.integer)) else fill.item()}
    raise ValueError(f"not a column action: {a}")


def _fmt_stats(a: str, st: dict) -> str:
    if a in ("strip_whitespace", "merge_categories"):
        return f"{st['changed']} values rewritten"
    if a in ("blank_to_na", "placeholders_to_na", "sentinel_to_na", "range_to_na", "replace_inf"):
        return f"{st['to_missing']} values become missing"
    if a in ("to_numeric", "to_date"):
        lost = f"; {st['to_missing']} unreadable values become missing" if st["to_missing"] else ""
        return f"{st['converted']} values converted{lost}"
    if a == "clip":
        return f"{st['changed']} values capped"
    if a == "impute":
        return f"{st['filled']} missing values filled" + (f" with {st['fill_value']!r}" if st.get("fill_value") is not None else "")
    return ""


# ------------------------------------------------------------------------------------------------ propose
def _fx(action: str, column: str | None, title: str, why: str, risk: str, params: dict, code: str, fid: str | None = None) -> Fix:
    return Fix(fid or f"{action}:{column if column is not None else '*'}", action, column, title, why, risk, params, code)


def propose_fixes(df: pd.DataFrame, audit: "AuditReport") -> list[Fix]:
    """One concrete fix per fixable audit finding. Impact is measured on the data (a dry run on that column)."""
    out: dict[str, Fix] = {}
    n = len(df)
    num_text_cols = {i.column for i in audit.issues if i.code in ("NUMERIC_AS_TEXT", "DATE_AS_TEXT") and i.column}

    def add(f: Fix) -> None:
        if f.column is not None and f.column not in df.columns and f.action not in ("rename_columns",):
            return
        if f.fix_id in out:
            return
        if f.column is not None and f.action not in ("drop_columns", "rename_columns", "drop_rows", "drop_duplicates"):
            try:
                _, st = _apply_col(df[f.column], f)
                f.impact = _fmt_stats(f.action, st)
                if f.action in ("to_numeric", "to_date") and st["to_missing"]:
                    f.risk = REVIEW  # a conversion that would blank out values is never pre-selected
            except Exception:  # noqa: BLE001 - a fix whose dry run fails is not offered
                return
        out[f.fix_id] = f

    for i in audit.issues:
        c, code = i.column, i.code
        d = i.detail or {}
        if code == "EMPTY_ROWS":
            f = _fx("drop_rows", None, "Remove rows that are completely empty", "These rows carry no information.", SAFE, {"kind": "all_missing"}, code, "drop_rows:empty")
            f.impact = f"{i.n_affected} rows removed"
            add(f)
        elif code == "MISALIGNED_ROWS":
            rows = [int(r) for r in d.get("rows", [])]
            if rows:
                f = _fx("drop_rows", None, f"Remove {len(rows)} shifted/corrupted row(s)",
                        "Their cells hold values of the wrong kind for most columns, which usually means a broken line. This also stops them from turning whole number columns into text.",
                        REVIEW, {"kind": "positions", "rows": rows}, code, "drop_rows:misaligned")
                f.impact = f"{len(rows)} rows removed (positions {rows[:5]}{'...' if len(rows) > 5 else ''})"
                add(f)
        elif code in ("EMPTY_COLUMN", "DUPLICATE_COLUMN") and c:
            why = "Column has no values." if code == "EMPTY_COLUMN" else "Column is an exact copy of another column."
            f = _fx("drop_columns", c, f"Drop column '{c}'", why, SAFE, {"columns": [c]}, code)
            f.impact = "1 column removed"
            add(f)
        elif code == "CONSTANT_COLUMN" and c:
            f = _fx("drop_columns", c, f"Drop constant column '{c}'", "Every value is the same, so it cannot help any analysis or model. Keep it if you need it for documentation.", REVIEW, {"columns": [c]}, code)
            f.impact = "1 column removed"
            add(f)
        elif code == "BAD_COLUMN_NAMES":
            mapping, taken = {}, {str(x) for x in df.columns}
            for k, col in enumerate(df.columns):
                name = str(col)
                new = name.strip() or f"unnamed_{k}"
                if new != name and new not in taken:
                    mapping[name] = new
                    taken.add(new)
            if mapping:
                f = _fx("rename_columns", None, f"Tidy {len(mapping)} column name(s) (trim spaces, name blanks)", "Padded or blank names break lookups.", SAFE, {"mapping": mapping}, code, "rename_columns:*")
                f.impact = f"{len(mapping)} names changed"
                add(f)
        elif code == "DUPLICATE_ROWS":
            f = _fx("drop_duplicates", None, f"Remove {i.n_affected} repeated rows (keep the first)", "Repeated rows double-count; check they are not genuine repeats first (e.g. two identical purchases).", REVIEW,
                    {"subset": None}, code, "drop_duplicates:*")
            f.impact = f"{i.n_affected} rows removed (measured before the other fixes; may be more once values are normalised)"
            add(f)
        elif not c:
            continue
        elif code == "WHITESPACE_PADDED":
            add(_fx("strip_whitespace", c, f"Trim spaces in '{c}'", "Leading/trailing spaces split otherwise equal values.", SAFE, {}, code))
        elif code == "BLANK_STRINGS":
            add(_fx("blank_to_na", c, f"Treat empty text in '{c}' as missing", "Empty strings are invisible to missing-value counts.", SAFE, {}, code))
        elif code == "PLACEHOLDER_VALUES":
            toks = list(d.get("tokens") or [])
            if toks:
                add(_fx("placeholders_to_na", c, f"Treat {toks[:4]} in '{c}' as missing", "These words stand in for missing data but are counted as real values.", SAFE, {"tokens": toks}, code))
        elif code == "SENTINEL_VALUE" and "value" in d:
            add(_fx("sentinel_to_na", c, f"Treat {d['value']} in '{c}' as missing", "A special code far outside the rest of the values usually means 'unknown'. Confirm that is true for this column.", REVIEW,
                    {"values": [d["value"]]}, code, f"sentinel_to_na:{c}:{d['value']}"))
        elif code == "CASE_OR_SPACING_VARIANTS":
            m = variant_map(df[c])
            if m:
                add(_fx("merge_categories", c, f"Merge spelling variants in '{c}'", "Values that differ only by case or spacing are the same category.", SAFE, {"mapping": m}, code, f"merge_categories:{c}:variants"))
        elif code == "NEAR_DUPLICATE_CATEGORIES":
            m = {b: a for a, b in d.get("pairs", [])}
            if m:
                add(_fx("merge_categories", c, f"Merge {len(m)} probable typo(s) in '{c}'", "Each rare label is spelled almost exactly like a much more common one. Similar is not always identical, so check the list.", REVIEW,
                        {"mapping": m}, code, f"merge_categories:{c}:typos"))
        elif code == "NUMERIC_AS_TEXT":
            fmt = d.get("format") or infer_numeric_format(df[c]) or {}
            lost = d.get("failed") or {}
            lost_txt = f" Values that cannot be read (become missing): {lost}." if lost else ""
            assumption = bool(fmt.get("multipliers") or fmt.get("unit"))
            params = {"decimal": fmt.get("decimal") or ".", "multipliers": dict(fmt.get("multipliers") or {}), "unit": fmt.get("unit")}
            add(_fx("to_numeric", c, f"Convert '{c}' to numbers", "Numbers stored as text cannot be averaged, sorted or correlated." + lost_txt
                    + (f" Suffix/unit assumption: {params['multipliers'] or params['unit']}." if assumption else ""),
                    REVIEW if (lost or assumption) else SAFE, params, code))
        elif code == "DATE_AS_TEXT":
            add(_fx("to_date", c, f"Convert '{c}' to dates", "Text dates cannot be sorted, binned or differenced."
                    + (" Day/month order is ambiguous; month-first is assumed." if d.get("ambiguous") else ""),
                    REVIEW if d.get("ambiguous") else SAFE, {"dayfirst": bool(d.get("dayfirst"))}, code))
        elif code == "INFINITE_VALUES":
            add(_fx("replace_inf", c, f"Replace infinity in '{c}' with missing", "Infinite values make every statistic undefined.", SAFE, {}, code))
        elif code == "EXTREME_OUTLIERS":
            x = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) >= 8:
                q1, q3 = float(x.quantile(0.25)), float(x.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    add(_fx("clip", c, f"Cap extreme values in '{c}' at the 3xIQR fences", "Capping keeps every row but stops a few extremes from dominating means and models. Real extremes are altered too, so only do this if they are not the point of your analysis.",
                            REVIEW, {"lower": q1 - 3 * iqr, "upper": q3 + 3 * iqr}, code))
        elif code == "NEGATIVE_VALUES":
            add(_fx("range_to_na", c, f"Treat negative values in '{c}' as missing", "The column name suggests a quantity that cannot be negative.", REVIEW, {"lower": 0, "upper": None}, code))
        elif code == "IMPLAUSIBLE_AGE":
            add(_fx("range_to_na", c, f"Treat ages above 120 in '{c}' as missing", "No person is that old; these are almost certainly typos.", REVIEW, {"lower": None, "upper": 120}, code))
        elif code == "PERCENT_OUT_OF_RANGE":
            add(_fx("range_to_na", c, f"Treat values outside 0-100 in '{c}' as missing", "A percentage cannot be outside 0..100.", REVIEW, {"lower": 0, "upper": 100}, code, f"range_to_na:{c}:pct"))
        elif code == "MISSING_VALUES" and c in df.columns and c not in num_text_cols:
            pct = float(i.pct_affected or 0.0)
            if pct >= MISSING_DROP_PCT:
                f = _fx("drop_columns", c, f"Drop mostly-empty column '{c}' ({pct:.0f}% missing)", "Too little data left to impute or analyse reliably.", REVIEW, {"columns": [c]}, code)
                f.impact = "1 column removed"
                add(f)
            elif pct <= IMPUTE_MAX_PCT:
                s = df[c]
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                    add(_fx("impute", c, f"Fill missing '{c}' with the median", "Keeps every row. The median is robust to outliers, but imputing shrinks the variance; if you model, fit the fill value on the training split only.",
                            REVIEW, {"strategy": "median"}, code))
                elif s.nunique(dropna=True) <= CATEGORICAL_IMPUTE_MAX_UNIQUE:
                    add(_fx("impute", c, f"Fill missing '{c}' with the label 'Unknown'", "Keeps every row and keeps 'not recorded' visible as its own category instead of hiding it in the most common one.",
                            REVIEW, {"strategy": "constant", "value": "Unknown"}, code))
    fixes = list(out.values())
    fixes.sort(key=lambda f: (RANK[f.action], f.column or "", f.fix_id))
    return fixes


def default_selection(fixes: list[Fix]) -> list[str]:
    return [f.fix_id for f in fixes if f.risk == SAFE]


# ------------------------------------------------------------------------------------------------ apply
def apply_fixes(df: pd.DataFrame, fixes: list[Fix], selected: set[str] | list[str] | None = None) -> CleanResult:
    """Apply the selected fixes (default: the safe ones) to a copy of df, in a fixed, documented order."""
    chosen = set(selected) if selected is not None else set(default_selection(fixes))
    todo = sorted((f for f in fixes if f.fix_id in chosen), key=lambda f: (RANK[f.action], f.column or "", f.fix_id))
    work = df.copy()
    res = CleanResult(df=work)
    # row drops are decided together on the ORIGINAL frame, then applied once, so positions stay valid
    drops = [f for f in todo if f.action == "drop_rows"]
    if drops:
        n0 = len(work)
        mask = np.zeros(n0, dtype=bool)
        flagged = []
        for f in drops:
            if f.params["kind"] == "all_missing":
                m = work.isna().all(axis=1).to_numpy()
            else:
                m = np.zeros(n0, dtype=bool)
                m[[r for r in f.params["rows"] if 0 <= r < n0]] = True
            flagged.append((f, int(m.sum())))
            mask |= m
        work = work.loc[~mask].reset_index(drop=True)
        for f, k in flagged:
            res.log.append(_entry(f, n0, len(work), f"{k} rows flagged ({int(mask.sum())} removed in total)"))
        res.applied += drops
    for f in todo:
        if f.action == "drop_rows":
            continue
        before = len(work)
        if f.action == "drop_columns":
            gone = [c for c in f.params["columns"] if c in work.columns]
            if not gone:
                res.skipped.append(f"{f.title}: column no longer present")
                continue
            work = work.drop(columns=gone)
            res.log.append(_entry(f, before, len(work), f"dropped {gone}"))
        elif f.action == "drop_duplicates":
            work = work.drop_duplicates(subset=f.params.get("subset"), keep="first").reset_index(drop=True)
            res.log.append(_entry(f, before, len(work), f"{before - len(work)} duplicate rows removed"))
        elif f.action == "rename_columns":
            mp = {k: v for k, v in f.params["mapping"].items() if k in work.columns and v not in work.columns}
            work = work.rename(columns=mp)
            res.log.append(_entry(f, before, len(work), f"{len(mp)} columns renamed"))
        else:
            if f.column not in work.columns:
                res.skipped.append(f"{f.title}: column '{f.column}' no longer present")
                continue
            new, st = _apply_col(work[f.column], f)
            work[f.column] = new
            res.log.append(_entry(f, before, len(work), _fmt_stats(f.action, st)))
        res.applied.append(f)
    res.df = work
    return res


def _entry(f: Fix, before: int, after: int, note: str) -> dict:
    return {"fix_id": f.fix_id, "title": f.title, "action": f.action, "column": f.column, "rows_before": before, "rows_after": after, "note": note}


# ------------------------------------------------------------------------------------------------ export script
_FUTURE = re.compile(r"^from __future__ import annotations\s*$", re.M)


def _code(f: Fix) -> str:
    a, p, c = f.action, f.params, repr(f.column)
    if a == "strip_whitespace":
        return f"df[{c}] = df[{c}].map(lambda v: v.strip() if isinstance(v, str) else v)"
    if a == "blank_to_na":
        return f"df[{c}] = df[{c}].mask((df[{c}].astype('string').str.strip() == '').fillna(False).to_numpy(dtype=bool))"
    if a == "placeholders_to_na":
        return f"df[{c}] = df[{c}].mask(df[{c}].astype('string').str.strip().str.lower().isin({list(p['tokens'])!r}).fillna(False).to_numpy(dtype=bool))"
    if a == "sentinel_to_na":
        return f"df[{c}] = df[{c}].mask(pd.to_numeric(df[{c}], errors='coerce').isin({list(p['values'])!r}).fillna(False).to_numpy(dtype=bool))"
    if a == "range_to_na":
        parts = []
        if p.get("lower") is not None:
            parts.append(f"(_x < {p['lower']!r})")
        if p.get("upper") is not None:
            parts.append(f"(_x > {p['upper']!r})")
        return f"_x = pd.to_numeric(df[{c}], errors='coerce')\ndf[{c}] = df[{c}].mask(({' | '.join(parts)}).fillna(False).to_numpy(dtype=bool))"
    if a == "merge_categories":
        return f"_map = {dict(p['mapping'])!r}\ndf[{c}] = df[{c}].map(lambda v: _map.get(v, v) if isinstance(v, str) else v)"
    if a == "to_numeric":
        return f"df[{c}] = to_number(df[{c}], {p.get('decimal', '.')!r}, {dict(p.get('multipliers') or {})!r}, {p.get('unit')!r})"
    if a == "to_date":
        return f"df[{c}] = to_date(df[{c}], {bool(p.get('dayfirst'))!r})"
    if a == "replace_inf":
        return f"_x = pd.to_numeric(df[{c}], errors='coerce')\ndf[{c}] = df[{c}].mask(np.isinf(_x.to_numpy(dtype='float64', na_value=np.nan)))"
    if a == "clip":
        return f"df[{c}] = pd.to_numeric(df[{c}], errors='coerce').clip(lower={p.get('lower')!r}, upper={p.get('upper')!r})"
    if a == "impute":
        if p["strategy"] == "median":
            return f"df[{c}] = df[{c}].fillna(pd.to_numeric(df[{c}], errors='coerce').median())"
        if p["strategy"] == "mode":
            return f"_m = df[{c}].mode(dropna=True)\nif len(_m):\n    df[{c}] = df[{c}].fillna(_m.iloc[0])"
        return f"df[{c}] = df[{c}].astype('object').fillna({p.get('value')!r})"
    if a == "drop_columns":
        return f"df = df.drop(columns=[c for c in {list(p['columns'])!r} if c in df.columns])"
    if a == "drop_duplicates":
        return f"df = df.drop_duplicates(subset={p.get('subset')!r}, keep='first').reset_index(drop=True)"
    if a == "rename_columns":
        return f"df = df.rename(columns={dict(p['mapping'])!r})"
    raise ValueError(a)


def build_script(applied: list[Fix], source_name: str = "your_data.csv") -> str:
    """A standalone pandas script (no DataPilot needed) that performs exactly the applied fixes, in order."""
    helpers = _FUTURE.sub("", inspect.getsource(cleanops)).split('"""', 2)[-1]
    lines = [
        '"""Cleaning script generated by DataPilot. Reproduces the cleaned dataset from the original file.',
        f'Fixes applied ({len(applied)}): ' + "; ".join(f.title for f in applied)[:600], '"""',
        "import re", "import numpy as np", "import pandas as pd", "", "# ---- helpers (verbatim from datapilot/cleanops.py) ----",
        helpers.replace("import re\n", "", 1).replace("import numpy as np\n", "", 1).replace("import pandas as pd\n", "", 1).strip("\n"), "",
        "# ---- load ----", f"SOURCE = {source_name!r}",
        "if SOURCE.endswith('.parquet'):\n    df = pd.read_parquet(SOURCE)\nelif SOURCE.endswith(('.xlsx', '.xlsm')):\n    df = pd.read_excel(SOURCE)\n"
        "elif SOURCE.endswith(('.json', '.jsonl')):\n    df = pd.read_json(SOURCE, lines=SOURCE.endswith('.jsonl'))\n"
        "elif SOURCE.endswith('.tsv'):\n    df = pd.read_csv(SOURCE, sep='\\t')\nelse:\n    df = pd.read_csv(SOURCE)  # change sep=/encoding= here if your file needs it",
        "", "# ---- fixes ----"]
    ordered = sorted(applied, key=lambda f: (RANK[f.action], f.column or "", f.fix_id))
    drops = [f for f in ordered if f.action == "drop_rows"]
    if drops:
        lines += [f"# {f.title}" for f in drops]
        lines.append("_drop = np.zeros(len(df), dtype=bool)")
        for f in drops:
            lines.append("_drop |= df.isna().all(axis=1).to_numpy()" if f.params["kind"] == "all_missing" else f"_drop[{[r for r in f.params['rows']]!r}] = True")
        lines.append("df = df.loc[~_drop].reset_index(drop=True)")
    for f in ordered:
        if f.action == "drop_rows":
            continue
        lines.append(f"# {f.title}")
        lines.append(_code(f))
    lines += ["", "df.to_csv('cleaned.csv', index=False)", "print(df.shape)"]
    return "\n".join(lines) + "\n"


def save_cleaned(df: pd.DataFrame, path) -> str:
    """Write CSV (always) or Parquet (when the path ends in .parquet and pyarrow is installed)."""
    path = str(path)
    if path.endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def fixes_to_json(fixes: list[Fix]) -> str:
    return json.dumps([f.as_dict() for f in fixes], indent=1, default=str)
