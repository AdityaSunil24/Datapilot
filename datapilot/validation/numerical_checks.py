"""Layer B: independent numerical recomputation of every reported statistic.

Each op is recomputed from the cleaned data with a DIFFERENT code path than the tool (manual formulas,
pure-Python grouping, own rank/DP routines; SciPy only for distribution functions such as t.sf). The
cleaning step itself is shared (a documented trust boundary) but its fingerprint is re-derived and compared.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..planning.schemas import Plan
from ..tools.results import ExecutionRecord, StepResult
from ..tools.sql_tools import memory_db_from_df, run_select
from .findings import TOL_DESCRIPTIVE, TOL_MOMENT, TOL_STATISTIC, Finding, close

Pair = tuple[str, Any, Any, tuple]  # (name, reported, recomputed, tol)


class RC:
    def __init__(self):
        self.pairs: list[Pair] = []
        self.n_used: int | None = None
        self.n_dropped: int | None = None
        self.notes: list[str] = []
        self.extra_fail: list[str] = []

    def add(self, name, reported, recomputed, tol=TOL_STATISTIC):
        self.pairs.append((name, reported, recomputed, tol))


# ------------------------------------------------------------------------------------------ helpers
def _arr(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=float, na_value=np.nan)


def _strs(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    s = df[col]
    null = s.isna().to_numpy()
    return s.astype("string").fillna("").to_numpy(dtype=object), null


def independent_mask(df: pd.DataFrame, filters: list[dict]) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for f in filters:
        col, op, val = f["column"], f["op"], f.get("value")
        null = df[col].isna().to_numpy()
        if op == "is_null":
            mask &= null
            continue
        if op == "not_null":
            mask &= ~null
            continue
        s = df[col]
        vals = val if op in ("in", "not_in") else [val]
        if pd.api.types.is_bool_dtype(s):
            conv = [v if isinstance(v, bool) else str(v).lower() in ("true", "1") for v in vals]
            arr = s.to_numpy(dtype=object)
            hit = np.array([a in conv for a in arr]) if op in ("in", "not_in") else (arr == conv[0])
        elif pd.api.types.is_numeric_dtype(s):
            nv = [float(v) for v in vals]
            a = _arr(df, col)
            with np.errstate(invalid="ignore"):
                hit = {"eq": a == nv[0], "ne": a != nv[0], "gt": a > nv[0], "ge": a >= nv[0], "lt": a < nv[0],
                       "le": a <= nv[0], "in": np.isin(a, nv), "not_in": ~np.isin(a, nv)}[op]
        else:
            a, _ = _strs(df, col)
            sv = [str(v) for v in vals]
            hit = {"eq": a == sv[0], "ne": a != sv[0], "in": np.isin(a, sv), "not_in": ~np.isin(a, sv)}[op]
        mask &= np.asarray(hit, dtype=bool) & ~null
    return mask


def _rank(a: np.ndarray) -> np.ndarray:
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    start = np.cumsum(cnt) - cnt
    return (start + (cnt + 1) / 2.0)[inv]


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    dx, dy = x - x.mean(), y - y.mean()
    return float((dx * dy).sum() / math.sqrt((dx * dx).sum() * (dy * dy).sum()))


def _quantile(sorted_v: np.ndarray, q: float) -> float:
    n = len(sorted_v)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return float(sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (pos - lo))


def _skew_kurt(v: np.ndarray):
    n = len(v)
    m, s = v.mean(), v.std(ddof=1)
    skew = kurt = None
    if n > 2 and s > 0:
        skew = n / ((n - 1) * (n - 2)) * float((((v - m) / s) ** 3).sum())
    if n > 3 and s > 0:
        kurt = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * float((((v - m) / s) ** 4).sum())
                - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return skew, kurt


def _welch(a: np.ndarray, b: np.ndarray):
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se2 = v1 / n1 + v2 / n2
    t = (m1 - m2) / math.sqrt(se2)
    df = se2**2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p = float(2 * stats.t.sf(abs(t), df))
    h = float(stats.t.ppf(0.975, df)) * math.sqrt(se2)
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    return dict(mean1=m1, mean2=m2, sd1=math.sqrt(v1), sd2=math.sqrt(v2), mean_diff=m1 - m2, t=t, df=df, p_value=p,
                ci_low=m1 - m2 - h, ci_high=m1 - m2 + h, cohens_d=d, hedges_g=g)


def _mwu_exact_pmf(n1: int, n2: int) -> np.ndarray:
    """Exact null distribution of U (no ties) by DP: counts of arrangements giving each U."""
    f = [[None] * (n2 + 1) for _ in range(n1 + 1)]
    for i in range(n1 + 1):
        for j in range(n2 + 1):
            if i == 0 or j == 0:
                f[i][j] = np.array([1.0])
            else:
                size = i * j + 1
                arr = np.zeros(size)
                a = f[i - 1][j]  # largest element is in group 1 -> contributes j to U
                arr[j: j + len(a)] += a
                b = f[i][j - 1]  # largest element in group 2 -> contributes 0
                arr[: len(b)] += b
                f[i][j] = arr
    out = f[n1][n2]
    return out / out.sum()


def _mwu(a: np.ndarray, b: np.ndarray, method: str):
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    r = _rank(allv)
    u1 = float(r[:n1].sum() - n1 * (n1 + 1) / 2)
    u2 = n1 * n2 - u1
    if method == "exact":
        pmf = _mwu_exact_pmf(n1, n2)
        ui = int(round(u1))
        p = min(1.0, 2 * min(float(pmf[: ui + 1].sum()), float(pmf[ui:].sum())))
    else:
        N = n1 + n2
        _, cnt = np.unique(allv, return_counts=True)
        tie = float((cnt**3 - cnt).sum())
        sigma = math.sqrt(n1 * n2 / 12 * ((N + 1) - tie / (N * (N - 1))))
        mu = n1 * n2 / 2
        z = (max(u1, u2) - mu - 0.5) / sigma
        p = min(1.0, float(2 * stats.norm.sf(z)))
    return u1, p


def _levels(df: pd.DataFrame, value: str, group: str):
    x = _arr(df, value)
    gs, gnull = _strs(df, group)
    valid = ~np.isnan(x) & ~gnull
    return x, gs, valid


# ------------------------------------------------------------------------------------------ recomputes
def rc_describe(df, p, r) -> RC:
    rc = RC()
    for i, c in enumerate(p["columns"]):
        v = _arr(df, c)
        v = v[~np.isnan(v)]
        n = len(v)
        row = r.tables["summary"][i]
        sv = np.sort(v)
        skew, kurt = _skew_kurt(v)
        base = f"tables.summary[{i}]."
        rc.add(base + "count", row["count"], n, TOL_DESCRIPTIVE)
        rc.add(base + "n_missing", row["n_missing"], len(df) - n, TOL_DESCRIPTIVE)
        rc.add(base + "mean", row["mean"], math.fsum(v) / n, TOL_DESCRIPTIVE)
        rc.add(base + "std", row["std"], math.sqrt(((v - v.mean()) ** 2).sum() / (n - 1)) if n > 1 else None, TOL_DESCRIPTIVE)
        rc.add(base + "min", row["min"], float(sv[0]), TOL_DESCRIPTIVE)
        rc.add(base + "max", row["max"], float(sv[-1]), TOL_DESCRIPTIVE)
        rc.add(base + "q1", row["q1"], _quantile(sv, 0.25), TOL_DESCRIPTIVE)
        rc.add(base + "median", row["median"], _quantile(sv, 0.5), TOL_DESCRIPTIVE)
        rc.add(base + "q3", row["q3"], _quantile(sv, 0.75), TOL_DESCRIPTIVE)
        rc.add(base + "skew", row["skew"], skew, TOL_MOMENT)
        rc.add(base + "kurtosis", row["kurtosis"], kurt, TOL_MOMENT)
    rc.add("values.n_rows", r.values["n_rows"], len(df), TOL_DESCRIPTIVE)
    return rc


def rc_value_counts(df, p, r) -> RC:
    rc = RC()
    s = df[p["column"]]
    miss = int(s.isna().sum())
    if p.get("include_missing"):
        vals = ["<missing>" if pd.isna(v) else str(v) for v in s.astype("string").to_numpy(dtype=object)]
        denom = len(s)
    else:
        vals = [str(v) for v in s.dropna().astype("string").to_numpy(dtype=object)]
        denom = len(vals)
    cnt = Counter(vals)
    order = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    shown = order[: p.get("top_n", 10)]
    rc.add("values.denominator", r.values["denominator"], denom, TOL_DESCRIPTIVE)
    rc.add("values.n_distinct", r.values["n_distinct"], len(cnt), TOL_DESCRIPTIVE)
    rc.add("values.n_missing", r.values["n_missing"], miss, TOL_DESCRIPTIVE)
    rows = r.tables["counts"]
    rc.add("tables.counts.len", len(rows), len(shown), TOL_DESCRIPTIVE)
    for i, (row, (v, c)) in enumerate(zip(rows, shown)):
        rc.add(f"tables.counts[{i}].value", row["value"], v, TOL_DESCRIPTIVE)
        rc.add(f"tables.counts[{i}].count", row["count"], c, TOL_DESCRIPTIVE)
        rc.add(f"tables.counts[{i}].proportion", row["proportion"], c / denom, TOL_DESCRIPTIVE)
    rc.n_used, rc.n_dropped = denom, (None if p.get("include_missing") else miss)
    return rc


def _py_key(v):
    return str(v)


def rc_group_aggregate(df, p, r) -> RC:
    rc = RC()
    gcols, tgt = p["group_by"], p.get("target")
    keys_arrs = []
    nulls = np.zeros(len(df), dtype=bool)
    for g in gcols:
        s = df[g]
        nulls |= s.isna().to_numpy()
        keys_arrs.append(s.astype(object).to_numpy())
    if tgt is not None:
        t = _arr(df, tgt)
        nulls |= np.isnan(t)
    groups: dict[tuple, list] = defaultdict(list)
    for i in np.flatnonzero(~nulls):
        k = tuple(_py_key(a[i]) for a in keys_arrs)
        groups[k].append(1.0 if tgt is None else t[i])
    n_total = len(groups)
    min_n = p.get("min_group_size", 1)
    kept = {k: np.asarray(v, dtype=float) for k, v in groups.items() if len(v) >= min_n}
    excl = [k for k, v in groups.items() if len(v) < min_n]
    metrics = {}
    for k, v in kept.items():
        m = {"n": len(v)}
        if tgt is not None:
            m.update(mean=math.fsum(v) / len(v), median=float(np.median(v)),
                     std=float(np.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - 1))) if len(v) > 1 else None,
                     min=float(v.min()), max=float(v.max()), sum=math.fsum(v))
        metrics[k] = m
    rc.add("values.n_groups_total", r.values["n_groups_total"], n_total, TOL_DESCRIPTIVE)
    rc.add("values.n_groups_excluded_small", r.values["n_groups_excluded_small"], len(excl), TOL_DESCRIPTIVE)
    rc.add("values.n_rows_in_excluded_groups", r.values["n_rows_in_excluded_groups"], sum(len(groups[k]) for k in excl), TOL_DESCRIPTIVE)
    rows = r.tables["groups"]
    top_n = p.get("top_n")
    expected_shown = len(metrics) if not top_n else min(top_n, len(metrics))
    rc.add("tables.groups.len", len(rows), expected_shown, TOL_DESCRIPTIVE)
    non_count = [a for a in p["aggs"] if a != "count"]
    sort_by = p.get("sort_by") or (non_count[0] if non_count else "n")
    seen = set()
    for i, row in enumerate(rows):
        k = tuple(_py_key(row[g]) for g in gcols)
        if k in seen:
            rc.extra_fail.append(f"group {k} listed twice")
        seen.add(k)
        m = metrics.get(k)
        if m is None:
            rc.extra_fail.append(f"reported group {k} does not exist or was excluded by min_group_size")
            continue
        rc.add(f"tables.groups[{i}].n", row["n"], m["n"], TOL_DESCRIPTIVE)
        for a in non_count:
            rc.add(f"tables.groups[{i}].{a}", row.get(a), m[a], TOL_DESCRIPTIVE)
    # ordering: monotone in sort_by; top_n boundary consistent
    if sort_by in (rows[0] if rows else {}):
        seq = [row[sort_by] for row in rows if row.get(sort_by) is not None]
        asc = p.get("ascending", False)
        ok = all((a <= b) if asc else (a >= b) for a, b in zip(seq, seq[1:]))
        if not ok:
            rc.extra_fail.append(f"table is not sorted by {sort_by} ({'ascending' if asc else 'descending'})")
        if top_n and len(metrics) > len(rows) and rows and sort_by in non_count + ["n"]:
            shown = {tuple(_py_key(row[g]) for g in gcols) for row in rows}
            rest = [metrics[k][sort_by] for k in metrics if k not in shown and metrics[k].get(sort_by) is not None]
            if rest and seq:
                worst_shown = max(seq) if asc else min(seq)
                best_rest = min(rest) if asc else max(rest)
                if (asc and best_rest < worst_shown - 1e-12) or (not asc and best_rest > worst_shown + 1e-12):
                    rc.extra_fail.append("top_n selection omitted a group that ranks higher than a shown group")
    rc.n_used = sum(len(v) for v in groups.values())
    rc.n_dropped = int(nulls.sum())
    return rc


def _kendall(x, y):
    n = len(x)
    s = 0.0
    for i in range(n - 1):
        s += float((np.sign(x[i + 1:] - x[i]) * np.sign(y[i + 1:] - y[i])).sum())
    n0 = n * (n - 1) / 2
    n1 = float(sum(c * (c - 1) / 2 for c in Counter(x.tolist()).values()))
    n2 = float(sum(c * (c - 1) / 2 for c in Counter(y.tolist()).values()))
    return s / math.sqrt((n0 - n1) * (n0 - n2))


def rc_correlation(df, p, r) -> RC:
    rc = RC()
    x, y = _arr(df, p["x"]), _arr(df, p["y"])
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    n = len(x)
    rc.add("values.n", r.values["n"], n, TOL_DESCRIPTIVE)
    m = p.get("method", "pearson")
    if m in ("pearson", "spearman"):
        xx, yy = (x, y) if m == "pearson" else (_rank(x), _rank(y))
        rr = _pearson(xx, yy)
        t = rr * math.sqrt((n - 2) / (1 - rr * rr)) if abs(rr) < 1 else math.inf
        pv = float(2 * stats.t.sf(abs(t), n - 2))
        rc.add("values.r", r.values["r"], rr)
        rc.add("values.p_value", r.values["p_value"], pv)
        if m == "pearson":
            rc.add("values.r_squared", r.values.get("r_squared"), rr * rr)
        if n > 3 and abs(rr) < 1:
            se = 1 / math.sqrt(n - 3) if m == "pearson" else math.sqrt((1 + rr * rr / 2) / (n - 3))
            z = math.atanh(rr)
            rc.add("values.ci_low", r.values.get("ci_low"), math.tanh(z - float(stats.norm.ppf(0.975)) * se))
            rc.add("values.ci_high", r.values.get("ci_high"), math.tanh(z + float(stats.norm.ppf(0.975)) * se))
    else:
        if n <= 3000:
            rc.add("values.r", r.values["r"], _kendall(x, y))
            rc.notes.append("Kendall p-value not independently recomputed")
        else:
            rc.notes.append("Kendall tau not recomputed for n>3000 (O(n^2))")
    rc.n_used, rc.n_dropped = n, int(len(ok) - n)
    return rc


def _two(df, p, r):
    x, gs, valid = _levels(df, p["value"], p["group"])
    levels = sorted(set(gs[valid].tolist()))
    chosen = p.get("groups") or levels
    arrs = [x[valid & (gs == c)] for c in chosen]
    excluded = int(valid.sum() - sum(len(a) for a in arrs))
    return chosen, arrs, int((~valid).sum()), excluded


def rc_ttest(df, p, r) -> RC:
    rc = RC()
    chosen, (a, b), dropped, excl = _two(df, p, r)
    w = _welch(a, b)
    rc.add("values.n1", r.values["n1"], len(a), TOL_DESCRIPTIVE)
    rc.add("values.n2", r.values["n2"], len(b), TOL_DESCRIPTIVE)
    rc.add("values.group1", r.values["group1"], chosen[0], TOL_DESCRIPTIVE)
    rc.add("values.group2", r.values["group2"], chosen[1], TOL_DESCRIPTIVE)
    for k, v in w.items():
        tol = TOL_DESCRIPTIVE if k in ("mean1", "mean2", "sd1", "sd2", "mean_diff") else TOL_STATISTIC
        rc.add(f"values.{k}", r.values[k], v, tol)
    rc.add("values.n_excluded_other_levels", r.values["n_excluded_other_levels"], excl, TOL_DESCRIPTIVE)
    rc.n_used, rc.n_dropped = len(a) + len(b), dropped
    return rc


def rc_mann_whitney(df, p, r) -> RC:
    rc = RC()
    chosen, (a, b), dropped, excl = _two(df, p, r)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    ties = len(np.unique(allv)) < n1 + n2
    method = "exact" if (min(n1, n2) <= 8 and not ties) else "asymptotic"
    u1, pv = _mwu(a, b, method)
    rc.add("values.p_method", r.values["p_method"], method, TOL_DESCRIPTIVE)
    rc.add("values.u", r.values["u"], u1)
    rc.add("values.p_value", r.values["p_value"], pv)
    rc.add("values.rank_biserial", r.values["rank_biserial"], 2 * u1 / (n1 * n2) - 1)
    rc.add("values.prob_superiority", r.values["prob_superiority"], u1 / (n1 * n2))
    rc.add("values.n1", r.values["n1"], n1, TOL_DESCRIPTIVE)
    rc.add("values.n2", r.values["n2"], n2, TOL_DESCRIPTIVE)
    rc.add("values.median1", r.values["median1"], _quantile(np.sort(a), 0.5), TOL_DESCRIPTIVE)
    rc.add("values.median2", r.values["median2"], _quantile(np.sort(b), 0.5), TOL_DESCRIPTIVE)
    rc.n_used, rc.n_dropped = n1 + n2, dropped
    return rc


def _multi(df, p):
    x, gs, valid = _levels(df, p["value"], p["group"])
    keep = []
    for lv in sorted(set(gs[valid].tolist())):
        a = x[valid & (gs == lv)]
        if len(a) >= p.get("min_group_size", 2):
            keep.append((lv, a))
    return keep, int((~valid).sum())


def rc_anova(df, p, r) -> RC:
    rc = RC()
    keep, dropped = _multi(df, p)
    arrs = [a for _, a in keep]
    k, N = len(arrs), sum(len(a) for a in arrs)
    allx = np.concatenate(arrs)
    gm = allx.mean()
    ssb = sum(len(a) * (a.mean() - gm) ** 2 for a in arrs)
    ssw = sum(((a - a.mean()) ** 2).sum() for a in arrs)
    F = (ssb / (k - 1)) / (ssw / (N - k))
    rc.add("values.n_total", r.values["n_total"], N, TOL_DESCRIPTIVE)
    rc.add("values.k_groups", r.values["k_groups"], k, TOL_DESCRIPTIVE)
    rc.add("values.df_between", r.values["df_between"], k - 1, TOL_DESCRIPTIVE)
    rc.add("values.df_within", r.values["df_within"], N - k, TOL_DESCRIPTIVE)
    rc.add("values.f", r.values["f"], F)
    rc.add("values.p_value", r.values["p_value"], float(stats.f.sf(F, k - 1, N - k)))
    rc.add("values.eta_squared", r.values["eta_squared"], float(ssb / (ssb + ssw)))
    for i, (lv, a) in enumerate(keep):
        row = r.tables["groups"][i]
        rc.add(f"tables.groups[{i}].group", row["group"], lv, TOL_DESCRIPTIVE)
        rc.add(f"tables.groups[{i}].n", row["n"], len(a), TOL_DESCRIPTIVE)
        rc.add(f"tables.groups[{i}].mean", row["mean"], math.fsum(a) / len(a), TOL_DESCRIPTIVE)
    rc.add("tables.groups.len", len(r.tables["groups"]), k, TOL_DESCRIPTIVE)
    rc.n_used, rc.n_dropped = N, dropped
    return rc


def rc_kruskal(df, p, r) -> RC:
    rc = RC()
    keep, dropped = _multi(df, p)
    arrs = [a for _, a in keep]
    k, N = len(arrs), sum(len(a) for a in arrs)
    allx = np.concatenate(arrs)
    ranks = _rank(allx)
    pos, H = 0, 0.0
    for a in arrs:
        rs = ranks[pos: pos + len(a)]
        H += rs.sum() ** 2 / len(a)
        pos += len(a)
    H = 12 / (N * (N + 1)) * H - 3 * (N + 1)
    _, cnt = np.unique(allx, return_counts=True)
    corr = 1 - float((cnt**3 - cnt).sum()) / (N**3 - N)
    H /= corr
    rc.add("values.n_total", r.values["n_total"], N, TOL_DESCRIPTIVE)
    rc.add("values.k_groups", r.values["k_groups"], k, TOL_DESCRIPTIVE)
    rc.add("values.h", r.values["h"], H)
    rc.add("values.p_value", r.values["p_value"], float(stats.chi2.sf(H, k - 1)))
    rc.add("values.epsilon_squared", r.values["epsilon_squared"], H * (N + 1) / (N * N - 1))
    rc.n_used, rc.n_dropped = N, dropped
    return rc


def rc_linear_regression(df, p, r) -> RC:
    """Independent OLS via numpy least squares + scipy distributions (the tool uses statsmodels)."""
    rc = RC()
    cols = [p["y"], *p["x"]]
    A = np.column_stack([_arr(df, c) for c in cols])
    ok = ~np.isnan(A).any(axis=1)
    A = A[ok]
    n, k = A.shape[0], len(p["x"])
    y, Xp = A[:, 0], A[:, 1:]
    X = np.column_stack([np.ones(n), Xp])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dfr = n - k - 1
    ssr = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    s2 = ssr / dfr
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tcrit = float(stats.t.ppf(0.975, dfr))
    r2 = 1 - ssr / sst
    F = ((sst - ssr) / k) / s2
    rc.add("values.n", r.values["n"], n, TOL_DESCRIPTIVE)
    rc.add("values.k_predictors", r.values["k_predictors"], k, TOL_DESCRIPTIVE)
    rc.add("values.df_resid", r.values["df_resid"], dfr, TOL_DESCRIPTIVE)
    rc.add("values.r_squared", r.values["r_squared"], r2)
    rc.add("values.adj_r_squared", r.values["adj_r_squared"], 1 - (1 - r2) * (n - 1) / dfr)
    rc.add("values.f", r.values["f"], F)
    rc.add("values.f_p_value", r.values["f_p_value"], float(stats.f.sf(F, k, dfr)))
    rc.add("values.rmse", r.values["rmse"], math.sqrt(s2))
    vifs = []
    for j in range(k):
        o = np.delete(Xp, j, axis=1)
        if o.shape[1] == 0:
            vifs.append(1.0)
            continue
        Z = np.column_stack([np.ones(n), o])
        b, *_ = np.linalg.lstsq(Z, Xp[:, j], rcond=None)
        e = Xp[:, j] - Z @ b
        r2j = 1 - float(e @ e) / float(((Xp[:, j] - Xp[:, j].mean()) ** 2).sum())
        vifs.append(1 / (1 - r2j))
    rc.add("values.max_vif", r.values["max_vif"], max(vifs), (1e-5, 1e-6))
    rows = r.tables["coefficients"]
    rc.add("tables.coefficients.len", len(rows), k + 1, TOL_DESCRIPTIVE)
    for i, row in enumerate(rows[: k + 1]):
        t = beta[i] / se[i]
        rc.add(f"tables.coefficients[{i}].coef", row["coef"], float(beta[i]))
        rc.add(f"tables.coefficients[{i}].se", row["se"], float(se[i]))
        rc.add(f"tables.coefficients[{i}].t", row["t"], float(t))
        rc.add(f"tables.coefficients[{i}].p_value", row["p_value"], float(2 * stats.t.sf(abs(t), dfr)))
        rc.add(f"tables.coefficients[{i}].ci_low", row["ci_low"], float(beta[i] - tcrit * se[i]))
        rc.add(f"tables.coefficients[{i}].ci_high", row["ci_high"], float(beta[i] + tcrit * se[i]))
    rc.n_used, rc.n_dropped = n, int(len(ok) - n)
    return rc


def rc_chi2(df, p, r) -> RC:
    rc = RC()
    a, an = _strs(df, p["a"])
    b, bn = _strs(df, p["b"])
    ok = ~an & ~bn
    ra, cb = sorted(set(a[ok].tolist())), sorted(set(b[ok].tolist()))
    ia, ib = {v: i for i, v in enumerate(ra)}, {v: i for i, v in enumerate(cb)}
    obs = np.zeros((len(ra), len(cb)))
    for x, y in zip(a[ok], b[ok]):
        obs[ia[x], ib[y]] += 1
    n = obs.sum()
    exp_ = np.outer(obs.sum(1), obs.sum(0)) / n
    chi2 = float(((obs - exp_) ** 2 / exp_).sum())
    dof = (len(ra) - 1) * (len(cb) - 1)
    rc.add("values.n", r.values["n"], int(n), TOL_DESCRIPTIVE)
    rc.add("values.chi2", r.values["chi2"], chi2)
    rc.add("values.df", r.values["df"], dof, TOL_DESCRIPTIVE)
    rc.add("values.p_value", r.values["p_value"], float(stats.chi2.sf(chi2, dof)))
    rc.add("values.cramers_v", r.values["cramers_v"], math.sqrt(chi2 / (n * (min(obs.shape) - 1))))
    rc.add("values.expected_min", r.values["expected_min"], float(exp_.min()))
    rc.add("values.n_rows_cat", r.values["n_rows_cat"], len(ra), TOL_DESCRIPTIVE)
    rc.add("values.n_cols_cat", r.values["n_cols_cat"], len(cb), TOL_DESCRIPTIVE)
    for i, cell in enumerate(r.tables["contingency"]):
        oi, oj = ia.get(cell["a"]), ib.get(cell["b"])
        if oi is None or oj is None:
            rc.extra_fail.append(f"contingency cell ({cell['a']},{cell['b']}) not present in data")
            continue
        rc.add(f"tables.contingency[{i}].observed", cell["observed"], int(obs[oi, oj]), TOL_DESCRIPTIVE)
        rc.add(f"tables.contingency[{i}].expected", cell["expected"], float(exp_[oi, oj]))
    if obs.shape == (2, 2):
        a_, b_, c_, d_ = obs.ravel()
        r1, c1 = a_ + b_, a_ + c_
        lo, hi = max(0, int(c1 - (n - r1))), min(int(r1), int(c1))
        pm = stats.hypergeom.pmf(np.arange(lo, hi + 1), int(n), int(r1), int(c1))
        pobs = stats.hypergeom.pmf(int(a_), int(n), int(r1), int(c1))
        rc.add("values.fisher_p", r.values.get("fisher_p"), float(min(1.0, pm[pm <= pobs * (1 + 1e-7)].sum())))
        odds = (a_ * d_) / (b_ * c_) if b_ * c_ > 0 else None
        rc.add("values.odds_ratio", r.values.get("odds_ratio"), odds)
    rc.n_used, rc.n_dropped = int(n), int((~ok).sum())
    return rc


def rc_outlier(df, p, r) -> RC:
    rc = RC()
    v = _arr(df, p["column"])
    v = v[~np.isnan(v)]
    sv = np.sort(v)
    n = len(v)
    if p.get("method", "iqr") == "iqr":
        k = p.get("k") or 1.5
        q1, q3 = _quantile(sv, 0.25), _quantile(sv, 0.75)
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        n_out = int(((v < lo) | (v > hi)).sum())
        rc.add("values.lower", r.values["lower"], lo, TOL_DESCRIPTIVE)
        rc.add("values.upper", r.values["upper"], hi, TOL_DESCRIPTIVE)
    else:
        k = p.get("k") or 3.0
        m, s = v.mean(), math.sqrt(((v - v.mean()) ** 2).sum() / (n - 1))
        n_out = int((np.abs((v - m) / s) > k).sum())
    rc.add("values.n", r.values["n"], n, TOL_DESCRIPTIVE)
    rc.add("values.n_outliers", r.values["n_outliers"], n_out, TOL_DESCRIPTIVE)
    rc.add("values.proportion", r.values["proportion"], n_out / n, TOL_DESCRIPTIVE)
    rc.n_used, rc.n_dropped = n, int(len(df) - n)
    return rc


def rc_chart(df, p, r) -> RC:
    rc = RC()
    ch = r.chart
    kind = p["kind"]
    plotted = ch.plotted
    rc.add("chart.kind", ch.kind, kind, TOL_DESCRIPTIVE)
    # label checks (mismatched axis labels are a real failure mode)
    if kind == "hist":
        exp_x, exp_y = p["x"], "Count"
        v = _arr(df, p["x"])
        v = v[~np.isnan(v)]
        counts, edges = np.histogram(v, bins=p.get("bins", 20))
        rc.add("chart.plotted.n", plotted.get("n"), len(v), TOL_DESCRIPTIVE)
        rc.add("chart.plotted.counts", plotted.get("counts"), counts.tolist(), TOL_DESCRIPTIVE)
        rc.add("chart.plotted.bin_edges", plotted.get("bin_edges"), edges.tolist(), TOL_DESCRIPTIVE)
        rc.n_used, rc.n_dropped = len(v), int(len(df) - len(v))
    elif kind == "bar":
        exp_x = p["x"]
        agg = p.get("agg", "count")
        yc = p.get("y")
        xs, xn = _strs(df, p["x"])
        ok = ~xn
        if yc is None:
            exp_y = "Count"
            y = np.ones(len(df))
        else:
            exp_y = f"{agg} of {yc}"
            y = _arr(df, yc)
            ok &= ~np.isnan(y)
        d = defaultdict(list)
        for lab, val in zip(xs[ok], y[ok]):
            d[lab].append(val)
        agg_fn = {"count": lambda v: float(len(v)), "mean": lambda v: math.fsum(v) / len(v),
                  "median": lambda v: float(np.median(v)), "sum": lambda v: math.fsum(v)}[agg]
        rows = sorted(((k, agg_fn(v), len(v)) for k, v in d.items()), key=lambda t: (-t[1], t[0]))[: p.get("top_n", 15)]
        rc.add("chart.plotted.labels", plotted.get("labels"), [t[0] for t in rows], TOL_DESCRIPTIVE)
        for i, (lab, h, nn) in enumerate(rows):
            hs = plotted.get("heights", [])
            ns = plotted.get("n_per_bar", [])
            rc.add(f"chart.plotted.heights[{i}]", hs[i] if i < len(hs) else None, h, TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.n_per_bar[{i}]", ns[i] if i < len(ns) else None, nn, TOL_DESCRIPTIVE)
        rc.n_used, rc.n_dropped = int(ok.sum()), int(len(df) - ok.sum())
    elif kind == "scatter":
        exp_x, exp_y = p["x"], p["y"]
        x, y = _arr(df, p["x"]), _arr(df, p["y"])
        ok = ~np.isnan(x) & ~np.isnan(y)
        rc.add("chart.plotted.n_points", plotted.get("n_points"), int(ok.sum()), TOL_DESCRIPTIVE)
        for nm, arr in (("x_min", x[ok].min()), ("x_max", x[ok].max())):
            rc.add(f"chart.plotted.{nm}", plotted.get(nm), float(arr), TOL_DESCRIPTIVE)
        for nm, arr in (("y_min", y[ok].min()), ("y_max", y[ok].max())):
            rc.add(f"chart.plotted.{nm}", plotted.get(nm), float(arr), TOL_DESCRIPTIVE)
        rc.n_used, rc.n_dropped = int(ok.sum()), int(len(df) - ok.sum())
    else:  # box
        exp_x, exp_y = (p.get("x") or ""), p["y"]
        y = _arr(df, p["y"])
        if p.get("x"):
            xs, xn = _strs(df, p["x"])
            ok = ~xn & ~np.isnan(y)
            labels = sorted(set(xs[ok].tolist()))
            data = [y[ok & (xs == lb)] for lb in labels]
        else:
            ok = ~np.isnan(y)
            labels, data = [p["y"]], [y[ok]]
        groups = plotted.get("groups", [])
        rc.add("chart.plotted.groups.len", len(groups), len(labels), TOL_DESCRIPTIVE)
        for i, (lb, d) in enumerate(zip(labels, data)):
            if i >= len(groups):
                break
            sd = np.sort(d)
            q1, med, q3 = _quantile(sd, 0.25), _quantile(sd, 0.5), _quantile(sd, 0.75)
            inside = sd[(sd >= q1 - 1.5 * (q3 - q1)) & (sd <= q3 + 1.5 * (q3 - q1))]
            g = groups[i]
            rc.add(f"chart.plotted.groups[{i}].label", g.get("label"), lb, TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.groups[{i}].n", g.get("n"), len(d), TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.groups[{i}].median", g.get("median"), med, TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.groups[{i}].q1", g.get("q1"), q1, TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.groups[{i}].q3", g.get("q3"), q3, TOL_DESCRIPTIVE)
            rc.add(f"chart.plotted.groups[{i}].n_outliers", g.get("n_outliers"), int(len(d) - len(inside)), TOL_DESCRIPTIVE)
        rc.n_used, rc.n_dropped = int(sum(len(d) for d in data)), int(len(df) - sum(len(d) for d in data))
    rc.add("chart.x_label", ch.x_label or "", exp_x or "", TOL_DESCRIPTIVE)
    rc.add("chart.y_label", ch.y_label or "", exp_y or "", TOL_DESCRIPTIVE)
    if not p.get("title"):
        needed = [t for t in (exp_x, p.get("y") if kind != "bar" else p.get("y")) if t]
        if kind == "hist":
            needed = [p["x"]]
        missing = [t for t in needed if t not in (ch.title or "")]
        if missing or not ch.title:
            rc.extra_fail.append(f"chart title {ch.title!r} does not mention {missing}")
    rc.notes.append("chart pixels are not verified; the plotted values stored with the chart are")
    return rc


def rc_sql(df, p, r, ds) -> RC:
    rc = RC()
    if ds.kind == "csv":
        con, allowed = memory_db_from_df(df), {"data"}
    else:
        from ..ingestion import open_sqlite_readonly
        con, allowed = open_sqlite_readonly(ds.path), set(ds.extra.get("all_tables", []))
    try:
        res = run_select(con, p["query"], allowed, max_rows=p.get("max_rows", 200))
    finally:
        con.close()
    rc.add("values.n_rows_returned", r.values["n_rows_returned"], len(res["rows"]), TOL_DESCRIPTIVE)
    rc.add("values.truncated", r.values["truncated"], res["truncated"], TOL_DESCRIPTIVE)
    rc.add("tables.rows.len", len(r.tables["rows"]), len(res["rows"]), TOL_DESCRIPTIVE)
    for i, (a, b) in enumerate(zip(r.tables["rows"], res["rows"])):
        for c in res["columns"]:
            rc.add(f"tables.rows[{i}].{c}", a.get(c), b[c], TOL_STATISTIC)
    rc.notes.append("SQL results are re-executed on an independent connection, not recomputed with different logic")
    return rc


_RC = {"describe": rc_describe, "value_counts": rc_value_counts, "group_aggregate": rc_group_aggregate,
       "correlation": rc_correlation, "ttest_welch": rc_ttest, "mann_whitney": rc_mann_whitney,
       "anova_oneway": rc_anova, "kruskal": rc_kruskal, "chi2_independence": rc_chi2, "outlier_count": rc_outlier, "linear_regression": rc_linear_regression,
       "chart": rc_chart}


def _same(a, b, tol) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))) or len(a) != len(b):
            return False
        return all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    return close(a, b, tol)


def check_numeric(plan: Plan, rec: ExecutionRecord, cleaned: pd.DataFrame, ds) -> list[Finding]:
    F: list[Finding] = []
    by_step = {r.step_id: r for r in rec.results}
    for step in plan.steps:
        r: StepResult | None = by_step.get(step.step_id)
        if r is None or r.status != "ok" or r.engine == "duckdb" or step.op not in _RC and step.op != "sql_query":
            continue
        rid = r.result_id
        try:
            fdump = [f.model_dump(mode="json") for f in step.filters]
            if step.op == "sql_query":
                rc, n_after = rc_sql(cleaned, step.params, r, ds), None
            else:
                mask = independent_mask(cleaned, fdump)
                dff = cleaned[mask]
                n_after = len(dff)
                rc = _RC[step.op](dff, step.params, r)
        except Exception as e:  # validator could not recompute: surfaced, never silently passed
            F.append(Finding(layer="B", check="recompute", severity="WARN", result_id=rid,
                             message=f"step {r.step_id} ({r.op}) could not be independently recomputed: {type(e).__name__}: {str(e)[:150]}"))
            continue
        bad = []
        for name, rep, rcv, tol in rc.pairs:
            if not _same(rep, rcv, tol):
                bad.append({"field": name, "reported": rep, "recomputed": rcv})
        bad_msgs = [f"{b['field']}: reported {b['reported']!r} vs recomputed {b['recomputed']!r}" for b in bad[:5]]
        bad_msgs += rc.extra_fail
        if n_after is not None:
            if r.n_rows_after_filter != n_after:
                bad_msgs.append(f"rows after filtering: reported {r.n_rows_after_filter} vs recomputed {n_after}")
            if rc.n_used is not None and r.n_used != rc.n_used:
                bad_msgs.append(f"n_used: reported {r.n_used} vs recomputed {rc.n_used}")
            if rc.n_dropped is not None and r.n_dropped_missing != rc.n_dropped:
                bad_msgs.append(f"n_dropped_missing: reported {r.n_dropped_missing} vs recomputed {rc.n_dropped}")
        if bad_msgs:
            F.append(Finding(layer="B", check="independent_recompute", severity="FAIL", result_id=rid,
                             message=f"step {r.step_id} ({r.op}): reported values disagree with independent recomputation: "
                                     + "; ".join(bad_msgs[:5]),
                             evidence={"mismatches": bad[:20], "extra": rc.extra_fail}))
        else:
            F.append(Finding(layer="B", check="independent_recompute", severity="PASS", result_id=rid,
                             message=f"step {r.step_id} ({r.op}): {len(rc.pairs)} reported values and the row/denominator counts match an independent recomputation",
                             evidence={"n_values_checked": len(rc.pairs), "notes": rc.notes}))
        for note in rc.notes:
            F.append(Finding(layer="B", check="recompute_scope", severity="INFO", result_id=rid, message=note))
    return F
