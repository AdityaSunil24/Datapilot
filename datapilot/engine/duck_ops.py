"""Allowlisted operations executed by DuckDB over ALL rows of the file.

Each function returns the same OpOutput fields as its pandas counterpart in tools/ops.py (equivalence is tested against
pandas on real data). Statistics that need row-level data (Shapiro-Wilk normality, per-group normality) use a deterministic
random sample of <= 5000 values and say so in the assumption detail. Operations not listed in DUCK_OPS run on the sample.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from ..tools import registry as R
from ..tools.ops import _INDEPENDENCE, Z975, OpError, OpOutput, _normality
from ..tools.results import AssumptionCheck
from .duck import DuckError, DuckSource, q

DUCK_OPS = {"describe", "value_counts", "group_aggregate", "correlation", "ttest_welch", "anova_oneway", "outlier_count"}
SAMPLE_N = 5000
MAX_GROUP_ROWS = 10_000


def supports(op: str, params: Any) -> bool:
    if op not in DUCK_OPS:
        return False
    return not (op == "correlation" and params.method != "pearson")


def _guard(fn):
    def wrapper(duck, p, filters, seed=0):
        try:
            return fn(duck, p, filters, seed)
        except DuckError as e:
            raise OpError(str(e)) from e
    wrapper.__name__ = fn.__name__
    return wrapper


def _check_finite(duck: DuckSource, from_: str, params: list, col: str) -> None:
    n_inf = int(duck.one(f"SELECT count_if(isinf({duck.num(col)})) FROM {from_}", params)[0])
    if n_inf:
        raise OpError(f"column {col!r} contains {n_inf} infinite value(s); statistics are undefined. Filter them out or clean the column first")


def _n_after(duck, from_, params) -> int:
    return int(duck.one(f"SELECT count(*) FROM {from_}", params)[0])


# -------------------------------------------------------------------------------------------------- describe
@_guard
def d_describe(duck: DuckSource, p: R.DescribeParams, filters, seed=0):
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    rows = []
    for c in p.columns:
        duck.need_numeric(c)
        _check_finite(duck, f, fp, c)
        x = duck.num(c)
        n, s, mn, mx, qs = duck.one(
            f"SELECT count({x}), fsum({x}), min({x}), max({x}), quantile_cont({x}, [0.25, 0.5, 0.75]) FROM {f}", fp)
        if n == 0:
            raise OpError(f"column {c!r} has no non-missing values")
        mean = s / n
        m2, m3, m4 = duck.one(f"SELECT fsum(pow({x} - ?, 2)), fsum(pow({x} - ?, 3)), fsum(pow({x} - ?, 4)) FROM {f} WHERE {x} IS NOT NULL",
                              [mean, mean, mean] + fp)
        std = math.sqrt(m2 / (n - 1)) if n > 1 else None
        skew = kurt = None
        if n > 2 and m2 > 0:
            g1 = (m3 / n) / (m2 / n) ** 1.5
            skew = g1 * math.sqrt(n * (n - 1)) / (n - 2)
        elif n > 2:
            skew = float("nan")
        if n > 3 and m2 > 0:
            g2 = (m4 / n) / (m2 / n) ** 2 - 3
            kurt = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)
        elif n > 3:
            kurt = float("nan")
        rows.append({"column": c, "count": int(n), "n_missing": int(n_rows - n), "mean": mean, "std": std, "min": mn, "q1": qs[0],
                     "median": qs[1], "q3": qs[2], "max": mx, "skew": skew, "kurtosis": kurt})
    return OpOutput(values={"n_rows": n_rows}, tables={"summary": rows}), n_rows


# -------------------------------------------------------------------------------------------------- value_counts
@_guard
def d_value_counts(duck: DuckSource, p: R.ValueCountsParams, filters, seed=0):
    duck.need(p.column)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    c = q(p.column)
    n_missing = int(duck.one(f"SELECT count_if({c} IS NULL) FROM {f}", fp)[0])
    key = f"coalesce(CAST({c} AS VARCHAR), '<missing>')" if p.include_missing else f"CAST({c} AS VARCHAR)"
    where = "TRUE" if p.include_missing else f"{c} IS NOT NULL"
    denom = n_rows if p.include_missing else n_rows - n_missing
    if denom == 0:
        raise OpError(f"column {p.column!r} has no non-missing values")
    n_distinct = int(duck.one(f"SELECT count(DISTINCT {key}) FROM {f} WHERE {where}", fp)[0])
    rows = duck.fetch(f"SELECT {key} AS v, count(*) AS n FROM {f} WHERE {where} GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT {int(p.top_n)}", fp)
    out = [{"value": str(v), "count": int(n), "proportion": n / denom} for v, n in rows]
    return OpOutput(values={"n_distinct": n_distinct, "denominator": int(denom), "n_missing": n_missing, "shown_n": len(out)},
                    tables={"counts": out}, n_used=int(denom), n_dropped_missing=None if p.include_missing else n_missing), n_rows


# -------------------------------------------------------------------------------------------------- group_aggregate
_AGG_SQL = {"mean": "avg({t})", "median": "quantile_cont({t}, 0.5)", "std": "stddev_samp({t})", "min": "min({t})", "max": "max({t})", "sum": "fsum({t})"}


@_guard
def d_group_aggregate(duck: DuckSource, p: R.GroupAggParams, filters, seed=0):
    duck.need(*p.group_by)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    keys = ", ".join(q(g) for g in p.group_by)
    key_ok = " AND ".join(f"{q(g)} IS NOT NULL" for g in p.group_by)
    if p.target is None:
        if set(p.aggs) - {"count"}:
            raise OpError("without a target column only the 'count' aggregation is possible")
        valid, sel = key_ok, ""
    else:
        duck.need_numeric(p.target)
        _check_finite(duck, f, fp, p.target)
        t = duck.num(p.target)
        valid = f"{key_ok} AND {t} IS NOT NULL"
        sel = "".join(f", {_AGG_SQL[a].format(t=t)} AS {q(a)}" for a in p.aggs if a != "count")
    n_valid = int(duck.one(f"SELECT count(*) FROM {f} WHERE {valid}", fp)[0])
    n_dropped = n_rows - n_valid
    if n_valid == 0:
        raise OpError("no rows remain after removing missing group/target values")
    base = f"SELECT {keys}, count(*) AS n{sel} FROM {f} WHERE {valid} GROUP BY {keys}"
    tot, n_small_groups, rows_small = duck.one(
        f"WITH g AS ({base}) SELECT count(*), count_if(n < ?), coalesce(sum(n) FILTER (WHERE n < ?), 0) FROM g",
        fp + [p.min_group_size, p.min_group_size])
    if tot - n_small_groups == 0:
        raise OpError(f"all groups have fewer than min_group_size={p.min_group_size} observations")
    non_count = [a for a in p.aggs if a != "count"]
    sort_by = p.sort_by or (non_count[0] if non_count else "n")
    cols = [*p.group_by, "n", *non_count]
    if sort_by not in cols:
        raise OpError(f"sort_by {sort_by!r} must be one of {cols}")
    by = [sort_by] + [c for c in p.group_by if c != sort_by]
    order = ", ".join(f"{q(c)} {'ASC' if (not (i == 0 and not p.ascending)) else 'DESC'} NULLS LAST" for i, c in enumerate(by))
    limit = p.top_n or MAX_GROUP_ROWS
    if not p.top_n and tot - n_small_groups > MAX_GROUP_ROWS:
        raise OpError(f"{tot - n_small_groups} groups; set top_n (<= 500) to limit the output")
    data = duck.fetch(f"WITH g AS ({base}) SELECT * FROM g WHERE n >= ? ORDER BY {order} LIMIT {int(limit)}", fp + [p.min_group_size])
    names = [*p.group_by, "n", *non_count]
    recs = [dict(zip(names, r)) for r in data]
    small = sum(1 for r in recs if r["n"] < 30)
    warns = [f"{small} of {len(recs)} shown groups have n < 30; their summaries are unstable"] if small else []
    return OpOutput(
        values={"n_groups_total": int(tot), "n_groups_shown": len(recs), "n_groups_excluded_small": int(n_small_groups),
                "n_rows_in_excluded_groups": int(rows_small), "min_group_size": p.min_group_size, "sorted_by": sort_by},
        tables={"groups": recs}, warnings=warns,
        n_used=int(n_valid), n_dropped_missing=n_dropped), n_rows


# -------------------------------------------------------------------------------------------------- correlation (pearson)
@_guard
def d_correlation(duck: DuckSource, p: R.CorrelationParams, filters, seed=0):
    duck.need_numeric(p.x)
    duck.need_numeric(p.y)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    _check_finite(duck, f, fp, p.x)
    _check_finite(duck, f, fp, p.y)
    X, Y = duck.num(p.x), duck.num(p.y)
    ok = f"{X} IS NOT NULL AND {Y} IS NOT NULL"
    n, sx, sy, minx, maxx, miny, maxy = duck.one(f"SELECT count(*), fsum({X}), fsum({Y}), min({X}), max({X}), min({Y}), max({Y}) FROM {f} WHERE {ok}", fp)
    n = int(n)
    n_dropped = n_rows - n
    if n < 3:
        raise OpError(f"need at least 3 complete pairs; found {n}")
    if maxx == minx or maxy == miny:
        raise OpError("a column has zero variance in the complete pairs; correlation is undefined")
    mx, my = sx / n, sy / n
    sxx, syy, sxy = duck.one(f"SELECT fsum(pow({X} - ?, 2)), fsum(pow({Y} - ?, 2)), fsum(({X} - ?) * ({Y} - ?)) FROM {f} WHERE {ok}", [mx, my, mx, my] + fp)
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    pv, ci = pearson_inference(r, n)
    values = {"method": "pearson", "n": n, "r": r, "p_value": pv, "ci_low": ci[0], "ci_high": ci[1], "r_squared": r * r}
    sdx, sdy = math.sqrt(sxx / (n - 1)), math.sqrt(syy / (n - 1))
    n_out = int(duck.one(f"SELECT count_if(abs(({X} - ?) / ?) > 3 OR abs(({Y} - ?) / ?) > 3) FROM {f} WHERE {ok}", [mx, sdx, my, sdy] + fp)[0])
    asm = [AssumptionCheck(name="sample_size", status="met" if n >= 10 else "violated", detail=f"n={n} complete pairs (>=10 recommended)", evidence={"n": n}),
           AssumptionCheck(name="functional_form", status="not_checked",
                           detail="linearity (pearson) / monotonicity (spearman, kendall) not verified; inspect a scatter chart"),
           _INDEPENDENCE]
    for col, name in ((p.x, p.x), (p.y, p.y)):
        xs = duck.sample_values(f, fp, duck.num(col), SAMPLE_N, seed, ok)
        a = _normality(f"normality_{name}", xs)
        if n > len(xs):
            a = a.model_copy(update={"detail": a.detail + f" (on a deterministic random sample of {len(xs)} of {n} complete pairs)"})
        asm.append(a)
    asm.append(AssumptionCheck(name="influential_points", status="info",
                               detail=f"{n_out} pair(s) with |z|>3 (Pearson r is sensitive to outliers)", evidence={"n_abs_z_gt_3": n_out}))
    return OpOutput(values=values, assumptions=asm, warnings=[], n_used=n, n_dropped_missing=n_dropped), n_rows


def pearson_inference(r: float, n: int) -> tuple[float, tuple[float, float]]:
    """p-value (t distribution) and Fisher-z 95% CI, as scipy.stats.pearsonr reports them."""
    if abs(r) >= 1:
        p = 0.0
    else:
        t = r * math.sqrt((n - 2) / (1 - r * r))
        p = float(2 * stats.t.sf(abs(t), n - 2))
    if n > 3 and abs(r) < 1:
        z, se = math.atanh(r), 1 / math.sqrt(n - 3)
        ci = (math.tanh(z - Z975 * se), math.tanh(z + Z975 * se))
    elif n > 3:
        ci = (r, r)  # perfect correlation: scipy reports a degenerate interval
    else:
        ci = (-1.0, 1.0)
    return p, ci


# -------------------------------------------------------------------------------------------------- group tests
def _group_rows(duck, f, fp, value, group):
    """[(label, n, mean, sum_sq_dev, median)] for rows with a value and a group, labels sorted like pandas."""
    X = duck.num(value)
    g = f"CAST({q(group)} AS VARCHAR)"
    ok = f"{X} IS NOT NULL AND {q(group)} IS NOT NULL"
    rows = duck.fetch(
        f"WITH s AS (SELECT {g} AS lab, {X} AS x FROM {f} WHERE {ok}), "
        f"m AS (SELECT lab, count(*) AS n, fsum(x) / count(*) AS mean, quantile_cont(x, 0.5) AS med FROM s GROUP BY lab) "
        f"SELECT m.lab, m.n, m.mean, fsum(pow(s.x - m.mean, 2)), m.med FROM s JOIN m USING (lab) GROUP BY m.lab, m.n, m.mean, m.med", fp)
    return sorted(((str(a), int(b), float(c), float(d), float(e)) for a, b, c, d, e in rows), key=lambda t: t[0])


def _levene(duck, f, fp, value, group, labels):
    X = duck.num(value)
    g = f"CAST({q(group)} AS VARCHAR)"
    ok = f"{X} IS NOT NULL AND {q(group)} IS NOT NULL AND {g} IN ({', '.join('?' for _ in labels)})"
    rows = duck.fetch(
        f"WITH s AS (SELECT {g} AS lab, {X} AS x FROM {f} WHERE {ok}), md AS (SELECT lab, quantile_cont(x, 0.5) AS md FROM s GROUP BY lab), "
        f"z AS (SELECT s.lab, abs(s.x - md.md) AS z FROM s JOIN md USING (lab)), "
        f"zm AS (SELECT lab, count(*) AS n, fsum(z) / count(*) AS mean FROM z GROUP BY lab) "
        f"SELECT zm.n, zm.mean, fsum(pow(z.z - zm.mean, 2)) FROM z JOIN zm USING (lab) GROUP BY zm.lab, zm.n, zm.mean", fp + list(labels))
    return levene_from_group_stats([(int(n), float(m), float(ss)) for n, m, ss in rows])


def levene_from_group_stats(stats_: list[tuple[int, float, float]]) -> tuple[float, float]:
    """Brown-Forsythe W and p from (n, mean of |x - group median|, sum sq dev of that) per group."""
    k, N = len(stats_), sum(n for n, _, _ in stats_)
    gm = sum(n * m for n, m, _ in stats_) / N
    num = sum(n * (m - gm) ** 2 for n, m, _ in stats_)
    den = sum(ss for _, _, ss in stats_)
    w = (N - k) / (k - 1) * num / den if den > 0 else float("nan")
    return float(w), float(stats.f.sf(w, k - 1, N - k)) if den > 0 else float("nan")


def _sample_with_label(duck, f, fp, X, group, label, seed):
    return duck.sample_values(f, fp, X, SAMPLE_N, seed, f"{X} IS NOT NULL AND CAST({q(group)} AS VARCHAR) = ?", [label])


@_guard
def d_ttest(duck: DuckSource, p: R.TwoGroupParams, filters, seed=0):
    duck.need_numeric(p.value)
    duck.need(p.group)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    _check_finite(duck, f, fp, p.value)
    rows = _group_rows(duck, f, fp, p.value, p.group)
    n_valid = sum(r[1] for r in rows)
    levels = [r[0] for r in rows]
    if p.groups:
        for gl in p.groups:
            if gl not in levels:
                raise OpError(f"group level {gl!r} not found in {p.group!r} (levels: {levels[:10]})")
        chosen = list(p.groups)
    else:
        if len(levels) != 2:
            raise OpError(f"{p.group!r} has {len(levels)} levels {levels[:6]}; name exactly two via 'groups' or use anova_oneway/kruskal")
        chosen = levels
    by = {r[0]: r for r in rows}
    (_, n1, m1, ss1, _), (_, n2, m2, ss2, _) = by[chosen[0]], by[chosen[1]]
    if n1 < 2 or n2 < 2:
        raise OpError(f"each group needs >= 2 observations (got {n1} and {n2})")
    v1, v2 = ss1 / (n1 - 1), ss2 / (n2 - 1)
    if v1 == 0 and v2 == 0:
        raise OpError("both groups have zero variance; t statistic undefined")
    res = welch_from_stats(m1, v1, n1, m2, v2, n2)
    s1, s2 = math.sqrt(v1), math.sqrt(v2)
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp if sp > 0 else float("nan")
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    excluded = n_valid - n1 - n2
    lev_w, lev_p = _levene(duck, f, fp, p.value, p.group, chosen)
    values = {"group1": chosen[0], "group2": chosen[1], "n1": n1, "n2": n2, "mean1": m1, "mean2": m2, "sd1": s1, "sd2": s2, "mean_diff": m1 - m2,
              "t": res["t"], "df": res["df"], "p_value": res["p"], "ci_low": res["ci_low"], "ci_high": res["ci_high"], "cohens_d": d, "hedges_g": g,
              "n_excluded_other_levels": excluded}
    asm = []
    for lab, n_g in ((chosen[0], n1), (chosen[1], n2)):
        xs = _sample_with_label(duck, f, fp, duck.num(p.value), p.group, lab, seed)
        a = _normality(f"normality_{lab}", xs)
        if n_g > len(xs):
            a = a.model_copy(update={"detail": a.detail + f" (on a deterministic random sample of {len(xs)} of {n_g} values)"})
        asm.append(a)
    asm += [AssumptionCheck(name="equal_variance", status="info",
                            detail=f"Levene (median-centred) p={lev_p:.4g}; Welch's test does not assume equal variances", evidence={"levene_p": lev_p}),
            _INDEPENDENCE]
    return OpOutput(values=values, assumptions=asm, n_used=n1 + n2, n_dropped_missing=n_rows - n_valid,
                    warnings=[f"{excluded} rows in other levels of {p.group!r} were excluded"] if excluded else []), n_rows


def welch_from_stats(m1, v1, n1, m2, v2, n2) -> dict:
    se2 = v1 / n1 + v2 / n2
    se = math.sqrt(se2)
    t = (m1 - m2) / se
    df = se2**2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    tc = float(stats.t.ppf(0.975, df))
    return {"t": t, "df": df, "p": float(2 * stats.t.sf(abs(t), df)), "ci_low": (m1 - m2) - tc * se, "ci_high": (m1 - m2) + tc * se}


@_guard
def d_anova(duck: DuckSource, p: R.MultiGroupParams, filters, seed=0):
    duck.need_numeric(p.value)
    duck.need(p.group)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    _check_finite(duck, f, fp, p.value)
    rows = _group_rows(duck, f, fp, p.value, p.group)
    n_valid = sum(r[1] for r in rows)
    keep = [r for r in rows if r[1] >= p.min_group_size]
    small = [r for r in rows if r[1] < p.min_group_size]
    if len(keep) < 2:
        raise OpError(f"fewer than 2 groups with >= {p.min_group_size} observations in {p.group!r}")
    k, N = len(keep), sum(r[1] for r in keep)
    gm = sum(r[1] * r[2] for r in keep) / N
    ssb = sum(r[1] * (r[2] - gm) ** 2 for r in keep)
    ssw = sum(r[3] for r in keep)
    sst = ssb + ssw
    if sst == 0:
        raise OpError("all values identical; ANOVA undefined")
    F = (ssb / (k - 1)) / (ssw / (N - k)) if ssw > 0 else float("inf")
    pv = float(stats.f.sf(F, k - 1, N - k))
    labels = [r[0] for r in keep]
    _, lev_p = _levene(duck, f, fp, p.value, p.group, labels)
    sds = [math.sqrt(r[3] / (r[1] - 1)) if r[1] > 1 else 0.0 for r in keep]
    asm = []
    for lab, n_g, *_ in keep[:8]:
        xs = _sample_with_label(duck, f, fp, duck.num(p.value), p.group, lab, seed)
        a = _normality(f"normality_{lab}", xs)
        if n_g > len(xs):
            a = a.model_copy(update={"detail": a.detail + f" (on a deterministic random sample of {len(xs)} of {n_g} values)"})
        asm.append(a)
    asm.append(AssumptionCheck(name="homogeneity_of_variance", status="met" if lev_p >= 0.05 else "violated",
                               detail=f"Levene (median-centred) p={lev_p:.4g}; max/min group SD ratio={max(sds) / max(min(sds), 1e-12):.2f}",
                               evidence={"levene_p": lev_p}))
    asm.append(_INDEPENDENCE)
    warns = ["ANOVA reports whether any group mean differs; no post-hoc comparison was performed"]
    if small:
        warns.append(f"{len(small)} group(s) with n < {p.min_group_size} were excluded")
    table = [{"group": r[0], "n": r[1], "mean": r[2], "sd": (math.sqrt(r[3] / (r[1] - 1)) if r[1] > 1 else None), "median": r[4]} for r in keep]
    return OpOutput(
        values={"n_total": N, "k_groups": k, "f": F, "df_between": k - 1, "df_within": N - k, "p_value": pv, "eta_squared": ssb / sst,
                "n_groups_excluded_small": len(small)},
        tables={"groups": table}, assumptions=asm, warnings=warns, n_used=N, n_dropped_missing=n_rows - n_valid), n_rows


# -------------------------------------------------------------------------------------------------- outliers
@_guard
def d_outlier(duck: DuckSource, p: R.OutlierParams, filters, seed=0):
    duck.need_numeric(p.column)
    f, fp = duck.filtered(filters)
    n_rows = _n_after(duck, f, fp)
    _check_finite(duck, f, fp, p.column)
    x = duck.num(p.column)
    n = int(duck.one(f"SELECT count({x}) FROM {f}", fp)[0])
    if n < 4:
        raise OpError("need at least 4 non-missing values")
    if p.method == "iqr":
        k = p.k or 1.5
        q1, q3 = duck.one(f"SELECT quantile_cont({x}, 0.25), quantile_cont({x}, 0.75) FROM {f}", fp)
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        n_out = int(duck.one(f"SELECT count_if({x} < ? OR {x} > ?) FROM {f}", [lo, hi] + fp)[0])
        vals = {"method": "iqr", "k": k, "q1": float(q1), "q3": float(q3), "lower": float(lo), "upper": float(hi)}
    else:
        k = p.k or 3.0
        s = float(duck.one(f"SELECT fsum({x}) FROM {f}", fp)[0])
        mean = s / n
        m2 = float(duck.one(f"SELECT fsum(pow({x} - ?, 2)) FROM {f}", [mean] + fp)[0])
        sd = math.sqrt(m2 / (n - 1))
        if sd == 0:
            raise OpError("zero variance: z-scores undefined")
        n_out = int(duck.one(f"SELECT count_if(abs(({x} - ?) / ?) > ?) FROM {f}", [mean, sd, k] + fp)[0])
        vals = {"method": "zscore", "k": k, "mean": mean, "sd": sd}
    vals.update({"n": n, "n_outliers": n_out, "proportion": n_out / n})
    return OpOutput(values=vals, n_used=n, n_dropped_missing=n_rows - n,
                    warnings=["values are flagged by a rule; they are not removed and are not necessarily errors"]), n_rows


RUNNERS = {"describe": d_describe, "value_counts": d_value_counts, "group_aggregate": d_group_aggregate, "correlation": d_correlation,
           "ttest_welch": d_ttest, "anova_oneway": d_anova, "outlier_count": d_outlier}
