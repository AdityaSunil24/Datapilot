"""Trusted deterministic implementations of the allowlisted operations.

Rules: no network, no file access except writing the chart PNG into the run directory, no eval/exec.
Every number returned is computed here with pandas/NumPy/SciPy; nothing is estimated by an LLM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
# imported at module load (before the worker disables sockets): statsmodels' lazy imports break once socket.socket is replaced
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402

from ..planning.schemas import Filter  # noqa: E402
from . import registry as R  # noqa: E402
from .results import AssumptionCheck, ChartInfo, jsonable  # noqa: E402
from .sql_tools import run_select  # noqa: E402


class OpError(ValueError):
    """A step cannot be computed on the data as specified (clear, user-facing)."""


@dataclass
class OpContext:
    df: pd.DataFrame  # cleaned + filtered rows for this step
    result_id: str
    out_dir: Path
    seed: int = 0
    sql_con: Any = None
    sql_allowed_tables: set[str] = field(default_factory=set)
    sql_timeout_s: float = 20.0
    n_rows_after_filter: int = 0


@dataclass
class OpOutput:
    values: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    n_used: int | None = None
    n_dropped_missing: int | None = None
    chart: ChartInfo | None = None


# ----------------------------------------------------------------------------- helpers
Z975 = float(stats.norm.ppf(0.975))


def _need(df: pd.DataFrame, *cols: str) -> None:
    for c in cols:
        if c is not None and c not in df.columns:
            raise OpError(f"unknown column {c!r}")


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    _need(df, col)
    s = df[col]
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        raise OpError(f"column {col!r} is not numeric (dtype {s.dtype}); add a to_numeric cleaning rule if it holds numbers as text")
    x = s.astype(float)
    n_inf = int(np.isinf(x.to_numpy()).sum())
    if n_inf:
        raise OpError(f"column {col!r} contains {n_inf} infinite value(s); statistics are undefined. Filter them out or clean the column first")
    return x


def _label(v: Any) -> str:
    return str(v)


def apply_filters(df: pd.DataFrame, filters: list[Filter]) -> tuple[pd.DataFrame, list[dict]]:
    """Comparison filters never match missing values; use is_null/not_null to select them."""
    applied = []
    out = df
    for f in filters:
        _need(out, f.column)
        s = out[f.column]
        n0 = len(out)
        if f.op == "is_null":
            mask = s.isna()
        elif f.op == "not_null":
            mask = s.notna()
        else:
            numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            if f.op in ("in", "not_in"):
                if not isinstance(f.value, list) or not f.value:
                    raise OpError(f"filter on {f.column!r}: '{f.op}' needs a non-empty list value")
                vals = f.value
            else:
                if isinstance(f.value, (list, dict)) or f.value is None:
                    raise OpError(f"filter on {f.column!r}: '{f.op}' needs a scalar value")
                vals = [f.value]
            if numeric:
                try:
                    nv = [float(v) for v in vals]
                except (TypeError, ValueError) as e:
                    raise OpError(f"filter on numeric column {f.column!r} needs numeric value(s)") from e
                x = s.astype(float)
                cmp = {
                    "eq": x == nv[0] if nv else None, "ne": x != nv[0] if nv else None,
                    "gt": x > nv[0] if nv else None, "ge": x >= nv[0] if nv else None,
                    "lt": x < nv[0] if nv else None, "le": x <= nv[0] if nv else None,
                    "in": x.isin(nv), "not_in": ~x.isin(nv),
                }[f.op]
            else:
                if f.op in ("gt", "ge", "lt", "le"):
                    raise OpError(f"filter on non-numeric column {f.column!r} supports only eq/ne/in/not_in/is_null/not_null")
                if pd.api.types.is_bool_dtype(s):
                    def _b(v):
                        if isinstance(v, bool):
                            return v
                        if str(v).lower() in ("true", "1"):
                            return True
                        if str(v).lower() in ("false", "0"):
                            return False
                        raise OpError(f"filter on boolean column {f.column!r} needs true/false")
                    bv = [_b(v) for v in vals]
                    cmp = {"eq": s == bv[0], "ne": s != bv[0], "in": s.isin(bv), "not_in": ~s.isin(bv)}[f.op]
                else:
                    ss = s.astype("string")
                    sv = [str(v) for v in vals]
                    cmp = {"eq": ss == sv[0], "ne": ss != sv[0], "in": ss.isin(sv), "not_in": ~ss.isin(sv)}[f.op]
            mask = cmp.fillna(False).astype(bool) & s.notna()
        out = out[mask]
        applied.append({"column": f.column, "op": f.op, "value": jsonable(f.value), "rows_before": n0, "rows_after": len(out)})
    return out, applied


def _normality(name: str, x: np.ndarray) -> AssumptionCheck:
    n = len(x)
    if n < 3:
        return AssumptionCheck(name=name, status="not_checked", detail=f"n={n} < 3: Shapiro-Wilk not defined")
    if n > 5000:
        return AssumptionCheck(name=name, status="not_checked",
                               detail=f"n={n} > 5000: Shapiro-Wilk p-values unreliable; inspect a histogram instead")
    if np.ptp(x) == 0:
        return AssumptionCheck(name=name, status="not_checked", detail="zero variance: normality not assessable")
    w, p = stats.shapiro(x)
    if p >= 0.05:
        st = "met"
    elif n < 200:
        st = "violated"
    else:
        st = "info"  # large n: Shapiro rejects trivial departures; do not treat as a violation
    return AssumptionCheck(name=name, status=st,
                           detail=f"Shapiro-Wilk W={w:.4f}, p={p:.4g}, n={n}", evidence={"shapiro_p": float(p), "n": n})


_INDEPENDENCE = AssumptionCheck(
    name="independence", status="not_checked",
    detail="independence of observations cannot be verified from the data alone")


def _two_groups(df: pd.DataFrame, value: str, group: str, groups: list[str] | None):
    _need(df, value, group)
    x = _numeric(df, value)
    g = df[group]
    valid = x.notna() & g.notna()
    n_dropped = int(len(df) - valid.sum())
    lab = g[valid].astype("string")
    levels = sorted(lab.unique())
    if groups:
        for gl in groups:
            if gl not in levels:
                raise OpError(f"group level {gl!r} not found in {group!r} (levels: {levels[:10]})")
        chosen = list(groups)
    else:
        if len(levels) != 2:
            raise OpError(f"{group!r} has {len(levels)} levels {levels[:6]}; name exactly two via 'groups' or use anova_oneway/kruskal")
        chosen = levels
    arrs = [x[valid][lab == c].to_numpy(dtype=float) for c in chosen]
    excluded = int(valid.sum() - sum(len(a) for a in arrs))
    return chosen, arrs, n_dropped, excluded


def _multi_groups(df: pd.DataFrame, value: str, group: str, min_n: int):
    _need(df, value, group)
    x = _numeric(df, value)
    g = df[group]
    valid = x.notna() & g.notna()
    n_dropped = int(len(df) - valid.sum())
    lab = g[valid].astype("string")
    xv = x[valid]
    levels = sorted(lab.unique())
    keep, small = [], []
    for lv in levels:
        a = xv[lab == lv].to_numpy(dtype=float)
        (keep if len(a) >= min_n else small).append((lv, a))
    if len(keep) < 2:
        raise OpError(f"fewer than 2 groups with >= {min_n} observations in {group!r}")
    return keep, small, n_dropped


# ----------------------------------------------------------------------------- operations
def op_describe(ctx: OpContext, p: R.DescribeParams) -> OpOutput:
    rows = []
    for c in p.columns:
        x = _numeric(ctx.df, c)
        xv = x.dropna().to_numpy()
        n = len(xv)
        if n == 0:
            raise OpError(f"column {c!r} has no non-missing values")
        rows.append({
            "column": c, "count": n, "n_missing": int(len(x) - n), "mean": xv.mean(),
            "std": xv.std(ddof=1) if n > 1 else None, "min": xv.min(), "q1": np.percentile(xv, 25),
            "median": np.median(xv), "q3": np.percentile(xv, 75), "max": xv.max(),
            "skew": float(pd.Series(xv).skew()) if n > 2 else None,
            "kurtosis": float(pd.Series(xv).kurt()) if n > 3 else None,
        })
    return OpOutput(values={"n_rows": len(ctx.df)}, tables={"summary": rows})


def op_value_counts(ctx: OpContext, p: R.ValueCountsParams) -> OpOutput:
    _need(ctx.df, p.column)
    s = ctx.df[p.column]
    n_missing = int(s.isna().sum())
    if p.include_missing:
        keyed = s.astype("string").fillna("<missing>")
        denom = len(s)
    else:
        keyed = s.dropna().astype("string")
        denom = len(keyed)
    if denom == 0:
        raise OpError(f"column {p.column!r} has no non-missing values")
    vc = keyed.value_counts()
    tab = pd.DataFrame({"value": vc.index.astype(str), "count": vc.to_numpy()})
    tab = tab.sort_values(["count", "value"], ascending=[False, True], kind="mergesort")
    shown = tab.head(p.top_n)
    rows = [{"value": r.value, "count": int(r.count), "proportion": r.count / denom} for r in shown.itertuples()]
    return OpOutput(
        values={"n_distinct": int(vc.shape[0]), "denominator": int(denom), "n_missing": n_missing,
                "shown_n": len(rows)},
        tables={"counts": rows}, n_used=int(denom), n_dropped_missing=None if p.include_missing else n_missing)


def op_group_aggregate(ctx: OpContext, p: R.GroupAggParams) -> OpOutput:
    df = ctx.df
    _need(df, *p.group_by)
    if p.target is None:
        if set(p.aggs) - {"count"}:
            raise OpError("without a target column only the 'count' aggregation is possible")
        sub = df[p.group_by]
        key_ok = sub.notna().all(axis=1)
        sub = sub[key_ok]
        n_dropped = int((~key_ok).sum())
        g = sub.groupby(p.group_by, observed=True, sort=False, dropna=True)
        tab = g.size().rename("n").reset_index()
    else:
        x = _numeric(df, p.target)
        sub = df[p.group_by].copy()
        sub["__t"] = x
        ok = sub.notna().all(axis=1)
        n_dropped = int((~ok).sum())
        sub = sub[ok]
        g = sub.groupby(p.group_by, observed=True, sort=False, dropna=True)["__t"]
        tab = g.agg("count").rename("n").reset_index()
        for a in p.aggs:
            if a == "count":
                continue
            col = g.agg({"mean": "mean", "median": "median", "std": lambda v: v.std(ddof=1), "min": "min",
                         "max": "max", "sum": "sum"}[a]).rename(a).reset_index()[a]
            tab[a] = col.to_numpy()
    if len(tab) == 0:
        raise OpError("no rows remain after removing missing group/target values")
    n_groups_total = len(tab)
    excl = tab[tab["n"] < p.min_group_size]
    tab = tab[tab["n"] >= p.min_group_size]
    if len(tab) == 0:
        raise OpError(f"all groups have fewer than min_group_size={p.min_group_size} observations")
    non_count = [a for a in p.aggs if a != "count"]
    sort_by = p.sort_by or (non_count[0] if non_count else "n")
    if sort_by not in tab.columns:
        raise OpError(f"sort_by {sort_by!r} must be one of {list(tab.columns)}")
    by = [sort_by] + [c for c in p.group_by if c != sort_by]
    tab = tab.sort_values(by, ascending=[p.ascending] + [True] * (len(by) - 1), kind="mergesort")
    n_used_all = int(tab["n"].sum() + excl["n"].sum())  # every row that entered the grouping, before top_n truncation
    if p.top_n:
        tab = tab.head(p.top_n)
    warns = []
    small = int((tab["n"] < 30).sum())
    if small:
        warns.append(f"{small} of {len(tab)} shown groups have n < 30; their summaries are unstable")
    return OpOutput(
        values={"n_groups_total": n_groups_total, "n_groups_shown": len(tab), "n_groups_excluded_small": len(excl),
                "n_rows_in_excluded_groups": int(excl["n"].sum()), "min_group_size": p.min_group_size,
                "sorted_by": sort_by},
        tables={"groups": tab.to_dict("records")}, warnings=warns,
        n_used=n_used_all, n_dropped_missing=n_dropped)


def op_correlation(ctx: OpContext, p: R.CorrelationParams) -> OpOutput:
    xs, ys = _numeric(ctx.df, p.x), _numeric(ctx.df, p.y)
    ok = xs.notna() & ys.notna()
    x, y = xs[ok].to_numpy(), ys[ok].to_numpy()
    n = len(x)
    n_dropped = int(len(xs) - n)
    if n < 3:
        raise OpError(f"need at least 3 complete pairs; found {n}")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise OpError("a column has zero variance in the complete pairs; correlation is undefined")
    ci = None
    warns = []
    if p.method == "pearson":
        res = stats.pearsonr(x, y)
        r, pv = float(res.statistic), float(res.pvalue)
        c = res.confidence_interval(0.95)
        ci = (float(c.low), float(c.high))
    elif p.method == "spearman":
        res = stats.spearmanr(x, y)
        r, pv = float(res.statistic), float(res.pvalue)
        if n > 3 and abs(r) < 1:
            z, se = math.atanh(r), math.sqrt((1 + r * r / 2) / (n - 3))
            ci = (math.tanh(z - Z975 * se), math.tanh(z + Z975 * se))
        else:
            warns.append("confidence interval not computed (n<=3 or |r|=1)")
    else:
        res = stats.kendalltau(x, y)
        r, pv = float(res.statistic), float(res.pvalue)
        warns.append("no confidence interval is computed for Kendall's tau")
    values = {"method": p.method, "n": n, "r": r, "p_value": pv,
              "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None}
    if p.method == "pearson":
        values["r_squared"] = r * r
    asm = [
        AssumptionCheck(name="sample_size", status="met" if n >= 10 else "violated",
                        detail=f"n={n} complete pairs (>=10 recommended)", evidence={"n": n}),
        AssumptionCheck(name="functional_form", status="not_checked",
                        detail="linearity (pearson) / monotonicity (spearman, kendall) not verified; inspect a scatter chart"),
        _INDEPENDENCE,
    ]
    if p.method == "pearson":
        asm.append(_normality(f"normality_{p.x}", x))
        asm.append(_normality(f"normality_{p.y}", y))
        zx, zy = np.abs((x - x.mean()) / x.std(ddof=1)), np.abs((y - y.mean()) / y.std(ddof=1))
        n_out = int(((zx > 3) | (zy > 3)).sum())
        asm.append(AssumptionCheck(name="influential_points", status="info",
                                   detail=f"{n_out} pair(s) with |z|>3 (Pearson r is sensitive to outliers)",
                                   evidence={"n_abs_z_gt_3": n_out}))
    return OpOutput(values=values, assumptions=asm, warnings=warns, n_used=n, n_dropped_missing=n_dropped)


def op_ttest_welch(ctx: OpContext, p: R.TwoGroupParams) -> OpOutput:
    names, (a, b), n_dropped, excluded = _two_groups(ctx.df, p.value, p.group, p.groups)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        raise OpError(f"each group needs >= 2 observations (got {n1} and {n2})")
    if a.var(ddof=1) == 0 and b.var(ddof=1) == 0:
        raise OpError("both groups have zero variance; t statistic undefined")
    res = stats.ttest_ind(a, b, equal_var=False)
    ci = res.confidence_interval(0.95)
    m1, m2 = float(a.mean()), float(b.mean())
    s1, s2 = float(a.std(ddof=1)), float(b.std(ddof=1))
    sp = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp if sp > 0 else float("nan")
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    lev = stats.levene(a, b, center="median")
    values = {"group1": names[0], "group2": names[1], "n1": n1, "n2": n2, "mean1": m1, "mean2": m2, "sd1": s1, "sd2": s2,
              "mean_diff": m1 - m2, "t": float(res.statistic), "df": float(res.df), "p_value": float(res.pvalue),
              "ci_low": float(ci.low), "ci_high": float(ci.high), "cohens_d": d, "hedges_g": g,
              "n_excluded_other_levels": excluded}
    asm = [_normality(f"normality_{names[0]}", a), _normality(f"normality_{names[1]}", b),
           AssumptionCheck(name="equal_variance", status="info",
                           detail=f"Levene (median-centred) p={lev.pvalue:.4g}; Welch's test does not assume equal variances",
                           evidence={"levene_p": float(lev.pvalue)}),
           _INDEPENDENCE]
    return OpOutput(values=values, assumptions=asm, n_used=n1 + n2, n_dropped_missing=n_dropped,
                    warnings=[f"{excluded} rows in other levels of {p.group!r} were excluded"] if excluded else [])


def op_mann_whitney(ctx: OpContext, p: R.TwoGroupParams) -> OpOutput:
    names, (a, b), n_dropped, excluded = _two_groups(ctx.df, p.value, p.group, p.groups)
    n1, n2 = len(a), len(b)
    if n1 < 1 or n2 < 1:
        raise OpError("each group needs >= 1 observation")
    ties = len(np.unique(np.concatenate([a, b]))) < n1 + n2
    method = "exact" if (min(n1, n2) <= 8 and not ties) else "asymptotic"
    res = stats.mannwhitneyu(a, b, alternative="two-sided", method=method)
    u1 = float(res.statistic)
    values = {"group1": names[0], "group2": names[1], "n1": n1, "n2": n2, "median1": float(np.median(a)),
              "median2": float(np.median(b)), "u": u1, "p_value": float(res.pvalue), "p_method": method,
              "has_ties": bool(ties), "rank_biserial": 2 * u1 / (n1 * n2) - 1,
              "prob_superiority": u1 / (n1 * n2), "n_excluded_other_levels": excluded}
    asm = [AssumptionCheck(name="shape_similarity", status="not_checked",
                           detail="a median-difference interpretation needs similar distribution shapes; otherwise the test addresses stochastic dominance"),
           _INDEPENDENCE]
    return OpOutput(values=values, assumptions=asm, n_used=n1 + n2, n_dropped_missing=n_dropped,
                    warnings=[f"{excluded} rows in other levels of {p.group!r} were excluded"] if excluded else [])


def _group_table(keep):
    return [{"group": lv, "n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
             "median": float(np.median(a))} for lv, a in keep]


def op_anova_oneway(ctx: OpContext, p: R.MultiGroupParams) -> OpOutput:
    keep, small, n_dropped = _multi_groups(ctx.df, p.value, p.group, p.min_group_size)
    arrs = [a for _, a in keep]
    k, N = len(arrs), sum(len(a) for a in arrs)
    allx = np.concatenate(arrs)
    gm = allx.mean()
    ssb = sum(len(a) * (a.mean() - gm) ** 2 for a in arrs)
    sst = float(((allx - gm) ** 2).sum())
    if sst == 0:
        raise OpError("all values identical; ANOVA undefined")
    res = stats.f_oneway(*arrs)
    lev = stats.levene(*arrs, center="median")
    asm = [_normality(f"normality_{lv}", a) for lv, a in keep[:8]]
    sds = [a.std(ddof=1) for a in arrs]
    asm.append(AssumptionCheck(
        name="homogeneity_of_variance", status="met" if lev.pvalue >= 0.05 else "violated",
        detail=f"Levene (median-centred) p={lev.pvalue:.4g}; max/min group SD ratio={max(sds) / max(min(sds), 1e-12):.2f}",
        evidence={"levene_p": float(lev.pvalue)}))
    asm.append(_INDEPENDENCE)
    warns = ["ANOVA reports whether any group mean differs; no post-hoc comparison was performed"]
    if small:
        warns.append(f"{len(small)} group(s) with n < {p.min_group_size} were excluded")
    return OpOutput(
        values={"n_total": N, "k_groups": k, "f": float(res.statistic), "df_between": k - 1, "df_within": N - k,
                "p_value": float(res.pvalue), "eta_squared": float(ssb / sst), "n_groups_excluded_small": len(small)},
        tables={"groups": _group_table(keep)}, assumptions=asm, warnings=warns, n_used=N, n_dropped_missing=n_dropped)


def op_kruskal(ctx: OpContext, p: R.MultiGroupParams) -> OpOutput:
    keep, small, n_dropped = _multi_groups(ctx.df, p.value, p.group, p.min_group_size)
    arrs = [a for _, a in keep]
    k, N = len(arrs), sum(len(a) for a in arrs)
    try:
        res = stats.kruskal(*arrs)
    except ValueError as e:
        raise OpError(f"Kruskal-Wallis undefined: {e}") from e
    H = float(res.statistic)
    warns = ["Kruskal-Wallis reports whether any group differs; no post-hoc comparison was performed"]
    if small:
        warns.append(f"{len(small)} group(s) with n < {p.min_group_size} were excluded")
    return OpOutput(
        values={"n_total": N, "k_groups": k, "h": H, "df": k - 1, "p_value": float(res.pvalue),
                "epsilon_squared": H * (N + 1) / (N * N - 1), "n_groups_excluded_small": len(small)},
        tables={"groups": [{"group": lv, "n": len(a), "median": float(np.median(a))} for lv, a in keep]},
        assumptions=[AssumptionCheck(name="shape_similarity", status="not_checked",
                                     detail="median interpretation requires similar shapes"), _INDEPENDENCE],
        warnings=warns, n_used=N, n_dropped_missing=n_dropped)


def op_linear_regression(ctx: OpContext, p: R.RegressionParams) -> OpOutput:
    cols = [p.y, *p.x]
    if len(set(cols)) != len(cols):
        raise OpError("outcome and predictors must be distinct columns")
    data = pd.concat([_numeric(ctx.df, c) for c in cols], axis=1)
    ok = data.notna().all(axis=1)
    n_dropped = int((~ok).sum())
    d = data[ok]
    n, k = len(d), len(p.x)
    if n < k + 3:
        raise OpError(f"need at least {k + 3} complete rows for {k} predictor(s); found {n}")
    if (d.nunique() < 2).any():
        raise OpError("a column has zero variance in the complete rows; the regression is undefined")
    X = sm.add_constant(d[p.x].to_numpy(), has_constant="add")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise OpError("predictors are perfectly collinear; remove a redundant predictor")
    res = sm.OLS(d[p.y].to_numpy(), X).fit()
    ci = res.conf_int(0.05)
    terms = ["(intercept)", *p.x]
    coefs = [{"term": t, "coef": float(res.params[i]), "se": float(res.bse[i]), "t": float(res.tvalues[i]),
              "p_value": float(res.pvalues[i]), "ci_low": float(ci[i, 0]), "ci_high": float(ci[i, 1])}
             for i, t in enumerate(terms)]
    vifs = [float(variance_inflation_factor(X, i + 1)) for i in range(k)] if k > 1 else [1.0]
    max_vif = max(vifs)
    values = {"n": n, "k_predictors": k, "r_squared": float(res.rsquared), "adj_r_squared": float(res.rsquared_adj),
              "f": float(res.fvalue), "f_p_value": float(res.f_pvalue), "df_model": k, "df_resid": int(res.df_resid),
              "rmse": float(np.sqrt(res.ssr / res.df_resid)), "max_vif": max_vif}
    asm = [_normality("residual_normality", np.asarray(res.resid))]
    try:
        bp_p = float(het_breuschpagan(res.resid, X)[1])
        asm.append(AssumptionCheck(name="homoscedasticity", status="violated" if bp_p < 0.05 else "met",
                                   detail=f"Breusch-Pagan p={bp_p:.3g}", evidence={"p_value": bp_p}))
    except Exception as e:  # diagnostics must never hide the fit, but the gap is reported
        asm.append(AssumptionCheck(name="homoscedasticity", status="not_checked", detail=f"Breusch-Pagan failed: {type(e).__name__}"))
    asm.append(AssumptionCheck(name="multicollinearity", status="violated" if max_vif > 10 else "met",
                               detail=f"max VIF = {max_vif:.3g} (threshold 10)", evidence={"vif": dict(zip(p.x, vifs))}))
    asm.append(AssumptionCheck(name="linearity", status="not_checked", detail="linearity of the relationships is not verified"))
    asm.append(_INDEPENDENCE)
    warns = ["coefficients describe association in this sample; they are not causal effects"]
    return OpOutput(values=values, tables={"coefficients": coefs}, assumptions=asm, warnings=warns,
                    n_used=n, n_dropped_missing=n_dropped)


def op_chi2(ctx: OpContext, p: R.Chi2Params) -> OpOutput:
    _need(ctx.df, p.a, p.b)
    sub = ctx.df[[p.a, p.b]]
    ok = sub.notna().all(axis=1)
    n_dropped = int((~ok).sum())
    sub = sub[ok].astype("string")
    if len(sub) == 0:
        raise OpError("no complete rows")
    ct = pd.crosstab(sub[p.a], sub[p.b])
    r, c = ct.shape
    if r < 2 or c < 2:
        raise OpError("both variables need at least 2 observed categories")
    if r > 30 or c > 30:
        raise OpError("too many categories (>30) for a chi-square table; group or filter first")
    res = stats.chi2_contingency(ct.to_numpy(), correction=False)
    exp_ = res.expected_freq
    n = int(ct.to_numpy().sum())
    v = math.sqrt(res.statistic / (n * (min(r, c) - 1)))
    cells = [{"a": str(ra), "b": str(cb), "observed": int(ct.loc[ra, cb]), "expected": float(exp_[i, j])}
             for i, ra in enumerate(ct.index) for j, cb in enumerate(ct.columns)]
    values = {"n": n, "n_rows_cat": r, "n_cols_cat": c, "chi2": float(res.statistic), "df": int(res.dof),
              "p_value": float(res.pvalue), "cramers_v": v, "expected_min": float(exp_.min()),
              "pct_cells_expected_lt5": float((exp_ < 5).mean() * 100), "yates_correction_applied": False}
    warns = []
    if r == 2 and c == 2:
        fe = stats.fisher_exact(ct.to_numpy())
        odds = float(fe.statistic)
        values["fisher_p"] = float(fe.pvalue)
        values["odds_ratio"] = odds if math.isfinite(odds) else None
        if not math.isfinite(odds):
            warns.append("odds ratio undefined (a zero cell)")
    ok_exp = (exp_ >= 5).mean() >= 0.8 and exp_.min() >= 1
    asm = [AssumptionCheck(name="expected_counts", status="met" if ok_exp else "violated",
                           detail=f"min expected={exp_.min():.2f}; {(exp_ < 5).mean() * 100:.0f}% of cells < 5 (need <=20% and none <1)"),
           _INDEPENDENCE]
    return OpOutput(values=values, tables={"contingency": cells}, assumptions=asm, warnings=warns, n_used=n,
                    n_dropped_missing=n_dropped)


def op_outlier_count(ctx: OpContext, p: R.OutlierParams) -> OpOutput:
    s = _numeric(ctx.df, p.column)
    x = s.dropna().to_numpy()
    n = len(x)
    if n < 4:
        raise OpError("need at least 4 non-missing values")
    if p.method == "iqr":
        k = p.k or 1.5
        q1, q3 = np.percentile(x, [25, 75])
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        flag = (x < lo) | (x > hi)
        vals = {"method": "iqr", "k": k, "q1": float(q1), "q3": float(q3), "lower": float(lo), "upper": float(hi)}
    else:
        k = p.k or 3.0
        sd = x.std(ddof=1)
        if sd == 0:
            raise OpError("zero variance: z-scores undefined")
        z = (x - x.mean()) / sd
        flag = np.abs(z) > k
        vals = {"method": "zscore", "k": k, "mean": float(x.mean()), "sd": float(sd)}
    vals.update({"n": n, "n_outliers": int(flag.sum()), "proportion": float(flag.mean())})
    return OpOutput(values=vals, n_used=n, n_dropped_missing=int(len(s) - n),
                    warnings=["values are flagged by a rule; they are not removed and are not necessarily errors"])


def op_chart(ctx: OpContext, p: R.ChartParams) -> OpOutput:
    df = ctx.df
    out = ctx.out_dir / f"{ctx.result_id}.png"
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    try:
        if p.kind == "hist":
            if not p.x:
                raise OpError("hist needs x")
            x = _numeric(df, p.x).dropna().to_numpy()
            if len(x) == 0:
                raise OpError("no non-missing values")
            counts, edges = np.histogram(x, bins=p.bins)
            ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", edgecolor="white")
            xl, yl, title = p.x, "Count", p.title or f"Distribution of {p.x} (n={len(x)})"
            plotted = {"counts": counts.tolist(), "bin_edges": edges.tolist(), "n": len(x)}
            n_used, n_drop = len(x), int(len(df) - len(x))
        elif p.kind == "bar":
            if not p.x:
                raise OpError("bar needs x (category column)")
            _need(df, p.x)
            if p.y is None:
                if p.agg != "count":
                    raise OpError("bar with agg other than 'count' needs y")
                sub = df[[p.x]].dropna()
                ser = sub.groupby(p.x, observed=True).size()
                npb = ser
                yl = "Count"
                n_used, n_drop = len(sub), int(len(df) - len(sub))
            else:
                y = _numeric(df, p.y)
                sub = pd.DataFrame({p.x: df[p.x], "__y": y}).dropna()
                gb = sub.groupby(p.x, observed=True)["__y"]
                ser = gb.agg(p.agg)
                npb = gb.size()
                yl = f"{p.agg} of {p.y}"
                n_used, n_drop = len(sub), int(len(df) - len(sub))
            if len(ser) == 0:
                raise OpError("no data to plot")
            order = pd.DataFrame({"label": ser.index.astype(str), "h": ser.to_numpy(float), "n": npb.reindex(ser.index).to_numpy()})
            order = order.sort_values(["h", "label"], ascending=[False, True], kind="mergesort").head(p.top_n)
            ax.bar(range(len(order)), order["h"], tick_label=order["label"])
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            xl, title = p.x, p.title or f"{yl} by {p.x} (top {len(order)})"
            plotted = {"labels": order["label"].tolist(), "heights": order["h"].tolist(), "agg": p.agg,
                       "n_per_bar": [int(v) for v in order["n"]]}
        elif p.kind == "scatter":
            if not (p.x and p.y):
                raise OpError("scatter needs x and y")
            xs, ys = _numeric(df, p.x), _numeric(df, p.y)
            ok = xs.notna() & ys.notna()
            x, y = xs[ok].to_numpy(), ys[ok].to_numpy()
            if len(x) == 0:
                raise OpError("no complete pairs")
            if len(x) > 200_000:
                raise OpError("too many points (>200000) for a scatter; use hist/box or aggregate first")
            ax.scatter(x, y, s=8, alpha=0.5)
            xl, yl, title = p.x, p.y, p.title or f"{p.y} vs {p.x} (n={len(x)})"
            plotted = {"n_points": len(x), "x_min": float(x.min()), "x_max": float(x.max()),
                       "y_min": float(y.min()), "y_max": float(y.max())}
            n_used, n_drop = len(x), int(len(df) - len(x))
        else:  # box
            if not p.y:
                raise OpError("box needs y (numeric)")
            y = _numeric(df, p.y)
            if p.x:
                _need(df, p.x)
                sub = pd.DataFrame({"g": df[p.x], "y": y}).dropna()
                labels = sorted(sub["g"].astype(str).unique())
                if len(labels) > 12:
                    raise OpError("box with more than 12 groups is unreadable; filter or aggregate first")
                data = [sub.loc[sub["g"].astype(str) == lb, "y"].to_numpy(float) for lb in labels]
            else:
                yy = y.dropna()
                sub = yy
                labels, data = [p.y], [yy.to_numpy(float)]
            if not data or any(len(d) == 0 for d in data):
                raise OpError("no data to plot")
            ax.boxplot(data, tick_labels=labels, whis=1.5)
            plotted_groups = []
            for lb, d in zip(labels, data):
                q1, med, q3 = np.percentile(d, [25, 50, 75])
                lo_f, hi_f = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
                inside = d[(d >= lo_f) & (d <= hi_f)]
                plotted_groups.append({"label": lb, "n": len(d), "median": float(med), "q1": float(q1), "q3": float(q3),
                                       "whisker_low": float(inside.min()), "whisker_high": float(inside.max()),
                                       "n_outliers": int(len(d) - len(inside))})
            xl, yl = (p.x or "", p.y)
            title = p.title or (f"{p.y} by {p.x}" if p.x else f"Distribution of {p.y}")
            plotted = {"groups": plotted_groups}
            n_used = int(sum(len(d) for d in data))
            n_drop = int(len(df) - n_used)
        ax.set_xlabel(xl or "")
        ax.set_ylabel(yl or "")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out)
    finally:
        plt.close(fig)
    info = ChartInfo(kind=p.kind, path=out.name, title=title, x_label=xl, y_label=yl, plotted=jsonable(plotted))
    return OpOutput(values={"n_plotted": n_used}, chart=info, n_used=n_used, n_dropped_missing=n_drop)


def op_sql_query(ctx: OpContext, p: R.SqlParams) -> OpOutput:
    if ctx.sql_con is None:
        raise OpError("no SQL source available")
    res = run_select(ctx.sql_con, p.query, ctx.sql_allowed_tables, max_rows=p.max_rows, timeout_s=ctx.sql_timeout_s)
    warns = ["query result is truncated at max_rows"] if res["truncated"] else []
    return OpOutput(values={"n_rows_returned": len(res["rows"]), "truncated": res["truncated"], "sql": res["canonical_sql"],
                            "columns": res["columns"]},
                    tables={"rows": res["rows"]}, warnings=warns)


OPS: dict[str, Callable[[OpContext, Any], OpOutput]] = {
    "describe": op_describe, "value_counts": op_value_counts, "group_aggregate": op_group_aggregate,
    "correlation": op_correlation, "ttest_welch": op_ttest_welch, "mann_whitney": op_mann_whitney,
    "anova_oneway": op_anova_oneway, "kruskal": op_kruskal, "chi2_independence": op_chi2,
    "outlier_count": op_outlier_count, "linear_regression": op_linear_regression, "chart": op_chart, "sql_query": op_sql_query,
}
assert set(OPS) == set(R.REGISTRY), "registry and implementations are out of sync"
