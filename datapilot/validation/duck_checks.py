"""Layer B for results computed by the DuckDB engine: independent recomputation over ALL rows.

The tools (engine/duck_ops.py) compute from two-pass sums with Kahan summation; this module recomputes with DuckDB's own
aggregate functions (avg, stddev_samp, corr, skewness, ...), per-group filtered queries, and different formulas for p-values
(beta distribution for Pearson, scipy ttest_ind_from_stats for Welch). The filter predicate builder is shared with the tools
(row filtering is the one component not recomputed independently) and Shapiro/Levene assumption diagnostics are not rechecked.
"""
from __future__ import annotations

import math

from scipy import stats

from ..engine.duck import DuckError, DuckSource, q
from ..planning.schemas import Plan
from ..tools.results import ExecutionRecord, StepResult
from .findings import TOL_DESCRIPTIVE, TOL_MOMENT, TOL_STATISTIC, Finding, close

MAX_GROUP_ROWS_CHECKED = 50


class _RC:
    def __init__(self):
        self.pairs: list = []
        self.notes: list[str] = []

    def add(self, name, rep, rec, tol=TOL_STATISTIC):
        self.pairs.append((name, rep, rec, tol))


def _same(a, b, tol) -> bool:
    if isinstance(a, str) or isinstance(b, str) or isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    return close(a, b, tol)


def _describe(duck, f, fp, r, p, rc):
    for i, c in enumerate(p["columns"]):
        x = duck.num(c)
        n, mean, sd, mn, mx, q1, med, q3, sk, ku = duck.one(
            f"SELECT count({x}), avg({x}), stddev_samp({x}), min({x}), max({x}), quantile_cont({x}, 0.25), quantile_cont({x}, 0.5), "
            f"quantile_cont({x}, 0.75), skewness({x}), kurtosis({x}) FROM {f}", fp)
        row = r.tables["summary"][i]
        rc.add(f"tables.summary[{i}].count", row["count"], n, TOL_DESCRIPTIVE)
        for k, v in (("mean", mean), ("std", sd), ("min", mn), ("max", mx), ("q1", q1), ("median", med), ("q3", q3)):
            rc.add(f"tables.summary[{i}].{k}", row[k], v)
        if n > 2:
            rc.add(f"tables.summary[{i}].skew", row["skew"], sk, TOL_MOMENT)
        if n > 3:
            rc.add(f"tables.summary[{i}].kurtosis", row["kurtosis"], ku, TOL_MOMENT)


def _value_counts(duck, f, fp, r, p, rc):
    c = q(p["column"])
    inc = p.get("include_missing", False)
    key = f"coalesce(CAST({c} AS VARCHAR), '<missing>')" if inc else f"CAST({c} AS VARCHAR)"
    total = duck.one(f"SELECT count(*) FROM {f}", fp)[0]
    nm = duck.one(f"SELECT count(*) FROM {f} WHERE {c} IS NULL", fp)[0]
    denom = total if inc else total - nm
    rc.add("values.denominator", r.values["denominator"], denom, TOL_DESCRIPTIVE)
    rc.add("values.n_missing", r.values["n_missing"], nm, TOL_DESCRIPTIVE)
    rc.add("values.n_distinct", r.values["n_distinct"], duck.one(f"SELECT count(*) FROM (SELECT DISTINCT {key} FROM {f} WHERE {'TRUE' if inc else c + ' IS NOT NULL'})", fp)[0], TOL_DESCRIPTIVE)
    last = None
    for i, row in enumerate(r.tables["counts"]):
        cnt = duck.one(f"SELECT count(*) FROM {f} WHERE {key} = ?", fp + [row["value"]])[0]
        rc.add(f"tables.counts[{i}].count", row["count"], cnt, TOL_DESCRIPTIVE)
        rc.add(f"tables.counts[{i}].proportion", row["proportion"], cnt / denom)
        if last is not None and cnt > last:
            rc.add("tables.counts.order", "descending", "not descending", TOL_DESCRIPTIVE)
        last = cnt


def _group_aggregate(duck, f, fp, r, p, rc):
    keys = p["group_by"]
    key_ok = " AND ".join(f"{q(g)} IS NOT NULL" for g in keys)
    tgt = p.get("target")
    valid = key_ok + (f" AND {duck.num(tgt)} IS NOT NULL" if tgt else "")
    mg = p.get("min_group_size", 1)
    inner = f"SELECT count(*) AS n FROM {f} WHERE {valid} GROUP BY {', '.join(q(g) for g in keys)}"
    tot = duck.one(f"SELECT count(*) FROM ({inner})", fp)[0]
    small = duck.one(f"SELECT count(*), coalesce(sum(n), 0) FROM ({inner}) WHERE n < ?", fp + [mg])
    rc.add("values.n_groups_total", r.values["n_groups_total"], tot, TOL_DESCRIPTIVE)
    rc.add("values.n_groups_excluded_small", r.values["n_groups_excluded_small"], small[0], TOL_DESCRIPTIVE)
    rc.add("values.n_rows_in_excluded_groups", r.values["n_rows_in_excluded_groups"], small[1], TOL_DESCRIPTIVE)
    rows = r.tables["groups"]
    rc.add("values.n_groups_shown", r.values["n_groups_shown"], len(rows), TOL_DESCRIPTIVE)
    sb = r.values["sorted_by"]
    asc = p.get("ascending", False)
    seq = [row[sb] for row in rows if row[sb] is not None]
    if any((a > b) if asc else (a < b) for a, b in zip(seq, seq[1:])):
        rc.add("tables.groups.sort_order", "sorted", "not sorted", TOL_DESCRIPTIVE)
    for i, row in enumerate(rows[:MAX_GROUP_ROWS_CHECKED]):
        cond = " AND ".join(f"{q(g)} = ?" for g in keys)
        params = fp + [row[g] for g in keys]
        agg = [a for a in p.get("aggs", ["count", "mean"]) if a != "count"]
        sel = ", ".join(["count(*)"] + [{"mean": "avg({t})", "median": "median({t})", "std": "stddev_samp({t})", "min": "min({t})", "max": "max({t})",
                                          "sum": "sum({t})"}[a].format(t=duck.num(tgt)) for a in agg])
        got = duck.one(f"SELECT {sel} FROM {f} WHERE {valid} AND {cond}", params)
        rc.add(f"tables.groups[{i}].n", row["n"], got[0], TOL_DESCRIPTIVE)
        for a, v in zip(agg, got[1:]):
            rc.add(f"tables.groups[{i}].{a}", row[a], v)
    if len(rows) > MAX_GROUP_ROWS_CHECKED:
        rc.notes.append(f"only the first {MAX_GROUP_ROWS_CHECKED} of {len(rows)} shown groups were recomputed")
    shown_n = sum(row["n"] for row in rows)
    rc.add("n_used", r.n_used, shown_n + small[1], TOL_DESCRIPTIVE)


def _correlation(duck, f, fp, r, p, rc):
    X, Y = duck.num(p["x"]), duck.num(p["y"])
    n, rr = duck.one(f"SELECT count(*), corr({X}, {Y}) FROM {f} WHERE {X} IS NOT NULL AND {Y} IS NOT NULL", fp)
    rc.add("values.n", r.values["n"], n, TOL_DESCRIPTIVE)
    rc.add("values.r", r.values["r"], rr)
    rc.add("values.r_squared", r.values["r_squared"], rr * rr)
    dist = stats.beta(n / 2 - 1, n / 2 - 1, loc=-1, scale=2)  # scipy.pearsonr's own formulation of the null distribution
    rc.add("values.p_value", r.values["p_value"], float(2 * dist.sf(abs(rr))) if abs(rr) < 1 else 0.0)
    if n > 3 and abs(rr) < 1:
        z, se = math.atanh(rr), 1 / math.sqrt(n - 3)
        rc.add("values.ci_low", r.values["ci_low"], math.tanh(z - 1.959963984540054 * se))
        rc.add("values.ci_high", r.values["ci_high"], math.tanh(z + 1.959963984540054 * se))


def _group_native(duck, f, fp, value, group):
    X = duck.num(value)
    rows = duck.fetch(f"SELECT CAST({q(group)} AS VARCHAR), count(*), avg({X}), var_samp({X}) FROM {f} "
                      f"WHERE {X} IS NOT NULL AND {q(group)} IS NOT NULL GROUP BY 1", fp)
    return {str(a): (int(n), float(m), (float(v) if v is not None else 0.0)) for a, n, m, v in rows}


def _ttest(duck, f, fp, r, p, rc):
    g = _group_native(duck, f, fp, p["value"], p["group"])
    l1, l2 = r.values["group1"], r.values["group2"]
    (n1, m1, v1), (n2, m2, v2) = g[l1], g[l2]
    rc.add("values.n1", r.values["n1"], n1, TOL_DESCRIPTIVE)
    rc.add("values.n2", r.values["n2"], n2, TOL_DESCRIPTIVE)
    rc.add("values.mean1", r.values["mean1"], m1)
    rc.add("values.mean2", r.values["mean2"], m2)
    rc.add("values.sd1", r.values["sd1"], math.sqrt(v1))
    rc.add("values.sd2", r.values["sd2"], math.sqrt(v2))
    t = stats.ttest_ind_from_stats(m1, math.sqrt(v1), n1, m2, math.sqrt(v2), n2, equal_var=False)
    rc.add("values.t", r.values["t"], float(t.statistic))
    rc.add("values.p_value", r.values["p_value"], float(t.pvalue))
    se2 = v1 / n1 + v2 / n2
    df = se2**2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    tc = float(stats.t.isf(0.025, df))
    rc.add("values.df", r.values["df"], df)
    rc.add("values.ci_low", r.values["ci_low"], (m1 - m2) - tc * math.sqrt(se2))
    rc.add("values.ci_high", r.values["ci_high"], (m1 - m2) + tc * math.sqrt(se2))
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    rc.add("values.hedges_g", r.values["hedges_g"], (m1 - m2) / sp * (1 - 3 / (4 * (n1 + n2) - 9)))
    rc.notes.append("Shapiro-Wilk and Levene assumption diagnostics are not independently rechecked")


def _anova(duck, f, fp, r, p, rc):
    g = _group_native(duck, f, fp, p["value"], p["group"])
    mg = p.get("min_group_size", 2)
    keep = {k: v for k, v in g.items() if v[0] >= mg}
    k, N = len(keep), sum(v[0] for v in keep.values())
    grand = sum(v[0] * v[1] for v in keep.values()) / N
    ssb = sum(v[0] * (v[1] - grand) ** 2 for v in keep.values())
    ssw = sum((v[0] - 1) * v[2] for v in keep.values())
    F = (ssb / (k - 1)) / (ssw / (N - k))
    rc.add("values.n_total", r.values["n_total"], N, TOL_DESCRIPTIVE)
    rc.add("values.k_groups", r.values["k_groups"], k, TOL_DESCRIPTIVE)
    rc.add("values.f", r.values["f"], F)
    rc.add("values.p_value", r.values["p_value"], float(stats.f.sf(F, k - 1, N - k)))
    rc.add("values.eta_squared", r.values["eta_squared"], ssb / (ssb + ssw))
    for i, row in enumerate(r.tables["groups"]):
        n_, m_, _ = keep[str(row["group"])]
        rc.add(f"tables.groups[{i}].n", row["n"], n_, TOL_DESCRIPTIVE)
        rc.add(f"tables.groups[{i}].mean", row["mean"], m_)
    rc.notes.append("Shapiro-Wilk and Levene assumption diagnostics are not independently rechecked")


def _outlier(duck, f, fp, r, p, rc):
    x = duck.num(p["column"])
    n = duck.one(f"SELECT count({x}) FROM {f}", fp)[0]
    rc.add("values.n", r.values["n"], n, TOL_DESCRIPTIVE)
    if p.get("method", "iqr") == "iqr":
        k = p.get("k") or 1.5
        q1, q3 = duck.one(f"SELECT quantile_cont({x}, [0.25, 0.75]) FROM {f}", fp)[0]
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        cnt = duck.one(f"SELECT count(*) FILTER (WHERE {x} < ? OR {x} > ?) FROM {f}", [lo, hi] + fp)[0]
        rc.add("values.q1", r.values["q1"], q1)
        rc.add("values.q3", r.values["q3"], q3)
    else:
        k = p.get("k") or 3.0
        mean, sd = duck.one(f"SELECT avg({x}), stddev_samp({x}) FROM {f}", fp)
        cnt = duck.one(f"SELECT count(*) FILTER (WHERE abs({x} - ?) > ? * ?) FROM {f}", [mean, k, sd] + fp)[0]
        rc.add("values.mean", r.values["mean"], mean)
        rc.add("values.sd", r.values["sd"], sd)
    rc.add("values.n_outliers", r.values["n_outliers"], cnt, TOL_DESCRIPTIVE)
    rc.add("values.proportion", r.values["proportion"], cnt / n)


_CHECKS = {"describe": _describe, "value_counts": _value_counts, "group_aggregate": _group_aggregate, "correlation": _correlation,
           "ttest_welch": _ttest, "anova_oneway": _anova, "outlier_count": _outlier}


def check_duck(plan: Plan, rec: ExecutionRecord, ds) -> list[Finding]:
    F: list[Finding] = []
    duck: DuckSource | None = getattr(ds, "duck", None)
    by_step = {r.step_id: r for r in rec.results}
    for step in plan.steps:
        r: StepResult | None = by_step.get(step.step_id)
        if r is None or r.status != "ok" or r.engine != "duckdb":
            continue
        rid = r.result_id
        if duck is None:
            F.append(Finding(layer="B", check="recompute", severity="WARN", result_id=rid,
                             message=f"step {r.step_id} ({r.op}) was computed by the DuckDB engine but the dataset was loaded without it; not recomputed"))
            continue
        rc = _RC()
        try:
            f, fp = duck.filtered(step.filters)
            n_after = int(duck.one(f"SELECT count(*) FROM {f}", fp)[0])
            _CHECKS[step.op](duck, f, fp, r, step.params, rc)
        except (DuckError, KeyError, TypeError, ZeroDivisionError, ValueError) as e:
            F.append(Finding(layer="B", check="recompute", severity="WARN", result_id=rid,
                             message=f"step {r.step_id} ({r.op}) could not be independently recomputed: {type(e).__name__}: {str(e)[:150]}"))
            continue
        bad = [{"field": n, "reported": a, "recomputed": b} for n, a, b, t in rc.pairs if not _same(a, b, t)]
        msgs = [f"{b['field']}: reported {b['reported']!r} vs recomputed {b['recomputed']!r}" for b in bad[:5]]
        if r.n_rows_after_filter != n_after:
            msgs.append(f"rows after filtering: reported {r.n_rows_after_filter} vs recomputed {n_after}")
        if r.n_rows_input != duck.n_rows:
            msgs.append(f"rows in the file: reported {r.n_rows_input} vs {duck.n_rows}")
        if msgs:
            F.append(Finding(layer="B", check="independent_recompute", severity="FAIL", result_id=rid,
                             message=f"step {r.step_id} ({r.op}): reported values disagree with independent full-data recomputation: " + "; ".join(msgs[:5]),
                             evidence={"mismatches": bad[:20]}))
        else:
            F.append(Finding(layer="B", check="independent_recompute", severity="PASS", result_id=rid,
                             message=f"step {r.step_id} ({r.op}): {len(rc.pairs)} reported values and the row counts match an independent recomputation over all {duck.n_rows} rows",
                             evidence={"n_values_checked": len(rc.pairs), "notes": rc.notes}))
        for note in rc.notes:
            F.append(Finding(layer="B", check="recompute_scope", severity="INFO", result_id=rid, message=note))
    return F
