"""Deterministic claim generation from stored execution results.

No LLM is involved: every sentence is a template and every number in it is emitted together with a
NumberRef pointing at the stored field it was formatted from. The result is then independently checked
by validation layer D (the generator is NOT trusted by the validator).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..tools.results import ExecutionRecord, StepResult
from ..validation.claim_checks import r_band
from ..validation.statistical_checks import ALPHA
from .evidence import Claim, NumberRef


def lab(x) -> str:
    """Backtick-quote a column name or data label (data is untrusted: strip backticks/newlines, bound length)."""
    s = str(x).replace("`", "'").replace("\n", " ").replace("\r", " ")
    return f"`{s[:60]}`"


@dataclass
class N:
    rid: str
    path: str
    value: object
    style: str = "float"  # count | float | pct | p
    absolute: bool = False  # format |value| and record that the link is to the absolute value


def fmt(v: float, style: str) -> str:
    if style == "count":
        return f"{int(round(v)):,}"
    if style == "pct":
        return f"{v * 100:.1f}%"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1000:
        return f"{v:,.1f}"
    if a >= 100:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    if a >= 0.01:
        return f"{v:.3f}"
    return f"{v:.3g}"


class Builder:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, kind: str, section: str, rids: list[str], *parts) -> None:
        text, refs = [], []
        for p in parts:
            if isinstance(p, str):
                text.append(p)
            elif p.value is None:
                text.append("n/a")
            elif p.style == "p":
                if p.value < 0.001:
                    text.append("p < 0.001")
                    refs.append(NumberRef(text="0.001", result_id=p.rid, path=p.path, relation="lt"))
                else:
                    t = f"{p.value:.3f}"
                    text.append(f"p = {t}")
                    refs.append(NumberRef(text=t, result_id=p.rid, path=p.path))
            else:
                t = fmt(abs(float(p.value)) if p.absolute else float(p.value), p.style)
                text.append(t)
                refs.append(NumberRef(text=t, result_id=p.rid, path=p.path, absolute=p.absolute))
        cid = f"C{len(self.claims) + 1}"
        self.claims.append(Claim(claim_id=cid, kind=kind, text="".join(text), result_ids=list(dict.fromkeys(rids)),
                                 numbers=refs, section=section))


def _sig(b: Builder, r: StepResult, what: str) -> None:
    p = r.values["p_value"]
    rid = r.result_id
    if p < ALPHA:
        b.add("interpretation", r.step_id, [rid], f"The {what} is statistically significant at alpha = 0.05 (", N(rid, "values.p_value", p, "p"),
              "; unadjusted for multiple tests).")
    else:
        b.add("inconclusive", r.step_id, [rid], f"The {what} is not statistically significant at alpha = 0.05 (", N(rid, "values.p_value", p, "p"),
              "). This does not show that no difference or association exists; the data may be insufficient to detect one.")


def _g_size(g: float) -> str:
    a = abs(g)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def generate_claims(rec: ExecutionRecord) -> list[Claim]:
    b = Builder()
    X = "EXEC"
    if rec.sample_info:
        si = rec.sample_info
        ok_r = [r for r in rec.results if r.status == "ok"]
        n_duck, n_samp = sum(r.engine == "duckdb" for r in ok_r), sum(r.engine == "sample" for r in ok_r)
        if si.get("engine") == "duckdb" and n_duck and not n_samp:
            b.add("limitation", "data", [X], "FULL-DATA ENGINE: every statistic below was computed by DuckDB over all ", N(X, "sample_info.n_rows_total", si["n_rows_total"], "count"),
                  " rows of the file. A uniform random sample of ", N(X, "sample_info.n_rows_sampled", si["n_rows_sampled"], "count"),
                  " rows was used only for column typing, plan checks and the normality diagnostics.")
        elif si.get("engine") == "duckdb":
            b.add("limitation", "data", [X], "FULL-DATA ENGINE: the file has ", N(X, "sample_info.n_rows_total", si["n_rows_total"], "count"),
                  " rows. Operations with a SQL implementation used all of them; the others used a uniform random sample of ",
                  N(X, "sample_info.n_rows_sampled", si["n_rows_sampled"], "count"), " rows and say so in their warnings, so those results estimate but do not equal the full-file values.")
        else:
            b.add("limitation", "data", [X], "LARGE FILE: this analysis uses a uniform random sample of ", N(X, "sample_info.n_rows_sampled", si["n_rows_sampled"], "count"), " of ",
                  N(X, "sample_info.n_rows_total", si["n_rows_total"], "count"), " rows (sampling seed ", N(X, "sample_info.seed", si["seed"], "count"),
                  "). Every statistic below describes the sample and estimates, but does not equal, the value for the whole file.")
    b.add("observation", "data", [X], ("The diagnostic sample has " if rec.sample_info.get("engine") == "duckdb" else "The analysed sample has ") if rec.sample_info else "The dataset has ", N(X, "n_rows_source", rec.n_rows_source, "count"), " rows before cleaning and ",
          N(X, "n_rows_cleaned", rec.n_rows_cleaned, "count"), " rows after the declared cleaning rules.")
    for i, e in enumerate(rec.cleaning_effects):
        base = f"cleaning_effects[{i}]"
        if e.rule == "to_numeric" and e.n_non_missing_before is not None:
            b.add("observation", "cleaning", [X], f"Cleaning rule to_numeric on {lab(e.column)}: ", N(X, f"{base}.n_converted", e.n_converted, "count"),
                  " of ", N(X, f"{base}.n_non_missing_before", e.n_non_missing_before, "count"), " non-missing values were parsed; ",
                  N(X, f"{base}.n_failed_parse", e.n_failed_parse, "count"), " could not be parsed and are missing in the derived column.")
        elif e.rule == "drop_duplicates":
            b.add("observation", "cleaning", [X], "Cleaning rule drop_duplicates changed the row count from ", N(X, f"{base}.rows_before", e.rows_before, "count"),
                  " to ", N(X, f"{base}.rows_after", e.rows_after, "count"), ".")
        else:
            b.add("observation", "cleaning", [X], f"Cleaning rule {e.rule} on {lab(e.column)} changed ", N(X, f"{base}.n_converted", e.n_converted or 0, "count"), " values.")

    for r in rec.results:
        if r.status != "ok":
            continue
        rid, v, s = r.result_id, r.values, r.step_id
        if r.op == "describe":
            for i, row in enumerate(r.tables.get("summary", [])[:12]):
                t = f"tables.summary[{i}]"
                b.add("observation", s, [rid], f"{lab(row['column'])}: n = ", N(rid, f"{t}.count", row["count"], "count"), ", mean = ", N(rid, f"{t}.mean", row["mean"]),
                      ", SD = ", N(rid, f"{t}.std", row["std"]), ", median = ", N(rid, f"{t}.median", row["median"]), ", minimum = ", N(rid, f"{t}.min", row["min"]),
                      ", maximum = ", N(rid, f"{t}.max", row["max"]), "; missing values = ", N(rid, f"{t}.n_missing", row["n_missing"], "count"), ".")
        elif r.op == "value_counts":
            b.add("observation", s, [rid], f"{lab(r.params.get('column'))} has ", N(rid, "values.n_distinct", v["n_distinct"], "count"), " distinct values among ",
                  N(rid, "values.denominator", v["denominator"], "count"), " rows (", N(rid, "values.n_missing", v["n_missing"], "count"), " missing).")
            for i, row in enumerate(r.tables.get("counts", [])[:8]):
                t = f"tables.counts[{i}]"
                b.add("observation", s, [rid], f"{lab(row['value'])}: ", N(rid, f"{t}.count", row["count"], "count"), " rows (", N(rid, f"{t}.proportion", row["proportion"], "pct"),
                      " of the denominator).")
        elif r.op == "group_aggregate":
            b.add("observation", s, [rid], "There are ", N(rid, "values.n_groups_total", v["n_groups_total"], "count"), " groups; ", N(rid, "values.n_groups_shown", v["n_groups_shown"], "count"),
                  " are shown and ", N(rid, "values.n_groups_excluded_small", v["n_groups_excluded_small"], "count"), " were excluded for being smaller than the minimum group size.")
            gb = list(r.params.get("group_by", []))
            rows = r.tables.get("groups", [])
            for i, row in enumerate(rows[:10]):
                t = f"tables.groups[{i}]"
                label = " / ".join(str(row.get(g)) for g in gb)
                parts: list = [f"{lab(label)}: "]
                first = True
                for k, val in row.items():
                    if k in gb or val is None or isinstance(val, str):
                        continue
                    if not first:
                        parts.append(", ")
                    first = False
                    parts += [("n" if k == "n" else k) + " = ", N(rid, f"{t}.{k}", val, "count" if k in ("n", "count") else "float")]
                b.add("observation", s, [rid], *parts, ".")
            mean_rows = [(i, row) for i, row in enumerate(rows) if row.get("mean") is not None]
            if len(mean_rows) >= 2:
                hi = max(mean_rows, key=lambda t_: t_[1]["mean"])
                lo = min(mean_rows, key=lambda t_: t_[1]["mean"])
                lh = " / ".join(str(hi[1].get(g)) for g in gb)
                ll = " / ".join(str(lo[1].get(g)) for g in gb)
                b.add("observation", s, [rid], f"Among the groups shown, the highest mean is {lab(lh)} (", N(rid, f"tables.groups[{hi[0]}].mean", hi[1]["mean"]), ") and the lowest is ",
                      lab(ll), " (", N(rid, f"tables.groups[{lo[0]}].mean", lo[1]["mean"]), "). This is a descriptive ranking of observed means; no test of differences was run in this step.")
            ns = [row["n"] for row in rows if isinstance(row.get("n"), (int, float))]
            if ns and min(ns) < 10:
                i = next(i for i, row in enumerate(rows) if row.get("n") == min(ns))
                b.add("limitation", s, [rid], "Some groups are small (smallest n = ", N(rid, f"tables.groups[{i}].n", min(ns), "count"), "), so their means are unstable.")
        elif r.op == "correlation":
            x, y = lab(r.params["x"]), lab(r.params["y"])
            parts = [f"{v['method'].capitalize()} correlation between {x} and {y}: r = ", N(rid, "values.r", v["r"]), ", n = ", N(rid, "values.n", v["n"], "count")]
            if v.get("ci_low") is not None:
                parts += [", 95% CI ", N(rid, "values.ci_low", v["ci_low"]), " to ", N(rid, "values.ci_high", v["ci_high"])]
            parts += [", ", N(rid, "values.p_value", v["p_value"], "p"), "."]
            b.add("observation", s, [rid], *parts)
            band = r_band(v["r"])
            direction = "positive" if v["r"] > 0 else "negative"
            form = "linear" if v["method"] == "pearson" else "monotonic"
            b.add("interpretation", s, [rid], f"The data show a {band} {direction} {form} association between {x} and {y} (|r| = ", N(rid, "values.r", v["r"], absolute=True), ").")
            if "r_squared" in v:
                b.add("observation", s, [rid], "r-squared = ", N(rid, "values.r_squared", v["r_squared"]), ", the share of variance in one variable that is linearly associated with the other.")
            _sig(b, r, "association")
            b.add("limitation", s, [rid], "This is an association in observational data; it does not establish that either variable influences the other, and confounders are not controlled.")
        elif r.op == "ttest_welch":
            g1, g2, val = lab(v["group1"]), lab(v["group2"]), lab(r.params["value"])
            b.add("observation", s, [rid], f"Mean of {val} for {g1}: ", N(rid, "values.mean1", v["mean1"]), " (SD ", N(rid, "values.sd1", v["sd1"]), ", n = ", N(rid, "values.n1", v["n1"], "count"),
                  f"); for {g2}: ", N(rid, "values.mean2", v["mean2"]), " (SD ", N(rid, "values.sd2", v["sd2"]), ", n = ", N(rid, "values.n2", v["n2"], "count"), ").")
            b.add("observation", s, [rid], f"Difference in means ({g1} minus {g2}) = ", N(rid, "values.mean_diff", v["mean_diff"]), ", 95% CI ", N(rid, "values.ci_low", v["ci_low"]), " to ",
                  N(rid, "values.ci_high", v["ci_high"]), "; Welch t = ", N(rid, "values.t", v["t"]), " on ", N(rid, "values.df", v["df"]), " degrees of freedom, ",
                  N(rid, "values.p_value", v["p_value"], "p"), "; Hedges g = ", N(rid, "values.hedges_g", v["hedges_g"]), ".")
            _sig(b, r, "difference in means")
            b.add("interpretation", s, [rid], f"The standardised difference is {_g_size(v['hedges_g'])} by conventional thresholds (|g| = ", N(rid, "values.hedges_g", v["hedges_g"], absolute=True), ").")
            b.add("limitation", s, [rid], "The comparison describes observed groups; it does not show that group membership produces the difference.")
        elif r.op == "mann_whitney":
            g1, g2, val = lab(v["group1"]), lab(v["group2"]), lab(r.params["value"])
            b.add("observation", s, [rid], f"Median of {val} for {g1}: ", N(rid, "values.median1", v["median1"]), " (n = ", N(rid, "values.n1", v["n1"], "count"), f"); for {g2}: ",
                  N(rid, "values.median2", v["median2"]), " (n = ", N(rid, "values.n2", v["n2"], "count"), ").")
            b.add("observation", s, [rid], "Mann-Whitney U = ", N(rid, "values.u", v["u"]), ", ", N(rid, "values.p_value", v["p_value"], "p"), "; rank-biserial correlation = ",
                  N(rid, "values.rank_biserial", v["rank_biserial"]), "; probability that a random ", g1, " value exceeds a random ", g2, " value (ties count half) = ",
                  N(rid, "values.prob_superiority", v["prob_superiority"]), ".")
            _sig(b, r, "difference in distributions")
            b.add("limitation", s, [rid], "The test addresses whether one group tends to have larger values; it is a statement about medians only if the distribution shapes are similar.")
        elif r.op == "anova_oneway":
            val, grp = lab(r.params["value"]), lab(r.params["group"])
            for i, row in enumerate(r.tables.get("groups", [])[:12]):
                t = f"tables.groups[{i}]"
                b.add("observation", s, [rid], f"{val} in {grp} = {lab(row['group'])}: n = ", N(rid, f"{t}.n", row["n"], "count"), ", mean = ", N(rid, f"{t}.mean", row["mean"]),
                      ", SD = ", N(rid, f"{t}.sd", row["sd"]), ".")
            b.add("observation", s, [rid], "One-way ANOVA: F(", N(rid, "values.df_between", v["df_between"], "count"), ", ", N(rid, "values.df_within", v["df_within"], "count"), ") = ",
                  N(rid, "values.f", v["f"]), ", ", N(rid, "values.p_value", v["p_value"], "p"), "; eta-squared = ", N(rid, "values.eta_squared", v["eta_squared"]), ".")
            _sig(b, r, "difference among group means")
            b.add("interpretation", s, [rid], "Group membership is associated with ", N(rid, "values.eta_squared", v["eta_squared"], "pct"), " of the variance in the outcome in this sample (descriptive).")
            b.add("limitation", s, [rid], "ANOVA does not say which groups differ; no post-hoc comparisons were run.")
        elif r.op == "kruskal":
            val, grp = lab(r.params["value"]), lab(r.params["group"])
            for i, row in enumerate(r.tables.get("groups", [])[:12]):
                t = f"tables.groups[{i}]"
                b.add("observation", s, [rid], f"{val} in {grp} = {lab(row['group'])}: n = ", N(rid, f"{t}.n", row["n"], "count"), ", median = ", N(rid, f"{t}.median", row["median"]), ".")
            b.add("observation", s, [rid], "Kruskal-Wallis H(", N(rid, "values.df", v["df"], "count"), ") = ", N(rid, "values.h", v["h"]), ", ", N(rid, "values.p_value", v["p_value"], "p"),
                  "; epsilon-squared = ", N(rid, "values.epsilon_squared", v["epsilon_squared"]), ".")
            _sig(b, r, "difference among group distributions")
            b.add("limitation", s, [rid], "The test does not say which groups differ; no post-hoc comparisons were run.")
        elif r.op == "linear_regression":
            y = lab(r.params["y"])
            b.add("observation", s, [rid], f"Linear regression of {y} on ", N(rid, "values.k_predictors", v["k_predictors"], "count"), " predictor(s) (n = ", N(rid, "values.n", v["n"], "count"), "): R-squared = ",
                  N(rid, "values.r_squared", v["r_squared"]), ", adjusted R-squared = ", N(rid, "values.adj_r_squared", v["adj_r_squared"]), ", F = ",
                  N(rid, "values.f", v["f"]), ", ", N(rid, "values.f_p_value", v["f_p_value"], "p"), ".")
            for i, row in enumerate(r.tables.get("coefficients", [])):
                if row["term"] == "(intercept)":
                    continue
                t = f"tables.coefficients[{i}]"
                b.add("observation", s, [rid], f"Coefficient of {lab(row['term'])}: ", N(rid, f"{t}.coef", row["coef"]), " (SE ", N(rid, f"{t}.se", row["se"]), ", 95% CI [",
                      N(rid, f"{t}.ci_low", row["ci_low"]), ", ", N(rid, f"{t}.ci_high", row["ci_high"]), "], ", N(rid, f"{t}.p_value", row["p_value"], "p"), ").")
            b.add("limitation", s, [rid], "Coefficients describe association within this sample, holding the other listed predictors fixed; they are not causal effects and omitted variables are not controlled.")
        elif r.op == "chi2_independence":
            a, c_ = lab(r.params["a"]), lab(r.params["b"])
            b.add("observation", s, [rid], f"Chi-square test of independence between {a} and {c_}: chi-square(", N(rid, "values.df", v["df"], "count"), ") = ", N(rid, "values.chi2", v["chi2"]), " (n = ",
                  N(rid, "values.n", v["n"], "count"), "), ", N(rid, "values.p_value", v["p_value"], "p"), "; Cramer's V = ", N(rid, "values.cramers_v", v["cramers_v"]), ".")
            _sig(b, r, "association between the two categorical variables")
            if v.get("pct_cells_expected_lt5", 0) > 20 or v.get("expected_min", 5) < 1:
                b.add("limitation", s, [rid], N(rid, "values.pct_cells_expected_lt5", v["pct_cells_expected_lt5"] / 100, "pct"), " of cells fall below the conventional minimum expected count (see the validator note), so the chi-square approximation may be unreliable.")
            b.add("limitation", s, [rid], "The test detects association between categories; it does not show that one variable influences the other.")
        elif r.op == "outlier_count":
            col = lab(r.params["column"])
            b.add("observation", s, [rid], f"{v['method'].upper() if v['method']=='iqr' else 'Z-score'} rule on {col}: ", N(rid, "values.n_outliers", v["n_outliers"], "count"), " of ",
                  N(rid, "values.n", v["n"], "count"), " values (", N(rid, "values.proportion", v["proportion"], "pct"), ") are flagged.")
            b.add("limitation", s, [rid], "Flagged values are not removed and are not necessarily errors.")
        elif r.op == "chart" and r.chart is not None:
            b.add("observation", s, [rid], f"A {r.chart.kind} chart was generated from ", N(rid, "values.n_plotted", v["n_plotted"], "count"), " observations; it summarises the same data visually.")
        elif r.op == "sql_query":
            b.add("observation", s, [rid], "The read-only SQL query returned ", N(rid, "values.n_rows_returned", v["n_rows_returned"], "count"), " rows.")
        if r.op in ("correlation", "ttest_welch", "mann_whitney", "anova_oneway", "kruskal", "chi2_independence", "linear_regression") and (r.n_dropped_missing or 0) > 0:
            b.add("limitation", s, [rid], N(rid, "n_dropped_missing", r.n_dropped_missing, "count"), " of ", N(rid, "n_rows_after_filter", r.n_rows_after_filter, "count"),
                  " rows had a missing value in a required column and were excluded (complete-case analysis).")
    return b.claims
