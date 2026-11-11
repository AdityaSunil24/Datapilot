"""Layer C: statistical-method suitability for the supported subset of operations.

Checks are re-derived from the cleaned data and the stored result - they do not trust the planner's
choice of method. Every rule below is a documented heuristic with an explicit threshold; a WARN means
"the conclusion is weaker than the p-value alone suggests", a FAIL means "the method does not fit the
variables". Assumptions that cannot be verified from data (independence, linearity) are reported as
such, never as satisfied.
"""
from __future__ import annotations

import pandas as pd

from ..planning.schemas import Plan
from ..tools.results import ExecutionRecord, StepResult
from .findings import Finding

ALPHA = 0.05  # documented significance threshold used throughout validation and reporting
LOW_CARD = 5  # numeric columns with <= this many distinct values are treated as ordinal/discrete
MIN_GROUP_WARN = 10
MAX_DROPPED_FRAC = 0.20
CONTINUOUS_AS_GROUP = 20  # numeric 'group' column with more distinct values than this is not a grouping variable

INFERENTIAL = {"correlation", "ttest_welch", "mann_whitney", "anova_oneway", "kruskal", "chi2_independence", "linear_regression"}

# effect-size floors below which a significant p-value is practically negligible (Cohen-style conventions)
_NEGLIGIBLE = {"r_squared": 0.02, "hedges_g": 0.2, "r": 0.1, "eta_squared": 0.01, "epsilon_squared": 0.01, "cramers_v": 0.1,
               "rank_biserial": 0.1}


def holm_adjust(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1), returned in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def _nunique(cleaned: pd.DataFrame, col: str) -> int:
    return int(cleaned[col].nunique(dropna=True))


def _is_numeric(cleaned: pd.DataFrame, col: str) -> bool:
    return pd.api.types.is_numeric_dtype(cleaned[col]) and not pd.api.types.is_bool_dtype(cleaned[col])


def _asm(r: StepResult, name_prefix: str):
    return [a for a in r.assumptions if a.name.startswith(name_prefix)]


def _step_checks(step, r: StepResult, cleaned: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (fail_reasons, warn_reasons) for one inferential step."""
    fails: list[str] = []
    warns: list[str] = []
    p, v, op = step.params, r.values, r.op

    # ---- variable-type suitability, from the cleaned data itself
    def need_numeric(col: str, role: str):
        if col not in cleaned.columns:
            fails.append(f"{role} column {col!r} is absent from the cleaned data")
        elif not _is_numeric(cleaned, col):
            fails.append(f"{role} column {col!r} is not numeric in the cleaned data (dtype {cleaned[col].dtype})")

    def need_group(col: str):
        if col not in cleaned.columns:
            fails.append(f"group column {col!r} is absent from the cleaned data")
            return
        nu = _nunique(cleaned, col)
        if _is_numeric(cleaned, col) and nu > CONTINUOUS_AS_GROUP:
            fails.append(f"group column {col!r} is numeric with {nu} distinct values; it looks continuous, not categorical")

    if op in ("ttest_welch", "mann_whitney", "anova_oneway", "kruskal"):
        need_numeric(p["value"], "value")
        need_group(p["group"])
    elif op == "linear_regression":
        need_numeric(p["y"], "outcome")
        for c in p["x"]:
            need_numeric(c, "predictor")
    elif op == "correlation":
        need_numeric(p["x"], "x")
        need_numeric(p["y"], "y")
    elif op == "chi2_independence":
        for k in ("a", "b"):
            col = p[k]
            if col in cleaned.columns and _is_numeric(cleaned, col) and _nunique(cleaned, col) > CONTINUOUS_AS_GROUP:
                fails.append(f"chi-square variable {col!r} is numeric with {_nunique(cleaned, col)} distinct values; continuous data should not be cross-tabulated")
    if fails:
        return fails, warns

    # ---- discrete/ordinal outcome with a mean-based method
    if op == "ttest_welch" and _nunique(cleaned, p["value"]) <= LOW_CARD:
        warns.append(f"outcome {p['value']!r} has only {_nunique(cleaned, p['value'])} distinct values; a mean-difference t-test on ordinal/binary data is questionable (consider mann_whitney or chi2_independence)")
    if op == "anova_oneway" and _nunique(cleaned, p["value"]) <= LOW_CARD:
        warns.append(f"outcome {p['value']!r} has only {_nunique(cleaned, p['value'])} distinct values; ANOVA on ordinal/binary data is questionable (consider kruskal)")
    if op == "correlation" and v.get("method") == "pearson":
        for k in ("x", "y"):
            if _nunique(cleaned, p[k]) <= LOW_CARD:
                warns.append(f"{p[k]!r} has <= {LOW_CARD} distinct values; Pearson r on ordinal/binary data is questionable (consider spearman)")

    if op == "linear_regression":
        k = v["k_predictors"]
        if v["n"] < max(10 * k, 20):
            warns.append(f"n={v['n']} is small for {k} predictor(s) (rule of thumb: >= 10 observations per predictor and >= 20); coefficients are unstable")
        if v["max_vif"] > 10:
            warns.append(f"max VIF {v['max_vif']:.3g} > 10: predictors are strongly collinear; individual coefficients are unreliable")
        for a in r.assumptions:
            if a.name == "homoscedasticity" and a.status == "violated":
                warns.append(f"heteroscedastic residuals ({a.detail}); the classical standard errors and p-values are unreliable")
            if a.name == "residual_normality" and a.status == "violated" and v["n"] < 200:
                warns.append("residuals are non-normal with n < 200; coefficient p-values/CIs are approximate")
        if _nunique(cleaned, p["y"]) <= LOW_CARD:
            warns.append(f"outcome {p['y']!r} has only {_nunique(cleaned, p['y'])} distinct values; linear regression on a binary/ordinal outcome is questionable")
        if v["n"] <= k + 1:
            fails.append("too few observations for the number of predictors")

    # ---- sample sizes
    sizes: list[int] = []
    if op in ("ttest_welch", "mann_whitney"):
        sizes = [v["n1"], v["n2"]]
    elif op in ("anova_oneway", "kruskal"):
        sizes = [g["n"] for g in r.tables.get("groups", [])]
    elif op in ("correlation", "linear_regression"):
        sizes = [v["n"]]
    if sizes and min(sizes) < MIN_GROUP_WARN:
        warns.append(f"smallest sample is n={min(sizes)} (< {MIN_GROUP_WARN}); estimates and p-values are unstable")

    # ---- assumption results reported by the tool
    if op == "ttest_welch":
        viol = [a for a in r.assumptions if a.name.startswith("normality_") and a.status == "violated"]
        if viol and min(sizes) < 30:
            warns.append("normality is rejected in a group with n < 30; the Welch t-test is not robust here (consider mann_whitney)")
    if op == "anova_oneway":
        hv = [a for a in r.assumptions if a.name == "homogeneity_of_variance" and a.status == "violated"]
        if hv:
            sizes_ = [g["n"] for g in r.tables.get("groups", [])]
            unbalanced = (max(sizes_) / max(min(sizes_), 1)) > 1.5 if sizes_ else False
            warns.append("variances differ across groups (Levene)" + ("; group sizes are unbalanced so the classical F-test is unreliable" if unbalanced else "") + " - consider kruskal or interpret with caution")
        nv = [a for a in r.assumptions if a.name.startswith("normality_") and a.status == "violated"]
        if nv and min(sizes) < 30:
            warns.append("normality is rejected in a group with n < 30 (consider kruskal)")
    if op == "correlation" and v.get("method") == "pearson":
        nv = [a for a in r.assumptions if a.name.startswith("normality_") and a.status == "violated"]
        if nv:
            warns.append("normality is rejected for a variable (n < 200); the Pearson p-value/CI are approximate - check spearman")
        inf = [a for a in r.assumptions if a.name == "influential_points"]
        if inf and inf[0].evidence.get("n_abs_z_gt_3", 0) > 0:
            warns.append(f"{inf[0].evidence['n_abs_z_gt_3']} pair(s) with |z| > 3 may influence Pearson r")
    if op == "chi2_independence":
        ex = [a for a in r.assumptions if a.name == "expected_counts" and a.status == "violated"]
        if ex:
            warns.append("expected-count rule violated (>20% of cells < 5 or a cell < 1); the chi-square approximation is unreliable" + ("; use the reported Fisher exact p for this 2x2 table" if "fisher_p" in v else ""))

    # ---- missing-data impact (complete-case analysis)
    avail = r.n_rows_after_filter or 0
    if avail and r.n_dropped_missing is not None and r.n_dropped_missing / avail > MAX_DROPPED_FRAC:
        warns.append(f"{r.n_dropped_missing} of {avail} rows ({100 * r.n_dropped_missing / avail:.1f}%) were dropped as missing; complete-case results may be biased (missingness mechanism is not testable here)")

    # ---- p-value / CI consistency (t-test: exact equivalence)
    if op == "ttest_welch" and v.get("ci_low") is not None:
        excl = not (v["ci_low"] <= 0 <= v["ci_high"])
        if excl != (v["p_value"] < ALPHA) and abs(v["p_value"] - ALPHA) > 1e-6:
            fails.append("p-value and 95% CI disagree about significance at alpha=0.05 (they are equivalent for the Welch t-test)")
    return fails, warns


def check_input_plausibility(plan: Plan, rec: ExecutionRecord, cleaned: pd.DataFrame) -> list[Finding]:
    """WARN when a step reads a numeric column that holds an isolated extreme value (possible data error or genuine extreme)."""
    from ..profiling import isolated_extremes
    F: list[Finding] = []
    seen: set[str] = set()
    by_step = {r.step_id: r for r in rec.results}
    for step in plan.steps:
        r = by_step.get(step.step_id)
        if r is None or r.status != "ok" or step.op in ("sql_query",):
            continue
        cols: list = []
        for v in step.params.values():
            cols += v if isinstance(v, list) else [v]
        for c in cols:
            if isinstance(c, str) and c in cleaned.columns and c not in seen and pd.api.types.is_numeric_dtype(cleaned[c]):
                ex = isolated_extremes(cleaned[c])
                if ex:
                    seen.add(c)
                    side, val, other = ex[0]
                    F.append(Finding(layer="C", check="input_plausibility", severity="WARN", result_id=r.result_id,
                                     message=f"step {step.step_id}: column {c!r} has an isolated {side} value {val:g} (next value {other:g}); "
                                             "it may be a data error or a genuine extreme and can dominate means and rankings",
                                     evidence={"column": c, "value": val, "nearest_other": other}))
    return F


def check_statistics(plan: Plan, rec: ExecutionRecord, cleaned: pd.DataFrame) -> list[Finding]:
    F: list[Finding] = check_input_plausibility(plan, rec, cleaned)
    by_step = {r.step_id: r for r in rec.results}
    inferential: list[StepResult] = []
    for step in plan.steps:
        r = by_step.get(step.step_id)
        if r is None or r.status != "ok" or r.op not in INFERENTIAL:
            continue
        inferential.append(r)
        try:
            fails, warns = _step_checks(step, r, cleaned)
        except (KeyError, TypeError) as e:  # a missing field is a Layer A problem; surface, never pass silently
            F.append(Finding(layer="C", check="method_suitability", severity="WARN", result_id=r.result_id,
                             message=f"step {r.step_id} ({r.op}): suitability could not be assessed ({type(e).__name__}: {e})"))
            continue
        if fails:
            F.append(Finding(layer="C", check="method_suitability", severity="FAIL", result_id=r.result_id,
                             message=f"step {r.step_id} ({r.op}) is not suitable for these variables: " + "; ".join(fails),
                             evidence={"reasons": fails}))
        elif warns:
            F.append(Finding(layer="C", check="method_suitability", severity="WARN", result_id=r.result_id,
                             message=f"step {r.step_id} ({r.op}): " + "; ".join(warns), evidence={"reasons": warns}))
        else:
            F.append(Finding(layer="C", check="method_suitability", severity="PASS", result_id=r.result_id,
                             message=f"step {r.step_id} ({r.op}): variable types, sample sizes and checkable assumptions are compatible with the method"))
        unchecked = [a.name for a in r.assumptions if a.status == "not_checked"]
        if unchecked:
            F.append(Finding(layer="C", check="unverifiable_assumptions", severity="INFO", result_id=r.result_id,
                             message=f"step {r.step_id}: assumptions that could not be verified from the data: {', '.join(unchecked)}"))
        # practical significance
        pv = r.values.get("p_value", r.values.get("f_p_value"))
        if pv is not None and pv < ALPHA:
            for k, floor in _NEGLIGIBLE.items():
                if k in r.values and r.values[k] is not None and abs(r.values[k]) < floor:
                    F.append(Finding(layer="C", check="practical_significance", severity="WARN", result_id=r.result_id,
                                     message=f"step {r.step_id}: p={pv:.3g} < {ALPHA} but |{k}|={abs(r.values[k]):.3g} is below the conventional {floor} threshold; the effect is statistically detectable but negligible in size"))
    if len(inferential) > 1:
        m = len(inferential)
        pv = [(r.step_id, r.values.get("p_value", r.values.get("f_p_value"))) for r in inferential]
        pv = [(sid, p) for sid, p in pv if isinstance(p, (int, float))]
        holm = holm_adjust([p for _, p in pv])
        lost = [sid for (sid, p), a in zip(pv, holm) if p < ALPHA <= a]
        msg = (f"{m} inferential tests were run with no multiplicity correction in the analysis; Holm-adjusted p-values: "
               + ", ".join(f"{sid}: {p:.3g} -> {a:.3g}" for (sid, p), a in zip(pv, holm)))
        if lost:
            msg += f". Step(s) {', '.join(lost)} are significant unadjusted but NOT after Holm correction"
        F.append(Finding(layer="C", check="multiplicity", severity="WARN", message=msg,
                         evidence={"n_tests": m, "bonferroni_alpha": ALPHA / m,
                                   "holm_adjusted": {sid: a for (sid, _), a in zip(pv, holm)}, "lose_significance": lost}))
    return F
