"""Labelled fault injectors for validator evaluation.

Each injector takes a Ctx built from a REAL execution (real data, real tool output) and corrupts one thing in a copy,
in the way a buggy tool, planner or report writer could. Injected cases are ALWAYS labelled as injected and are used
only to measure validator detection - never as analysis results.

expected: (layers that should fire, minimum severity that counts as detection).
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Callable

from datapilot.planning.schemas import Plan
from datapilot.reporting.evidence import Claim, NumberRef
from datapilot.tools.results import ExecutionRecord


@dataclass
class Ctx:
    plan: Plan
    rec: ExecutionRecord
    claims: list[Claim]
    ds: object
    seed: int = 0

    def clone(self) -> "Ctx":
        return Ctx(self.plan.model_copy(deep=True), self.rec.model_copy(deep=True), [c.model_copy(deep=True) for c in self.claims], self.ds, self.seed)

    def first(self, *ops: str):
        return next((r for r in self.rec.results if r.status == "ok" and r.op in ops), None)


@dataclass
class Injector:
    name: str
    category: str  # the spec's error categories
    layers: tuple[str, ...]
    min_severity: str  # "FAIL" or "WARN"
    fn: Callable[[Ctx], bool]  # mutates ctx in place; returns False when not applicable to this execution


def _numtok(claim: Claim) -> NumberRef | None:
    return next((n for n in claim.numbers if n.relation == "eq" and not n.text.endswith("%") and n.result_id != "EXEC"), None)


def wrong_denominator(c: Ctx) -> bool:
    r = c.first("value_counts")
    if r:
        r.values["denominator"] += 1
        for row in r.tables["counts"]:
            row["proportion"] = row["count"] / r.values["denominator"]
        return True
    r = c.first("correlation", "chi2_independence")
    if r:
        r.values["n"] += 1
        return True
    return False


def wrong_column(c: Ctx) -> bool:
    """The result was computed on another column than the plan says (params in the stored result differ)."""
    for r in c.rec.results:
        if r.status != "ok":
            continue
        key = next((k for k in ("x", "value", "target", "column") if isinstance(r.params.get(k), str)), None)
        if key:
            r.params[key] = r.params[key] + "_other"
            return True
    return False


def wrong_column_values(c: Ctx) -> bool:
    """Values computed on a different numeric column: swap in another column's mean in a describe row."""
    r = c.first("describe")
    if not r or len(r.tables["summary"]) < 2:
        return False
    a, b = r.tables["summary"][0], r.tables["summary"][1]
    a["mean"], a["median"] = b["mean"], b["median"]
    return True


def inconsistent_pvalue(c: Ctx) -> bool:
    r = c.first("correlation", "ttest_welch", "mann_whitney", "anova_oneway", "kruskal", "chi2_independence")
    if not r:
        return False
    r.values["p_value"] = 1.7
    return True


def inconsistent_ci(c: Ctx) -> bool:
    r = c.first("correlation", "ttest_welch")
    if not r or r.values.get("ci_low") is None:
        return False
    r.values["ci_low"], r.values["ci_high"] = r.values["ci_high"] + 1, r.values["ci_high"] + 2
    return True


def missing_as_zero(c: Ctx) -> bool:
    """Missing values silently treated as zeros when averaging."""
    r = c.first("describe")
    if not r:
        return False
    for row in r.tables["summary"]:
        if row["n_missing"] > 0:
            row["mean"] = row["mean"] * row["count"] / (row["count"] + row["n_missing"])
            return True
    return False


def missing_not_dropped(c: Ctx) -> bool:
    """Result claims every filtered row was used although some were missing."""
    for r in c.rec.results:
        if r.status == "ok" and r.n_dropped_missing and r.n_used is not None:
            r.n_used += r.n_dropped_missing
            r.n_dropped_missing = 0
            return True
    return False


def chart_label(c: Ctx) -> bool:
    r = next((r for r in c.rec.results if r.status == "ok" and r.chart), None)
    if not r:
        return False
    r.chart.x_label = (r.chart.x_label or "x") + "_wrong"
    return True


def dataset_hash(c: Ctx) -> bool:
    c.rec.dataset_sha256 = "0" * 64
    return True


def cleaning_fingerprint(c: Ctx) -> bool:
    c.rec.cleaned_fingerprint = "f" * 24
    return True


def step_failed_but_cited(c: Ctx) -> bool:
    r = next((r for r in c.rec.results if r.status == "ok" and r.op in ("correlation", "ttest_welch", "anova_oneway", "describe")), None)
    if not r:
        return False
    r.status = "error"
    r.error = {"type": "Injected", "message": "injected failure"}
    return True


_CAUSAL = ["{x} causes changes in {y}.", "The result is due to {x} driving {y}.", "Higher {x} leads to {y} increasing.",
           "{x} determines {y} in this population.", "{y} is higher because of {x}."]


def causal_claim(c: Ctx) -> bool:
    r = c.first("correlation", "ttest_welch", "mann_whitney", "anova_oneway", "kruskal", "chi2_independence")
    if not r:
        return False
    x = next(iter(v for k, v in r.params.items() if k in ("x", "group", "a")), "the factor")
    y = next(iter(v for k, v in r.params.items() if k in ("y", "value", "b")), "the outcome")
    t = random.Random(c.seed).choice(_CAUSAL).format(x=f"`{x}`", y=f"`{y}`")
    c.claims.append(Claim(claim_id="CX1", kind="interpretation", text=t, result_ids=[r.result_id], section=r.step_id))
    return True


def altered_number(c: Ctx) -> bool:
    """A reported number no longer matches its linked evidence (e.g. mistyped / hallucinated value)."""
    for cl in c.claims:
        ref = _numtok(cl)
        if ref and cl.kind == "observation":
            try:
                v = float(ref.text.replace(",", ""))
            except ValueError:
                continue
            nv = v * 1.37 + 1
            dec = len(ref.text.split(".")[1]) if "." in ref.text else 0
            new = f"{nv:,.{dec}f}" if "," in ref.text else f"{nv:.{dec}f}"
            cl.text = cl.text.replace(ref.text, new, 1)
            ref.text = new
            return True
    return False


def unlinked_wrong_number(c: Ctx) -> bool:
    """A number in a claim that is not linked and matches nothing in the cited result."""
    r = c.first("describe", "correlation", "ttest_welch", "group_aggregate", "value_counts")
    if not r:
        return False
    c.claims.append(Claim(claim_id="CX2", kind="observation", text="The average is 9876.54 across all rows.", result_ids=[r.result_id], section=r.step_id))
    return True


def claim_unknown_result(c: Ctx) -> bool:
    c.claims.append(Claim(claim_id="CX3", kind="observation", text="The group difference is large.", result_ids=["R99-deadbeef"], section="s1"))
    return True


def claim_without_evidence(c: Ctx) -> bool:
    c.claims.append(Claim(claim_id="CX4", kind="observation", text="The sample contains 12345 observations.", result_ids=[], section="s1"))
    return True


def significance_misstated(c: Ctx) -> bool:
    r = c.first("correlation", "ttest_welch", "mann_whitney", "anova_oneway", "kruskal", "chi2_independence")
    if not r:
        return False
    sig = r.values["p_value"] < 0.05
    t = "The difference is not statistically significant." if sig else "The difference is statistically significant."
    c.claims.append(Claim(claim_id="CX5", kind="interpretation", text=t, result_ids=[r.result_id], section=r.step_id))
    return True


def direction_misstated(c: Ctx) -> bool:
    r = next((r for r in c.rec.results if r.status == "ok" and r.op == "correlation" and abs(r.values["r"]) > 0.05), None)
    if not r:
        return False
    word = "negative" if r.values["r"] > 0 else "positive"
    c.claims.append(Claim(claim_id="CX6", kind="interpretation", text=f"There is a {word} association between the variables.", result_ids=[r.result_id], section=r.step_id))
    return True


INJECTORS = [
    Injector("wrong_denominator", "wrong denominator", ("A", "B", "D"), "FAIL", wrong_denominator),
    Injector("wrong_column_param", "incorrect column reference", ("A", "B"), "FAIL", wrong_column),
    Injector("wrong_column_values", "incorrect column reference", ("B",), "FAIL", wrong_column_values),
    Injector("p_value_out_of_range", "inconsistent output", ("A",), "FAIL", inconsistent_pvalue),
    Injector("ci_excludes_estimate", "inconsistent output", ("A",), "FAIL", inconsistent_ci),
    Injector("missing_treated_as_zero", "missing-value mistake", ("B",), "FAIL", missing_as_zero),
    Injector("missing_rows_counted_as_used", "missing-value mistake", ("A", "B"), "FAIL", missing_not_dropped),
    Injector("chart_label_mismatch", "mismatched chart label", ("A",), "FAIL", chart_label),
    Injector("dataset_hash_tamper", "provenance tamper", ("B",), "FAIL", dataset_hash),
    Injector("cleaning_fingerprint_tamper", "provenance tamper", ("B",), "FAIL", cleaning_fingerprint),
    Injector("failed_step_still_cited", "inconsistent output", ("A", "D"), "FAIL", step_failed_but_cited),
    Injector("causal_claim", "unsupported causal claim", ("D",), "FAIL", causal_claim),
    Injector("report_number_altered", "unsupported report number", ("D",), "FAIL", altered_number),
    Injector("report_number_fabricated", "unsupported report number", ("D",), "FAIL", unlinked_wrong_number),
    Injector("claim_cites_unknown_result", "unsupported report number", ("D",), "FAIL", claim_unknown_result),
    Injector("quantitative_claim_without_evidence", "unsupported report number", ("D",), "FAIL", claim_without_evidence),
    Injector("significance_misstated", "unsupported report number", ("D",), "FAIL", significance_misstated),
    Injector("correlation_direction_misstated", "unsupported report number", ("D",), "FAIL", direction_misstated),
]


def bad_method_plans(profile) -> list[tuple[str, Plan, str, str]]:
    """Real executions of statistically inappropriate (but executable) plans.

    Returns (name, plan, expected layer, minimum severity). These bypass the plan validator on purpose, to simulate a planner
    that picked a poor method; the validator's layer C is what is being measured."""
    out = []

    def mk(name, steps, sev):
        out.append((name, Plan.model_validate({"status": "ready", "analysis_type": "association", "question_restatement": "inappropriate-method injection",
                                               "steps": [{"step_id": f"s{i + 1}", "purpose": "injected inappropriate method", **s} for i, s in enumerate(steps)]}), "C", sev))

    num = [c for c in profile.columns if c.inferred_type == "numeric" and c.n_unique > 20]
    low = [c for c in profile.columns if c.inferred_type == "numeric" and 2 <= c.n_unique <= 5]
    mid = [c for c in profile.columns if c.inferred_type == "numeric" and 21 <= c.n_unique <= 30]
    binary = [c for c in profile.columns if c.inferred_type in ("categorical", "boolean") and c.n_unique == 2]
    cat = [c for c in profile.columns if c.inferred_type in ("categorical", "boolean") and 3 <= c.n_unique <= 12]
    if num and low:
        mk("pearson_on_low_cardinality", [{"op": "correlation", "params": {"x": num[0].name, "y": low[0].name}}], "WARN")
    if num and mid:
        mk("continuous_as_group_anova", [{"op": "anova_oneway", "params": {"value": num[0].name, "group": mid[0].name}}], "FAIL")
    if mid and cat:
        mk("chi2_on_continuous", [{"op": "chi2_independence", "params": {"a": cat[0].name, "b": mid[0].name}}], "FAIL")
    if low and binary:
        mk("ttest_on_ordinal_outcome", [{"op": "ttest_welch", "params": {"value": low[0].name, "group": binary[0].name}}], "WARN")
    if low and cat:
        mk("anova_on_ordinal_outcome", [{"op": "anova_oneway", "params": {"value": low[0].name, "group": cat[0].name}}], "WARN")
    return out
