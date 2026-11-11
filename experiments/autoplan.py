"""Rule-based plan generator (NOT an LLM, NOT an agent).

Purpose: produce realistic, *valid* analysis plans over real datasets so the validator can be evaluated on genuine
tool outputs without a language model. Rules are fixed; only column types/cardinalities from the profile are used.
It makes no claim about planning quality.
"""
from __future__ import annotations

from datapilot.planning.schemas import Plan
from datapilot.profiling import DatasetProfile


def auto_plan(profile: DatasetProfile) -> Plan | None:
    num = [c for c in profile.columns if c.inferred_type == "numeric" and c.n_unique > 5 and c.n_missing < profile.n_rows]
    cat = [c for c in profile.columns if c.inferred_type in ("categorical", "boolean") and 2 <= c.n_unique <= 12]
    binary = [c for c in cat if c.n_unique == 2]
    multi = [c for c in cat if 3 <= c.n_unique <= 12]
    steps: list[dict] = []

    def add(op, params, purpose):
        steps.append({"step_id": f"s{len(steps) + 1}", "purpose": purpose, "op": op, "params": params})

    if num:
        add("describe", {"columns": [c.name for c in num[:4]]}, "descriptive summary of numeric columns")
        add("outlier_count", {"column": num[0].name}, "IQR outlier count")
        add("chart", {"kind": "hist", "x": num[0].name}, "distribution chart")
    if len(num) >= 2:
        add("correlation", {"x": num[0].name, "y": num[1].name}, "pearson correlation")
        add("chart", {"kind": "scatter", "x": num[0].name, "y": num[1].name}, "scatter chart")
    if cat:
        add("value_counts", {"column": cat[0].name}, "frequency table")
    if num and cat:
        add("group_aggregate", {"group_by": [cat[0].name], "target": num[0].name, "aggs": ["count", "mean", "std"]}, "group summary")
    if num and binary:
        add("ttest_welch", {"value": num[0].name, "group": binary[0].name}, "welch t-test")
        add("mann_whitney", {"value": num[0].name, "group": binary[0].name}, "mann-whitney")
    if num and multi:
        add("anova_oneway", {"value": num[0].name, "group": multi[0].name}, "one-way anova")
        add("kruskal", {"value": num[0].name, "group": multi[0].name}, "kruskal-wallis")
    if len(cat) >= 2:
        add("chi2_independence", {"a": cat[0].name, "b": cat[1].name}, "chi-square independence")
    if not steps:
        return None
    return Plan.model_validate({"status": "ready", "analysis_type": "mixed", "question_restatement": "rule-based coverage plan (evaluation only)", "steps": steps})
