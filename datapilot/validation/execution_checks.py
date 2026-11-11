"""Layer A: execution success, output schema, finite-value policy, ranges, count plausibility."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..planning.schemas import Plan
from ..tools.registry import REGISTRY
from ..tools.results import ExecutionRecord, StepResult
from .findings import Finding

_UNIT_INTERVAL = {"p_value", "proportion", "cramers_v", "eta_squared", "epsilon_squared", "prob_superiority", "fisher_p",
                  "r_squared", "pct_missing"}
_SIGNED_UNIT = {"r", "rank_biserial", "ci_low_r"}
_NONNEG_COUNTS = {"n", "n1", "n2", "n_total", "n_plotted", "n_outliers", "n_distinct", "denominator", "n_missing",
                  "k_groups", "n_groups_total", "n_groups_shown", "n_rows_returned"}


def _leaf_floats(o: Any, path: str = ""):
    if isinstance(o, bool) or o is None:
        return
    if isinstance(o, (int, float)):
        yield path, float(o)
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _leaf_floats(v, f"{path}.{k}" if path else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaf_floats(v, f"{path}[{i}]")


def check_execution(plan: Plan, rec: ExecutionRecord, out_dir: Path | None = None) -> list[Finding]:
    F: list[Finding] = []
    if rec.status in ("timeout", "error"):
        F.append(Finding(layer="A", check="execution_status", severity="FAIL",
                         message=f"execution ended with status {rec.status}: {rec.error or 'see step errors'}"))
    elif rec.status == "partial":
        F.append(Finding(layer="A", check="execution_status", severity="WARN",
                         message="some steps failed; only successful steps can support claims"))
    else:
        F.append(Finding(layer="A", check="execution_status", severity="PASS", message="all steps executed"))

    by_step = {r.step_id: r for r in rec.results}
    ids = [r.result_id for r in rec.results]
    if len(set(ids)) != len(ids):
        F.append(Finding(layer="A", check="unique_result_ids", severity="FAIL", message="duplicate result ids"))
    for eff in rec.cleaning_effects:
        ok = eff.rows_after <= eff.rows_before and (eff.n_converted is None or eff.n_non_missing_before is None
                                                    or eff.n_converted <= max(eff.n_non_missing_before, 0) + 0 or eff.rule != "to_numeric")
        if not ok:
            F.append(Finding(layer="A", check="cleaning_effect_consistent", severity="FAIL",
                             message=f"inconsistent cleaning effect for rule {eff.rule}", evidence=eff.model_dump()))
    for step in plan.steps:
        r = by_step.get(step.step_id)
        if r is None:
            F.append(Finding(layer="A", check="result_present", severity="FAIL",
                             message=f"no result recorded for step {step.step_id} ({step.op})"))
            continue
        F.extend(_check_result(step, r, rec, out_dir))
    for sid in by_step:
        if sid not in {s.step_id for s in plan.steps}:
            F.append(Finding(layer="A", check="unplanned_result", severity="FAIL", result_id=by_step[sid].result_id,
                             message=f"result for step {sid} which is not in the plan"))
    return F


def _check_result(step, r: StepResult, rec: ExecutionRecord, out_dir: Path | None) -> list[Finding]:
    F: list[Finding] = []
    rid = r.result_id
    if r.status != "ok":
        msg = (r.error or {}).get("message", "unknown error")
        return [Finding(layer="A", check="step_executed", severity="FAIL", result_id=rid,
                        message=f"step {r.step_id} ({r.op}) failed: {msg}", evidence={"error": r.error})]
    problems: list[str] = []
    spec = REGISTRY.get(r.op)
    if spec is None or r.op != step.op:
        problems.append(f"result op {r.op!r} differs from planned op {step.op!r} or is not allowlisted")
    if r.params != step.params:
        problems.append("result parameters differ from the planned parameters")
    if spec:
        missing = [k for k in spec.expected_values if k not in r.values]
        if missing:
            problems.append(f"missing expected values {missing}")
        miss_t = [k for k in spec.expected_tables if k not in r.tables]
        if miss_t:
            problems.append(f"missing expected tables {miss_t}")
    for path, v in list(_leaf_floats(r.values)) + list(_leaf_floats(r.tables)):
        if not math.isfinite(v):
            problems.append(f"non-finite value at {path}")
    for k, v in r.values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if k in _UNIT_INTERVAL and not (0 <= v <= 1):
            problems.append(f"{k}={v} outside [0,1]")
        if k in _SIGNED_UNIT and not (-1 <= v <= 1):
            problems.append(f"{k}={v} outside [-1,1]")
        if k in _NONNEG_COUNTS and (v < 0 or float(v) != int(v)):
            problems.append(f"count {k}={v} is negative or non-integer")
    v = r.values
    if all(k in v for k in ("ci_low", "ci_high")) and v["ci_low"] is not None:
        est = v.get("r", v.get("mean_diff"))
        if est is not None and not (v["ci_low"] - 1e-9 <= est <= v["ci_high"] + 1e-9):
            problems.append("point estimate lies outside its confidence interval")
    for k in ("df", "df_between", "df_within"):
        if k in v and v[k] is not None and v[k] <= 0:
            problems.append(f"{k} must be positive")
    expected_in = (rec.sample_info or {}).get("n_rows_total", rec.n_rows_cleaned) if r.engine == "duckdb" else rec.n_rows_cleaned
    if r.n_rows_input != expected_in:
        problems.append(f"n_rows_input={r.n_rows_input} but the dataset has {expected_in} rows")
    if r.op != "sql_query":
        if r.n_rows_after_filter > r.n_rows_input:
            problems.append("rows after filtering exceed input rows")
        if r.n_used is not None and r.n_used + (r.n_dropped_missing or 0) > r.n_rows_after_filter:
            problems.append("n_used + dropped-missing exceeds rows available after filtering")
        if r.n_used is not None and r.n_used <= 0:
            problems.append("no observations were used")
    if r.chart is not None:
        ch, pp = r.chart, step.params
        if ch.kind != pp.get("kind"):
            problems.append(f"chart kind {ch.kind!r} differs from the planned kind {pp.get('kind')!r}")
        exp_x = pp.get("x") or ""
        exp_y = {"hist": "Count", "bar": "Count" if not pp.get("y") else f"{pp.get('agg', 'count')} of {pp.get('y')}",
                 "scatter": pp.get("y"), "box": pp.get("y")}.get(pp.get("kind"))
        if (ch.x_label or "") != exp_x:
            problems.append(f"chart x label {ch.x_label!r} does not match the planned column {exp_x!r}")
        if exp_y is not None and (ch.y_label or "") != exp_y:
            problems.append(f"chart y label {ch.y_label!r} does not match the expected {exp_y!r}")
    if r.chart is not None and out_dir is not None:
        p = out_dir / (r.chart.path or "")
        if not r.chart.path or not p.is_file() or p.stat().st_size < 1000 or p.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            problems.append("chart image file is missing or not a valid PNG")
    if problems:
        F.append(Finding(layer="A", check="output_schema", severity="FAIL", result_id=rid,
                         message=f"step {r.step_id} ({r.op}): " + "; ".join(problems[:6]), evidence={"problems": problems}))
    else:
        F.append(Finding(layer="A", check="output_schema", severity="PASS", result_id=rid,
                         message=f"step {r.step_id} ({r.op}): expected fields present, values finite and in range, counts plausible"))
    return F
