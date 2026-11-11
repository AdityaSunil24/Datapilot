"""Pre-execution plan validation: schema, allowlist, columns, types, parameters, SQL."""
from __future__ import annotations

import difflib
from typing import Literal

from pydantic import BaseModel, ValidationError

from ..cleaning import NormalizeText, ParseDate, ReplaceWithNA, ToNumeric, default_output_name
from ..config import Limits
from ..profiling import DatasetProfile
from ..tools.registry import REGISTRY
from ..tools.sql_tools import SqlRejected, unknown_columns, validate_select
from .schemas import Plan


class PlanIssue(BaseModel):
    code: str
    message: str
    step_id: str | None = None
    severity: Literal["error", "warn"] = "error"


def _suggest(name: str, cols) -> str:
    m = difflib.get_close_matches(name, list(cols), n=3, cutoff=0.6)
    return f" Did you mean {m}?" if m else ""


def _schema_with_cleaning(plan: Plan, profile: DatasetProfile, issues: list[PlanIssue]) -> dict[str, tuple[str, int | None]]:
    """name -> (type, n_unique|None) after the declared cleaning rules."""
    schema: dict[str, tuple[str, int | None]] = {c.name: (c.inferred_type, c.n_unique) for c in profile.columns}
    for r in plan.cleaning:
        col = getattr(r, "column", None)
        if col is not None and col not in schema:
            issues.append(PlanIssue(code="UNKNOWN_COLUMN", message=f"cleaning rule {r.rule!r} references unknown column {col!r}." + _suggest(col, schema)))
            continue
        if r.rule == "drop_duplicates":
            for c in r.subset or []:
                if c not in schema:
                    issues.append(PlanIssue(code="UNKNOWN_COLUMN", message=f"drop_duplicates subset has unknown column {c!r}." + _suggest(c, schema)))
            continue
        out = default_output_name(r)
        if out in schema:
            issues.append(PlanIssue(code="OUTPUT_COLLISION", message=f"cleaning output column {out!r} already exists"))
            continue
        if isinstance(r, ToNumeric):
            schema[out] = ("numeric", None)
        elif isinstance(r, ReplaceWithNA):
            schema[out] = schema[col]
        elif isinstance(r, ParseDate):
            schema[out] = ("text", None)
        elif isinstance(r, NormalizeText):
            schema[out] = ("categorical" if schema[col][0] in ("categorical", "boolean") else "text", schema[col][1])
    return schema


def _cols_of(value) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [v for v in value if isinstance(v, str)]


def validate_plan(plan: Plan, profile: DatasetProfile, source_kind: str = "csv",
                  sqlite_tables: list[str] | None = None, limits: Limits | None = None) -> list[PlanIssue]:
    limits = limits or Limits()
    issues: list[PlanIssue] = []
    if plan.status == "needs_clarification":
        if not plan.clarification_question:
            issues.append(PlanIssue(code="MISSING_CLARIFICATION", message="status needs_clarification requires clarification_question"))
        if plan.steps:
            issues.append(PlanIssue(code="STEPS_WITH_CLARIFICATION", message="a plan awaiting clarification must not contain steps"))
        return issues
    if plan.status == "unsupported":
        if not plan.unsupported_reason:
            issues.append(PlanIssue(code="MISSING_REASON", message="status unsupported requires unsupported_reason"))
        if plan.steps:
            issues.append(PlanIssue(code="STEPS_WITH_UNSUPPORTED", message="an unsupported plan must not contain steps"))
        return issues
    if not plan.steps:
        issues.append(PlanIssue(code="NO_STEPS", message="a ready plan needs at least one step"))
        return issues
    if len(plan.steps) > limits.plan_max_steps:
        issues.append(PlanIssue(code="TOO_MANY_STEPS", message=f"{len(plan.steps)} steps; limit is {limits.plan_max_steps}"))
    ids = [s.step_id for s in plan.steps]
    if len(set(ids)) != len(ids):
        issues.append(PlanIssue(code="DUPLICATE_STEP_ID", message="step ids must be unique"))

    schema = _schema_with_cleaning(plan, profile, issues)
    sql_allowed = {"data"} if source_kind == "csv" else set(sqlite_tables or [])

    for st in plan.steps:
        spec = REGISTRY.get(st.op)
        if spec is None:
            issues.append(PlanIssue(code="UNKNOWN_OP", step_id=st.step_id,
                                    message=f"operation {st.op!r} is not allowlisted; allowed: {sorted(REGISTRY)}"))
            continue
        try:
            params = spec.params_model.model_validate(st.params)
        except ValidationError as e:
            for err in e.errors()[:4]:
                issues.append(PlanIssue(code="INVALID_PARAMS", step_id=st.step_id,
                                        message=f"{st.op}: {err['msg']} at {list(err['loc'])}"))
            continue
        pd_ = params.model_dump()
        # filters
        for f in st.filters:
            if f.column not in schema:
                issues.append(PlanIssue(code="UNKNOWN_COLUMN", step_id=st.step_id,
                                        message=f"filter column {f.column!r} not found." + _suggest(f.column, schema)))
                continue
            t = schema[f.column][0]
            if f.op in ("gt", "ge", "lt", "le") and t != "numeric":
                issues.append(PlanIssue(code="FILTER_TYPE", step_id=st.step_id,
                                        message=f"filter {f.op!r} needs a numeric column; {f.column!r} is {t}"))
            if f.op in ("in", "not_in") and not isinstance(f.value, list):
                issues.append(PlanIssue(code="FILTER_VALUE", step_id=st.step_id, message=f"filter {f.op!r} needs a list value"))
            if f.op in ("eq", "ne", "gt", "ge", "lt", "le") and isinstance(f.value, (list, dict)):
                issues.append(PlanIssue(code="FILTER_VALUE", step_id=st.step_id, message=f"filter {f.op!r} needs a scalar value"))
        if st.op == "sql_query":
            if st.filters:
                issues.append(PlanIssue(code="SQL_FILTERS", step_id=st.step_id, message="filters are not applied to sql_query; use WHERE"))
            try:
                validate_select(params.query, sql_allowed)
                if source_kind == "csv":
                    unk = unknown_columns(params.query, set(schema))
                    if unk:
                        issues.append(PlanIssue(code="UNKNOWN_COLUMN", step_id=st.step_id,
                                                message=f"sql_query uses {unk}, which are not columns of this table (SQLite would silently read a double-quoted unknown name "
                                                        f"as a text literal and return a wrong answer). Available columns: {', '.join(list(schema)[:60])}." + _suggest(unk[0], schema)))
            except SqlRejected as e:
                issues.append(PlanIssue(code="SQL_REJECTED", step_id=st.step_id, message=str(e)))
            continue
        # column roles
        for pname, role in spec.column_roles.items():
            for col in _cols_of(pd_.get(pname)):
                if col not in schema:
                    issues.append(PlanIssue(code="UNKNOWN_COLUMN", step_id=st.step_id,
                                            message=f"{st.op}.{pname}: column {col!r} not found." + _suggest(col, schema)))
                    continue
                t, nu = schema[col]
                if role.startswith("numeric") and t != "numeric":
                    prof = profile.column(col)
                    hint = ""
                    if prof and prof.numeric_parse_fraction and prof.numeric_parse_fraction >= 0.5:
                        hint = " It looks like numbers stored as text: add a to_numeric cleaning rule and use the derived column."
                    issues.append(PlanIssue(code="TYPE_MISMATCH", step_id=st.step_id,
                                            message=f"{st.op}.{pname}: {col!r} is {t}, a numeric column is required.{hint}"))
                if role.startswith("group"):
                    if t in ("datetime", "empty", "constant"):
                        issues.append(PlanIssue(code="TYPE_MISMATCH", step_id=st.step_id,
                                                message=f"{st.op}.{pname}: {col!r} is {t} and cannot define groups"))
                    elif t == "numeric" and nu is not None and nu > 50:
                        issues.append(PlanIssue(code="TYPE_MISMATCH", step_id=st.step_id,
                                                message=f"{st.op}.{pname}: numeric column {col!r} has {nu} distinct values; not a grouping variable"))
                    elif t == "text" and nu is not None and nu > 200:
                        issues.append(PlanIssue(code="MANY_GROUPS", step_id=st.step_id, severity="warn",
                                                message=f"{st.op}.{pname}: {col!r} has {nu} distinct values"))
        # operation-specific semantics
        if st.op in ("ttest_welch", "mann_whitney"):
            g = pd_["group"]
            nu = schema.get(g, ("", None))[1]
            if nu is not None and nu != 2 and not pd_.get("groups"):
                issues.append(PlanIssue(code="NEED_TWO_GROUPS", step_id=st.step_id,
                                        message=f"{g!r} has {nu} levels; name exactly two in 'groups' or use anova_oneway/kruskal"))
        if st.op == "correlation" and pd_["x"] == pd_["y"]:
            issues.append(PlanIssue(code="DEGENERATE", step_id=st.step_id, message="x and y are the same column"))
        if st.op == "chi2_independence" and pd_["a"] == pd_["b"]:
            issues.append(PlanIssue(code="DEGENERATE", step_id=st.step_id, message="a and b are the same column"))
        if st.op == "chart":
            need = {"hist": ["x"], "bar": ["x"], "scatter": ["x", "y"], "box": ["y"]}[pd_["kind"]]
            for n in need:
                if not pd_.get(n):
                    issues.append(PlanIssue(code="INVALID_PARAMS", step_id=st.step_id,
                                            message=f"chart kind {pd_['kind']!r} requires {n}"))
            for n in ("x", "y"):
                col = pd_.get(n)
                if col and col in schema:
                    t = schema[col][0]
                    numeric_required = (pd_["kind"] == "hist" and n == "x") or (pd_["kind"] == "scatter") or \
                                       (pd_["kind"] == "box" and n == "y") or (pd_["kind"] == "bar" and n == "y")
                    if numeric_required and t != "numeric":
                        issues.append(PlanIssue(code="TYPE_MISMATCH", step_id=st.step_id,
                                                message=f"chart {pd_['kind']}.{n}: {col!r} is {t}, numeric required"))
        if st.op == "group_aggregate" and pd_.get("target") is None and set(pd_["aggs"]) - {"count"}:
            issues.append(PlanIssue(code="INVALID_PARAMS", step_id=st.step_id, message="aggregations other than count need a target"))
    return issues


def errors_only(issues: list[PlanIssue]) -> list[PlanIssue]:
    return [i for i in issues if i.severity == "error"]
