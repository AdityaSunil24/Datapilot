"""Typed analysis plan. LLM-facing schema keeps `params` generic; strict params validation happens
in the plan validator against the registry (so a malformed plan is rejected before execution)."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..cleaning import CleaningRule
from ..tools.registry import REGISTRY

FilterOp = Literal["eq", "ne", "gt", "ge", "lt", "le", "in", "not_in", "is_null", "not_null"]


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    op: FilterOp
    value: Any = None  # scalar for eq/ne/gt/ge/lt/le; list for in/not_in; ignored for is_null/not_null


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str = Field(pattern=r"^s\d{1,2}$")
    purpose: str = Field(min_length=3, max_length=300)
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    filters: list[Filter] = Field(default_factory=list, max_length=8)
    assumptions: list[str] = Field(default_factory=list, max_length=8)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ready", "needs_clarification", "unsupported"] = "ready"
    question_restatement: str = Field(default="", max_length=500)
    analysis_type: Literal["descriptive", "association", "comparison", "mixed"] = "descriptive"
    clarification_question: str | None = Field(default=None, max_length=400)
    unsupported_reason: str | None = Field(default=None, max_length=400)
    assumptions: list[str] = Field(default_factory=list, max_length=10)
    cleaning: list[CleaningRule] = Field(default_factory=list, max_length=12)
    steps: list[Step] = Field(default_factory=list, max_length=12)


def plan_hash(plan: Plan) -> str:
    blob = json.dumps(plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def plan_json_schema() -> dict:
    """JSON schema passed to the LLM for structured output, with op restricted to the registry."""
    schema = Plan.model_json_schema()
    step = schema.get("$defs", {}).get("Step")
    if step:
        step["properties"]["op"] = {"type": "string", "enum": sorted(REGISTRY)}
    return schema


_ID = re.compile(r"^s(\d+)$")


def renumber_steps(plan: Plan) -> Plan:
    """Convenience for manual plan building: s1..sN in order."""
    for i, s in enumerate(plan.steps, 1):
        s.step_id = f"s{i}"
    return plan
