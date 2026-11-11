"""Validation findings and aggregate outcome (PASS / WARN / FAIL)."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from .. import VALIDATOR_VERSION

Severity = Literal["PASS", "WARN", "FAIL", "INFO"]
Layer = Literal["A", "B", "C", "D"]

# Documented tolerances (relative, absolute). Recomputation uses independent code paths, so agreement is
# expected to ~1e-12; the looser bounds cover legitimate floating-point differences only.
TOL_DESCRIPTIVE = (1e-9, 1e-12)
TOL_STATISTIC = (1e-7, 1e-12)
# Skewness/kurtosis are dimensionless moments; for near-symmetric data on large-magnitude columns both implementations
# return numerical zero that differs by ~1e-11 (found in E2 held-out run 1), so the absolute floor is 1e-8.
TOL_MOMENT = (1e-7, 1e-8)


class Finding(BaseModel):
    layer: Layer
    check: str
    severity: Severity
    message: str
    result_id: str | None = None
    evidence: dict = Field(default_factory=dict)


class ValidationReport(BaseModel):
    validator_version: str = VALIDATOR_VERSION
    overall: Literal["PASS", "WARN", "FAIL"]
    findings: list[Finding]
    layers_run: list[str] = Field(default_factory=list)

    def by_severity(self, sev: str) -> list[Finding]:
        return [f for f in self.findings if f.severity == sev]

    def for_result(self, rid: str) -> list[Finding]:
        return [f for f in self.findings if f.result_id == rid]

    def failed_result_ids(self) -> set[str]:
        return {f.result_id for f in self.findings if f.severity == "FAIL" and f.result_id}


def overall_of(findings: list[Finding]) -> str:
    sevs = {f.severity for f in findings}
    return "FAIL" if "FAIL" in sevs else ("WARN" if "WARN" in sevs else "PASS")


def close(a, b, tol=TOL_STATISTIC) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= tol[1] + tol[0] * max(abs(a), abs(b))
