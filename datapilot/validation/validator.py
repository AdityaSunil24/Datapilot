"""Validation Agent: orchestrates layers A-D and returns an evidence-backed PASS/WARN/FAIL report.

The validator is deterministic code. It never edits a result and never proposes a corrected number: its only
outputs are findings, and the decision to retry is made by the workflow under a bounded budget.
"""
from __future__ import annotations

import pandas as pd

from ..cleaning import CleaningError, apply_cleaning
from ..ingestion import Dataset
from ..planning.schemas import Plan, plan_hash
from ..reporting.evidence import Claim
from ..tools.executor import fingerprint_df
from ..tools.results import ExecutionRecord
from .duck_checks import check_duck
from .claim_checks import check_claims, claim_verdicts
from .execution_checks import check_execution
from .findings import Finding, ValidationReport, overall_of
from .numerical_checks import check_numeric
from .statistical_checks import check_statistics

ALL_LAYERS = ("A", "B", "C", "D")


def _integrity(plan: Plan, rec: ExecutionRecord, ds: Dataset, cleaned: pd.DataFrame | None) -> list[Finding]:
    F: list[Finding] = []
    if rec.dataset_sha256 != ds.report.sha256:
        F.append(Finding(layer="B", check="dataset_hash", severity="FAIL",
                         message="the dataset hash recorded at execution differs from the loaded dataset; results do not belong to this file",
                         evidence={"recorded": rec.dataset_sha256, "loaded": ds.report.sha256}))
    if rec.plan_hash != plan_hash(plan):
        F.append(Finding(layer="B", check="plan_hash", severity="FAIL",
                         message="the plan hash recorded at execution differs from the plan under validation",
                         evidence={"recorded": rec.plan_hash, "plan": plan_hash(plan)}))
    if cleaned is not None:
        if rec.cleaned_fingerprint != fingerprint_df(cleaned):
            F.append(Finding(layer="B", check="cleaning_fingerprint", severity="FAIL",
                             message="re-applying the declared cleaning rules gives a different dataset than the one the tools used"))
        elif len(cleaned) != rec.n_rows_cleaned:
            F.append(Finding(layer="B", check="cleaning_rowcount", severity="FAIL",
                             message=f"cleaned row count {rec.n_rows_cleaned} differs from re-derived {len(cleaned)}"))
        else:
            F.append(Finding(layer="B", check="cleaning_fingerprint", severity="PASS",
                             message="re-applying the declared cleaning rules reproduces the dataset the tools used (fingerprint match)"))
    if rec.status == "ok" and rec.n_rows_source != len(ds.df):
        F.append(Finding(layer="B", check="source_rowcount", severity="FAIL",
                         message=f"source row count {rec.n_rows_source} differs from loaded dataset ({len(ds.df)})"))
    return F


def validate(plan: Plan, rec: ExecutionRecord, ds: Dataset, claims: list[Claim] | None = None,
             out_dir=None, layers: tuple[str, ...] = ALL_LAYERS) -> ValidationReport:
    """Run the requested layers. Layer D requires `claims`."""
    F: list[Finding] = []
    cleaned: pd.DataFrame | None = None
    try:
        cleaned, _ = apply_cleaning(ds.df, list(plan.cleaning))
    except CleaningError as e:
        F.append(Finding(layer="B", check="cleaning_rederive", severity="FAIL", message=f"declared cleaning rules cannot be re-applied: {e}"))
    run: list[str] = []
    if "A" in layers:
        F += check_execution(plan, rec, out_dir)
        run.append("A")
    if "B" in layers:
        F += _integrity(plan, rec, ds, cleaned)
        if cleaned is not None:
            F += check_numeric(plan, rec, cleaned, ds)
            F += check_duck(plan, rec, ds)
        run.append("B")
    if "C" in layers and cleaned is not None:
        F += check_statistics(plan, rec, cleaned)
        run.append("C")
    if "D" in layers:
        if claims is None:
            F.append(Finding(layer="D", check="claims_missing", severity="WARN", message="no claims were supplied; claim support was not assessed"))
        else:
            dF = check_claims(claims, rec, F)
            verdicts = claim_verdicts(dF)
            for c in claims:
                if c.claim_id not in verdicts:
                    dF.append(Finding(layer="D", check="claim_supported", severity="PASS",
                                      message=f"[{c.claim_id}] all {len(c.numbers)} linked numbers match stored results; wording is within what the computation supports",
                                      evidence={"claim_id": c.claim_id}))
            F += dF
        run.append("D")
    return ValidationReport(overall=overall_of(F), findings=F, layers_run=run)
