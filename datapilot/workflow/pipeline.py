"""Workflow orchestration as an explicit, typed state machine with bounded retries.

States and legal transitions are declared in ALLOWED; any other transition raises, so a bug cannot silently
skip validation or loop. Repair is bounded by Limits.max_repairs (default 1) and only runs for LLM-produced plans
whose validation FAILED; it never edits a result. Every state change is persisted as an event.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

from .. import CLEANING_RULES_VERSION, EXECUTOR_VERSION, PROFILER_VERSION, VALIDATOR_VERSION, __version__
from ..config import Settings
from ..ingestion import Dataset, load_dataset
from ..planning.llm import LLMClient
from ..planning.plan_validator import PlanIssue, errors_only, validate_plan
from ..planning.planner import PlannerOutcome, plan_question
from ..planning.schemas import Plan, plan_hash
from ..profiling import DatasetProfile, profile_dataframe
from ..reporting.claims import generate_claims
from ..reporting.report_builder import Report, build_report
from ..storage.run_store import RunStore
from ..tools.executor import execute_isolated
from ..tools.results import ExecutionRecord
from ..validation.findings import ValidationReport
from ..validation.validator import validate


class State(str, Enum):
    CREATED = "CREATED"
    PROFILED = "PROFILED"
    PLANNING = "PLANNING"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    UNSUPPORTED = "UNSUPPORTED"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    PLAN_FAILED = "PLAN_FAILED"
    EXECUTING = "EXECUTING"
    VALIDATING = "VALIDATING"
    REPAIRING = "REPAIRING"
    REPORTING = "REPORTING"
    DONE = "DONE"
    FAILED = "FAILED"


TERMINAL = {State.NEEDS_CLARIFICATION, State.UNSUPPORTED, State.LLM_UNAVAILABLE, State.PLAN_FAILED, State.DONE, State.FAILED}
ALLOWED: dict[State, set[State]] = {
    State.CREATED: {State.PROFILED, State.FAILED},
    State.PROFILED: {State.PLANNING, State.EXECUTING, State.FAILED},  # EXECUTING directly when a plan is supplied
    State.PLANNING: {State.NEEDS_CLARIFICATION, State.UNSUPPORTED, State.LLM_UNAVAILABLE, State.PLAN_FAILED, State.EXECUTING, State.FAILED},
    State.EXECUTING: {State.VALIDATING, State.REPORTING, State.FAILED},
    State.VALIDATING: {State.REPAIRING, State.REPORTING, State.FAILED},
    State.REPAIRING: {State.EXECUTING, State.REPORTING, State.FAILED},
    State.REPORTING: {State.DONE, State.FAILED},
}


class IllegalTransition(RuntimeError):
    pass


Progress = Callable[[str, str], None]


@dataclass
class RunResult:
    run_id: str
    state: State
    outcome: str
    message: str = ""
    run_dir: Path | None = None
    plan: Plan | None = None
    planner: PlannerOutcome | None = None
    plan_issues: list[PlanIssue] = field(default_factory=list)
    record: ExecutionRecord | None = None
    validation: ValidationReport | None = None
    report: Report | None = None
    profile: DatasetProfile | None = None
    attempts: int = 0
    llm_calls: list[dict] = field(default_factory=list)
    narration: str | None = None
    narration_problems: list[str] = field(default_factory=list)


def new_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def get_profile(ds: Dataset, settings: Settings) -> DatasetProfile:
    """Profile with a content-addressed cache (key: file hash + table + profiler version)."""
    key = hashlib.sha256(f"{ds.report.sha256}|{ds.table}|{PROFILER_VERSION}".encode()).hexdigest()[:20]
    cache = settings.data_dir / "cache" / f"profile_{key}.json"
    try:
        return DatasetProfile.model_validate_json(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    prof = profile_dataframe(ds.df)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(prof.model_dump_json(), encoding="utf-8")
    except OSError:
        pass
    return prof


def _feedback(vr: ValidationReport) -> list[str]:
    """Findings handed back to the planner: layers A-C failures/warnings, text only."""
    sel = [f for f in vr.findings if f.layer in ("A", "B", "C") and f.severity in ("FAIL", "WARN")]
    sel.sort(key=lambda f: f.severity != "FAIL")
    return [f"[{f.severity}] {f.layer}/{f.check}: {f.message}" for f in sel]


def _outcome(vr: ValidationReport | None, rec: ExecutionRecord) -> str:
    if rec.status == "timeout":
        return "timeout"
    if rec.status == "error":
        return "execution_failed"
    if vr is None:
        return "unvalidated" if rec.status == "ok" else "unvalidated_partial"
    return {"PASS": "validated_pass", "WARN": "validated_warn", "FAIL": "validated_fail"}[vr.overall]


class Pipeline:
    def __init__(self, settings: Settings, store: RunStore, llm: LLMClient | None = None):
        self.settings, self.store, self.llm = settings, store, llm
        self._llm_start = 0

    # ------------------------------------------------------------------------------ state machine
    def _go(self, run_id: str, cur: State, nxt: State, msg: str, progress: Progress | None) -> State:
        if nxt not in ALLOWED.get(cur, set()):
            raise IllegalTransition(f"{cur.value} -> {nxt.value} is not allowed")
        self.store.update(run_id, state=nxt.value)
        self.store.event(run_id, nxt.value, msg)
        if progress:
            progress(nxt.value, msg)
        return nxt

    def plan_only(self, ds: Dataset, question: str) -> PlannerOutcome:
        """Run only the Planning Agent so the UI can show the plan for approval before anything executes.

        Raises RuntimeError if no model is configured. LLM calls are recorded on the client (llm.calls)."""
        if self.llm is None:
            raise RuntimeError("no language model configured")
        profile = get_profile(ds, self.settings)
        sqlite_tables = ds.extra.get("all_tables") if ds.kind == "sqlite" else None
        return plan_question(question, profile, self.llm, ds.kind, sqlite_tables, self.settings.limits, df=ds.df)

    def run(self, ds: Dataset, question: str = "", *, plan: Plan | None = None, validation_enabled: bool = True,
            progress: Progress | None = None, run_id: str | None = None, plan_source: str | None = None,
            llm_calls_from: int | None = None) -> RunResult:
        """Execute the full workflow.

        plan: a ready-made plan (skips the Planning Agent). plan_source: 'llm' marks a plan produced by plan_only() and
        approved by the user (repairs stay enabled); default is 'manual' when a plan is given. llm_calls_from: index into
        llm.calls where this run's LLM usage starts (so planning calls made before run() are counted)."""
        cfg, lim = self.settings, self.settings.limits
        from ..mode import is_cie3
        if is_cie3():
            validation_enabled = False  # CIE3: no validation agent (layers A-D off), no repair loop
        run_id = run_id or new_run_id()
        run_dir = cfg.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        llm_start = llm_calls_from if llm_calls_from is not None else len(getattr(self.llm, "calls", []))
        self._llm_start = llm_start
        plan_source = plan_source or ("manual" if plan is not None else "llm")
        used_llm_cfg = getattr(getattr(self, "llm", None), "config", None) or cfg.llm  # the model actually used, not the default
        config_public = {"llm": used_llm_cfg.public_dict() if plan_source == "llm" else None,
                         "limits": {k: getattr(lim, k) for k in lim.__dataclass_fields__}, "validation_enabled": validation_enabled}
        self.store.create_run(
            run_id, dataset_name=ds.report.filename, dataset_sha256=ds.report.sha256, dataset_path=str(ds.path), source_kind=ds.kind,
            table_name=ds.table, question=question, plan_source=plan_source,
            validation_enabled=int(validation_enabled), config_json=config_public, seed=cfg.random_seed, run_dir=str(run_dir),
            versions_json={"datapilot": __version__, "executor": EXECUTOR_VERSION, "profiler": PROFILER_VERSION,
                           "cleaning": CLEANING_RULES_VERSION, "validator": VALIDATOR_VERSION})
        res = RunResult(run_id=run_id, state=State.CREATED, outcome="", run_dir=run_dir)
        st = State.CREATED
        self.store.event(run_id, "CREATED", f"dataset {ds.report.filename} sha256={ds.report.sha256[:12]}")
        try:
            profile = get_profile(ds, cfg)
            res.profile = profile
            st = self._go(run_id, st, State.PROFILED, f"{profile.n_rows} rows x {profile.n_cols} columns profiled", progress)

            # ---------------------------------------------------------------- plan
            sqlite_tables = ds.extra.get("all_tables") if ds.kind == "sqlite" else None
            if plan is None:
                st = self._go(run_id, st, State.PLANNING, "planning agent started", progress)
                if self.llm is None:
                    return self._finish(res, st, State.LLM_UNAVAILABLE, "llm_unavailable",
                                        "no language model is configured; supply a plan manually or start a model server", progress)
                po = plan_question(question, profile, self.llm, ds.kind, sqlite_tables, lim, df=ds.df)
                res.planner, res.plan_issues = po, po.issues
                if po.status == "llm_unavailable":
                    return self._finish(res, st, State.LLM_UNAVAILABLE, "llm_unavailable", po.message, progress)
                if po.status in ("failed", "needs_clarification", "unsupported") or po.plan is None:
                    res.plan = po.plan
                    target = {"needs_clarification": State.NEEDS_CLARIFICATION, "unsupported": State.UNSUPPORTED}.get(po.status, State.PLAN_FAILED)
                    msg = (po.plan.clarification_question if po.plan and po.status == "needs_clarification" else
                           po.plan.unsupported_reason if po.plan and po.status == "unsupported" else po.message) or po.status
                    return self._finish(res, st, target, po.status if po.status != "failed" else "plan_failed", msg or "", progress)
                plan = po.plan
            else:
                st = self._go(run_id, st, State.PLANNING, f"{plan_source} plan supplied; validating", progress)
                issues = validate_plan(plan, profile, ds.kind, sqlite_tables, lim)
                res.plan_issues = issues
                if errors_only(issues):
                    res.plan = plan
                    return self._finish(res, st, State.PLAN_FAILED, "plan_failed",
                                        "; ".join(f"{i.code}: {i.message}" for i in errors_only(issues))[:600], progress)
                if plan.status != "ready":
                    res.plan = plan
                    tgt = State.NEEDS_CLARIFICATION if plan.status == "needs_clarification" else State.UNSUPPORTED
                    return self._finish(res, st, tgt, plan.status, plan.clarification_question or plan.unsupported_reason or "", progress)
            st = self._go(run_id, st, State.EXECUTING, f"plan {plan_hash(plan)} validated: {len(plan.steps)} steps", progress)

            # ------------------------------------------------- execute / validate / bounded repair
            rec: ExecutionRecord | None = None
            vr: ValidationReport | None = None
            claims = []
            budget = 1 + (lim.max_repairs if (plan_source == "llm" and validation_enabled and self.llm is not None) else 0)
            for attempt in range(1, budget + 1):
                res.attempts = attempt
                att_dir = run_dir / f"attempt{attempt}"
                rec = execute_isolated(ds, plan, att_dir, seed=cfg.random_seed, limits=lim)
                res.record, res.plan = rec, plan
                (att_dir / "plan.json").write_text(plan.model_dump_json(indent=1), encoding="utf-8")
                self.store.event(run_id, "EXECUTED", f"attempt {attempt}: status={rec.status}, {len(rec.results)} step results, {rec.elapsed_s:.2f}s")
                if not validation_enabled:
                    vr, claims = None, generate_claims(rec)
                    break
                st = self._go(run_id, st, State.VALIDATING, f"attempt {attempt}: running validation layers A-D", progress)
                claims = generate_claims(rec)
                vr = validate(plan, rec, ds, claims, att_dir, layers=("A", "B", "C", "D"))
                (att_dir / "validation.json").write_text(vr.model_dump_json(indent=1), encoding="utf-8")
                res.validation = vr
                self.store.event(run_id, "VALIDATED", f"attempt {attempt}: {vr.overall}")
                if vr.overall != "FAIL" or attempt == budget or rec.status == "timeout":
                    break
                st = self._go(run_id, st, State.REPAIRING, f"validation FAILED; requesting a revised plan (repair {attempt}/{budget - 1})", progress)
                po = plan_question(question, profile, self.llm, ds.kind, sqlite_tables, lim,
                                   prior_plan_json=plan.model_dump_json(), feedback=_feedback(vr), df=ds.df)
                res.planner = po
                if po.status != "ready" or po.plan is None:
                    self.store.event(run_id, "REPAIR_ABANDONED", f"planner returned {po.status}: {po.message[:200]}")
                    break  # keep the failed attempt and report it honestly
                plan = po.plan
                st = self._go(run_id, st, State.EXECUTING, f"re-executing revised plan {plan_hash(plan)}", progress)
            assert rec is not None
            res.validation = vr
            if self.llm is not None and question.strip() and rec.status in ("ok", "partial"):
                from ..reporting.narrate import narrate
                nar = narrate(question, rec, vr, self.llm)  # text is returned only if every number in it matches a computed result
                res.narration, res.narration_problems = nar.text, nar.problems
            res.llm_calls = [c.as_dict() for c in getattr(self.llm, "calls", [])[llm_start:]]

            # ---------------------------------------------------------------- report
            st = self._go(run_id, st, State.REPORTING, "building evidence-linked report", progress)
            final_dir = run_dir / f"attempt{res.attempts}"
            repro = (f"python -m datapilot.cli rerun --run-dir \"{run_dir}\"\n"
                     f"# dataset: {ds.report.filename}  sha256={ds.report.sha256}\n# plan: {final_dir / 'plan.json'}")
            report = build_report(run_id=run_id, question=question, ds=ds, profile=profile, plan=plan, rec=rec, validation=vr, claims=claims,
                                  config_public=config_public["llm"] or {"llm": "not used (manual plan)"}, llm_calls=res.llm_calls, exec_dir=final_dir,
                                  out_dir=run_dir / "report", plan_source=plan_source, attempts=res.attempts, real_dir=cfg.real_dir, repro_command=repro, narration=res.narration)
            res.report = report
            (run_dir / "run_meta.json").write_text(json.dumps({
                "run_id": run_id, "final_attempt": res.attempts, "seed": cfg.random_seed, "dataset_path": str(ds.path), "dataset_kind": ds.kind,
                "dataset_table": ds.table, "dataset_sha256": ds.report.sha256, "allow_bad_lines": ds.report.skipped_bad_lines > 0,
                "sampled": ds.report.sampled, "sample_seed": ds.report.sample_seed, "engine": ds.report.engine, "plan_hash": plan_hash(plan), "validation_enabled": validation_enabled}, indent=1), encoding="utf-8")
            self.store.update(run_id, plan_hash=plan_hash(plan), plan_json=plan.model_dump(mode="json"),
                              validation_overall=vr.overall if vr else None, attempts=res.attempts,
                              report_md=str(report.md_path), report_html=str(report.html_path), llm_calls_json=res.llm_calls)
            return self._finish(res, st, State.DONE, _outcome(vr, rec), f"{len(rec.results)} steps; execution {rec.status}"
                                + (f"; validation {vr.overall}" if vr else "; NOT validated"), progress)
        except IllegalTransition:
            raise
        except Exception as e:  # noqa: BLE001 - surfaced as FAILED with the real error, never as a fake success
            self.store.update(run_id, error=f"{type(e).__name__}: {str(e)[:400]}")
            return self._finish(res, st if st not in TERMINAL else State.REPORTING, State.FAILED, "internal_error", f"{type(e).__name__}: {str(e)[:300]}", progress)

    def _finish(self, res: RunResult, cur: State, nxt: State, outcome: str, msg: str, progress: Progress | None) -> RunResult:
        if nxt not in ALLOWED.get(cur, set()):
            nxt = State.FAILED  # e.g. internal error raised from a state with no FAILED edge; still terminal, never silent
        self.store.update(res.run_id, state=nxt.value, outcome=outcome, finished_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        self.store.event(res.run_id, nxt.value, f"{outcome}: {msg}")
        if progress:
            progress(nxt.value, msg)
        res.state, res.outcome, res.message = nxt, outcome, msg
        if res.planner is not None and not res.llm_calls:
            res.llm_calls = [c.as_dict() for c in getattr(self.llm, "calls", [])[self._llm_start:]]
        self.store.update(res.run_id, llm_calls_json=res.llm_calls)
        return res


# ------------------------------------------------------------------------------------ reproducibility
_VOLATILE = {"elapsed_s", "started_at", "finished_at"}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in _VOLATILE}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def reproduce(run_dir: Path, settings: Settings) -> dict:
    """Re-execute the stored final plan on the stored dataset and compare every result with the original record."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    att = run_dir / f"attempt{meta['final_attempt']}"
    plan = Plan.model_validate_json((att / "plan.json").read_text(encoding="utf-8"))
    ds = load_dataset(meta["dataset_path"], table=meta.get("dataset_table"), limits=settings.limits, allow_bad_lines=meta.get("allow_bad_lines", False),
                      allow_sampling=meta.get("sampled", False) and meta.get("engine", "pandas") == "pandas", sample_seed=meta.get("sample_seed", 0),
                      engine=meta.get("engine", "pandas"), cache_dir=settings.data_dir / "cache" / "duck")
    if ds.report.sha256 != meta["dataset_sha256"]:
        return {"reproducible": False, "reason": "dataset file changed since the original run (hash mismatch)", "mismatches": []}
    orig = ExecutionRecord.model_validate_json((att / "execution.json").read_text(encoding="utf-8"))
    tmp = run_dir / f"repro_{int(time.time())}"
    new = execute_isolated(ds, plan, tmp, seed=meta["seed"], limits=settings.limits)
    a = _strip(orig.model_dump(mode="json"))
    b = _strip(new.model_dump(mode="json"))
    mism = []
    for key in ("status", "dataset_sha256", "plan_hash", "cleaned_fingerprint", "n_rows_cleaned"):
        if a.get(key) != b.get(key):
            mism.append({"field": key, "original": a.get(key), "rerun": b.get(key)})
    ra, rb = {r["result_id"]: r for r in a["results"]}, {r["result_id"]: r for r in b["results"]}
    if set(ra) != set(rb):
        mism.append({"field": "result_ids", "original": sorted(ra), "rerun": sorted(rb)})
    for rid in set(ra) & set(rb):
        if ra[rid] != rb[rid]:
            mism.append({"field": f"results[{rid}]", "original": "differs", "rerun": "differs"})
    return {"reproducible": not mism, "n_results": len(ra), "mismatches": mism, "rerun_dir": str(tmp)}
