"""Evidence-linked report generation (a workflow stage, not an agent).

The report is assembled only from stored execution results, the validator's findings and deterministic claim
templates. It is built as a list of typed blocks and rendered to Markdown and to self-contained HTML; every
string that originates in data (column names, labels, filenames) is HTML-escaped by the HTML renderer.
"""
from __future__ import annotations

import base64
import html
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import CLEANING_RULES_VERSION, EXECUTOR_VERSION, PROFILER_VERSION, VALIDATOR_VERSION, __version__
from ..ingestion import Dataset
from ..planning.schemas import Plan
from ..profiling import DatasetProfile
from ..tools.registry import REGISTRY
from ..tools.results import ExecutionRecord
from ..validation.claim_checks import claim_verdicts
from ..validation.findings import ValidationReport
from .evidence import Claim

ICON = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL", "INFO": "INFO"}


# ----------------------------------------------------------------------------------- block model
@dataclass
class Block:
    kind: str  # h1 h2 h3 p ul table image code banner
    text: str = ""
    items: list[str] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    path: str = ""
    level: str = ""  # banner: PASS/WARN/FAIL/NONE


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def to_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.kind in ("h1", "h2", "h3"):
            out.append("#" * int(b.kind[1]) + " " + b.text + "\n")
        elif b.kind == "p":
            out.append(b.text + "\n")
        elif b.kind == "banner":
            out.append(f"> **{b.text}**\n")
        elif b.kind == "ul":
            out.append("\n".join(f"- {i}" for i in b.items) + "\n")
        elif b.kind == "code":
            out.append("```\n" + b.text + "\n```\n")
        elif b.kind == "image":
            out.append(f"![{b.text}]({b.path})\n")
        elif b.kind == "table":
            out.append("| " + " | ".join(_md_escape(h) for h in b.headers) + " |")
            out.append("|" + "|".join("---" for _ in b.headers) + "|")
            out += ["| " + " | ".join(_md_escape(c) for c in r) + " |" for r in b.rows]
            out.append("")
    return "\n".join(out)


_CSS = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1b1f24;line-height:1.5}
table{border-collapse:collapse;margin:.6rem 0;font-size:.9rem}th,td{border:1px solid #cfd6dd;padding:.25rem .5rem;text-align:left;vertical-align:top}
th{background:#f1f4f7}code,pre{background:#f1f4f7;border-radius:4px}pre{padding:.6rem;overflow:auto}code{padding:0 .2rem}
.banner{padding:.6rem .9rem;border-radius:6px;font-weight:600;margin:.8rem 0}.PASS{background:#e3f4e8;border:1px solid #2e8b57}
.WARN{background:#fff4d6;border:1px solid #b8860b}.FAIL{background:#fde3e3;border:1px solid #b22222}.NONE{background:#e8eaed;border:1px solid #6b7280}
img{max-width:100%;border:1px solid #cfd6dd}"""


def _inline_html(text: str) -> str:
    """Escape, then render `code` spans."""
    esc = html.escape(text)
    parts = esc.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def to_html(blocks: list[Block], base_dir: Path, title: str) -> str:
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{_CSS}</style></head><body>"]
    for b in blocks:
        if b.kind in ("h1", "h2", "h3"):
            out.append(f"<{b.kind}>{_inline_html(b.text)}</{b.kind}>")
        elif b.kind == "p":
            out.append(f"<p>{_inline_html(b.text)}</p>")
        elif b.kind == "banner":
            out.append(f"<div class='banner {html.escape(b.level)}'>{_inline_html(b.text)}</div>")
        elif b.kind == "ul":
            out.append("<ul>" + "".join(f"<li>{_inline_html(i)}</li>" for i in b.items) + "</ul>")
        elif b.kind == "code":
            out.append(f"<pre>{html.escape(b.text)}</pre>")
        elif b.kind == "image":
            p = base_dir / b.path
            try:
                data = base64.b64encode(p.read_bytes()).decode()
                out.append(f"<p><img alt='{html.escape(b.text)}' src='data:image/png;base64,{data}'><br><small>{html.escape(b.text)}</small></p>")
            except OSError:
                out.append(f"<p><em>chart file missing: {html.escape(b.path)}</em></p>")
        elif b.kind == "table":
            out.append("<table><tr>" + "".join(f"<th>{_inline_html(h)}</th>" for h in b.headers) + "</tr>")
            out += ["<tr>" + "".join(f"<td>{_inline_html(c)}</td>" for c in r) + "</tr>" for r in b.rows]
            out.append("</table>")
    out.append("</body></html>")
    return "\n".join(out)


# ------------------------------------------------------------------------------------- the report
@dataclass
class Report:
    markdown: str
    html: str
    data: dict
    md_path: Path
    html_path: Path
    json_path: Path


def _claim_row(c: Claim, verdict: str, validated: bool) -> str:
    rid = ", ".join(c.result_ids) or "-"
    mark = f"[{verdict}] " if validated else "[unchecked] "
    return f"{mark}**{c.claim_id}** {c.text} _(evidence: {rid})_"


def _find_provenance(sha: str, real_dir: Path | None) -> dict | None:
    if real_dir is None:
        return None
    p = real_dir / "provenance.json"
    try:
        entries = json.loads(p.read_text(encoding="utf-8")).get("entries", {})
    except (OSError, ValueError):
        return None
    for key, e in entries.items():
        files = [e.get("sha256")] + [t.get("sha256") for t in (e.get("tables") or {}).values()] + [f.get("sha256") for f in (e.get("files") or {}).values()]
        if sha in files:
            return {"entry": key, "name": e.get("name"), "licence": e.get("licence"), "source_url": e.get("source_url"), "citation": e.get("citation")}
    return None


def build_report(*, run_id: str, question: str, ds: Dataset, profile: DatasetProfile, plan: Plan, rec: ExecutionRecord,
                 validation: ValidationReport | None, claims: list[Claim], config_public: dict, llm_calls: list[dict],
                 exec_dir: Path, out_dir: Path, plan_source: str, attempts: int, real_dir: Path | None = None,
                 repro_command: str = "", narration: str | None = None) -> Report:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "charts").mkdir(exist_ok=True)
    validated = validation is not None
    verdicts = claim_verdicts(validation.findings) if validation else {}
    results = {r.result_id: r for r in rec.results}
    failed_results = [r for r in rec.results if r.status != "ok"]
    B: list[Block] = []

    B.append(Block("h1", f"DataPilot analysis report — run {run_id}"))
    if validated:
        B.append(Block("banner", f"Validation status: {validation.overall} (layers run: {', '.join(validation.layers_run)}). "
                                 f"{sum(f.severity == 'FAIL' for f in validation.findings)} failing and {sum(f.severity == 'WARN' for f in validation.findings)} warning findings.",
                       level=validation.overall))
    elif __import__("datapilot.mode", fromlist=["is_cie3"]).is_cie3():
        B.append(Block("banner", "CIE3 build: results come from the allowlisted executor and are shown as computed (no independent validation stage).", level="NONE"))
    else:
        B.append(Block("banner", "NOT VALIDATED: the validation stage was disabled for this run. No numerical, statistical or claim-support check was applied; "
                                 "treat every statement below as unverified.", level="NONE"))

    if narration:
        B.append(Block("h2", "Answer"))
        B.append(Block("p", narration))
        B.append(Block("p", "Written by the language model from the computed results. The findings and tables below are the evidence."
                       if __import__("datapilot.mode", fromlist=["is_cie3"]).is_cie3() else
                       "Written by the language model from the verified results only; every number in it was matched against the computed results. "
                       "The cited findings and tables below are the evidence."))
    from ..explain import build_summary, diagnose_step_error, suggest_data_fixes
    summary = build_summary(question, plan, rec, profile, validation)
    B.append(Block("h2", "Summary in plain language"))
    B.append(Block("p", "Generated from the computed results by fixed templates (no language model); each number is cited by result id and appears in the tables below."))
    bullets: list[str] = []
    for x in summary + [""]:
        if x.startswith("- "):
            bullets.append(x[2:])
            continue
        if bullets:
            B.append(Block("ul", items=bullets))
            bullets = []
        if x:
            B.append(Block("p", x))
    B += [Block("h2", "1. Question"), Block("p", question or "(no free-text question: manually supplied plan)")]
    if plan.question_restatement:
        B.append(Block("p", f"Planner restatement: {plan.question_restatement}"))
    B.append(Block("p", f"Analysis type declared in the plan: {plan.analysis_type}. Plan source: {plan_source}. Planner/repair attempts: {attempts}."))

    # ---- provenance
    r = ds.report
    prov = _find_provenance(r.sha256, real_dir)
    B += [Block("h2", "2. Data provenance"),
          Block("table", headers=["Field", "Value"], rows=[
              ["file", r.filename], ["kind", r.kind + (f" (table {r.table})" if r.table else "")], ["size (bytes)", str(r.size_bytes)],
              ["SHA-256", r.sha256], ["rows x columns (as loaded)", f"{r.n_rows} x {r.n_cols}"],
              ["encoding / delimiter", f"{r.encoding or 'n/a'} / {r.delimiter!r}" if r.delimiter else (r.encoding or "n/a")],
              ["malformed rows skipped", str(r.skipped_bad_lines)], ["missing-value handling at load", r.na_handling]])]
    if r.warnings:
        B.append(Block("ul", items=[f"load warning: {w}" for w in r.warnings]))
    if prov:
        B.append(Block("p", f"Registered public dataset: {prov['name']}. Licence (as recorded at download): {prov['licence']}. Source: {prov['source_url']}"
                            + (f" Citation: {prov['citation']}" if prov.get("citation") else "")))
    else:
        B.append(Block("p", "This file is not a registered public dataset; its origin and licence are the responsibility of the user who supplied it."))

    # ---- profile
    B.append(Block("h2", "3. Dataset profile"))
    B.append(Block("p", f"Observed facts (computed): {profile.n_rows} rows, {profile.n_cols} columns, {profile.n_duplicate_rows} fully duplicated rows, "
                        f"{profile.facts.get('total_missing_cells', 0)} missing cells. Column types below are inferred heuristically."))
    B.append(Block("table", headers=["column", "inferred type", "dtype", "missing", "% missing", "distinct"],
                   rows=[[c.name, c.effective_type() + (" (stored as text)" if c.stored_as_text() else ""), c.pandas_dtype, str(c.n_missing), f"{c.pct_missing:.2f}", str(c.n_unique)] for c in profile.columns[:80]]))
    obs = [w for w in profile.warnings if w.kind == "observed"]
    heur = [w for w in profile.warnings if w.kind == "heuristic"]
    if obs:
        B += [Block("h3", "Quality findings (observed)"), Block("ul", items=[f"{w.column + ': ' if w.column else ''}{w.message}" for w in obs])]
    if heur:
        B += [Block("h3", "Quality warnings (heuristic; may be false alarms)"), Block("ul", items=[f"{w.column + ': ' if w.column else ''}{w.message}" for w in heur[:30]])]
    fx = suggest_data_fixes(profile)
    if fx:
        B += [Block("h3", "Suggested data fixes (not applied unless listed under Cleaning decisions or plan assumptions)"),
              Block("ul", items=[f"{f.label}: {f.detail}" for f in fx])]

    # ---- cleaning
    B.append(Block("h2", "4. Cleaning decisions"))
    if plan.cleaning:
        B.append(Block("p", f"Rules (version {CLEANING_RULES_VERSION}) create derived columns; the source data is never modified."))
        B.append(Block("code", json.dumps([c.model_dump(mode="json") for c in plan.cleaning], indent=1)))
        B.append(Block("table", headers=["rule", "column", "output", "rows before", "rows after", "converted", "new missing", "unparseable"],
                       rows=[[e.rule, str(e.column or ""), str(e.output_column or ""), str(e.rows_before), str(e.rows_after), _fmt(e.n_converted), _fmt(e.n_new_missing), _fmt(e.n_failed_parse)]
                             for e in rec.cleaning_effects]))
    else:
        B.append(Block("p", "No cleaning rules were applied; analyses use the data exactly as loaded."))

    # ---- methods
    B.append(Block("h2", "5. Plan and methods"))
    if plan.assumptions:
        B += [Block("p", "Plan assumptions (declared by the planner):"), Block("ul", items=list(plan.assumptions))]
    rows = []
    for s in plan.steps:
        spec = REGISTRY.get(s.op)
        rows.append([s.step_id, s.op, s.purpose, json.dumps(s.params, sort_keys=True)[:200],
                     json.dumps([f.model_dump(mode="json") for f in s.filters])[:120] if s.filters else "",
                     (spec.method_class if spec else "?"), (spec.assumptions if spec else "")[:200]])
    B.append(Block("table", headers=["step", "operation", "purpose", "parameters", "filters", "class", "method assumptions"], rows=rows))

    # ---- results
    B.append(Block("h2", "6. Results"))
    ok_claims = [c for c in claims if not validated or verdicts.get(c.claim_id, "PASS") != "FAIL"]
    bad_claims = [c for c in claims if validated and verdicts.get(c.claim_id, "PASS") == "FAIL"]
    sec = lambda kind: [c for c in ok_claims if c.kind == kind]  # noqa: E731
    B.append(Block("h3", "6.1 Computed observations"))
    B.append(Block("ul", items=[_claim_row(c, verdicts.get(c.claim_id, "PASS"), validated) for c in sec("observation")] or ["(none)"]))
    B.append(Block("h3", "6.2 Interpretation (association and description only; no causal inference)"))
    B.append(Block("ul", items=[_claim_row(c, verdicts.get(c.claim_id, "PASS"), validated) for c in sec("interpretation")] or ["(none)"]))

    B.append(Block("h3", "6.3 Limitations and uncertainty"))
    lim = [_claim_row(c, verdicts.get(c.claim_id, "PASS"), validated) for c in sec("limitation")]
    if validation:
        lim += [f"validator ({f.layer}/{f.check}): {f.message}" for f in validation.findings if f.layer in ("B", "C") and f.severity == "WARN"]
        lim += [f"validator ({f.layer}/{f.check}): {f.message}" for f in validation.findings if f.layer == "C" and f.severity == "INFO"]
    for res in rec.results:
        for a in res.assumptions:
            if a.status == "violated":
                lim.append(f"step {res.step_id} ({res.op}) assumption '{a.name}' appears violated: {a.detail}")
        for w in res.warnings:
            lim.append(f"step {res.step_id} ({res.op}) tool note: {w}")
    B.append(Block("ul", items=lim or ["(none recorded)"]))

    B.append(Block("h3", "6.4 Unsupported or inconclusive findings"))
    unsup = [_claim_row(c, verdicts.get(c.claim_id, "PASS"), validated) for c in sec("inconclusive")]
    for c in bad_claims:
        reasons = "; ".join(f.message.split("] ", 1)[-1] for f in validation.findings if f.evidence.get("claim_id") == c.claim_id and f.severity == "FAIL")
        unsup.append(f"NOT SUPPORTED — **{c.claim_id}** was withheld from the findings above. Reason: {reasons}. Draft text: {c.text}")
    for res in failed_results:
        why, fixtxt = diagnose_step_error(res.op, (res.error or {}).get("message", ""))
        unsup.append(f"step {res.step_id} ({res.op}) produced no result: {why} Suggested fix: {fixtxt} (technical detail: {(res.error or {}).get('message', 'unknown error')[:200]})")
    if plan.status == "unsupported":
        unsup.append(f"unsupported request: {plan.unsupported_reason}")
    B.append(Block("ul", items=unsup or ["(none)"]))

    # ---- charts and tables
    charts = [(res.step_id, res) for res in rec.results if res.status == "ok" and res.chart and res.chart.path]
    if charts:
        B.append(Block("h3", "6.5 Charts"))
        for sid, res in charts:
            src = exec_dir / res.chart.path
            if src.is_file():
                shutil.copy2(src, out_dir / "charts" / res.chart.path)
                B.append(Block("image", f"{res.chart.title} [{res.result_id}]", path=f"charts/{res.chart.path}"))
    B.append(Block("h3", "6.6 Computed tables"))
    for res in rec.results:
        if res.status != "ok":
            continue
        for tname, trows in res.tables.items():
            if not trows or res.op == "chi2_independence":
                continue
            hdr = list(trows[0].keys())
            B.append(Block("p", f"{res.step_id} / {res.op} / {tname} [{res.result_id}] (first {min(len(trows), 25)} of {len(trows)} rows)"))
            B.append(Block("table", headers=hdr, rows=[[_fmt(r_.get(h)) for h in hdr] for r_ in trows[:25]]))

    # ---- validation
    B.append(Block("h2", "7. Validation"))
    if validation:
        by_layer: dict[str, dict[str, int]] = {}
        for f in validation.findings:
            by_layer.setdefault(f.layer, {}).setdefault(f.severity, 0)
            by_layer[f.layer][f.severity] += 1
        names = {"A": "execution/schema", "B": "numerical consistency", "C": "statistical suitability", "D": "claim-to-evidence"}
        B.append(Block("table", headers=["layer", "check family", "PASS", "WARN", "FAIL", "INFO"],
                       rows=[[l, names[l], *[str(by_layer.get(l, {}).get(s, 0)) for s in ("PASS", "WARN", "FAIL", "INFO")]] for l in validation.layers_run]))
        nonpass = [f for f in validation.findings if f.severity in ("FAIL", "WARN")]
        B.append(Block("table", headers=["severity", "layer", "check", "result id", "message"],
                       rows=[[f.severity, f.layer, f.check, f.result_id or "", f.message[:400]] for f in sorted(nonpass, key=lambda f: (f.severity != "FAIL", f.layer))[:80]]
                       or [["-", "-", "-", "-", "no warnings or failures"]]))
        B.append(Block("p", f"Validator version {VALIDATOR_VERSION}. Layer B recomputes statistics with independent code; layer D lexical checks (causal wording, overclaiming) are heuristics and can miss paraphrases."))
    else:
        B.append(Block("p", "Validation was disabled for this run."))

    # ---- evidence index
    B.append(Block("h2", "8. Evidence index"))
    B.append(Block("table", headers=["result id", "step", "operation", "n used", "dropped (missing)", "elapsed s"],
                   rows=[[x.result_id, x.step_id, x.op, _fmt(x.n_used), _fmt(x.n_dropped_missing), f"{x.elapsed_s:.3f}"] for x in rec.results]))

    # ---- metadata
    B.append(Block("h2", "9. Execution metadata"))
    calls_ok = [c for c in llm_calls if c.get("ok")]
    meta = [["run id", run_id], ["datapilot", __version__], ["executor / profiler / cleaning / validator versions", f"{EXECUTOR_VERSION} / {PROFILER_VERSION} / {CLEANING_RULES_VERSION} / {VALIDATOR_VERSION}"],
            ["dataset SHA-256", rec.dataset_sha256], ["plan hash", rec.plan_hash], ["cleaned-data fingerprint", rec.cleaned_fingerprint or ""],
            ["random seed", str(rec.seed)], ["execution status", rec.status], ["execution time (s)", f"{rec.elapsed_s:.3f}"],
            ["started / finished (UTC)", f"{rec.started_at} / {rec.finished_at}"],
            ["LLM calls (ok/total, measured)", f"{len(calls_ok)}/{len(llm_calls)}"],
            ["LLM latency (s, measured)", f"{sum(c.get('latency_s', 0) for c in llm_calls):.2f}" if llm_calls else "n/a (no LLM used)"],
            ["LLM tokens (prompt/completion, as reported by server)",
             f"{sum(c.get('prompt_tokens') or 0 for c in calls_ok)}/{sum(c.get('completion_tokens') or 0 for c in calls_ok)}" if calls_ok else "n/a"],
            ["model configuration", json.dumps(config_public, sort_keys=True)]]
    B.append(Block("table", headers=["item", "value"], rows=meta))
    B.append(Block("p", "Determinism: descriptive statistics, tests and SQL are deterministic for fixed data, plan and seed. Plans produced by an LLM are not guaranteed reproducible; "
                        "re-running a stored plan is."))

    B.append(Block("h2", "10. Reproduction"))
    B.append(Block("code", repro_command or "python -m datapilot.cli rerun --run-dir <this run directory>"))

    md = to_markdown(B)
    htm = to_html(B, out_dir, f"DataPilot report {run_id}")
    md_path, html_path, json_path = out_dir / "report.md", out_dir / "report.html", out_dir / "report.json"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(htm, encoding="utf-8")
    data = {"run_id": run_id, "question": question, "summary": summary, "validation_overall": validation.overall if validation else None,
            "validated": validated, "claims": [{**c.model_dump(), "verdict": verdicts.get(c.claim_id)} for c in claims],
            "withheld_claims": [c.claim_id for c in bad_claims], "narration": narration, "execution": rec.model_dump(mode="json"),
            "validation": validation.model_dump(mode="json") if validation else None, "plan": plan.model_dump(mode="json"),
            "dataset": ds.report.model_dump(mode="json"), "llm_calls": llm_calls, "config": config_public}
    json_path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    return Report(markdown=md, html=htm, data=data, md_path=md_path, html_path=html_path, json_path=json_path)
