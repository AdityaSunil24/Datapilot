"""DataPilot Streamlit UI.  Run:  streamlit run app/ui.py

Every number shown comes from stored execution results; failure states are displayed as failures.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from datapilot.config import default_settings
from datapilot.ingestion import IngestionError, load_dataset, save_upload, sqlite_tables
from datapilot.mode import is_cie3
from dataclasses import replace

from datapilot.planning.llm import make_client
from datapilot.planning.plan_validator import errors_only, validate_plan
from datapilot.planning.schemas import Plan
from datapilot.storage.run_store import RunStore
from datapilot.tools.registry import REGISTRY
from datapilot.fixes import apply_fixes, build_script, default_selection, propose_fixes, save_cleaned
from datapilot.quality import audit_dataframe
from datapilot.workflow.pipeline import Pipeline, get_profile, reproduce

st.set_page_config(page_title="DataPilot", layout="wide")

SETTINGS = default_settings()
SQLITE_EXT = {".sqlite", ".sqlite3", ".db"}


@st.cache_resource
def _store() -> RunStore:
    return RunStore(SETTINGS.data_dir / "runs.db")


def _registered() -> dict[str, dict]:
    """Registered real datasets from data/real/provenance.json -> {label: {path, licence, source}}."""
    out: dict[str, dict] = {}
    prov = SETTINGS.real_dir / "provenance.json"
    try:
        entries = json.loads(prov.read_text(encoding="utf-8")).get("entries", {})
    except (OSError, ValueError):
        return out
    for key, e in entries.items():
        base = SETTINGS.real_dir / key
        if e.get("file"):
            out[f"{key}: {Path(e['file']).name}"] = {"path": SETTINGS.real_dir / e["file"], "entry": e}
        for name in (e.get("tables") or {}):
            out[f"{key}: {name}"] = {"path": base / "tables" / name, "entry": e}
        for name in (e.get("files") or {}):
            out[f"{key}: {name}"] = {"path": base / name, "entry": e}
    return {k: v for k, v in out.items() if v["path"].is_file()}


def _llm_cfg():
    """The model configuration in effect: the sidebar choice (if any) over the .env / environment default."""
    pick = st.session_state.get("_model_pick")
    cfg = replace(SETTINGS.llm, model=pick) if pick else SETTINGS.llm
    if "_think" in st.session_state:
        cfg = replace(cfg, think=bool(st.session_state["_think"]))
    return cfg


def _llm_status(cfg=None) -> dict:
    import time
    cfg = cfg or _llm_cfg()
    cached = st.session_state.get("_llm_status")
    if cached and time.time() - cached[0] < 10 and cached[2] == (cfg.provider, cfg.model):
        return cached[1]
    s = make_client(cfg).status()
    st.session_state["_llm_status"] = (time.time(), s, (cfg.provider, cfg.model))
    return s


# ------------------------------------------------------------------------------------------ sidebar
def sidebar() -> None:
    st.sidebar.title("DataPilot")
    st.sidebar.caption("Evidence-verified data analysis. Research prototype.")
    st.sidebar.subheader("1. Data")
    src = st.sidebar.radio("Source", ["Registered public dataset", "Upload CSV / SQLite"], label_visibility="collapsed")
    allow_bad = st.sidebar.checkbox("Skip malformed CSV rows (counted and reported)", value=False)
    sample_large = st.sidebar.checkbox("Large files: analyse a reproducible random sample", value=False,
                                       help=f"Files over {SETTINGS.limits.max_file_mb} MB or {SETTINGS.limits.max_rows:,} rows are otherwise rejected. "
                                            f"With this on, a uniform random sample of {SETTINGS.limits.sample_rows:,} rows is analysed and the report says so.")
    st.session_state["_sample_large"] = sample_large
    engine = st.sidebar.selectbox("Engine", ["pandas", "auto", "duckdb"], help="duckdb: CSV/Parquet of any size are scanned in place and statistics are computed over ALL rows "
                                  "(auto = duckdb only for files over the size limit). pandas loads the file into memory.")
    st.session_state["_engine"] = engine
    ds = None
    try:
        if src.startswith("Registered"):
            reg = _registered()
            if not reg:
                st.sidebar.warning("No registered datasets found. Run `python scripts/fetch_datasets.py all`.")
            else:
                label = st.sidebar.selectbox("Dataset", sorted(reg))
                st.sidebar.caption(f"Licence: {reg[label]['entry'].get('licence', 'unknown')}")
                ds = _load(reg[label]["path"], None, allow_bad, [SETTINGS.real_dir])
        else:
            up = st.sidebar.file_uploader("File", type=["csv", "tsv", "txt", "xlsx", "json", "jsonl", "parquet", "sqlite", "sqlite3", "db"])
            if up is not None:
                path = save_upload(up.getvalue(), up.name, SETTINGS.uploads_dir, SETTINGS.limits)
                table = None
                if path.suffix.lower() in SQLITE_EXT:
                    tabs = sqlite_tables(path, SETTINGS.limits, [SETTINGS.uploads_dir])
                    table = st.sidebar.selectbox("Table", [t["table"] for t in tabs])
                ds = _load(path, table, allow_bad, [SETTINGS.uploads_dir])
    except IngestionError as e:
        st.sidebar.error(f"Cannot load this file: {e}")
    ov = st.session_state.get("_override_path")
    if ov and Path(ov).is_file():
        try:
            ds = _load(Path(ov), None, False, [SETTINGS.uploads_dir])
            st.sidebar.success(f"Analysing the CLEANED data ({Path(ov).name}).")
            if st.sidebar.button("Switch back to the original file"):
                st.session_state.pop("_override_path", None)
                st.rerun()
        except IngestionError as e:
            st.sidebar.error(f"Cannot load the cleaned data: {e}")
            st.session_state.pop("_override_path", None)
    st.session_state["ds"] = ds
    st.sidebar.subheader("2. Options")
    from datapilot.mode import is_cie3
    if is_cie3():
        st.sidebar.info("Mode: CIE3 (Generative AI): single LLM planner, in-process execution, no validation agent.")
        st.session_state["validate"] = False
    else:
        st.sidebar.success("Mode: SEE (Agentic): routing, self-repair, validation A-D, sandbox, verified narration.")
        st.session_state["validate"] = st.sidebar.checkbox("Run the validation stage", value=True,
                                                           help="Disable only for ablation experiments: results are then reported as NOT validated.")
    st.sidebar.subheader("Language model")
    base = SETTINGS.llm
    if base.provider == "ollama":
        names = _llm_status(base).get("models", [])
        if names:
            default = base.model if base.model in names else (next((n for n in names if n.split(":")[0] == base.model), names[0]))
            st.sidebar.selectbox("Model", names, index=names.index(default), key="_model_pick",
                                 help=f"Installed Ollama models. Default `{base.model}` comes from DATAPILOT_MODEL (a terminal variable overrides .env).")
    else:
        st.sidebar.warning(f"Hosted model at {base.api_base}: your question, column names and a few sample values per column are sent to this service (never full rows).")
    cfg = _llm_cfg()
    if cfg.provider == "ollama" and any(t in cfg.model.lower() for t in ("qwen3", "deepseek-r1")):
        st.sidebar.checkbox("Reasoning (thinking) mode", value=SETTINGS.llm.think, key="_think",
                            help="On: the model reasons before answering. Often more accurate on hard or ambiguous questions, but slower (minutes on a laptop GPU). Off: faster. Default from DATAPILOT_THINK.")
        cfg = _llm_cfg()
    s = _llm_status(cfg)
    if not s["reachable"]:
        st.sidebar.error(f"Model server not reachable at {cfg.api_base if cfg.provider == 'openai' else cfg.host}" + (f" ({s['error']})" if s.get("error") and cfg.provider == "openai" else "") + f". Natural-language planning is unavailable; profiling, manual plans, "
                         "execution, validation and reports still work.")
    elif not s["model_available"]:
        st.sidebar.error((f"Server reachable but model `{cfg.model}` is not pulled (`ollama pull {cfg.model}`)." if cfg.provider == "ollama" else f"Model API problem: {s.get('error') or 'model not listed'}.") + " Natural-language planning is unavailable.")
    else:
        st.sidebar.success(f"Model `{cfg.model}` available (temperature {cfg.temperature}, seed {cfg.seed}).")


def _load(path: Path, table: str | None, allow_bad: bool, roots: list[Path]):
    sl = bool(st.session_state.get("_sample_large"))
    eng = st.session_state.get("_engine", "pandas")
    key = (str(path), table, allow_bad, sl, eng)
    if st.session_state.get("_ds_key") == key and st.session_state.get("_ds_obj") is not None:
        return st.session_state["_ds_obj"]
    with st.spinner("Loading and validating the file..."):
        ds = load_dataset(path, table=table, limits=SETTINGS.limits, allow_bad_lines=allow_bad, allowed_roots=roots, allow_sampling=sl, engine=eng, cache_dir=SETTINGS.data_dir / "cache" / "duck")
    st.session_state["_ds_key"], st.session_state["_ds_obj"] = key, ds
    return ds


# ------------------------------------------------------------------------------------------- tabs
@st.cache_data(show_spinner=False, max_entries=8)
def _audit_cached(sha: str, sampled: bool, _ds):
    return audit_dataframe(_ds.df, _ds.report.warnings, sampled)


def _audit(ds):
    return _audit_cached(ds.report.sha256 + str(ds.table), ds.report.sampled, ds)


@st.cache_data(show_spinner="Scanning every row...", max_entries=4)
def _exact_cached(sha: str, _ds):
    from datapilot.engine.duck_audit import exact_stats
    return exact_stats(_ds.duck)


@st.cache_data(show_spinner=False, max_entries=8)
def _fixes_cached(key: str, _ds, _audit):
    return propose_fixes(_ds.df, _audit)


def _fix_panel(ds, audit) -> None:
    """Pick fixes (safe ones pre-ticked), apply them to a COPY, download the result and a reproducible script, or analyse the cleaned data."""
    st.subheader("Fix these issues")
    if getattr(ds, "df", None) is None or ds.report.engine == "duckdb":
        st.info("Fixes need the table in memory. Use the pandas engine (with the sampling option for very large files), or run `python -m datapilot.cli clean`.")
        return
    key = ds.report.sha256 + str(ds.table) + str(ds.report.sampled)
    fixes = _fixes_cached(key, ds, audit)
    if not fixes:
        st.success("Nothing the implemented fixes can repair automatically.")
        return
    st.caption("Every fix below is computed from your data, not from a fixed rule list. **safe** fixes lose no information and are pre-ticked; "
               "**review** fixes rest on an assumption or remove information, so tick them only after reading why. Your original file is never changed.")
    chosen = []
    for f in fixes:
        label = f"[{f.risk}] {f.title}" + (f" — {f.impact}" if f.impact else "")
        if st.checkbox(label, value=f.risk == "safe", key=f"fix_{key}_{f.fix_id}", help=f.why):
            chosen.append(f.fix_id)
    if st.button("Apply selected fixes", disabled=not chosen):
        res = apply_fixes(ds.df, fixes, set(chosen))
        st.session_state["_cleaned"] = {"key": key, "res": res, "name": Path(ds.report.filename).stem}
    cl = st.session_state.get("_cleaned")
    if cl and cl["key"] == key:
        res = cl["res"]
        st.success(f"Cleaned copy: {len(res.df):,} rows × {res.df.shape[1]} columns (was {len(ds.df):,} × {ds.df.shape[1]}).")
        for e in res.log:
            st.write(f"- **{e['title']}**: {e['note']}")
        for s in res.skipped:
            st.warning(f"Skipped: {s}")
        st.dataframe(res.df.head(20), width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download cleaned CSV", res.df.to_csv(index=False).encode("utf-8"), file_name=f"{cl['name']}_cleaned.csv")
        c2.download_button("Download cleaning script (.py)", build_script(res.applied, ds.report.filename), file_name=f"{cl['name']}_cleaning.py")
        if c3.button("Analyse the cleaned data"):
            import io
            try:
                buf = io.BytesIO()
                res.df.to_parquet(buf, index=False)  # parquet keeps real number/date types; CSV would turn dates back into text
                path = save_upload(buf.getvalue(), f"{cl['name']}_cleaned.parquet", SETTINGS.uploads_dir, SETTINGS.limits)
            except Exception:  # noqa: BLE001 - e.g. pyarrow missing: fall back to CSV and say what is lost
                path = save_upload(res.df.to_csv(index=False).encode("utf-8"), f"{cl['name']}_cleaned.csv", SETTINGS.uploads_dir, SETTINGS.limits)
                st.warning("Parquet is unavailable, so the cleaned data was saved as CSV: dates will be read as text again.")
            st.session_state["_override_path"] = str(path)
            st.rerun()


def tab_data(ds) -> None:
    r = ds.report
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{r.n_rows:,}")
    c2.metric("Columns", r.n_cols)
    c3.metric("Size", f"{r.size_bytes / 1e6:.2f} MB")
    c4.metric("Skipped malformed rows", r.skipped_bad_lines)
    st.caption(f"SHA-256 `{r.sha256}` · {r.kind}{' · table ' + r.table if r.table else ''} · encoding {r.encoding or 'n/a'}")
    for w in r.warnings:
        st.warning(w)
    with st.spinner("Auditing data quality..."):
        audit = _audit(ds)
    c = audit.counts()
    st.subheader(f"Data quality audit: {c['high']} high · {c['medium']} medium · {c['low']} low · {c['info']} info")
    st.caption("Counts are computed from the data; 'heuristic' items are rules of thumb and can be false alarms. Nothing is changed in your data.")
    if not audit.issues:
        st.success("No issues detected by the implemented checks (this does not prove the data are clean).")
    for sev, fn in (("high", st.error), ("medium", st.warning), ("low", st.info), ("info", st.caption)):
        for i in [x for x in audit.issues if x.severity == sev]:
            col = f"`{i.column}` " if i.column else ""
            n = f" — {i.n_affected:,} rows ({i.pct_affected:.1f}%)" if i.n_affected is not None and i.pct_affected is not None else ""
            fn(f"**{i.code}** {col}[{i.kind}]{n}: {i.message}" + (f"\n\nExamples: {i.examples[:5]}" if i.examples else "") + (f"\n\nSuggested fix: {i.suggestion}" if i.suggestion else ""))
    st.download_button("Download audit (Markdown)", audit.to_markdown(), file_name="data_quality_audit.md")
    if getattr(ds, "duck", None) is not None:
        with st.expander("Exact whole-file counts (the audit above runs on a sample of a large file)"):
            ex = _exact_cached(ds.report.sha256, ds)
            st.write(f"**{ex['n_rows']:,} rows**, **{ex['n_duplicate_rows']:,}** fully duplicated rows (exact, all rows scanned).")
            st.dataframe(pd.DataFrame([{"column": k, "missing": v["missing"], "% missing": v["pct_missing"], "min": v["min"], "max": v["max"]}
                                       for k, v in ex["columns"].items()]), hide_index=True, width="stretch")
    _fix_panel(ds, audit)
    with st.spinner("Profiling..."):
        prof = get_profile(ds, SETTINGS)
    obs = [w for w in prof.warnings if w.kind == "observed"]
    heur = [w for w in prof.warnings if w.kind == "heuristic"]
    if obs:
        st.subheader("Quality findings (observed)")
        for w in obs:
            st.warning(f"{w.column + ': ' if w.column else ''}{w.message}")
    if heur:
        with st.expander(f"Heuristic warnings ({len(heur)}) — may be false alarms"):
            for w in heur:
                st.write(f"- **{w.severity}** {w.column + ': ' if w.column else ''}{w.message}")
    st.subheader("Columns")
    st.dataframe(pd.DataFrame([{"column": c.name, "type (what the values are)": c.effective_type() + (" - stored as text" if c.stored_as_text() else ""), "dtype": c.pandas_dtype, "missing": c.n_missing, "% missing": c.pct_missing,
                                "distinct": c.n_unique, "top values": "; ".join(f"{v} ({k})" for v, k in c.top_values[:3]),
                                "min": (c.numeric or {}).get("min"), "median": (c.numeric or {}).get("median"), "max": (c.numeric or {}).get("max"),
                                "IQR outliers (heuristic)": c.n_iqr_outliers} for c in prof.columns]), hide_index=True, width="stretch")
    with st.expander("Preview (first 20 rows of the source data)"):
        st.dataframe(ds.df.head(20), width="stretch")


def _plan_view(plan: Plan, issues) -> None:
    st.markdown(f"**Restated question:** {plan.question_restatement or '—'}  \n**Analysis type:** {plan.analysis_type}")
    if plan.assumptions:
        st.markdown("**Assumptions**")
        for a in plan.assumptions:
            st.write(f"- {a}")
    if plan.cleaning:
        st.markdown("**Cleaning rules** (create derived columns; the source data is not modified)")
        st.json([c.model_dump(mode="json") for c in plan.cleaning], expanded=False)
    st.markdown("**Steps**")
    st.dataframe(pd.DataFrame([{"step": s.step_id, "operation": s.op, "purpose": s.purpose, "parameters": json.dumps(s.params, sort_keys=True),
                                "filters": json.dumps([f.model_dump(mode="json") for f in s.filters]) if s.filters else "",
                                "method class": REGISTRY[s.op].method_class if s.op in REGISTRY else "?"} for s in plan.steps]), hide_index=True, width="stretch")
    for i in issues:
        (st.error if i.severity == "error" else st.warning)(f"[{i.step_id or 'plan'}] {i.code}: {i.message}")


def _run(ds, question: str, plan: Plan, plan_source: str, llm_from: int | None, llm) -> None:
    pipe = Pipeline(SETTINGS, _store(), llm)
    with st.status("Running analysis...", expanded=True) as status:
        def progress(state: str, msg: str) -> None:
            status.write(f"**{state}** — {msg}")
        res = pipe.run(ds, question, plan=plan, validation_enabled=st.session_state.get("validate", True), progress=progress,
                       plan_source=plan_source, llm_calls_from=llm_from)
        ok = res.outcome in ("validated_pass", "validated_warn", "unvalidated")
        status.update(label=f"Finished: {res.outcome}" + (f" — {res.message}" if res.message else ""), state="complete" if ok else "error", expanded=not ok)
    st.session_state["last_run_id"] = res.run_id
    if ok:
        st.success(f"Run {res.run_id} finished ({res.outcome}). Open the Results tab.")
    else:
        st.error(f"Run {res.run_id} did not complete cleanly ({res.outcome}): {res.message}. See the Results tab for the evidence.")


def _replan(new_question: str) -> None:
    """Button callback: runs before widgets are drawn, so the question box may be changed safely."""
    st.session_state["question"] = new_question
    st.session_state.pop("planned", None)
    st.session_state["_auto_plan"] = True


def tab_analyze(ds) -> None:
    prof = get_profile(ds, SETTINGS)
    s = _llm_status()
    llm_ready = s["reachable"] and s["model_available"]
    st.subheader("Ask a question")
    if not llm_ready:
        st.info("Natural-language planning needs the local language model (see the sidebar). You can still build a plan by hand below; execution, validation and reports do not need the model.")
    q = st.text_area("Analytical question", key="question", placeholder="e.g. Which categories have the highest average rating, and is size related to rating?", height=90)
    auto = st.session_state.pop("_auto_plan", False)
    if st.button("Create analysis plan", disabled=not (llm_ready and q.strip()), type="primary") or (auto and llm_ready and q.strip()):
        llm = make_client(_llm_cfg())
        n0 = len(llm.calls)
        with st.spinner("Planning agent working (the model may take a while on CPU)..."):
            po = Pipeline(SETTINGS, _store(), llm).plan_only(ds, q.strip())
        st.session_state["planned"] = {"po": po, "question": q.strip(), "llm": llm, "n0": n0}
    pl = st.session_state.get("planned")
    if pl:
        po = pl["po"]
        if po.status == "llm_unavailable":
            st.error(f"The language model is unavailable: {po.message}")
        elif po.status == "needs_clarification" and po.plan:
            st.warning(f"The planner needs a clarification: **{po.plan.clarification_question}**")
            ans = st.text_input("Your answer", key="clar")
            st.button("Re-plan with this answer", disabled=not ans.strip(), on_click=_replan,
                      args=(f"{pl['question']}\nClarification: {ans.strip()}",))
        elif po.status == "unsupported" and po.plan:
            st.error(f"Not supported by the available operations: {po.plan.unsupported_reason}")
        elif po.status == "failed" or po.plan is None:
            st.error(f"No valid plan could be produced after {po.attempts} attempt(s).")
            from datapilot.explain import diagnose_plan_issues
            diags = diagnose_plan_issues(po.issues, prof)
            st.markdown("**Why it failed and what to do**")
            for d in diags:
                st.markdown(f"- **Problem:** {d.reason}  \n  **Solution:** {d.solution}")
            hints = [d.hint for d in diags if d.hint]
            if hints:
                st.info("Suggested correction(s) to add to your question:\n\n" + "\n".join(f"- {h}" for h in hints[:4]))
                st.button("Retry planning with these corrections", key="retry_hints", on_click=_replan,
                          args=(pl["question"] + "\n" + " ".join(hints[:4]),))
            st.caption("You can also edit the question above, or build the plan by hand in the panel below.")
        else:
            if po.dropped:
                st.warning(f"Partial plan: the model's step(s) {', '.join(po.dropped)} were invalid and were removed. Check below that the remaining steps still answer your question "
                           "(the removed steps are listed under Assumptions); otherwise rephrase and re-plan.")
            st.success(f"Plan ready ({len(po.plan.steps)} steps). Review it, then approve to execute.")
            _plan_view(po.plan, po.issues)
            from datapilot.explain import apply_data_fixes, suggest_data_fixes
            fixes = suggest_data_fixes(prof)
            chosen = []
            if fixes:
                st.markdown("**Data problems found (optional fixes; the source file is never changed)**")
                for f in fixes:
                    if st.checkbox(f.label, key=f"fix_{f.fix_id}", help=f.detail):
                        chosen.append(f)
            if st.button("Approve and run", type="primary", key="approve"):
                _run(ds, pl["question"], apply_data_fixes(po.plan, chosen), "llm", pl["n0"], pl["llm"])

    with st.expander("Build a plan by hand (no language model needed)"):
        st.caption("Operations: " + ", ".join(f"`{k}`" for k in REGISTRY))
        op = st.selectbox("Show parameters and example for", sorted(REGISTRY))
        st.json({"description": REGISTRY[op].description, "assumptions": REGISTRY[op].assumptions, "example_params": REGISTRY[op].example}, expanded=False)
        numeric = [c.name for c in prof.columns if c.inferred_type == "numeric"][:3]
        template = {"status": "ready", "analysis_type": "descriptive", "question_restatement": "Descriptive summary", "assumptions": [],
                    "steps": ([{"step_id": "s1", "purpose": "summarise numeric columns", "op": "describe", "params": {"columns": numeric}}] if numeric else [])}
        txt = st.text_area("Plan JSON", value=json.dumps(template, indent=1), height=280, key=f"manual_plan_{ds.report.sha256[:12]}_{ds.table}")
        c1, c2 = st.columns(2)
        parsed, err = None, None
        try:
            parsed = Plan.model_validate_json(txt)
        except ValueError as e:
            err = str(e)[:600]
        if err:
            st.error(f"Plan is not valid JSON for the plan schema: {err}")
        if parsed is not None:
            sq = ds.extra.get("all_tables") if ds.kind == "sqlite" else None
            issues = validate_plan(parsed, prof, ds.kind, sq, SETTINGS.limits)
            for i in issues:
                (st.error if i.severity == "error" else st.warning)(f"[{i.step_id or 'plan'}] {i.code}: {i.message}")
            if not issues:
                st.success("Plan passes schema, allowlist, column and type checks.")
            if c1.button("Run manual plan", disabled=bool(errors_only(issues)) or not parsed.steps):
                _run(ds, "", parsed, "manual", None, None)


def show_run(run_id: str, key: str) -> None:
    row = _store().get(run_id)
    if row is None:
        st.error("Run not found.")
        return
    run_dir = Path(row["run_dir"])
    outcome = row.get("outcome") or row.get("state")
    msg = f"Run `{run_id}` — state {row['state']}, outcome **{outcome}**, validation **{row.get('validation_overall') or ('disabled' if not row['validation_enabled'] else 'n/a')}**"
    {"validated_pass": st.success, "validated_warn": st.warning, "unvalidated": st.warning}.get(outcome, st.error)(msg)
    if row.get("error"):
        st.error(row["error"])
    rj = run_dir / "report" / "report.json"
    if not rj.is_file():
        st.info("No report was produced for this run. Event log:")
        st.dataframe(pd.DataFrame(_store().events(run_id)), hide_index=True, width="stretch")
        return
    rep = json.loads(rj.read_text(encoding="utf-8"))
    t1, t2, t3, t4, t5, t6 = st.tabs(["Findings", "Plan", "Tables & charts", "Validation", "Evidence", "Metadata & downloads"])
    claims, verdicts = rep["claims"], {c["claim_id"]: c.get("verdict") for c in rep["claims"]}
    withheld = set(rep["withheld_claims"])
    with t1:
        if rep.get("narration"):
            st.subheader("Answer")
            st.markdown(rep["narration"])
            st.caption("Written by the language model from the computed results." if is_cie3() else
                       "Written by the language model from the verified results only; every number in it was matched against the computed results. The cited findings below are the evidence.")
            st.divider()
        if rep.get("summary"):
            st.subheader("Summary")
            st.markdown("\n\n".join(rep["summary"]))
            st.divider()
        if not rep["validated"] and not is_cie3():
            st.error("NOT VALIDATED — validation was disabled; nothing below has been checked.")
        for title, kind in (("Computed observations", "observation"), ("Interpretation (association/description only)", "interpretation"),
                            ("Limitations and uncertainty", "limitation"), ("Inconclusive", "inconclusive")):
            items = [c for c in claims if c["kind"] == kind and c["claim_id"] not in withheld]
            if items:
                st.subheader(title)
                for c in items:
                    tag = f"`{c['verdict']}`" if c.get("verdict") else "`unchecked`"
                    st.markdown(f"{tag} **{c['claim_id']}** {c['text']}  \n<sub>evidence: {', '.join(c['result_ids']) or '—'}</sub>", unsafe_allow_html=True)
        if withheld:
            st.subheader("Withheld: unsupported claims")
            fails = rep["validation"]["findings"] if rep["validation"] else []
            for c in claims:
                if c["claim_id"] in withheld:
                    why = "; ".join(f["message"] for f in fails if f["evidence"].get("claim_id") == c["claim_id"] and f["severity"] == "FAIL")
                    st.error(f"{c['claim_id']}: {why}")
        for r in rep["execution"]["results"]:
            if r["status"] != "ok":
                st.error(f"Step {r['step_id']} ({r['op']}) failed: {(r.get('error') or {}).get('message')}")
    with t2:
        _plan_view(Plan.model_validate(rep["plan"]), [])
    with t3:
        for r in rep["execution"]["results"]:
            if r["status"] != "ok":
                continue
            if r.get("chart") and r["chart"].get("path"):
                p = run_dir / "report" / "charts" / r["chart"]["path"]
                if p.is_file():
                    st.image(str(p), caption=f"{r['chart']['title']} [{r['result_id']}]")
            for tname, rows in r["tables"].items():
                if rows:
                    st.markdown(f"**{r['step_id']} · {r['op']} · {tname}** `{r['result_id']}`")
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with t4:
        v = rep["validation"]
        if not v:
            st.info("The validation agent is not part of the CIE3 build." if is_cie3() else "Validation was disabled for this run.")
        else:
            st.markdown(f"Overall: **{v['overall']}** (layers {', '.join(v['layers_run'])})")
            sev = st.multiselect("Show", ["FAIL", "WARN", "INFO", "PASS"], default=["FAIL", "WARN", "INFO"], key=f"sev_{key}")
            f = pd.DataFrame([{"severity": x["severity"], "layer": x["layer"], "check": x["check"], "result": x.get("result_id") or "", "message": x["message"]}
                              for x in v["findings"] if x["severity"] in sev])
            st.dataframe(f, hide_index=True, width="stretch")
    with t5:
        ids = [r["result_id"] for r in rep["execution"]["results"]]
        if ids:
            rid = st.selectbox("Result id", ids, key=f"rid_{key}")
            r = next(x for x in rep["execution"]["results"] if x["result_id"] == rid)
            st.json({k: r[k] for k in ("op", "status", "params", "filters", "n_rows_input", "n_rows_after_filter", "n_used", "n_dropped_missing", "values", "error")})
            if r["assumptions"]:
                st.dataframe(pd.DataFrame(r["assumptions"]), hide_index=True, width="stretch")
            if r["warnings"]:
                st.write(r["warnings"])
            st.markdown("**Claims citing this result**")
            for c in claims:
                if rid in c["result_ids"]:
                    st.write(f"- {c['claim_id']} ({c.get('verdict')}): {c['text']}")
    with t6:
        ex = rep["execution"]
        st.json({"dataset_sha256": ex["dataset_sha256"], "plan_hash": ex["plan_hash"], "cleaned_fingerprint": ex["cleaned_fingerprint"], "seed": ex["seed"],
                 "executor_version": ex["executor_version"], "execution_status": ex["status"], "elapsed_s": ex["elapsed_s"], "attempts": row.get("attempts"),
                 "llm_calls": rep["llm_calls"], "config": rep["config"], "versions": row.get("versions_json")}, expanded=False)
        rd = run_dir / "report"
        c1, c2, c3, c4 = st.columns(4)
        c1.download_button("report.html", (rd / "report.html").read_bytes(), f"datapilot_{run_id}.html", "text/html", key=f"h_{key}")
        c2.download_button("report.md", (rd / "report.md").read_bytes(), f"datapilot_{run_id}.md", "text/markdown", key=f"m_{key}")
        c3.download_button("report.json", rj.read_bytes(), f"datapilot_{run_id}.json", "application/json", key=f"j_{key}")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(rd.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(rd).as_posix())
            plan_file = run_dir / f"attempt{row.get('attempts') or 1}" / "plan.json"
            if plan_file.is_file():
                z.write(plan_file, "plan.json")
        c4.download_button("bundle.zip (report + charts + plan)", buf.getvalue(), f"datapilot_{run_id}.zip", "application/zip", key=f"z_{key}")


def tab_results() -> None:
    rid = st.session_state.get("last_run_id")
    if not rid:
        st.info("No run yet. Load a dataset, then create a plan (or build one by hand) in the Analyze tab.")
        return
    show_run(rid, "last")


def tab_history() -> None:
    runs = _store().list_runs(100)
    if not runs:
        st.info("No runs recorded yet.")
        return
    st.dataframe(pd.DataFrame([{"run": r["run_id"], "created (UTC)": r["created_at"], "dataset": r["dataset_name"], "plan": r["plan_source"],
                                "question": (r["question"] or "")[:80], "outcome": r["outcome"] or r["state"], "validation": r["validation_overall"] or ("off" if not r["validation_enabled"] else "")}
                               for r in runs]), hide_index=True, width="stretch")
    rid = st.selectbox("Open run", [r["run_id"] for r in runs])
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Reproduce (re-execute stored plan)"):
        with st.spinner("Re-executing..."):
            try:
                out = reproduce(Path(_store().get(rid)["run_dir"]), SETTINGS)
                (st.success if out["reproducible"] else st.error)(
                    "Identical results on re-execution." if out["reproducible"] else f"Results differ: {out.get('reason') or out['mismatches'][:3]}")
            except (OSError, ValueError, IngestionError) as e:
                st.error(f"Cannot reproduce this run: {e}")
    if c2.button("Delete run files"):
        _store().delete_run(rid)
        st.rerun()
    show_run(rid, "hist")


def tab_about() -> None:
    st.markdown("""
**What this is.** A research prototype. The language model (if configured) only *plans*: it never computes numbers. All values come from allowlisted
pandas/NumPy/SciPy/SQLite operations executed in a separate worker process; a validation stage recomputes statistics independently, checks method
suitability and checks that every report number is linked to a stored result.

**Privacy and retention.** Uploaded files are stored under `data/uploads/` and run artefacts under `data/runs/` until you delete them (History → Delete run
files). Nothing is sent to a cloud service by DataPilot; the model server is whatever `DATAPILOT_OLLAMA_HOST` points to. Only schema and aggregate
summaries (never full datasets) are placed in prompts. A local model does not by itself guarantee privacy.

**Limits.** Process isolation is not a security sandbox. Independence, linearity and the missing-data mechanism cannot be verified from data. Results are
association/description, not causal. See `docs/SECURITY.md` and `docs/LIMITATIONS.md`.
""")


def main() -> None:
    sidebar()
    ds = st.session_state.get("ds")
    tabs = st.tabs(["Data & profile", "Analyze", "Results", "History", "About"])
    with tabs[0]:
        if ds is None:
            st.info("Choose a registered public dataset or upload a CSV/SQLite file in the sidebar.")
        else:
            tab_data(ds)
    with tabs[1]:
        if ds is None:
            st.info("Load a dataset first.")
        else:
            tab_analyze(ds)
    with tabs[2]:
        tab_results()
    with tabs[3]:
        tab_history()
    with tabs[4]:
        tab_about()


main()
