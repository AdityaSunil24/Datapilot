"""linear_regression op: real-data end-to-end (Palmer Penguins) + labelled SYNTHETIC edge cases."""
import numpy as np
import pandas as pd
import pytest

from datapilot.workflow.pipeline import Pipeline, State
from tests.conftest import make_ds, plan_of

STEP = {"op": "linear_regression", "params": {"y": "body_mass_g", "x": ["flipper_length_mm", "bill_length_mm"]}}


@pytest.mark.realdata
def test_regression_real_data_validates_and_matches_numpy(settings, store, penguins):
    res = Pipeline(settings, store, None).run(penguins, "", plan=plan_of(STEP))
    assert res.state is State.DONE and res.validation.overall in ("PASS", "WARN")
    assert any(f.layer == "B" and f.check == "independent_recompute" and f.severity == "PASS" for f in res.validation.findings)
    r = res.record.results[0]
    d = penguins.df[["body_mass_g", "flipper_length_mm", "bill_length_mm"]].dropna()
    X = np.column_stack([np.ones(len(d)), d[["flipper_length_mm", "bill_length_mm"]].to_numpy(float)])
    beta = np.linalg.lstsq(X, d["body_mass_g"].to_numpy(float), rcond=None)[0]
    assert r.values["n"] == len(d)
    assert [c["coef"] for c in r.tables["coefficients"]] == pytest.approx(list(beta), rel=1e-9)
    assert "not causal" in res.report.md_path.read_text().lower()


def test_collinear_predictors_rejected_and_high_vif_warned(settings, store, tmp_path):
    # SYNTHETIC (labelled): x2 = x1 + tiny noise -> VIF huge; exact duplicate -> op error
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=100)
    df = pd.DataFrame({"y": 2 * x1 + rng.normal(size=100), "x1": x1, "x2": x1 + rng.normal(scale=0.01, size=100), "x3": x1 * 1.0})
    ds = make_ds(tmp_path, df)
    res = Pipeline(settings, store, None).run(ds, "", plan=plan_of({"op": "linear_regression", "params": {"y": "y", "x": ["x1", "x2"]}}))
    assert any(f.layer == "C" and f.severity == "WARN" and "VIF" in f.message for f in res.validation.findings)
    res2 = Pipeline(settings, store, None).run(ds, "", plan=plan_of({"op": "linear_regression", "params": {"y": "y", "x": ["x1", "x3"]}}))
    assert res2.record.results[0].status != "ok"


def test_tampered_coefficient_fails_validation(settings, store, tmp_path):
    from datapilot.validation.validator import validate
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    ds = make_ds(tmp_path, pd.DataFrame({"y": 3 * x + rng.normal(size=60), "x": x}))
    pl = Pipeline(settings, store, None)
    plan = plan_of({"op": "linear_regression", "params": {"y": "y", "x": ["x"]}})
    res = pl.run(ds, "", plan=plan)
    rec = res.record
    rec.results[0].tables["coefficients"][1]["coef"] += 0.5
    v = validate(plan, rec, ds, [], res.run_dir / "tamper", ('A', 'B', 'C'))
    assert v.overall == "FAIL" and any(f.layer == "B" and f.severity == "FAIL" for f in v.findings)


def test_non_ascii_values_survive_worker_roundtrip(tmp_path):
    """Windows defaults text I/O to cp1252; app names like 'Ɛə' must not crash result writing."""
    import pandas as pd
    from datapilot.ingestion import load_dataset
    from datapilot.tools.executor import execute_isolated
    from datapilot.planning.schemas import Plan
    p = tmp_path / "a.csv"
    pd.DataFrame({"App": ["Əpp", "日本語", "café"] * 4, "Rating": [4.1, 4.5, 3.9] * 4}).to_csv(p, index=False, encoding="utf-8")
    ds = load_dataset(p)
    plan = Plan.model_validate({"question_restatement": "q", "analysis_type": "descriptive", "steps": [
        {"step_id": "s1", "op": "value_counts", "purpose": "count apps", "params": {"column": "App", "top_n": 5}}]})
    rec = execute_isolated(ds, plan, tmp_path / "out")
    assert rec.status == "ok", rec.error


def test_planner_autofixes_text_stored_numbers(tmp_path):
    """Play-Store-style file: LLM uses text 'Reviews' without a cleaning rule; planner adds to_numeric itself."""
    import json
    import pandas as pd
    from datapilot.ingestion import load_dataset
    from datapilot.profiling import profile_dataframe
    from datapilot.planning.planner import plan_question
    from tests.conftest import StubLLM
    p = tmp_path / "play.csv"
    pd.DataFrame({"App": [f"app{i}" for i in range(300)], "Reviews": [f"{i * 7:,}" for i in range(300)],
                  "Rating": [3 + (i % 20) / 10 for i in range(300)]}).to_csv(p, index=False)
    ds = load_dataset(p)
    prof = profile_dataframe(ds.df)
    bad = {"status": "ready", "analysis_type": "descriptive", "question_restatement": "q", "steps": [
        {"step_id": "s1", "purpose": "mean reviews by app", "op": "group_aggregate",
         "params": {"aggs": ["mean"], "group_by": ["App"], "min_group_size": 1, "target": "Reviews"}}]}
    out = plan_question("which app has highest review", prof, StubLLM(replies=[json.dumps(bad)]))
    assert out.status == "ready", out.issues
    assert out.plan.cleaning and out.plan.cleaning[0].column == "Reviews"
    assert out.plan.steps[0].params["target"] == "Reviews__num"


def test_group_aggregate_n_used_counts_rows_cut_by_top_n_and_min_group_size(tmp_path):
    """Run 20261101-091235: top_n + min_group_size made n_used undercount; validator (layer B) flagged it."""
    import pandas as pd
    from datapilot.ingestion import load_dataset
    from datapilot.planning.schemas import Plan
    from datapilot.tools.executor import execute_isolated
    from datapilot.validation.validator import validate
    p = tmp_path / "g.csv"
    pd.DataFrame({"g": [f"k{i % 40}" if i % 5 else f"s{i}" for i in range(400)], "v": [float(i) for i in range(400)]}).to_csv(p, index=False)
    ds = load_dataset(p)
    plan = Plan.model_validate({"status": "ready", "analysis_type": "descriptive", "steps": [
        {"step_id": "s1", "purpose": "top group by mean", "op": "group_aggregate",
         "params": {"group_by": ["g"], "target": "v", "aggs": ["mean"], "min_group_size": 2, "top_n": 1}}]})
    rec = execute_isolated(ds, plan, tmp_path / "out")
    assert rec.results[0].n_used == 400
    vr = validate(plan, rec, ds, None, layers=("A", "B"))
    assert vr.overall != "FAIL", [f.message for f in vr.findings if f.severity == "FAIL"]
