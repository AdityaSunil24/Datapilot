import json
import subprocess
import sys

import pandas as pd
import pytest

from datapilot.reporting.report_builder import to_html, Block
from datapilot.workflow.pipeline import Pipeline
from tests.conftest import ROOT, make_ds, plan_of


def test_report_escapes_hostile_data(settings, store, tmp_path):
    """SYNTHETIC TEST FIXTURE: a column, a group label and a filename carry HTML/markdown injection."""
    evil = "<script>alert(1)</script>"
    df = pd.DataFrame({evil: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "g": ["<img src=x onerror=alert(2)>", "b"] * 3})
    ds = make_ds(tmp_path, df, "x<b>.csv" if __import__("os").name != "nt" else "x&amp;b.csv")  # < > are illegal in Windows file names
    plan = plan_of({"op": "describe", "params": {"columns": [evil]}}, {"op": "group_aggregate", "params": {"group_by": ["g"], "target": evil}})
    res = Pipeline(settings, store, None).run(ds, "", plan=plan)
    assert res.state.value == "DONE"
    html_out = res.report.html
    assert "<script>" not in html_out and "<img src=x" not in html_out and "&lt;script&gt;" in html_out


def test_html_renderer_escapes_everything():
    out = to_html([Block("p", "a <b>bold</b> `<i>`"), Block("table", headers=["<h>"], rows=[["<td>"]])], __import__("pathlib").Path("."), "<t>")
    assert "<b>bold" not in out and "<td>&lt" not in out.replace("<td>&lt;td&gt;", "") or "&lt;td&gt;" in out
    assert "<title>&lt;t&gt;</title>" in out


def test_store_crud_and_delete(store, tmp_path):
    d = tmp_path / "rundir"
    d.mkdir()
    (d / "f").write_text("x")
    store.create_run("a", dataset_name="d", run_dir=str(d), config_json={"k": 1})
    store.event("a", "S", "msg")
    store.update("a", outcome="ok", plan_json={"p": 1})
    row = store.get("a")
    assert row["config_json"] == {"k": 1} and row["plan_json"] == {"p": 1} and store.events("a")[0]["message"] == "msg"
    with pytest.raises(KeyError):
        store.update("a", evil_column=1)
    assert store.delete_run("a") and store.get("a") is None and not d.exists() and not store.delete_run("a")


@pytest.mark.realdata
def test_cli_run_plan_profile_and_rerun(tmp_path):
    env = {**{k: v for k, v in __import__("os").environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE")}, "DATAPILOT_DATA_DIR": str(tmp_path / "d")}  # SYSTEMROOT is required by Windows sockets
    plan = tmp_path / "plan.json"
    plan.write_text(plan_of({"op": "describe", "params": {"columns": ["body_mass_g"]}}).model_dump_json())
    data = str(ROOT / "data/real/penguins/penguins.csv")
    run = lambda *a: subprocess.run([sys.executable, "-m", "datapilot.cli", *a], capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)
    p = run("profile", "--data", data)
    assert p.returncode == 0 and json.loads(p.stdout)["n_rows"] == 344
    r = run("run-plan", "--data", data, "--plan", str(plan))
    assert r.returncode == 0 and "outcome=validated" in r.stdout, r.stdout + r.stderr
    run_dir = next((tmp_path / "d" / "runs").iterdir())
    rr = run("rerun", "--run-dir", str(run_dir))
    assert rr.returncode == 0 and json.loads(rr.stdout)["reproducible"] is True
    assert run("ask", "--data", data, "--question", "q").returncode == 1  # no model server: honest failure, nonzero exit
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"")
    assert run("profile", "--data", str(bad)).returncode == 2


@pytest.mark.realdata
def test_streamlit_app_states(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(ROOT / "data"))  # registered real datasets live here
    monkeypatch.setenv("DATAPILOT_OLLAMA_HOST", "http://127.0.0.1:9")
    at = AppTest.from_file(str(ROOT / "app/ui.py"), default_timeout=90).run()
    assert not at.exception
    assert any("not reachable" in e.value for e in at.sidebar.error)  # model absence is stated, not hidden
    sel = next(s for s in at.sidebar.selectbox if s.label == "Dataset")
    sel.select("penguins: penguins.csv").run()
    assert not at.exception and ("Rows", "344") in [(m.label, m.value) for m in at.metric]
    # Analyze tab: the NL planning button is disabled without a model; the manual plan runs for real
    assert next(b for b in at.button if b.label == "Create analysis plan").disabled
    run_btn = next(b for b in at.button if b.label == "Run manual plan")
    run_btn.click().run()
    assert not at.exception
    assert any("finished" in s.value for s in at.success), [e.value for e in at.error]
