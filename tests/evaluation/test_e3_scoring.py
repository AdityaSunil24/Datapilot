"""E3 harness pieces that do not need a model. The harness itself is NOT run here (no LLM reachable)."""
import subprocess
import sys

from experiments.run_e3 import extract_numbers, score


def test_extract_numbers():
    assert extract_numbers("@mean_fare[34.65], n=1,234 and -0.5 and 1e3") == [34.65, 1234.0, -0.5, 1000.0]


def test_score_uses_e1_tolerance_rule():
    s = score([34.649, 99.0], {"mean_fare": "34.65", "other": "1.00"})
    assert s["hits"] == {"mean_fare": True, "other": False} and not s["all_correct"] and s["n_hit"] == 1


def test_blocked_without_model_produces_no_results(tmp_path):
    r = subprocess.run([sys.executable, "-m", "experiments.run_e3", "--out", str(tmp_path / "e3")],
                       capture_output=True, text=True, env={**{k: v for k, v in __import__("os").environ.items() if k in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME", "USERPROFILE")},
                            "DATAPILOT_OLLAMA_HOST": "http://127.0.0.1:9"})
    assert r.returncode == 3 and "BLOCKED" in r.stderr and not list(tmp_path.iterdir())


def test_harness_loop_runs_end_to_end_with_labelled_test_double(tmp_path):
    """TEST DOUBLE model: checks the harness plumbing (arms, scoring, summary) - these numbers mean nothing about any model."""
    import json
    from experiments.run_e3 import main
    from tests.conftest import StubLLM
    plan = {"status": "ready", "analysis_type": "descriptive", "question_restatement": "mean fare",
            "steps": [{"step_id": "s1", "purpose": "mean of Fare", "op": "describe", "params": {"columns": ["Fare"]}}]}
    llm = StubLLM(replies=[plan])
    rc = main(tmp_path / "e3", 1, "BC", llm=llm, only={0})
    s = json.loads((tmp_path / "e3.summary.json").read_text())
    assert rc == 0 and s["arms"]["B"]["runs"] == 1 and s["arms"]["C"]["runs"] == 1
    assert s["arms"]["C"]["question_all_correct"] == 1.0 and s["arms"]["B"]["errors"] == 0
