import pandas as pd
from datapilot.explain import (apply_data_fixes, build_summary, column_hints, diagnose_plan_issues, diagnose_step_error, suggest_data_fixes)
from datapilot.planning.plan_validator import PlanIssue
from datapilot.planning.schemas import Plan
from datapilot.profiling import profile_dataframe


def _df():
    n = 300
    d = pd.DataFrame({"Category": ["a", "b", "c"] * 100, "Rating": [3 + (i % 20) / 10 for i in range(n)],
                      "Fuel Usage": [float(i % 7) for i in range(n)], "Reviews": [f"{i:,}" for i in range(n)]})
    d.loc[5, "Rating"] = 19.0
    return pd.concat([d, d.iloc[[1, 2]]], ignore_index=True)  # 2 duplicates


def test_hints_map_words_to_columns_and_flag_unmatched():
    prof = profile_dataframe(_df())
    h = column_hints("which category has the highest average consumption of rating", prof)
    assert 'column "Category"' in h and 'column "Rating"' in h and "rank=descending" in h and "aggregate=mean" in h
    assert "NO COLUMN NAME MATCHES" in h and "consumption" in h and "Reviews" in h  # unmatched term + numbers-as-text listed


def test_diagnoses_give_reason_solution_and_hint():
    prof = profile_dataframe(_df())
    d = diagnose_plan_issues([PlanIssue(code="UNKNOWN_COLUMN", step_id="s1", message="x: column 'Ratng' not found.")], prof)[0]
    assert "Ratng" in d.reason and "Rating" in d.solution and "Rating" in d.hint
    why, fix = diagnose_step_error("ttest_welch", "all groups have fewer than min_group_size=5 observations")
    assert "not enough" in why and "min_group_size" in fix


def test_data_fixes_are_applied_to_plan_and_summary_explains():
    prof = profile_dataframe(_df())
    fx = suggest_data_fixes(prof)
    assert {f.kind for f in fx} == {"drop_duplicates", "exclude_extreme"}
    plan = Plan.model_validate({"step_id": None} if False else {"status": "ready", "analysis_type": "descriptive", "steps": [
        {"step_id": "s1", "purpose": "mean rating by category", "op": "group_aggregate",
         "params": {"group_by": ["Category"], "target": "Rating", "aggs": ["mean"], "min_group_size": 1}}]})
    p2 = apply_data_fixes(plan, fx)
    assert p2.cleaning[0].rule == "drop_duplicates"
    assert p2.steps[0].filters[0].column == "Rating" and p2.steps[0].filters[0].op == "le" and p2.steps[0].filters[0].value == 4.9
    assert any("User-approved fix" in a for a in p2.assumptions)


def test_planner_salvages_valid_steps_when_one_step_uses_a_result_name_as_column():
    import json
    from datapilot.planning.planner import plan_question
    from tests.conftest import StubLLM
    prof = profile_dataframe(_df())
    bad = {"status": "ready", "analysis_type": "descriptive", "question_restatement": "q", "steps": [
        {"step_id": "s1", "purpose": "mean by category", "op": "group_aggregate",
         "params": {"group_by": ["Category"], "target": "Fuel Usage", "aggs": ["mean"], "min_group_size": 1}},
        {"step_id": "s2", "purpose": "chart the means", "op": "chart", "params": {"kind": "bar", "x": "Category", "y": "mean", "agg": "mean"}}]}
    out = plan_question("avg fuel usage by category", prof, StubLLM(replies=[json.dumps(bad)]))
    assert out.status == "ready" and [s.step_id for s in out.plan.steps] == ["s1"] and out.dropped == ["s2"]
    assert any("PARTIAL PLAN" in a for a in out.plan.assumptions)


def test_openai_compatible_client_against_a_local_fake_server():
    import json as _j
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from datapilot.config import LLMConfig
    from datapilot.planning.llm import make_client
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code, obj):
            b = _j.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            seen["auth"] = self.headers.get("Authorization"); self._send(200, {"data": [{"id": "m1"}]})
        def do_POST(self):
            body = _j.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.setdefault("formats", []).append((body.get("response_format") or {}).get("type"))
            if (body.get("response_format") or {}).get("type") == "json_schema":
                return self._send(400, {"error": "unsupported"})
            self._send(200, {"choices": [{"message": {"content": '{"status":"ready"}'}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = LLMConfig(provider="openai", api_base=f"http://127.0.0.1:{srv.server_port}/v1", api_key="sk-secret-123", model="m1")
    c = make_client(cfg)
    st = c.status()
    assert st["reachable"] and st["model_available"] and seen["auth"] == "Bearer sk-secret-123"
    r = c.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], json_schema={"type": "object"})
    srv.shutdown()
    assert r.text == '{"status":"ready"}' and seen["formats"] == ["json_schema", "json_object"] and r.completion_tokens == 2
    assert "sk-secret-123" not in str(cfg.public_dict()) and "api_key" not in cfg.public_dict()
