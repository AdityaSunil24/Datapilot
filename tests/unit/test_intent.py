import json

import pandas as pd

from datapilot.planning.intent import intent_schema
from datapilot.planning.planner import plan_question
from datapilot.profiling import profile_dataframe
from tests.conftest import StubLLM


def _prof():
    n = 200
    d = pd.DataFrame({"item": [f"i{k % 40}" for k in range(n)], "kind": ["a", "b"] * 100, "score": [float(k % 31) for k in range(n)],
                      "cost": [f"{k * 3:,}" for k in range(n)], "size": [float(k % 13) for k in range(n)]})
    return profile_dataframe(d)


def _form(**kw):
    base = dict(task="ranking", measure="none", group_by="none", other_column="none", aggregate="mean", direction="highest", top_n=3,
                filters=[], missing_concept="none", restatement="r")
    return json.dumps({**base, **kw})


def test_schema_only_allows_real_columns():
    sc = intent_schema(_prof())["properties"]
    assert "score" in sc["measure"]["enum"] and "cost" in sc["measure"]["enum"]      # numbers stored as text are measures
    assert "item" in sc["group_by"]["enum"] and "score" not in sc["group_by"]["enum"] and "mean" not in sc["measure"]["enum"]


def test_ranking_intent_builds_a_valid_plan_with_automatic_cleaning(intent_mode):
    out = plan_question("which item has the highest cost", _prof(), StubLLM(replies=[_form(measure="cost", group_by="item")]))
    assert out.status == "ready" and out.plan.cleaning[0].column == "cost"
    s1 = out.plan.steps[0]
    assert s1.op == "group_aggregate" and s1.params["target"] == "cost__num" and s1.params["group_by"] == ["item"] and s1.params["top_n"] == 3


def test_compare_two_groups_uses_welch_and_relationship_uses_correlation(intent_mode):
    out = plan_question("does score differ by kind", _prof(), StubLLM(replies=[_form(task="compare_groups", measure="score", group_by="kind")]))
    assert [s.op for s in out.plan.steps][:2] == ["group_aggregate", "ttest_welch"]
    out = plan_question("is score related to size", _prof(), StubLLM(replies=[_form(task="relationship", measure="score", other_column="size")]))
    assert out.plan.steps[0].op == "correlation" and out.plan.analysis_type == "association"


def test_concept_without_a_column_asks_for_clarification_instead_of_guessing(intent_mode):
    llm = StubLLM(replies=[_form(measure="score", group_by="item", missing_concept="sentiment")])
    out = plan_question("which item is most positive", _prof(), llm)
    assert out.status == "needs_clarification" and "sentiment" in out.plan.clarification_question and "score" in out.plan.clarification_question
    assert len(llm.calls) == 1


def test_unsupported_and_fallback_to_freeform_on_unusable_output(intent_mode):
    out = plan_question("predict next year", _prof(), StubLLM(replies=[_form(task="unsupported")]))
    assert out.status == "unsupported"
    good = {"status": "ready", "analysis_type": "descriptive", "question_restatement": "q", "steps": [
        {"step_id": "s1", "purpose": "describe score", "op": "describe", "params": {"columns": ["score"]}}]}
    out = plan_question("describe score", _prof(), StubLLM(replies=["not json", json.dumps(good)]))   # intent unusable -> free-form planner
    assert out.status == "ready" and out.plan.steps[0].op == "describe"


def test_ollama_timeout_is_reported_as_slow_not_unreachable_and_thinking_flag_follows_the_setting(monkeypatch):
    import requests
    from dataclasses import replace
    from datapilot.config import LLMConfig
    from datapilot.planning.llm import LLMUnavailable, OllamaClient
    sent = {}

    class S:
        trust_env = True
        def post(self, url, json=None, timeout=None):
            sent.update(json)
            raise requests.ReadTimeout("slow")

    c = OllamaClient(replace(LLMConfig(), model="qwen3:14b", request_timeout_s=5, think=False))
    monkeypatch.setattr(c, "_session", lambda: S())
    try:
        c.chat([{"role": "user", "content": "x"}])
        raise AssertionError("expected LLMUnavailable")
    except LLMUnavailable as e:
        assert "did not answer within 5 s" in str(e) and "cannot reach" not in str(e)
    assert sent["think"] is False and sent["keep_alive"] == "30m"


def test_full_column_name_beats_partial_word_match_and_list_items_runs(tmp_path, intent_mode):
    from datapilot.explain import column_hints
    from datapilot.ingestion import load_dataset
    from datapilot.tools.executor import execute_isolated
    n = 120
    df = pd.DataFrame({"App": [f"a{i}" for i in range(n)], "Content Rating": ["Everyone", "Teen", "Mature"] * 40, "Rating": [3 + (i % 20) / 10 for i in range(n)]})
    p = tmp_path / "t.csv"; df.to_csv(p, index=False)
    ds = load_dataset(p); prof = profile_dataframe(ds.df)
    h = column_hints("list of apps in each category of content Rating", prof)
    assert 'EXACT: the question contains the full column name "Content Rating"' in h and '~ column "Rating"' not in h
    out = plan_question("list of apps in each category of content Rating", prof, StubLLM(replies=[_form(task="list_items", group_by="Content Rating", other_column="App")]))
    assert out.status == "ready" and [s.op for s in out.plan.steps] == ["sql_query", "sql_query"]
    rec = execute_isolated(ds, out.plan, tmp_path / "o")
    assert all(r.status == "ok" for r in rec.results), [r.error for r in rec.results]
    assert len(rec.results[1].tables["rows"]) == n
    # a "summary" that names a grouping column becomes a breakdown of that column (not statistics of the first numeric column)
    out = plan_question("overview by content rating", prof, StubLLM(replies=[_form(task="summary", group_by="Content Rating")]))
    assert out.plan.steps[0].op == "value_counts" and out.plan.steps[0].params["column"] == "Content Rating"
