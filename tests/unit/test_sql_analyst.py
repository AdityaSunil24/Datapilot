"""Open-ended questions: the LLM writes SQL, DataPilot guards, probes and repairs it. Uses scripted replies (StubLLM), not a model."""
import json

import pandas as pd

from datapilot.planning.planner import plan_question
from datapilot.planning.sql_analyst import derived_rules
from datapilot.profiling import profile_dataframe
from tests.conftest import StubLLM


def _df(n=240):
    return pd.DataFrame({
        "city": ["Paris", "Rome", "Oslo", "Kyiv"] * (n // 4),
        "sales": [f"${(k % 50) * 10 + 5:,}" for k in range(n)],  # number stored as text
        "day": pd.Series(pd.date_range("2021-01-01", periods=n)).dt.strftime("%d/%m/%Y"),  # dates stored as text (day first)
        "qty": [k % 9 for k in range(n)],
    })


def _form(**kw):
    base = dict(status="ready", restatement="r", assumptions=["a"], queries=[{"purpose": "total sales by city", "sql": 'SELECT "city", SUM("sales__num") AS total, COUNT(*) AS n FROM data GROUP BY "city"'}])
    return json.dumps({**base, **kw})


def test_derived_columns_are_inferred_from_the_data_not_from_names():
    df = _df()
    names = {getattr(r, "output_column", None) or f"{r.column}__{'date' if r.rule == 'parse_date' else 'num'}" for r in derived_rules(profile_dataframe(df), df)}
    assert names == {"sales__num", "day__date"}


def test_valid_sql_becomes_a_ready_plan(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "sql")
    df = _df()
    out = plan_question("total sales by city", profile_dataframe(df), StubLLM(replies=[_form()]), df=df)
    assert out.status == "ready" and out.plan.steps[0].op == "sql_query" and out.attempts == 1
    assert {r.rule for r in out.plan.cleaning} == {"to_numeric", "parse_date"}


def test_a_query_with_an_unknown_column_is_sent_back_with_the_database_error(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "sql")
    df = _df()
    bad = _form(queries=[{"purpose": "revenue", "sql": 'SELECT SUM("revenue") FROM data'}])
    llm = StubLLM(replies=[bad, _form()])
    out = plan_question("total sales", profile_dataframe(df), llm, df=df)
    assert out.status == "ready" and out.attempts == 2
    assert "revenue" in json.dumps(llm.seen[1])  # the error text reached the model


def test_writes_are_rejected_then_repaired(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "sql")
    df = _df()
    evil = _form(queries=[{"purpose": "drop it", "sql": "DROP TABLE data"}])
    out = plan_question("q", profile_dataframe(df), StubLLM(replies=[evil, _form()]), df=df)
    assert out.status == "ready" and all(s.params["query"].upper().startswith("SELECT") for s in out.plan.steps)


def test_missing_concept_asks_instead_of_substituting(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "sql")
    df = _df()
    f = json.dumps({"status": "needs_clarification", "clarification_question": "No column holds profit; do you mean sales?", "queries": []})
    out = plan_question("which city is most profitable", profile_dataframe(df), StubLLM(replies=[f]), df=df)
    assert out.status == "needs_clarification" and "profit" in out.plan.clarification_question


def test_auto_mode_hands_open_ended_intents_to_the_sql_analyst(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "auto")
    df = _df()
    intent = json.dumps(dict(task="open_ended", measure="none", group_by="none", other_column="none", aggregate="mean", direction="highest", top_n=3,
                             filters=[], missing_concept="none", restatement="r"))
    out = plan_question("monthly sales trend", profile_dataframe(df), StubLLM(replies=[intent, _form()]), df=df)
    assert out.status == "ready" and out.plan.steps[0].op == "sql_query"


def test_unusable_sql_falls_back_to_the_free_form_planner(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "sql")
    df = _df()
    out = plan_question("q", profile_dataframe(df), StubLLM(replies=["not json", "not json", "not json", "not json"]), df=df)
    assert out.status in ("failed", "llm_unavailable") or out.plan is None or out.plan.status != "ready"


def test_time_grain_questions_skip_the_fixed_templates(monkeypatch):
    """'each year' needs a date part, which the fixed templates cannot take: they would count raw date strings and answer a different question."""
    monkeypatch.setenv("DATAPILOT_PLANNER", "auto")
    df = _df()
    for q in ("how many rows per year", "monthly sales trend", "sales over time", "orders by month"):
        llm = StubLLM(replies=[_form()])  # ONLY a SQL reply is scripted: if the intent planner ran first it would consume it and fail
        out = plan_question(q, profile_dataframe(df), llm, df=df)
        assert out.status == "ready" and out.plan.steps[0].op == "sql_query", q
        assert len(llm.seen) == 1, q
