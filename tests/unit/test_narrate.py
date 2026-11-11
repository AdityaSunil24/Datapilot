"""The LLM-written answer is used only when every number in it traces to a computed result."""
from types import SimpleNamespace as NS

from datapilot.reporting.narrate import narrate, verify_narration

EV = [{"result_id": "R1", "op": "group_aggregate", "what": {}, "n_rows_used": 10357, "values": {"n_groups_total": 523},
       "tables": {"groups": [{"Category": "GAME", "mean": 4.25, "n": 1144}, {"Category": "FAMILY", "mean": 4.19, "n": 1832}]}, "warnings": []},
      {"result_id": "R2", "op": "describe", "what": {}, "n_rows_used": 1, "values": {"total": 78143257, "share": 0.125}, "tables": {}, "warnings": []}]
Q = "Which category has the highest average rating?"


def test_true_statements_pass():
    assert verify_narration("GAME has the highest average rating, 4.25, across 1,144 apps [R1].", EV, Q) == []
    assert verify_narration("About 78 million in total [R2], which is 12.5% of the base [R2].", EV, Q) == []
    assert verify_narration("Rounded, GAME scores 4.3 [R1].", EV, Q) == []


def test_invented_or_computed_numbers_and_bad_citations_fail():
    assert verify_narration("GAME has an average of 4.52 [R1].", EV, Q)
    assert verify_narration("GAME is 0.06 above FAMILY [R1].", EV, Q)  # a difference nobody computed
    assert verify_narration("The total is 80 million [R2].", EV, Q)
    assert verify_narration("Total 78143256 [R2].", EV, Q)             # off by one is not rounding at full precision
    assert verify_narration("GAME rated 4.25 [R9].", EV, Q)            # result id does not exist


class _LLM:
    def __init__(self, text):
        self.text, self.seen = text, []

    def chat(self, messages, json_schema=None, purpose=""):
        self.seen.append(messages)
        return NS(text=self.text)


def _rec(status="ok"):
    r = NS(result_id="R1", op="group_aggregate", status=status, params={}, n_used=3, values={"a": 4.25}, tables={"groups": [{"g": "x", "mean": 4.25}]}, warnings=[])
    return NS(results=[r])


def _val(overall="PASS", failed=()):
    return NS(overall=overall, failed_result_ids=lambda: set(failed))


def test_good_text_is_used_and_bad_text_is_dropped(monkeypatch):
    monkeypatch.setenv("DATAPILOT_NARRATE", "1")  # conftest turns narration off globally
    assert narrate(Q, _rec(), _val(), _LLM("x leads with 4.25 [R1].")).text == "x leads with 4.25 [R1]."
    n = narrate(Q, _rec(), _val(), _LLM("x leads with 9.99 [R1]."))
    assert n.text is None and n.problems


def test_no_answer_is_written_for_failed_validation_or_without_a_question(monkeypatch):
    monkeypatch.setenv("DATAPILOT_NARRATE", "1")
    llm = _LLM("x leads with 4.25 [R1].")
    assert narrate(Q, _rec(), _val("FAIL", ["R1"]), llm).text is None and llm.seen == []
    assert narrate("", _rec(), _val(), llm).text is None
    assert narrate(Q, _rec(), _val(failed=["R1"]), llm).text is None  # the only result was withheld
    monkeypatch.setenv("DATAPILOT_NARRATE", "0")
    assert narrate(Q, _rec(), _val(), llm).text is None
