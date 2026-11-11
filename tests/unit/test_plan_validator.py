import pandas as pd
import pytest

from datapilot.planning.plan_validator import errors_only, validate_plan
from datapilot.profiling import profile_dataframe
from tests.conftest import plan_of

DF = pd.DataFrame({"txt": ["1,000", "2,000", "3,000"] * 10, "num": [float(i) for i in range(30)], "cat": ["a", "b", "c"] * 10,
                   "bin": ["x", "y"] * 15, "num2": [float(i % 7) for i in range(30)]})  # SYNTHETIC TEST FIXTURE
P = profile_dataframe(DF)


def codes(plan):
    return {i.code for i in errors_only(validate_plan(plan, P))}


def test_valid_plan_has_no_errors():
    assert not errors_only(validate_plan(plan_of({"op": "correlation", "params": {"x": "num", "y": "num2"}},
                                                 {"op": "ttest_welch", "params": {"value": "num", "group": "bin"}}), P))


@pytest.mark.parametrize("step,code", [
    ({"op": "exec_shell", "params": {}}, "UNKNOWN_OP"),
    ({"op": "correlation", "params": {"x": "num", "y": "ghost"}}, "UNKNOWN_COLUMN"),
    ({"op": "correlation", "params": {"x": "txt", "y": "num"}}, "TYPE_MISMATCH"),
    ({"op": "correlation", "params": {"x": "num", "y": "num"}}, "DEGENERATE"),
    ({"op": "ttest_welch", "params": {"value": "num", "group": "cat"}}, "NEED_TWO_GROUPS"),
    ({"op": "ttest_welch", "params": {"value": "num", "group": "bin", "bogus": 1}}, "INVALID_PARAMS"),
    ({"op": "chart", "params": {"kind": "hist"}}, "INVALID_PARAMS"),
    ({"op": "group_aggregate", "params": {"group_by": ["cat"], "aggs": ["mean"]}}, "INVALID_PARAMS"),
    ({"op": "describe", "params": {"columns": ["num"]}, "filters": [{"column": "cat", "op": "gt", "value": 1}]}, "FILTER_TYPE"),
    ({"op": "sql_query", "params": {"query": "DROP TABLE data"}}, "SQL_REJECTED"),
    ({"op": "sql_query", "params": {"query": "SELECT * FROM secrets"}}, "SQL_REJECTED"),
])
def test_invalid_steps_rejected_before_execution(step, code):
    assert code in codes(plan_of(step))


def test_unknown_column_suggests_close_match():
    msg = validate_plan(plan_of({"op": "describe", "params": {"columns": ["nom"]}}), P)[0].message
    assert "Did you mean" in msg


def test_text_numbers_hint_and_cleaning_derived_column_accepted():
    msg = validate_plan(plan_of({"op": "describe", "params": {"columns": ["txt"]}}), P)[0].message
    assert "to_numeric" in msg
    ok = plan_of({"op": "describe", "params": {"columns": ["txt__num"]}}, cleaning=[{"rule": "to_numeric", "column": "txt", "strip_chars": ","}])
    assert not errors_only(validate_plan(ok, P))


def test_status_rules_and_step_limits():
    from datapilot.planning.schemas import Plan
    assert "STEPS_WITH_CLARIFICATION" in {i.code for i in validate_plan(Plan(status="needs_clarification", clarification_question="q?", steps=plan_of({"op": "describe", "params": {"columns": ["num"]}}).steps), P)}
    assert "MISSING_REASON" in {i.code for i in validate_plan(Plan(status="unsupported"), P)}
    assert "NO_STEPS" in {i.code for i in validate_plan(Plan(status="ready"), P)}
    big = plan_of(*[{"op": "describe", "params": {"columns": ["num"]}}] * 12)
    from datapilot.config import Limits
    assert "TOO_MANY_STEPS" in {i.code for i in validate_plan(big, P, limits=Limits(plan_max_steps=5))}


def test_malformed_plan_json_rejected_by_schema():
    from datapilot.planning.schemas import Plan
    for bad in ['{"status":"ready","steps":[{"step_id":"x","op":"describe"}]}', '{"status":"hack"}', '{"steps":[],"extra":1}', "not json"]:
        with pytest.raises(ValueError):
            Plan.model_validate_json(bad)


def test_holm_adjust_matches_statsmodels():
    # SYNTHETIC p-values (labelled): compare our Holm against statsmodels' implementation
    from statsmodels.stats.multitest import multipletests
    from datapilot.validation.statistical_checks import holm_adjust
    ps = [0.001, 0.04, 0.03, 0.2, 0.049, 0.5]
    assert holm_adjust(ps) == pytest.approx(list(multipletests(ps, method="holm")[1]))
