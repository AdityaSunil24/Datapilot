"""Every injector must be caught by the validator on a REAL execution (penguins); the clean control must not FAIL."""
import pytest

from datapilot.reporting.claims import generate_claims
from datapilot.tools.executor import execute_isolated
from datapilot.validation.validator import validate
from experiments.autoplan import auto_plan
from experiments.faults import INJECTORS, Ctx, bad_method_plans
from datapilot.profiling import profile_dataframe

pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    from datapilot.ingestion import load_csv
    from tests.conftest import REAL
    ds = load_csv(REAL / "penguins" / "penguins.csv")
    prof = profile_dataframe(ds.df)
    plan = auto_plan(prof)
    out = tmp_path_factory.mktemp("exec")
    rec = execute_isolated(ds, plan, out)
    return ds, plan, rec, out


def test_clean_control_has_no_failures(base):
    ds, plan, rec, out = base
    vr = validate(plan, rec, ds, generate_claims(rec), out)
    assert vr.overall in ("PASS", "WARN") and not vr.by_severity("FAIL")


@pytest.mark.parametrize("inj", INJECTORS, ids=lambda i: i.name)
def test_injected_fault_is_detected(base, inj):
    ds, plan, rec, out = base
    c = Ctx(plan, rec, generate_claims(rec), ds, seed=1).clone()
    assert inj.fn(c), f"{inj.name} not applicable on penguins"
    vr = validate(c.plan, c.rec, ds, c.claims, out)
    fired = {f.layer for f in vr.findings if f.severity == "FAIL"}
    assert vr.overall == "FAIL" and fired & set(inj.layers), (inj.name, fired)


def test_inappropriate_methods_detected_on_real_execution(tmp_path):
    from datapilot.ingestion import load_csv
    from tests.conftest import REAL
    ds = load_csv(REAL / "dabench" / "tables" / "abalone.csv")
    prof = profile_dataframe(ds.df)
    found = bad_method_plans(prof)
    assert found, "abalone should offer at least one inappropriate-method case"
    for name, plan, layer, sev in found:
        rec = execute_isolated(ds, plan, tmp_path / name)
        if rec.status != "ok":
            continue  # the tool itself refused; nothing for the validator to judge
        vr = validate(plan, rec, ds, generate_claims(rec), tmp_path / name)
        assert any(f.layer == layer and f.severity in (("FAIL",) if sev == "FAIL" else ("FAIL", "WARN")) for f in vr.findings), name


# ---- regression tests for defects found by E2 (held-out run 1) ---------------------------------------
def test_regression_hostile_column_name_cannot_suppress_causal_detection():
    from datapilot.reporting.evidence import Claim
    from datapilot.tools.results import ExecutionRecord, StepResult
    from datapilot.validation.claim_checks import check_claims
    r = StepResult(result_id="R1-aaaaaaaa", step_id="s1", op="correlation", method_class="association", status="ok", values={"r": 0.5, "p_value": 0.01, "n": 10})
    rec = ExecutionRecord(status="ok", dataset_sha256="x", plan_hash="y", seed=0, executor_version="1", results=[r])
    # the guard word 'No' / 'not' appears only inside quoted data labels
    for txt in ("`Year` determines `No. of cases` in this population.", "`not a cause` leads to higher `Not related` values."):
        f = check_claims([Claim(claim_id="C1", kind="interpretation", text=txt, result_ids=["R1-aaaaaaaa"])], rec, [])
        assert any(x.check == "causal_language" and x.severity == "FAIL" for x in f), txt
    ok = check_claims([Claim(claim_id="C2", kind="interpretation", text="This does not show that `x` determines `y`.", result_ids=["R1-aaaaaaaa"])], rec, [])
    assert not any(x.check == "causal_language" for x in ok)  # a real disclaimer is still honoured


@pytest.mark.realdata
def test_regression_near_zero_skew_is_not_a_numerical_mismatch(tmp_path):
    import numpy as np, pandas as pd
    from tests.conftest import make_ds, plan_of
    from datapilot.tools.executor import run_plan_core
    x = np.linspace(-2.6e8, -2.4e8, 329)  # symmetric, large magnitude: skewness is numerically zero (found on a real DABench table)
    ds = make_ds(tmp_path, pd.DataFrame({"X": x}))
    plan = plan_of({"op": "describe", "params": {"columns": ["X"]}})
    rec = run_plan_core(ds, plan, tmp_path / "o")
    vr = validate(plan, rec, ds, generate_claims(rec), tmp_path / "o")
    assert not [f for f in vr.findings if f.severity == "FAIL"]
