"""DuckDB full-data engine: equivalence with pandas on REAL data, pipeline/validator integration, lockdown, tampering.
Synthetic data (labelled) is used only for scale/NA-token/filter parity and fault injection."""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapilot.config import Limits
from datapilot.ingestion import IngestionError, load_dataset
from datapilot.profiling import profile_dataframe
from datapilot.tools.executor import run_plan_core
from datapilot.workflow.pipeline import Pipeline, State, reproduce
from experiments.autoplan import auto_plan
from tests.conftest import REAL, plan_of


def close(a, b, rt=1e-7, at=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, float) and math.isnan(a):
            return isinstance(b, float) and math.isnan(b)
        return abs(a - b) <= at + rt * max(abs(a), abs(b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def compare(pl, ds_p, ds_d, tmp):
    a, b = run_plan_core(ds_p, pl, tmp / "a"), run_plan_core(ds_d, pl, tmp / "b")
    n = 0
    for ra, rb in zip(a.results, b.results):
        if rb.status == "error" or rb.engine != "duckdb":
            assert ra.status == rb.status or rb.engine != "duckdb"
            if rb.status == "error" and ra.op in ("describe", "correlation", "anova_oneway", "outlier_count", "group_aggregate", "ttest_welch", "value_counts"):
                assert (ra.error or {}).get("message") == rb.error["message"]
            continue
        assert ra.status == "ok", ra.error
        assert close(ra.values, rb.values), (ra.op, ra.values, rb.values)
        assert close(ra.tables, rb.tables) and ra.n_used == rb.n_used and ra.n_dropped_missing == rb.n_dropped_missing
        assert ra.n_rows_after_filter == rb.n_rows_after_filter
        n += 1
    return n


REAL_FILES = ["penguins/penguins.csv", "dabench/tables/titanic.csv", "dabench/tables/insurance.csv", "dabench/tables/abalone.csv",
              "dabench/tables/auto-mpg.csv", "dabench/tables/Credit.csv", "dabench/tables/hotel_data.csv", "dabench/tables/baro_2015.csv",
              "dabench/tables/microsoft.csv", "dabench/tables/2014_q4.csv"]


@pytest.mark.realdata
@pytest.mark.parametrize("rel", REAL_FILES)
def test_duckdb_equals_pandas_on_real_tables(rel, tmp_path):
    f = REAL / rel
    if not f.is_file():
        pytest.skip("real data missing")
    dp, dd = load_dataset(f, allow_bad_lines=True), load_dataset(f, engine="duckdb")
    assert list(dp.df.columns) == list(dd.df.columns)  # pandas' own column names (blank/padded headers included)
    pl = auto_plan(profile_dataframe(dp.df))
    assert pl is not None
    assert compare(pl, dp, dd, tmp_path) >= 1


@pytest.mark.realdata
def test_filters_match_pandas_on_real_data(tmp_path):
    f = REAL / "dabench/tables/titanic.csv"
    dp, dd = load_dataset(f), load_dataset(f, engine="duckdb")
    for flt in ([{"column": "Sex", "op": "eq", "value": "female"}], [{"column": "Pclass", "op": "in", "value": [1, 2]}],
                [{"column": "Age", "op": "gt", "value": 30}, {"column": "Embarked", "op": "not_in", "value": ["S"]}],
                [{"column": "Cabin", "op": "is_null"}], [{"column": "Age", "op": "not_null"}, {"column": "Fare", "op": "le", "value": 10.5}],
                [{"column": "Pclass", "op": "ne", "value": 3}]):
        pl = plan_of({"op": "describe", "params": {"columns": ["Fare", "Age"]}, "filters": flt},
                     {"op": "correlation", "params": {"x": "Age", "y": "Fare"}, "filters": flt},
                     {"op": "group_aggregate", "params": {"group_by": ["Pclass"], "target": "Fare", "aggs": ["count", "mean", "median", "std"]}, "filters": flt},
                     {"op": "value_counts", "params": {"column": "Sex", "include_missing": True}, "filters": flt})
        assert compare(pl, dp, dd, tmp_path / str(abs(hash(str(flt))))) == 4


def test_scale_parity_na_tokens_and_unicode(tmp_path):
    # SYNTHETIC (labelled): 200k rows with NA tokens, NULLs, unicode labels and an extreme-scale column
    rng = np.random.default_rng(5)
    n = 200_000
    g = rng.choice(["α", "β", "γ", "δ with space"], n)
    x = rng.normal(1e6, 5e5, n) + (g == "β") * 2e5
    df = pd.DataFrame({"x": x, "y": 0.3 * x + rng.normal(0, 1e5, n), "g": g, "k": rng.integers(0, 5, n), "small": rng.normal(0, 1e-6, n)})
    df.loc[rng.random(n) < 0.05, "x"] = np.nan
    df.loc[rng.random(n) < 0.02, "g"] = rng.choice(["NA", "null", "N/A", ""], 1)[0]
    p = tmp_path / "scale.csv"
    df.to_csv(p, index=False)
    dp, dd = load_dataset(p), load_dataset(p, engine="duckdb")
    pl = plan_of({"op": "describe", "params": {"columns": ["x", "y", "small"]}}, {"op": "correlation", "params": {"x": "x", "y": "y"}},
                 {"op": "group_aggregate", "params": {"group_by": ["g"], "target": "x", "aggs": ["count", "mean", "median", "std", "min", "sum"], "min_group_size": 2}},
                 {"op": "ttest_welch", "params": {"value": "x", "group": "g", "groups": ["α", "β"]}},
                 {"op": "anova_oneway", "params": {"value": "x", "group": "g"}},
                 {"op": "outlier_count", "params": {"column": "x"}}, {"op": "outlier_count", "params": {"column": "y", "method": "zscore"}},
                 {"op": "value_counts", "params": {"column": "g", "include_missing": True}})
    assert compare(pl, dp, dd, tmp_path) == 8


def test_sample_is_deterministic_and_uses_duckdb_for_full_counts(tmp_path):
    # SYNTHETIC (labelled)
    n = 20_000
    p = tmp_path / "s.csv"
    pd.DataFrame({"i": np.arange(n), "x": np.random.default_rng(1).normal(size=n)}).to_csv(p, index=False)
    lim = Limits(sample_rows=500)
    a, b = load_dataset(p, limits=lim, engine="duckdb"), load_dataset(p, limits=lim, engine="duckdb")
    assert a.report.sampled and a.report.n_rows_total == n and len(a.df) == 500 and a.df.equals(b.df) and a.df["i"].is_monotonic_increasing
    rec = run_plan_core(a, plan_of({"op": "describe", "params": {"columns": ["x"]}}, {"op": "mann_whitney", "params": {"value": "x", "group": "i", "groups": ["1", "2"]}}),
                        tmp_path / "o", limits=lim)
    r0 = rec.results[0]
    assert r0.engine == "duckdb" and r0.values["n_rows"] == n and r0.tables["summary"][0]["count"] == n and r0.n_rows_input == n
    assert rec.sample_info["engine"] == "duckdb" and rec.sample_info["n_rows_total"] == n


@pytest.mark.realdata
def test_pipeline_validates_with_independent_full_data_recompute_and_reproduces(settings, store, tmp_path):
    ds = load_dataset(REAL / "penguins/penguins.csv", engine="duckdb", limits=Limits(sample_rows=100))
    pl = plan_of({"op": "describe", "params": {"columns": ["body_mass_g"]}},
                 {"op": "correlation", "params": {"x": "flipper_length_mm", "y": "body_mass_g"}},
                 {"op": "ttest_welch", "params": {"value": "body_mass_g", "group": "sex"}},
                 {"op": "anova_oneway", "params": {"value": "body_mass_g", "group": "species"}},
                 {"op": "kruskal", "params": {"value": "body_mass_g", "group": "species"}})
    st = replace(settings, limits=Limits(sample_rows=100))
    res = Pipeline(st, store, None).run(ds, "", plan=pl)
    assert res.state is State.DONE and res.validation.overall in ("PASS", "WARN"), [f.message for f in res.validation.findings if f.severity == "FAIL"]
    engines = [r.engine for r in res.record.results]
    assert engines == ["duckdb"] * 4 + ["sample"]
    assert sum(f.check == "independent_recompute" and f.severity == "PASS" and "all 344 rows" in f.message for f in res.validation.findings) == 4
    md = res.report.md_path.read_text()
    assert "FULL-DATA ENGINE" in md and "344" in md
    assert reproduce(res.run_dir, st)["reproducible"] is True
    assert next(r for r in res.record.results if r.op == "correlation").values["n"] == 342  # published value for the full table


@pytest.mark.realdata
def test_tampered_duckdb_result_fails_validation(settings, store):
    from datapilot.validation.validator import validate
    ds = load_dataset(REAL / "penguins/penguins.csv", engine="duckdb")
    pl = plan_of({"op": "ttest_welch", "params": {"value": "body_mass_g", "group": "sex"}}, {"op": "group_aggregate", "params": {"group_by": ["species"], "target": "body_mass_g"}})
    res = Pipeline(settings, store, None).run(ds, "", plan=pl)
    assert res.validation.overall != "FAIL"
    rec = res.record
    rec.results[0].values["mean1"] += 1.0
    rec.results[1].tables["groups"][0]["n"] += 1
    v = validate(pl, rec, ds, [], res.run_dir / "t", ("A", "B", "C"))
    bad = [f for f in v.findings if f.layer == "B" and f.severity == "FAIL"]
    assert len(bad) == 2 and v.overall == "FAIL"


def test_duckdb_connection_is_locked_down(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(p, index=False)
    (tmp_path / "secret.csv").write_text("x\n1\n")
    duck = load_dataset(p, engine="duckdb").duck
    for sql in (f"SELECT * FROM read_csv('{tmp_path / 'secret.csv'}')", f"COPY data TO '{tmp_path / 'out.csv'}'", "SET enable_external_access=true",
                "INSTALL httpfs", "ATTACH '/tmp/x.db'"):
        with pytest.raises(Exception):
            duck.con.execute(sql)
    assert not (tmp_path / "out.csv").exists()


def test_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n3\n4,5,6\n")
    with pytest.raises(IngestionError):
        load_dataset(tmp_path / "bad.csv", engine="duckdb")
    pd.DataFrame({"a": [1, 2]}).to_excel(tmp_path / "x.xlsx", index=False)
    ds = load_dataset(tmp_path / "x.xlsx", engine="duckdb")
    assert ds.duck is None and any("no full-data engine" in w for w in ds.report.warnings)
