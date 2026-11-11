"""Tool correctness against hand-derived answers (SYNTHETIC TEST FIXTURES) and published values (real data)."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from datapilot.tools.executor import run_plan_core
from tests.conftest import make_ds, plan_of


def run(tmp_path, df, *steps, cleaning=None):
    ds = make_ds(tmp_path, df)
    rec = run_plan_core(ds, plan_of(*steps, cleaning=cleaning), tmp_path / "out")
    return rec, rec.results


def one(tmp_path, df, op, params, **kw):
    rec, res = run(tmp_path, df, {"op": op, "params": params, **kw})
    assert res[0].status == "ok", res[0].error
    return res[0]


def test_describe_hand_values(tmp_path):
    r = one(tmp_path, pd.DataFrame({"v": [1, 2, 3, 4, 100]}), "describe", {"columns": ["v"]})
    row = r.tables["summary"][0]
    assert row["count"] == 5 and row["mean"] == 22 and row["median"] == 3
    assert row["std"] == pytest.approx(math.sqrt(1902.5))  # sample SD (ddof=1): (441+400+361+324+6084)/4
    assert (row["q1"], row["q3"]) == (2, 4)


def test_correlation_textbook_value(tmp_path):
    r = one(tmp_path, pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 5, 4, 5]}), "correlation", {"x": "x", "y": "y"})
    assert r.values["r"] == pytest.approx(6 / math.sqrt(60))  # Sxy=6, Sxx=10, Syy=6
    n, rr = 5, r.values["r"]
    t = rr * math.sqrt((n - 2) / (1 - rr * rr))
    assert r.values["p_value"] == pytest.approx(2 * stats.t.sf(abs(t), n - 2))
    assert r.values["ci_low"] < rr < r.values["ci_high"]


def test_welch_hand_values(tmp_path):
    df = pd.DataFrame({"g": list("aaabbb"), "v": [1, 2, 3, 2, 3, 4]})
    r = one(tmp_path, df, "ttest_welch", {"value": "v", "group": "g"})
    v = r.values
    assert (v["n1"], v["n2"], v["mean1"], v["mean2"], v["mean_diff"]) == (3, 3, 2, 3, -1)
    assert v["t"] == pytest.approx(-1 / math.sqrt(2 / 3))  # SE = sqrt(1/3 + 1/3)
    assert v["df"] == pytest.approx(4.0)  # equal variances and sizes: Welch df = n1+n2-2
    assert v["p_value"] == pytest.approx(2 * stats.t.sf(abs(v["t"]), 4))
    # Hedges g: d = -1/sp with sp = 1; correction J = 1 - 3/(4*6-9) = 0.8
    assert v["cohens_d"] == pytest.approx(-1.0) and v["hedges_g"] == pytest.approx(-0.8)
    assert v["ci_low"] < v["mean_diff"] < v["ci_high"]


def test_mann_whitney_exact_hand_values(tmp_path):
    df = pd.DataFrame({"g": list("aaabbb"), "v": [1, 2, 3, 4, 5, 6]})
    v = one(tmp_path, df, "mann_whitney", {"value": "v", "group": "g"}).values
    assert v["u"] == 0 and v["rank_biserial"] == -1 and v["prob_superiority"] == 0
    assert v["p_value"] == pytest.approx(2 / math.comb(6, 3))  # exact two-sided: 2 / C(6,3) = 0.1
    assert v["p_method"] == "exact"


def test_anova_hand_values(tmp_path):
    df = pd.DataFrame({"g": list("aaabbbccc"), "v": [1, 2, 3, 2, 3, 4, 3, 4, 5]})
    v = one(tmp_path, df, "anova_oneway", {"value": "v", "group": "g"}).values
    assert v["f"] == pytest.approx(3.0)  # SSB=6, SSW=6 -> (6/2)/(6/6)
    assert v["eta_squared"] == pytest.approx(0.5)
    assert (v["df_between"], v["df_within"]) == (2, 6)
    assert v["p_value"] == pytest.approx(stats.f.sf(3.0, 2, 6))


def test_chi2_hand_values_no_continuity_correction(tmp_path):
    rows = [("x", "p")] * 10 + [("x", "q")] * 20 + [("y", "p")] * 30 + [("y", "q")] * 40
    df = pd.DataFrame(rows, columns=["a", "b"])
    v = one(tmp_path, df, "chi2_independence", {"a": "a", "b": "b"}).values
    # N(ad-bc)^2 / (r1 r2 c1 c2) = 100 * 200^2 / (30*70*40*60)
    assert v["chi2"] == pytest.approx(100 * 200**2 / (30 * 70 * 40 * 60))
    assert v["cramers_v"] == pytest.approx(math.sqrt(v["chi2"] / 100))
    assert v["yates_correction_applied"] is False and "fisher_p" in v


def test_value_counts_denominators(tmp_path):
    df = pd.DataFrame({"c": ["x", "x", "y", None]})
    r = one(tmp_path, df, "value_counts", {"column": "c"})
    assert r.values["denominator"] == 3 and r.values["n_missing"] == 1
    assert [x["proportion"] for x in r.tables["counts"]] == pytest.approx([2 / 3, 1 / 3])
    r2 = one(tmp_path, df, "value_counts", {"column": "c", "include_missing": True})
    assert r2.values["denominator"] == 4 and any(x["value"] == "<missing>" for x in r2.tables["counts"])


def test_group_aggregate_excludes_missing_target_from_n_and_mean(tmp_path):
    df = pd.DataFrame({"g": list("aaab"), "t": [1.0, 3.0, None, 10.0]})
    r = one(tmp_path, df, "group_aggregate", {"group_by": ["g"], "target": "t", "aggs": ["count", "mean", "std"]})
    a = next(x for x in r.tables["groups"] if x["g"] == "a")
    assert a["n"] == 2 and a["mean"] == 2.0 and a["std"] == pytest.approx(math.sqrt(2))
    assert r.n_dropped_missing == 1


def test_group_aggregate_min_group_size_reported(tmp_path):
    df = pd.DataFrame({"g": list("aaab"), "t": [1.0, 2.0, 3.0, 4.0]})
    r = one(tmp_path, df, "group_aggregate", {"group_by": ["g"], "target": "t", "min_group_size": 2})
    assert r.values["n_groups_total"] == 2 and r.values["n_groups_excluded_small"] == 1 and r.values["n_rows_in_excluded_groups"] == 1


def test_outlier_count_iqr(tmp_path):
    v = one(tmp_path, pd.DataFrame({"v": [1, 2, 3, 4, 100]}), "outlier_count", {"column": "v"}).values
    assert (v["q1"], v["q3"], v["lower"], v["upper"], v["n_outliers"]) == (2, 4, -1, 7, 1)


def test_filters_never_match_missing_and_are_recorded(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, None, 4.0], "g": list("aabb")})
    r = one(tmp_path, df, "describe", {"columns": ["x"]}, filters=[{"column": "x", "op": "gt", "value": 1}])
    assert r.n_rows_after_filter == 2 and r.tables["summary"][0]["count"] == 2  # NaN excluded by gt
    assert r.filters[0]["rows_before"] == 4 and r.filters[0]["rows_after"] == 2


def test_chart_png_and_plotted_values(tmp_path):
    r = one(tmp_path, pd.DataFrame({"x": [1.0, 2, 3, 4], "y": [2.0, 4, 6, 8]}), "chart", {"kind": "scatter", "x": "x", "y": "y"})
    png = (tmp_path / "out" / r.chart.path).read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and r.chart.plotted["n_points"] == 4
    assert (r.chart.x_label, r.chart.y_label) == ("x", "y")


# ------------------------------------------------------------------------------- error states
def test_errors_are_reported_not_improvised(tmp_path):
    df = pd.DataFrame({"s": ["a", "b", "c"], "n": [1.0, 2.0, 3.0], "one": [1.0, 1.0, 1.0]})
    rec, res = run(tmp_path, df,
                   {"op": "correlation", "params": {"x": "s", "y": "n"}},        # text column
                   {"op": "correlation", "params": {"x": "n", "y": "ghost"}},    # unknown column
                   {"op": "correlation", "params": {"x": "n", "y": "one"}},      # zero variance
                   {"op": "ttest_welch", "params": {"value": "n", "group": "s"}},  # 3 levels, no 'groups'
                   {"op": "describe", "params": {"columns": ["n"]}, "filters": [{"column": "n", "op": "gt", "value": 99}]},  # empty after filter
                   {"op": "run_python", "params": {"code": "print(1)"}},          # not allowlisted
                   {"op": "describe", "params": {"columns": ["n"], "evil": 1}})   # extra param forbidden
    assert [r.status for r in res] == ["error"] * 7
    kinds = [r.error["type"] for r in res]
    assert kinds[5] == "UnsupportedOperation" and kinds[6] == "InvalidParameters"
    assert all(not r.values for r in res)  # no numbers are ever produced for a failed step
    assert rec.status == "error"


def test_infinite_values_are_rejected_not_silently_nan(tmp_path):
    # regression: correlation used to return status ok with every statistic None when a column contained inf
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.inf], "y": [1.0, 2.0, 3.0, 4.0], "g": list("aabb")})
    for op, par in [("correlation", {"x": "x", "y": "y"}), ("describe", {"columns": ["x"]}), ("ttest_welch", {"value": "x", "group": "g"}),
                    ("outlier_count", {"column": "x"})]:
        _, res = run(tmp_path, df, {"op": op, "params": par})
        assert res[0].status == "error" and "infinite" in res[0].error["message"], op


def test_results_deterministic_across_runs(tmp_path):
    df = pd.DataFrame({"g": list("aabbcc") * 5, "v": np.arange(30) % 7 + 0.5})
    steps = ({"op": "anova_oneway", "params": {"value": "v", "group": "g"}}, {"op": "kruskal", "params": {"value": "v", "group": "g"}})
    _, a = run(tmp_path, df, *steps)
    _, b = run(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, df, *steps)
    assert [r.values for r in a] == [r.values for r in b] and [r.result_id for r in a] == [r.result_id for r in b]


# -------------------------------------------------------- real-data published values (palmerpenguins docs)
@pytest.mark.realdata
def test_penguins_known_summary_values(penguins, tmp_path):
    p = plan_of({"op": "correlation", "params": {"x": "flipper_length_mm", "y": "body_mass_g"}},
                {"op": "group_aggregate", "params": {"group_by": ["species"], "target": "body_mass_g", "aggs": ["count", "mean"]}},
                {"op": "group_aggregate", "params": {"group_by": ["sex"], "target": "body_mass_g", "aggs": ["mean"]}})
    rec = run_plan_core(penguins, p, tmp_path / "o")
    r, sp, sx = rec.results
    assert r.values["n"] == 342 and r.values["r"] == pytest.approx(0.8712, abs=5e-5)  # widely published value
    means = {g["species"]: g["mean"] for g in sp.tables["groups"]}
    assert means["Adelie"] == pytest.approx(3700.66, abs=0.01) and means["Gentoo"] == pytest.approx(5076.02, abs=0.01)
    assert means["Chinstrap"] == pytest.approx(3733.09, abs=0.01)
    sm = {g["sex"]: g["mean"] for g in sx.tables["groups"]}
    assert sm["female"] == pytest.approx(3862.27, abs=0.01) and sm["male"] == pytest.approx(4545.68, abs=0.01)
