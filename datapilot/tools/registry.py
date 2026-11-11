"""Registry of supported operations: typed parameters, column roles, expected outputs.

This is the ONLY set of operations a plan may reference. Unknown ops are rejected at plan time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DescribeParams(_P):
    columns: list[str] = Field(min_length=1, max_length=30)


class ValueCountsParams(_P):
    column: str
    top_n: int = Field(default=10, ge=1, le=50)
    include_missing: bool = False


Agg = Literal["count", "mean", "median", "std", "min", "max", "sum"]


class GroupAggParams(_P):
    group_by: list[str] = Field(min_length=1, max_length=2)
    target: str | None = None
    aggs: list[Agg] = Field(default_factory=lambda: ["count", "mean"], min_length=1, max_length=6)
    min_group_size: int = Field(default=1, ge=1)
    sort_by: str | None = None
    ascending: bool = False
    top_n: int | None = Field(default=None, ge=1, le=500)


class CorrelationParams(_P):
    x: str
    y: str
    method: Literal["pearson", "spearman", "kendall"] = "pearson"


class TwoGroupParams(_P):
    value: str
    group: str
    groups: list[str] | None = Field(default=None, min_length=2, max_length=2)


class MultiGroupParams(_P):
    value: str
    group: str
    min_group_size: int = Field(default=2, ge=2)


class RegressionParams(_P):
    y: str
    x: list[str] = Field(min_length=1, max_length=5)


class Chi2Params(_P):
    a: str
    b: str


class OutlierParams(_P):
    column: str
    method: Literal["iqr", "zscore"] = "iqr"
    k: float | None = Field(default=None, gt=0, le=10)


class ChartParams(_P):
    kind: Literal["hist", "bar", "scatter", "box"]
    x: str | None = None
    y: str | None = None
    agg: Literal["count", "mean", "median", "sum"] = "count"
    bins: int = Field(default=20, ge=3, le=100)
    top_n: int = Field(default=15, ge=1, le=50)
    title: str | None = Field(default=None, max_length=100)


class SqlParams(_P):
    query: str = Field(min_length=1, max_length=4000)
    max_rows: int = Field(default=200, ge=1, le=1000)


@dataclass(frozen=True)
class OpSpec:
    name: str
    description: str
    params_model: type[BaseModel]
    method_class: Literal["descriptive", "association", "inference", "visualization", "query"]
    # param name -> role used by the plan validator
    column_roles: dict[str, str] = field(default_factory=dict)
    expected_values: tuple[str, ...] = ()
    expected_tables: tuple[str, ...] = ()
    example: dict = field(default_factory=dict)
    assumptions: str = ""


REGISTRY: dict[str, OpSpec] = {}


def _reg(spec: OpSpec) -> None:
    REGISTRY[spec.name] = spec


_reg(OpSpec(
    "describe", "Summary statistics (count, missing, mean, sd, quartiles, min/max, skew, kurtosis) for numeric columns.",
    DescribeParams, "descriptive", {"columns": "numeric_list"}, ("n_rows",), ("summary",),
    {"columns": ["<numeric column>"]}))
_reg(OpSpec(
    "value_counts", "Frequency table of one column with explicit denominator.",
    ValueCountsParams, "descriptive", {"column": "any"}, ("n_distinct", "denominator", "n_missing"), ("counts",),
    {"column": "<column>", "top_n": 10}))
_reg(OpSpec(
    "group_aggregate", "Group by 1-2 columns and aggregate a numeric target (count/mean/median/std/min/max/sum); group sizes reported.",
    GroupAggParams, "descriptive", {"group_by": "group_list", "target": "numeric"},
    ("n_groups_total", "n_groups_shown", "n_groups_excluded_small"), ("groups",),
    {"group_by": ["<category column>"], "target": "<numeric column>", "aggs": ["count", "mean"], "min_group_size": 1}))
_reg(OpSpec(
    "correlation", "Correlation between two numeric columns (pearson/spearman/kendall) with n, p-value and 95% CI where defined. Association only.",
    CorrelationParams, "association", {"x": "numeric", "y": "numeric"}, ("n", "r", "p_value"), (),
    {"x": "<numeric column>", "y": "<numeric column>", "method": "pearson"},
    "pairwise-complete rows; linearity (pearson) / monotonicity not verified; independence not verifiable"))
_reg(OpSpec(
    "ttest_welch", "Welch two-sample t-test of a numeric column across exactly two groups; mean difference, 95% CI, Hedges g.",
    TwoGroupParams, "inference", {"value": "numeric", "group": "group"},
    ("n1", "n2", "mean1", "mean2", "t", "df", "p_value", "mean_diff", "ci_low", "ci_high", "hedges_g"), (),
    {"value": "<numeric column>", "group": "<2-level column>"},
    "independent observations (unverifiable); approx. normality or large n; unequal variances allowed"))
_reg(OpSpec(
    "mann_whitney", "Mann-Whitney U test across exactly two groups; rank-biserial effect size.",
    TwoGroupParams, "inference", {"value": "numeric", "group": "group"},
    ("n1", "n2", "u", "p_value", "rank_biserial"), (),
    {"value": "<numeric column>", "group": "<2-level column>"},
    "independent observations; tests stochastic dominance, not medians unless distribution shapes match"))
_reg(OpSpec(
    "anova_oneway", "One-way ANOVA of a numeric column across >=2 groups; eta squared. No post-hoc tests.",
    MultiGroupParams, "inference", {"value": "numeric", "group": "group"},
    ("n_total", "k_groups", "f", "df_between", "df_within", "p_value", "eta_squared"), ("groups",),
    {"value": "<numeric column>", "group": "<category column>"},
    "independence; approx. normal residuals; homogeneous variances (Levene checked)"))
_reg(OpSpec(
    "kruskal", "Kruskal-Wallis H test across >=2 groups; epsilon squared. No post-hoc tests.",
    MultiGroupParams, "inference", {"value": "numeric", "group": "group"},
    ("n_total", "k_groups", "h", "df", "p_value", "epsilon_squared"), ("groups",),
    {"value": "<numeric column>", "group": "<category column>"},
    "independence; similar distribution shapes for a median interpretation"))
_reg(OpSpec(
    "linear_regression", "Ordinary least squares of a numeric outcome on 1-5 numeric predictors (complete cases): coefficients with SE, t, p, 95% CI, R-squared, F test, VIF, residual diagnostics. Association only.",
    RegressionParams, "inference", {"y": "numeric", "x": "numeric_list"},
    ("n", "k_predictors", "r_squared", "adj_r_squared", "f", "f_p_value", "df_resid", "rmse", "max_vif"), ("coefficients",),
    {"y": "<numeric column>", "x": ["<numeric column>"]},
    "linearity, independence (unverifiable); residual normality and homoscedasticity are tested; multicollinearity via VIF"))
_reg(OpSpec(
    "chi2_independence", "Pearson chi-square test of independence for two categorical columns; Cramer's V; Fisher exact for 2x2.",
    Chi2Params, "inference", {"a": "group", "b": "group"},
    ("n", "n_rows_cat", "n_cols_cat", "chi2", "df", "p_value", "cramers_v", "expected_min"), ("contingency",),
    {"a": "<category column>", "b": "<category column>"},
    "independent observations; expected counts >=5 in >=80% of cells and >=1 in all cells"))
_reg(OpSpec(
    "outlier_count", "Count values flagged as outliers by IQR fences (k=1.5) or z-score (k=3). Flags only; nothing is removed.",
    OutlierParams, "descriptive", {"column": "numeric"}, ("n", "n_outliers", "proportion"), (),
    {"column": "<numeric column>", "method": "iqr"}))
_reg(OpSpec(
    "chart", "Matplotlib chart: hist(x), bar(x[,y,agg]), scatter(x,y) or box(y[,x]). Plotted values are stored for verification.",
    ChartParams, "visualization", {"x": "any", "y": "any"}, ("n_plotted",), (),
    {"kind": "hist", "x": "<numeric column>", "bins": 20}))
_reg(OpSpec(
    "sql_query", "Read-only SELECT. CSV datasets: table 'data' (cleaned). SQLite datasets: the database's own tables (raw; cleaning not applied).",
    SqlParams, "query", {}, ("n_rows_returned", "truncated"), ("rows",),
    {"query": "SELECT col, COUNT(*) AS n FROM data GROUP BY col", "max_rows": 200}))


def op_catalog_for_llm() -> list[dict]:
    """Compact catalog (name, purpose, params schema, example) for planner prompts."""
    out = []
    from ..mode import is_cie3
    for s in REGISTRY.values():
        if is_cie3() and s.name == "sql_query":
            continue  # CIE3: SQL analyst hidden
        props = {}
        for k, v in s.params_model.model_json_schema().get("properties", {}).items():
            props[k] = {kk: vv for kk, vv in v.items() if kk in ("type", "enum", "default", "items", "anyOf", "minimum", "maximum")}
        out.append({"op": s.name, "what": s.description, "params": props, "example_params": s.example,
                    "assumptions": s.assumptions, "kind": s.method_class})
    return out
