"""Data-quality audit. Planted-defect data are SYNTHETIC (labelled): the point is to check that every planted defect is found
with the right count, and that clean data raise no high-severity issue."""
import numpy as np
import pandas as pd
import pytest

from datapilot.quality import audit_dataframe


def codes(rep, col=None):
    return {(i.code) for i in rep.issues if col is None or i.column == col}


def get(rep, code, col=None):
    return next(i for i in rep.issues if i.code == code and (col is None or i.column == col))


@pytest.fixture
def dirty():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "age": rng.integers(18, 70, n).astype(float),
        "price": rng.gamma(2, 20, n),
        "city": rng.choice(["London", "Paris", "Berlin"], n),
        "salary_text": [f"${v:,.0f}" for v in rng.normal(50000, 8000, n)],
        "score": rng.normal(50, 10, n),
        "const": 1,
        "mostly_missing": np.where(rng.random(n) < 0.6, np.nan, 1.0),
    })
    df.loc[0, "age"] = 250                       # implausible age
    df.loc[1:8, "age"] = -1                      # sentinel
    df.loc[10, "price"] = -5                     # negative price
    df.loc[20:29, "city"] = "N/A"                # placeholder
    df.loc[30:34, "city"] = "london "            # case + whitespace variants
    df.loc[40:42, "city"] = "Pariss"             # near-duplicate label
    df.loc[50, "score"] = 5000                   # extreme outlier
    df["score_copy"] = df["score"] * 2           # rescaled copy
    df = pd.concat([df, df.iloc[[60, 61, 62]]], ignore_index=True)  # 3 exact duplicates
    return df


def test_every_planted_defect_is_found_with_exact_counts(dirty):
    r = audit_dataframe(dirty)
    assert get(r, "DUPLICATE_ROWS").n_affected == 3
    assert get(r, "IMPLAUSIBLE_AGE", "age").n_affected == 1
    assert get(r, "SENTINEL_VALUE", "age").n_affected == 8
    assert get(r, "NEGATIVE_VALUES", "price").n_affected == 1
    assert get(r, "PLACEHOLDER_VALUES", "city").n_affected == 10
    assert get(r, "NUMERIC_AS_TEXT", "salary_text").severity == "high"
    assert "CASE_OR_SPACING_VARIANTS" in codes(r, "city")
    assert "NEAR_DUPLICATE_CATEGORIES" in codes(r, "city")
    assert get(r, "EXTREME_OUTLIERS", "score").n_affected >= 1
    assert "CONSTANT_COLUMN" in codes(r, "const")
    assert get(r, "MISSING_VALUES", "mostly_missing").severity == "high"
    assert "NEAR_DUPLICATE_COLUMNS" in codes(r) or "DUPLICATE_COLUMN" in codes(r)
    assert "ID_LIKE_COLUMN" in codes(r, "customer_id")
    assert r.counts()["high"] >= 3
    assert "Data quality audit" in r.to_markdown()


def test_clean_data_has_no_high_or_medium_issue():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300), "g": rng.choice(["a", "b", "c"], 300)})
    r = audit_dataframe(df)
    assert [i.code for i in r.issues if i.severity in ("high", "medium")] == []


@pytest.mark.realdata
def test_real_penguins_audit_matches_known_facts():
    from datapilot.ingestion import load_csv
    from tests.conftest import REAL
    ds = load_csv(REAL / "penguins" / "penguins.csv")
    r = audit_dataframe(ds.df)
    miss = {i.column: i.n_affected for i in r.issues if i.code == "MISSING_VALUES"}
    assert miss == {} or all(v == int(ds.df[c].isna().sum()) for c, v in miss.items())  # counts equal pandas' own
    assert not any(i.code == "DUPLICATE_ROWS" for i in r.issues) == (ds.df.duplicated().sum() == 0)


def test_isolated_extreme_flagged_but_real_scale_edges_not():
    import numpy as np
    import pandas as pd
    from datapilot.profiling import isolated_extremes, profile_dataframe
    rng = np.random.default_rng(0)
    r = pd.Series(np.round(rng.uniform(1, 5, 500) * 2) / 2)
    assert isolated_extremes(r) == []                      # legitimate 1.0 / 5.0 are not errors
    r2 = pd.concat([r, pd.Series([19.0])], ignore_index=True)
    assert isolated_extremes(r2)[0][:2] == ("max", 19.0)
    prof = profile_dataframe(pd.DataFrame({"Rating": r2}))
    assert any(w.code == "ISOLATED_EXTREME" for w in prof.warnings)
