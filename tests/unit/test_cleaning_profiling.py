import numpy as np
import pandas as pd
import pytest

from datapilot.cleaning import CleaningError, DropDuplicates, NormalizeText, ReplaceWithNA, ToNumeric, apply_cleaning, parse_numeric_text
from datapilot.profiling import profile_dataframe


# ------------------------------------------------------------------------------ cleaning (SYNTHETIC TEST FIXTURES)
def test_to_numeric_suffix_multipliers_and_failures_are_counted():
    s = pd.Series(["19M", "14k", "Varies with device", "1,000+", None, "abc"])
    out, failed = parse_numeric_text(s, strip_chars=",+", suffix_multipliers={"M": 1.0, "k": 0.001})
    assert out.iloc[0] == 19.0 and out.iloc[1] == pytest.approx(0.014) and out.iloc[3] == 1000.0
    assert out.iloc[[2, 4, 5]].isna().all()
    assert failed == {"Varies with device": 1, "abc": 1}  # unparseable values are surfaced, not dropped silently


def test_cleaning_never_mutates_source_and_records_effect():
    df = pd.DataFrame({"size": ["10M", "x", "5M", "5M"]})
    before = df.copy(deep=True)
    clean, eff = apply_cleaning(df, [ToNumeric(column="size", strip_chars="", suffix_multipliers={"M": 1.0})])
    pd.testing.assert_frame_equal(df, before)
    assert "size" in clean.columns and "size__num" in clean.columns
    e = eff[0]
    assert (e.n_non_missing_before, e.n_converted, e.n_new_missing, e.n_failed_parse) == (4, 3, 1, 1)


def test_cleaning_refuses_to_overwrite_and_unknown_columns():
    df = pd.DataFrame({"a": ["1"], "a__num": [1.0]})
    with pytest.raises(CleaningError, match="already exists"):
        apply_cleaning(df, [ToNumeric(column="a")])
    with pytest.raises(CleaningError, match="unknown column"):
        apply_cleaning(df, [NormalizeText(column="nope")])
    with pytest.raises(CleaningError, match="overwrite"):
        apply_cleaning(df, [ToNumeric(column="a", output_column="a")])


def test_replace_with_na_and_normalize_text_and_drop_duplicates():
    df = pd.DataFrame({"c": [" A", "a", "NaN-ish", "a"], "d": [1, 2, 3, 2]})
    clean, eff = apply_cleaning(df, [ReplaceWithNA(column="c", values=["NaN-ish"]), NormalizeText(column="c__clean", lowercase=True), DropDuplicates(subset=["c__clean__norm", "d"])])
    assert clean["c__clean"].isna().sum() == 1
    assert eff[0].n_new_missing == 1 and eff[1].n_converted >= 1
    assert eff[2].rows_before == 4 and eff[2].rows_after == 3  # one duplicate (a,2) removed and recorded


def test_cleaning_rules_reject_unknown_fields():
    with pytest.raises(Exception):
        ToNumeric(column="a", evil="x")


# ------------------------------------------------------------------------------ profiling
def test_profile_facts_hand_values():  # SYNTHETIC TEST FIXTURE
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0, None, 3.0], "c": ["a", "a", "b", "b", None], "k": [7] * 5})
    p = profile_dataframe(df)
    assert (p.n_rows, p.n_cols, p.n_duplicate_rows) == (5, 3, 0)
    n, c, k = p.columns
    assert (n.n_missing, n.pct_missing, n.n_unique, n.inferred_type) == (1, 20.0, 3, "numeric")
    assert n.numeric["mean"] == pytest.approx(2.25) and n.numeric["median"] == 2.5
    assert c.inferred_type == "categorical" and c.top_values[0] == ("a", 2)
    assert k.inferred_type == "constant"
    assert p.facts["total_missing_cells"] == 2


def test_profile_detects_numbers_stored_as_text_and_duplicates_and_case_variants():
    df = pd.DataFrame({"size": ["10M", "20M", "30M", "40M"] * 5, "cat": ["Tools", "tools", "TOOLS ", "Games"] * 5, "x": [1.0, 2.0, 3.0, 4.0] * 5})
    p = profile_dataframe(df)
    codes = {(w.code, w.column) for w in p.warnings}
    assert ("DUPLICATE_ROWS", None) in codes
    assert ("CASE_VARIANT_CATEGORIES", "cat") in codes
    assert p.n_duplicate_rows == 16


def test_observed_vs_heuristic_labelling():
    df = pd.DataFrame({"a": [None, None, None, 1.0, 2.0] * 3, "b": [1.0, 2.0, 3.0, 4.0, 5.0] * 2 + [1.0, 2.0, 3.0, 4.0, 1000.0]})
    p = profile_dataframe(df)
    kinds = {w.code: w.kind for w in p.warnings}
    assert kinds["HIGH_MISSING"] == "observed" and kinds["OUTLIERS_IQR"] == "heuristic"


@pytest.mark.realdata
def test_penguins_profile_known_facts(penguins):
    p = profile_dataframe(penguins.df)
    assert (p.n_rows, p.n_cols, p.facts["total_missing_cells"], p.n_duplicate_rows) == (344, 8, 19, 0)
    miss = {c.name: c.n_missing for c in p.columns}
    assert miss["sex"] == 11 and miss["body_mass_g"] == 2
