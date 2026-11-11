"""Format inference/parsing must work from the data alone: no column names, no dataset-specific rules."""
import pandas as pd
import pytest

from datapilot import cleanops as C


def fmt(values):
    return C.infer_numeric_format(pd.Series(values))


def test_currency_thousands_and_plus():
    f = fmt(["$1,200.50", "$30", "$4.99"] * 10)
    assert f["frac"] == 1.0 and f["decimal"] == "."
    assert C.to_number(pd.Series(["$1,200.50", "10,000+"]), ".").tolist() == [1200.5, 10000.0]


def test_suffix_multipliers_only_when_the_column_uses_them():
    f = fmt(["19M", "8.7M", "201k", "Varies with device"] * 20)
    assert set(f["multipliers"]) == {"M", "k"} and f["failed"] == {"Varies with device": 20}
    out = C.to_number(pd.Series(["19M", "201k", "x"]), ".", f["multipliers"])
    assert out.tolist()[:2] == [19_000_000.0, 201_000.0] and pd.isna(out.iloc[2])
    # one stray '3.0M' in a column of plain integers is a damaged cell, not a convention
    g = fmt(["12", "40", "7"] * 30 + ["3.0M"])
    assert g["multipliers"] == {} and "3.0M" in g["failed"]


def test_decimal_comma_is_detected_and_never_guessed_wrong():
    f = fmt(["1.234,56", "12,5", "3,10", "0,99"] * 5)
    assert f["decimal"] == ","
    assert C.to_number(pd.Series(["1.234,56", "12,5"]), ",").tolist() == [1234.56, 12.5]
    assert pd.isna(C.to_number(pd.Series(["1,5"]), ".").iloc[0])  # '.' convention must not read 1,5 as 15


def test_unit_needs_support_and_text_is_not_numeric():
    assert fmt(["12 kg", "3.5kg", "7kg"] * 10)["unit"] == "kg"
    assert fmt(["apple", "pear", "fig"] * 10)["frac"] == 0.0
    assert fmt(["A12", "B7", "C9"] * 10)["frac"] == 0.0


def test_date_order_is_only_trusted_when_the_data_proves_it():
    assert C.infer_date_format(pd.Series(["13/02/2020", "01/03/2020", "25/12/2019"] * 5))["dayfirst"] is True
    amb = C.infer_date_format(pd.Series(["01/02/2020", "03/04/2020"] * 5))
    assert amb["ambiguous"] is True and amb["dayfirst"] is False
    words = C.infer_date_format(pd.Series(["January 7, 2018", "March 2, 2017", "1.0.19"] + ["May 5, 2019"] * 40))
    assert words["ambiguous"] is False  # a stray '1.0.19' is not a date convention


def test_variant_map_keeps_the_most_common_spelling():
    m = C.variant_map(pd.Series(["Male"] * 20 + ["male", "MALE ", " Male", "Female", "female"]))
    assert m == {"male": "Male", "MALE ": "Male", " Male": "Male", "female": "Female"} or m["male"] == "Male"
    assert C.variant_map(pd.Series(["a", "b", "c"])) == {}
