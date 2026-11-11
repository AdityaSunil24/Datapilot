"""A column is understood by what its VALUES are, not by how it is stored: dates and numbers kept as text still count as dates and numbers."""
import numpy as np
import pandas as pd

from datapilot.profiling import compact_profile_for_llm, profile_dataframe


def _df(n=300):
    rng = np.random.default_rng(0)
    days = pd.Series(pd.date_range("2019-01-01", periods=n))
    return pd.DataFrame({
        "written_dates": days.dt.strftime("%B %d, %Y"),            # 'January 07, 2019'
        "slash_dates": days.dt.strftime("%d/%m/%Y"),              # day first (13+ appears)
        "iso_stamp": days.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "real_dates": days,                                        # already datetime
        "money": [f"${v:,.2f}" for v in rng.uniform(1, 9999, n)],  # numbers stored as text
        "months": rng.choice(["January", "March", "June", "October"], n),   # words that dateutil can parse, but are not dates
        "codes": [f"A{k % 90 + 10}" for k in range(n)],            # identifiers
        "words": rng.choice(["Everyone", "Teen", "Mature"], n),
    })


def test_text_dates_are_dates_and_words_codes_months_are_not():
    prof = {c.name: c for c in profile_dataframe(_df()).columns}
    for name in ("written_dates", "slash_dates", "iso_stamp", "real_dates"):
        assert prof[name].effective_type() == "datetime", name
    assert prof["written_dates"].stored_as_text() and not prof["real_dates"].stored_as_text()
    assert prof["slash_dates"].date_format["dayfirst"] is True
    for name in ("months", "codes", "words"):
        assert prof[name].effective_type() != "datetime", name
    assert prof["money"].effective_type() == "numeric" and prof["money"].stored_as_text()


def test_planners_are_told_what_the_values_are():
    cols = {c["name"]: c for c in compact_profile_for_llm(profile_dataframe(_df()))["columns"]}
    assert cols["written_dates"]["type"] == "datetime" and cols["written_dates"]["stored_as"] == "text" and cols["written_dates"]["date_examples"]
    assert cols["money"]["type"] == "numeric" and cols["money"]["stored_as"] == "text"
    assert "stored_as" not in cols["real_dates"] and "stored_as" not in cols["words"]


def test_the_wrong_storage_type_is_reported_as_a_warning():
    warned = {w.column for w in profile_dataframe(_df()).warnings if w.code == "DATE_AS_TEXT"}
    assert {"written_dates", "slash_dates", "iso_stamp"} <= warned and "months" not in warned and "codes" not in warned
