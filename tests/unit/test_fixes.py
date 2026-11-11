"""The fix engine: proposals come from the data, safe/review labelling, order of application, exported script == app result."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from datapilot.fixes import apply_fixes, build_script, default_selection, propose_fixes
from datapilot.quality import audit_dataframe


def messy(n=400, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "rid": np.arange(n),
        "cost": [f"${v:,.2f}" for v in rng.uniform(1, 5000, n)],
        "bytes": rng.choice(["1.5M", "300k", "2M"], n),
        "when": pd.Series(pd.date_range("2020-01-01", periods=n)).dt.strftime("%d/%m/%Y"),
        "city": rng.choice(["Paris", "paris ", " PARIS", "Berlin", "Rome"], n, p=[.4, .1, .1, .2, .2]),
        "status": rng.choice(["ok", "n/a", "fine"], n),
        "score": rng.normal(50, 5, n),
    })
    df["score_copy"] = df["score"]
    df.loc[:7, "score"] = -999.0
    return pd.concat([df, df.iloc[:6]], ignore_index=True)


def ids(fixes):
    return {f.fix_id for f in fixes}


def test_proposals_are_derived_from_the_data():
    df = messy()
    fx = propose_fixes(df, audit_dataframe(df))
    got = ids(fx)
    assert {"to_numeric:cost", "to_numeric:bytes", "to_date:when", "drop_duplicates:*"} <= got
    byte_fix = next(f for f in fx if f.fix_id == "to_numeric:bytes")
    assert byte_fix.params["multipliers"] == {"M": 1e6, "k": 1e3} and byte_fix.risk == "review"  # suffix meaning is an assumption
    assert next(f for f in fx if f.fix_id == "to_numeric:cost").risk == "safe"
    assert all(f.risk in ("safe", "review") and f.impact is not None for f in fx)
    assert "drop_duplicates:*" not in default_selection(fx)  # removing rows is never pre-selected


def test_apply_changes_a_copy_and_fixes_the_types():
    df = messy()
    before = df.copy()
    fx = propose_fixes(df, audit_dataframe(df))
    res = apply_fixes(df, fx, ids(fx))
    pd.testing.assert_frame_equal(df, before)  # source untouched
    assert pd.api.types.is_float_dtype(res.df["cost"]) and pd.api.types.is_datetime64_any_dtype(res.df["when"])
    assert res.df["bytes"].max() == 2_000_000
    assert len(res.df) == len(df) - 6  # the 6 repeated rows
    after = audit_dataframe(res.df)
    assert after.counts()["high"] <= audit_dataframe(df).counts()["high"]
    assert not any(i.code in ("NUMERIC_AS_TEXT", "DATE_AS_TEXT") for i in after.issues)


def test_default_selection_is_lossless():
    df = messy()
    fx = propose_fixes(df, audit_dataframe(df))
    res = apply_fixes(df, fx)  # safe only
    assert len(res.df) == len(df)
    assert res.df["bytes"].dtype == object or str(res.df["bytes"].dtype).startswith(("str", "string"))  # review fix not applied


def test_exported_script_reproduces_the_in_app_result(tmp_path):
    df = messy()
    src = tmp_path / "in.csv"
    df.to_csv(src, index=False)
    df = pd.read_csv(src)
    fx = propose_fixes(df, audit_dataframe(df))
    res = apply_fixes(df, fx, ids(fx))
    script = tmp_path / "s.py"
    script.write_text(build_script(res.applied, str(src)), encoding="utf-8")
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    expected = tmp_path / "exp.csv"
    res.df.to_csv(expected, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "cleaned.csv"), pd.read_csv(expected))


def test_a_clean_table_gets_no_destructive_proposals():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.integers(0, 100, 300), "g": rng.choice(["x", "y", "z"], 300)})
    assert [f for f in propose_fixes(df, audit_dataframe(df)) if f.action in ("drop_rows", "drop_duplicates", "sentinel_to_na", "merge_categories")] == []


def test_a_shifted_row_is_found_without_knowing_any_column_name():
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame({"p": [f"{v:.1f}" for v in rng.uniform(1, 9, n)], "q": rng.choice(["red", "green", "blue"], n),
                       "r": [str(v) for v in rng.integers(100, 999, n)], "s": rng.choice(["yes", "no"], n), "t": [f"{v}" for v in rng.integers(1, 50, n)]})
    df.loc[150] = ["red", "7", "no", "12", "x"]  # cells slid sideways: wrong kind of value in several columns at once
    fx = propose_fixes(df, audit_dataframe(df))
    mis = next(f for f in fx if f.fix_id == "drop_rows:misaligned")
    assert mis.params["rows"] == [150] and mis.risk == "review"
