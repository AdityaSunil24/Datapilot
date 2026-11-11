"""Large-file sampling. Data are SYNTHETIC (labelled test fixture) because the behaviour under test is size handling."""
import numpy as np
import pandas as pd
import pytest

from datapilot.config import Limits
from datapilot.ingestion import IngestionError, load_csv


@pytest.fixture
def big_csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({"id": np.arange(n), "x": rng.normal(10, 2, n), "g": rng.choice(["a", "b", "c"], n), "t": [f"{i},\"q\"\nline" if i % 997 == 0 else "ok" for i in range(n)]})
    p = tmp_path / "big.csv"
    df.to_csv(p, index=False)
    return p, df


def test_over_limit_rejected_without_opt_in(big_csv):
    with pytest.raises(IngestionError, match="random sample"):
        load_csv(big_csv[0], Limits(max_rows=1000))


def test_sample_is_deterministic_uniform_and_disclosed(big_csv):
    p, df = big_csv
    lim = Limits(max_rows=1000, sample_rows=800)
    a = load_csv(p, lim, allow_sampling=True, sample_seed=7)
    b = load_csv(p, lim, allow_sampling=True, sample_seed=7)
    c = load_csv(p, lim, allow_sampling=True, sample_seed=8)
    assert a.report.sampled and a.report.n_rows_total == 5000 and len(a.df) == 800 and a.df.equals(b.df) and not a.df["id"].equals(c.df["id"])
    assert a.df["id"].is_unique and set(a.df["id"]) <= set(df["id"])
    assert any("LARGE FILE" in w for w in a.report.warnings)
    assert abs(a.df["x"].mean() - df["x"].mean()) < 0.3  # sample estimates the population mean (loose, seeded)
    assert a.df["x"].dtype.kind == "f" and a.df["id"].dtype.kind == "i"  # dtypes inferred over the sample as a whole


def test_size_limit_triggers_sampling_and_pipeline_reports_it(big_csv, settings, store):
    from dataclasses import replace
    from datapilot.workflow.pipeline import Pipeline, reproduce
    from tests.conftest import plan_of
    p, _ = big_csv
    lim = Limits(max_file_mb=0, max_rows=1000, sample_rows=800)  # 0 MB -> every file is "too large"
    ds = load_csv(p, lim, allow_sampling=True)
    st = replace(settings, limits=lim)
    res = Pipeline(st, store, None).run(ds, "", plan=plan_of({"op": "describe", "params": {"columns": ["x"]}}))
    assert res.record.sample_info == {"n_rows_total": 5000, "n_rows_sampled": 800, "seed": 0}
    assert "random sample" in res.report.md_path.read_text()
    assert res.validation.overall in ("PASS", "WARN")
    assert reproduce(res.run_dir, st)["reproducible"] is True
