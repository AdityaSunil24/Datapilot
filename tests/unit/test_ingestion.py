import os
import sqlite3

import pandas as pd
import pytest

from datapilot.config import Limits
from datapilot.ingestion import (IngestionError, load_csv, load_dataset, resolve_safe_path, sanitize_filename, save_upload,
                                 sqlite_tables, load_sqlite_table, open_sqlite_readonly)


def w(tmp_path, name, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_csv_basic_roundtrip_and_hash(tmp_path):  # SYNTHETIC TEST FIXTURE
    p = w(tmp_path, "a.csv", b"x,y\n1,a\n2,b\n,c\n")
    ds = load_csv(p)
    assert (ds.report.n_rows, ds.report.n_cols) == (3, 2)
    assert ds.df["x"].isna().sum() == 1
    import hashlib
    assert ds.report.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()


def test_empty_file_rejected(tmp_path):
    with pytest.raises(IngestionError, match="empty"):
        load_csv(w(tmp_path, "e.csv", b""))


def test_header_only_rejected(tmp_path):
    with pytest.raises(IngestionError, match="no data rows"):
        load_csv(w(tmp_path, "h.csv", b"a,b,c\n"))


def test_nul_bytes_rejected(tmp_path):
    with pytest.raises(IngestionError, match="NUL"):
        load_csv(w(tmp_path, "n.csv", b"a,b\n1,\x002\n"))


def test_sqlite_content_with_csv_extension_rejected(tmp_path):
    db = tmp_path / "x.db"
    sqlite3.connect(db).executescript("create table t(a); insert into t values (1);")
    (tmp_path / "fake.csv").write_bytes(db.read_bytes())
    with pytest.raises(IngestionError, match="SQLite"):
        load_csv(tmp_path / "fake.csv")


def test_malformed_rows_error_by_default_and_counted_when_allowed(tmp_path):
    p = w(tmp_path, "m.csv", b"a,b\n1,2\n3,4,5\n6,7\n")
    with pytest.raises(IngestionError, match="malformed"):
        load_csv(p)
    ds = load_csv(p, allow_bad_lines=True)
    assert ds.report.skipped_bad_lines == 1 and ds.report.n_rows == 2
    assert any("skipped" in x for x in ds.report.warnings)


def test_latin1_decoded_with_explicit_warning(tmp_path):
    p = w(tmp_path, "l.csv", "name,v\ncaf\xe9,1\n".encode("latin-1"))
    ds = load_csv(p)
    assert ds.report.encoding == "latin-1"
    assert any("not valid UTF-8" in x for x in ds.report.warnings)
    assert ds.df["name"].iloc[0] == "café"


def test_utf8_bom_handled(tmp_path):
    ds = load_csv(w(tmp_path, "b.csv", b"\xef\xbb\xbfa,b\n1,2\n"))
    assert list(ds.df.columns) == ["a", "b"] and ds.report.encoding == "utf-8-sig"


def test_semicolon_delimiter_sniffed(tmp_path):
    ds = load_csv(w(tmp_path, "s.csv", b"a;b\n1;2\n3;4\n"))
    assert ds.report.delimiter == ";" and ds.df.shape == (2, 2)


def test_size_and_row_and_col_limits(tmp_path):
    p = w(tmp_path, "big.csv", b"a\n" + b"1\n" * 50)
    with pytest.raises(IngestionError, match="rows"):
        load_csv(p, Limits(max_rows=10))
    with pytest.raises(IngestionError, match="limit"):
        load_csv(p, Limits(max_file_mb=0))
    with pytest.raises(IngestionError, match="columns"):
        load_csv(w(tmp_path, "wide.csv", b",".join(b"c%d" % i for i in range(30)) + b"\n" + b",".join(b"1" for _ in range(30)) + b"\n"), Limits(max_cols=10))


def test_unsupported_extension(tmp_path):
    with pytest.raises(IngestionError, match="unsupported"):
        load_dataset(w(tmp_path, "x.exe", b"MZ"))


def test_duplicate_headers_warned(tmp_path):
    ds = load_csv(w(tmp_path, "d.csv", b"a,a\n1,2\n"))
    assert any("duplicate header" in x for x in ds.report.warnings)


# ---------------------------------------------------------------------- security
@pytest.mark.parametrize("name", ["../../etc/passwd", "..\\..\\windows\\system32\\x.csv", "a/b/c.csv", "x\x00y.csv"])
def test_sanitize_filename_strips_directories(name):
    out = sanitize_filename(name)
    assert "/" not in out and "\\" not in out and ".." not in out and "\x00" not in out


@pytest.mark.parametrize("bad", ["", "..", ".", "///"])
def test_sanitize_filename_rejects_empty(bad):
    with pytest.raises(IngestionError):
        sanitize_filename(bad)


def test_upload_traversal_name_stays_inside_uploads(tmp_path):
    out = save_upload(b"a,b\n1,2\n", "../../evil.csv", tmp_path / "uploads")
    assert (tmp_path / "uploads") in out.parents and out.name == "evil.csv"


def test_allowed_roots_block_path_outside_and_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = w(tmp_path, "outside.csv", b"a\n1\n")
    with pytest.raises(IngestionError, match="outside"):
        load_csv(outside, allowed_roots=[root])
    try:
        os.symlink(outside, root / "link.csv")
    except OSError:
        pytest.skip("creating symlinks needs a privilege this OS user lacks (Windows without developer mode)")
    with pytest.raises(IngestionError, match="outside"):
        load_csv(root / "link.csv", allowed_roots=[root])
    with pytest.raises(IngestionError, match="not a regular file"):
        resolve_safe_path(root)


def test_upload_limits(tmp_path):
    with pytest.raises(IngestionError, match="empty"):
        save_upload(b"", "a.csv", tmp_path)
    with pytest.raises(IngestionError, match="limit"):
        save_upload(b"x" * 2_100_000, "a.csv", tmp_path, Limits(max_file_mb=2))


# ---------------------------------------------------------------------- sqlite
def make_db(tmp_path, name="t.db"):
    p = tmp_path / name
    con = sqlite3.connect(p)
    con.executescript("create table people(name text, age integer); insert into people values ('a',30),('b',null);"
                      "create table empty_t(x); create table other(y); insert into other values (1);")
    con.commit(); con.close()
    return p


def test_sqlite_listing_and_load(tmp_path):  # SYNTHETIC TEST FIXTURE
    p = make_db(tmp_path)
    tabs = {t["table"]: t for t in sqlite_tables(p)}
    assert tabs["people"]["n_rows"] == 2 and tabs["empty_t"]["n_rows"] == 0
    ds = load_dataset(p, table="people")
    assert ds.df.shape == (2, 2) and ds.df["age"].isna().sum() == 1
    with pytest.raises(IngestionError, match="select one"):
        load_dataset(p)
    with pytest.raises(IngestionError, match="no rows"):
        load_sqlite_table(p, "empty_t")
    with pytest.raises(IngestionError, match="not found"):
        load_sqlite_table(p, "nope")


def test_sqlite_not_a_database(tmp_path):
    with pytest.raises(IngestionError, match="not a SQLite"):
        sqlite_tables(w(tmp_path, "bad.db", b"this is not sqlite at all, just text....."))


def test_sqlite_connection_is_read_only(tmp_path):
    p = make_db(tmp_path)
    con = open_sqlite_readonly(p)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("insert into people values ('x', 1)")
    with pytest.raises(sqlite3.OperationalError):
        con.execute("drop table people")
    con.close()


def test_excel_json_parquet_load_and_sample(tmp_path):
    # SYNTHETIC fixture (labelled): format coverage, not data analysis
    import pandas as pd
    from datapilot.config import Limits
    from datapilot.ingestion import IngestionError, load_dataset
    df = pd.DataFrame({"a": range(50), "b": [f"x{i % 3}" for i in range(50)]})
    df.to_excel(tmp_path / "t.xlsx", index=False)
    df.to_json(tmp_path / "t.json", orient="records")
    df.to_json(tmp_path / "t.jsonl", orient="records", lines=True)
    df.to_parquet(tmp_path / "t.parquet")
    for name in ("t.xlsx", "t.json", "t.jsonl", "t.parquet"):
        ds = load_dataset(tmp_path / name)
        assert ds.df.shape == (50, 2) and list(ds.df["a"]) == list(range(50)) and ds.report.sha256
    with pytest.raises(IngestionError, match="random sample"):
        load_dataset(tmp_path / "t.parquet", limits=Limits(max_rows=10))
    s = load_dataset(tmp_path / "t.parquet", limits=Limits(max_rows=10, sample_rows=20), allow_sampling=True)
    assert s.report.sampled and len(s.df) == 20 and s.report.n_rows_total == 50
    (tmp_path / "bad.xlsx").write_bytes(b"not an excel file")
    with pytest.raises(IngestionError, match="cannot read"):
        load_dataset(tmp_path / "bad.xlsx")
