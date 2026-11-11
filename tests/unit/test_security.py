"""Security tests: dangerous SQL, worker hardening, prompt-injection surface, secrets. (SYNTHETIC TEST FIXTURES)"""
import os
import subprocess
import sys

import pandas as pd
import pytest

from datapilot.tools.executor import _worker_env
from datapilot.tools.sql_tools import SqlRejected, memory_db_from_df, run_select, validate_select

T = {"data"}
DANGEROUS = [
    "DROP TABLE data", "DELETE FROM data", "UPDATE data SET a=1", "INSERT INTO data VALUES (1)", "CREATE TABLE x(a)",
    "ALTER TABLE data ADD COLUMN z", "ATTACH DATABASE '/etc/passwd' AS p", "PRAGMA table_info(data)", "VACUUM",
    "SELECT * FROM data; DROP TABLE data", "SELECT 1; SELECT 2", "SELECT * FROM sqlite_master", "SELECT * FROM sqlite_schema",
    "SELECT * FROM other_table", "SELECT load_extension('x')", "SELECT readfile('/etc/passwd')", "SELECT writefile('/tmp/x','y')",
    "SELECT * FROM pragma_table_info('data')", "SELECT * FROM json_each('[1]')", "SELECT zeroblob(2000000000)", "SELECT randomblob(2000000000)",
    "SELECT fts3_tokenizer('x')", "WITH x AS (SELECT 1) DELETE FROM data", "SELECT * FROM main.data", "SELECT * FROM temp.data",
    "SELECT ?", "SELECT :p", "EXPLAIN SELECT 1", "", "   ", "SELECT * FROM data WHERE a = (SELECT sql FROM sqlite_master)",
    "SELECT * INTO newt FROM data", "REPLACE INTO data VALUES (1)", "BEGIN; SELECT 1",
]


@pytest.mark.parametrize("q", DANGEROUS)
def test_dangerous_sql_rejected(q):
    with pytest.raises(SqlRejected):
        validate_select(q, T)


@pytest.mark.parametrize("q", DANGEROUS)
def test_dangerous_sql_never_executes(q):
    con = memory_db_from_df(pd.DataFrame({"a": [1, 2]}))
    with pytest.raises(SqlRejected):
        run_select(con, q, T)
    assert con.execute("select count(*) from data").fetchone()[0] == 2  # table intact


def test_safe_selects_allowed_and_row_cap():
    con = memory_db_from_df(pd.DataFrame({"a": list(range(50)), "g": ["x", "y"] * 25}))
    r = run_select(con, "SELECT g, COUNT(*) AS n, AVG(a) AS m FROM data GROUP BY g ORDER BY g", T)
    assert [x["n"] for x in r["rows"]] == [25, 25]
    r = run_select(con, "WITH c AS (SELECT a FROM data WHERE a > 40) SELECT a FROM c", T, max_rows=3)
    assert len(r["rows"]) == 3 and r["truncated"]


def test_sql_timeout_stops_runaway_query():
    con = memory_db_from_df(pd.DataFrame({"a": list(range(3000))}))
    with pytest.raises(SqlRejected, match="time limit"):
        run_select(con, "SELECT COUNT(*) FROM data a, data b, data c", T, timeout_s=0.5)


def test_worker_blocks_network_and_env_is_scrubbed(monkeypatch):
    code = "from datapilot.tools.worker import _harden; _harden(2048); import socket\ntry:\n socket.socket()\n print('OPEN')\nexcept OSError as e:\n print('BLOCKED')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout
    assert "BLOCKED" in out
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pw@proxy")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    env = _worker_env(__import__("pathlib").Path("/tmp/x"))
    assert not any(k in env for k in ("OPENAI_API_KEY", "HTTPS_PROXY", "AWS_SECRET_ACCESS_KEY")) and "sk-secret" not in "".join(env.values())


def test_llm_config_snapshot_strips_credentials(monkeypatch):
    from datapilot.config import LLMConfig
    monkeypatch.setenv("DATAPILOT_OLLAMA_HOST", "http://user:password@10.0.0.5:11434")
    snap = LLMConfig().public_dict()
    assert "password" not in str(snap) and "user" not in str(snap) and snap["host"] == "http://10.0.0.5:11434"


def test_dotenv_is_loaded_but_real_env_wins(tmp_path, monkeypatch):
    import importlib
    import datapilot.config as cfg
    (tmp_path / ".env").write_text("# c\nDATAPILOT_MODEL=qwen2.5:14b-instruct\nDATAPILOT_DATA_DIR=\"x\"\nOTHER=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPILOT_MODEL", raising=False)
    monkeypatch.setenv("DATAPILOT_DATA_DIR", "keep")
    monkeypatch.delenv("OTHER", raising=False)
    cfg._load_dotenv()
    import os
    assert os.environ["DATAPILOT_MODEL"] == "qwen2.5:14b-instruct"
    assert os.environ["DATAPILOT_DATA_DIR"] == "keep"
    assert "OTHER" not in os.environ
    monkeypatch.delenv("DATAPILOT_MODEL", raising=False)
