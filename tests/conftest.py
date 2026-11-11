"""Shared fixtures.

SYNTHETIC TEST FIXTURES: every DataFrame built here is artificial, with answers derived by hand, and exists only to
check arithmetic, error handling and security controls. None of it is, or may be presented as, real data or a result.
The StubLLM is a TEST DOUBLE that returns pre-written JSON to exercise orchestration code paths; it is not a model and
is never used for product runs or evaluation numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pytest

from datapilot.config import LLMConfig, Limits, Settings
from datapilot.ingestion import Dataset, load_csv
from datapilot.planning.llm import LLMBadOutput, LLMCallRecord, LLMResponse, LLMUnavailable
from datapilot.planning.schemas import Plan
from datapilot.storage.run_store import RunStore

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"


def pytest_configure(config):
    config.addinivalue_line("markers", "realdata: needs the real datasets under data/real")


@pytest.fixture()
def settings(tmp_path) -> Settings:
    # real_dir points at the repo's real datasets (read-only use); everything written goes under tmp_path
    s = Settings(limits=Limits(exec_timeout_s=60), data_dir=tmp_path / "data")
    return s


@pytest.fixture()
def store(tmp_path) -> RunStore:
    return RunStore(tmp_path / "runs.db")


def make_ds(tmp_path: Path, df: pd.DataFrame, name: str = "synthetic_fixture.csv") -> Dataset:
    """SYNTHETIC TEST FIXTURE -> written to a CSV and loaded through the real ingestion path."""
    p = tmp_path / name
    df.to_csv(p, index=False)
    return load_csv(p)


def plan_of(*steps: dict, cleaning: list | None = None, analysis_type: str = "mixed") -> Plan:
    out = []
    for i, s in enumerate(steps, 1):
        s = dict(s)
        s.setdefault("step_id", f"s{i}")
        s.setdefault("purpose", f"test step {i}")
        out.append(s)
    return Plan.model_validate({"status": "ready", "analysis_type": analysis_type, "question_restatement": "test", "cleaning": cleaning or [], "steps": out})


@pytest.fixture()
def penguins(tmp_path) -> Dataset:
    p = REAL / "penguins" / "penguins.csv"
    if not p.is_file():
        pytest.skip("real dataset missing: run scripts/fetch_datasets.py penguins")
    return load_csv(p)


@dataclass
class StubLLM:
    """TEST DOUBLE (not a model): replies with scripted strings, records every prompt it was sent."""

    replies: list = field(default_factory=list)  # str | Exception
    config: LLMConfig = field(default_factory=LLMConfig)
    calls: list = field(default_factory=list)
    seen: list = field(default_factory=list)

    def chat(self, messages, json_schema=None, purpose=""):
        self.seen.append(messages)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            self.calls.append(LLMCallRecord(purpose, "stub", 0.0, False, error=str(r)))
            raise r
        self.calls.append(LLMCallRecord(purpose, "stub", 0.001, True, 10, 10))
        return LLMResponse(r if isinstance(r, str) else json.dumps(r), "stub", 0.001, 10, 10)


@pytest.fixture()
def stub_llm():
    return StubLLM


@pytest.fixture(autouse=True)
def _default_planner_is_freeform(monkeypatch):
    """Legacy planner tests script full plans; intent-planner tests opt in with the 'intent_mode' fixture."""
    monkeypatch.setenv("DATAPILOT_PLANNER", "freeform")
    monkeypatch.setenv("DATAPILOT_NARRATE", "0")  # the scripted StubLLM replies are plans, not prose


@pytest.fixture()
def intent_mode(monkeypatch):
    monkeypatch.setenv("DATAPILOT_PLANNER", "intent")
