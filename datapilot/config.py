"""Central configuration. Model settings live here (env-overridable), never in application logic."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    """Read DATAPILOT_* settings from a .env file (current directory, then the project root).
    Real environment variables always win; other keys in the file are ignored on purpose."""
    for d in (Path.cwd(), Path(__file__).resolve().parents[1]):
        f = d / ".env"
        if not f.is_file():
            continue
        try:
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("\"'")
                if k.startswith("DATAPILOT_") and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            pass


_load_dotenv()


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v else default


@dataclass(frozen=True)
class Heuristics:
    """Generic, dataset-independent thresholds used by heuristics. Nothing here refers to any particular dataset.
    They only produce warnings or optional suggestions; none of them silently changes data."""

    isolated_gap_iqr: float = 3.0       # a max/min is 'isolated' if its gap to the next distinct value exceeds this many IQRs
    isolated_gap_spread: float = 1.0    # ...and the gap must also exceed this multiple of the whole spread (max-min) of the remaining values
    isolated_max_share: float = 0.001   # ...and at most this share of rows (min 3 rows) sit on that value
    isolated_min_rows: int = 20         # columns shorter than this are not assessed
    small_group_n: int = 5              # a ranked group with fewer observations is flagged as unreliable
    name_match_ratio: float = 0.82      # fuzzy ratio for matching question words to column names
    numeric_text_fraction: float = 0.8  # share of text values that must parse as numbers to call a column 'numbers stored as text'


HEUR = Heuristics()


@dataclass(frozen=True)
class Limits:
    """Resource limits applied to ingestion and execution."""

    max_file_mb: int = 100
    max_rows: int = 2_000_000
    max_cols: int = 500
    plan_max_steps: int = 12
    exec_timeout_s: int = 120  # wall-clock limit for the whole plan (worker subprocess is killed)
    worker_memory_mb: int = 3072  # RLIMIT_AS where the OS supports it (Linux/macOS); not enforced on Windows
    sql_max_rows: int = 1000
    sql_timeout_s: float = 20.0
    sample_rows: int = 500_000  # target size of the uniform random sample used for files over the limits (opt-in)
    max_sample_file_gb: int = 20  # hard cap on files that may be streamed for sampling
    max_repairs: int = 1  # planner repair attempts after the first plan (bounded)


@dataclass(frozen=True)
class LLMConfig:
    """Local model configuration (Ollama). No paid API is required or supported by default.

    The default model name is an engineering choice that could NOT be verified against the Ollama
    library from the build environment (network policy). The client checks availability at runtime
    via /api/tags and reports a clear error if the model has not been pulled.
    """

    provider: str = field(default_factory=lambda: os.environ.get("DATAPILOT_PROVIDER", "ollama").lower())  # "ollama" | "openai" (any OpenAI-compatible API)
    api_base: str = field(default_factory=lambda: os.environ.get("DATAPILOT_API_BASE", "https://api.openai.com/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("DATAPILOT_API_KEY", ""), repr=False)  # never persisted or printed
    host: str = field(default_factory=lambda: os.environ.get("DATAPILOT_OLLAMA_HOST", "http://127.0.0.1:11434"))
    model: str = field(default_factory=lambda: os.environ.get("DATAPILOT_MODEL", "qwen2.5:7b-instruct"))
    temperature: float = field(default_factory=lambda: _env_float("DATAPILOT_TEMPERATURE", 0.0))
    seed: int = field(default_factory=lambda: _env_int("DATAPILOT_SEED", 0))
    num_ctx: int = field(default_factory=lambda: _env_int("DATAPILOT_NUM_CTX", 8192))
    think: bool = field(default_factory=lambda: os.environ.get("DATAPILOT_THINK", "on").lower() not in ("off", "0", "false", "no"))  # reasoning for thinking models (qwen3, deepseek-r1)
    request_timeout_s: float = field(default_factory=lambda: _env_float("DATAPILOT_LLM_TIMEOUT_S", 600.0))

    def public_dict(self) -> dict:
        """Snapshot safe to persist (no credentials; host stripped of any userinfo)."""
        from urllib.parse import urlsplit

        u = urlsplit(self.api_base if self.provider == "openai" else self.host)
        host = f"{u.scheme}://{u.hostname}" + (f":{u.port}" if u.port else "") + (u.path.rstrip("/") if self.provider == "openai" else "")
        return {
            "provider": self.provider,
            "host": host,
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "think": self.think,
        }


@dataclass(frozen=True)
class Settings:
    limits: Limits = field(default_factory=Limits)
    llm: LLMConfig = field(default_factory=LLMConfig)
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATAPILOT_DATA_DIR", "data")).resolve())
    random_seed: int = 0

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def real_dir(self) -> Path:
        return self.data_dir / "real"


def default_settings() -> Settings:
    return Settings()
