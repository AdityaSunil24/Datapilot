"""Local LLM access via Ollama's HTTP API. Model/host come from config, not code.

Only measured values are recorded (latency, token counts reported by the server). If the server or
model is unavailable an explicit LLMUnavailable is raised; there is no fallback to canned output.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import requests

from ..config import LLMConfig


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    """Server unreachable, model not pulled, or request timed out."""


class LLMBadOutput(LLMError):
    """The model answered but not with usable structured output."""


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class LLMCallRecord:
    purpose: str
    model: str
    latency_s: float
    ok: bool
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class LLMClient(Protocol):
    config: LLMConfig

    def chat(self, messages: list[dict], json_schema: dict | None = None, purpose: str = "") -> LLMResponse: ...


@dataclass
class OllamaClient:
    config: LLMConfig = field(default_factory=LLMConfig)
    calls: list[LLMCallRecord] = field(default_factory=list)

    def _session(self) -> requests.Session:
        s = requests.Session()
        host = urlsplit(self.config.host).hostname or ""
        if host in ("127.0.0.1", "localhost", "::1"):
            s.trust_env = False  # never route loopback traffic through a proxy
        return s

    def status(self) -> dict:
        """{'reachable': bool, 'model_available': bool, 'models': [...], 'error': str|None}"""
        try:
            r = self._session().get(f"{self.config.host}/api/tags", timeout=5)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError) as e:
            return {"reachable": False, "model_available": False, "models": [], "error": str(e)[:200]}
        want = self.config.model
        avail = any(n == want or n.split(":")[0] == want for n in names) or want in names
        return {"reachable": True, "model_available": avail, "models": names, "error": None}

    def chat(self, messages: list[dict], json_schema: dict | None = None, purpose: str = "") -> LLMResponse:
        payload = {
            "model": self.config.model, "messages": messages, "stream": False,
            "options": {"temperature": self.config.temperature, "seed": self.config.seed, "num_ctx": self.config.num_ctx},
        }
        if json_schema is not None:
            payload["format"] = json_schema
        payload["keep_alive"] = "30m"  # keep the model in memory between questions (reloading a 14B model takes a long time)
        thinking_model = any(t in self.config.model.lower() for t in ("qwen3", "deepseek-r1"))
        if thinking_model:
            payload["think"] = bool(self.config.think)  # True: model reasons first (slower, may be more accurate); False: answers directly
        t0 = time.monotonic()
        try:
            r = self._session().post(f"{self.config.host}/api/chat", json=payload, timeout=self.config.request_timeout_s)
            if r.status_code == 400 and "think" in payload:  # older Ollama versions do not know the option: retry without it
                payload.pop("think")
                r = self._session().post(f"{self.config.host}/api/chat", json=payload, timeout=self.config.request_timeout_s)
        except requests.ReadTimeout as e:
            self.calls.append(LLMCallRecord(purpose, self.config.model, time.monotonic() - t0, False, error="timeout"))
            raise LLMUnavailable(f"Ollama is running but did not answer within {self.config.request_timeout_s:.0f} s (the model may still be loading, or it is too slow "
                                 f"on this hardware). Try again, pick a smaller model, or raise DATAPILOT_LLM_TIMEOUT_S in .env.") from e
        except requests.RequestException as e:
            self.calls.append(LLMCallRecord(purpose, self.config.model, time.monotonic() - t0, False, error=str(e)[:200]))
            raise LLMUnavailable(f"cannot reach Ollama at {self.config.host}: {e}") from e
        dt_ = time.monotonic() - t0
        if r.status_code == 404:
            self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error="model not found"))
            raise LLMUnavailable(f"model {self.config.model!r} is not available on the server; run `ollama pull {self.config.model}`")
        if r.status_code != 200:
            self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error=f"HTTP {r.status_code}"))
            raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            j = r.json()
            text = j["message"]["content"]
        except (ValueError, KeyError) as e:
            self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error="malformed response"))
            raise LLMBadOutput("Ollama response was not in the expected format") from e
        rec = LLMCallRecord(purpose, self.config.model, dt_, True, j.get("prompt_eval_count"), j.get("eval_count"))
        self.calls.append(rec)
        return LLMResponse(text, self.config.model, dt_, rec.prompt_tokens, rec.completion_tokens)


@dataclass
class OpenAICompatClient:
    """Hosted or self-hosted model behind an OpenAI-compatible /chat/completions API (OpenAI, Groq, OpenRouter, Gemini's
    compatibility endpoint, vLLM, LM Studio ...). Same interface and the same plan validation as the Ollama client.
    PRIVACY: the prompt (question, column names, a few sample values per column; never full rows) leaves this computer."""

    config: LLMConfig = field(default_factory=LLMConfig)
    calls: list[LLMCallRecord] = field(default_factory=list)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

    def _session(self) -> requests.Session:
        s = requests.Session()
        if (urlsplit(self.config.api_base).hostname or "") in ("127.0.0.1", "localhost", "::1"):
            s.trust_env = False
        return s

    def status(self) -> dict:
        if not self.config.api_key and "localhost" not in self.config.api_base and "127.0.0.1" not in self.config.api_base:
            return {"reachable": False, "model_available": False, "models": [], "error": "DATAPILOT_API_KEY is not set"}
        try:
            r = self._session().get(f"{self.config.api_base.rstrip('/')}/models", headers=self._headers(), timeout=10)
            if r.status_code in (401, 403):
                return {"reachable": True, "model_available": False, "models": [], "error": f"API key rejected (HTTP {r.status_code})"}
            r.raise_for_status()
            names = [m.get("id", "").removeprefix("models/") for m in r.json().get("data", r.json() if isinstance(r.json(), list) else [])]
        except (requests.RequestException, ValueError, AttributeError) as e:
            return {"reachable": False, "model_available": False, "models": [], "error": str(e)[:200]}
        return {"reachable": True, "model_available": (self.config.model in names) or not names, "models": names, "error": None}

    def chat(self, messages: list[dict], json_schema: dict | None = None, purpose: str = "") -> LLMResponse:
        import json as _json
        msgs = [dict(m) for m in messages]
        if json_schema is not None:  # state the expected structure in the prompt too: providers differ in schema enforcement
            hint = "\n\nReturn ONLY one JSON object that conforms to this JSON schema:\n" + _json.dumps(json_schema, separators=(",", ":"))
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] += hint
            else:
                msgs.insert(0, {"role": "system", "content": hint})
        base = {"model": self.config.model, "messages": msgs, "temperature": self.config.temperature, "seed": self.config.seed}
        formats = ([{"type": "json_schema", "json_schema": {"name": "plan", "schema": json_schema, "strict": False}}, {"type": "json_object"}, None]
                   if json_schema is not None else [None])
        t0 = time.monotonic()
        last = ""
        for fmt in formats:
            payload = dict(base, **({"response_format": fmt} if fmt else {}))
            try:
                r = self._session().post(f"{self.config.api_base.rstrip('/')}/chat/completions", headers=self._headers(), json=payload,
                                         timeout=self.config.request_timeout_s)
            except requests.RequestException as e:
                self.calls.append(LLMCallRecord(purpose, self.config.model, time.monotonic() - t0, False, error=str(e)[:200]))
                raise LLMUnavailable(f"cannot reach {self.config.api_base}: {e}") from e
            if r.status_code == 400 and fmt is not None:  # provider rejects this response_format: fall back to the next one
                last = r.text[:200]
                continue
            dt_ = time.monotonic() - t0
            if r.status_code in (401, 403):
                self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error=f"HTTP {r.status_code}"))
                raise LLMUnavailable("the API key was rejected; check DATAPILOT_API_KEY")
            if r.status_code != 200:
                self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error=f"HTTP {r.status_code}"))
                raise LLMUnavailable(f"model API returned HTTP {r.status_code}: {r.text[:200]}")
            try:
                j = r.json()
                text = j["choices"][0]["message"]["content"] or ""
            except (ValueError, KeyError, IndexError) as e:
                self.calls.append(LLMCallRecord(purpose, self.config.model, dt_, False, error="malformed response"))
                raise LLMBadOutput("the model API response was not in the expected format") from e
            u = j.get("usage") or {}
            rec = LLMCallRecord(purpose, self.config.model, dt_, True, u.get("prompt_tokens"), u.get("completion_tokens"))
            self.calls.append(rec)
            return LLMResponse(text, self.config.model, dt_, rec.prompt_tokens, rec.completion_tokens)
        self.calls.append(LLMCallRecord(purpose, self.config.model, time.monotonic() - t0, False, error="response_format rejected"))
        raise LLMUnavailable(f"the model API rejected every response format: {last}")


def make_client(config: LLMConfig):
    """Client for the configured provider."""
    return OpenAICompatClient(config) if config.provider == "openai" else OllamaClient(config)
