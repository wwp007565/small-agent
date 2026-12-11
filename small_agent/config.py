"""Configuration and lightweight .env loader (zero external dependencies)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(env_path: str | Path = ".env") -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    path = Path(env_path)
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class AgentConfig:
    """Runtime settings for the OpenAI-compatible client and agent loop."""

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    temperature: float | None = 0.2
    timeout: float = 60.0
    max_steps: int = 10
    subagent_model: str = ""
    subagent_max_depth: int = 1
    subagent_max_steps: int = 20
    fallback_models: list[str] = field(default_factory=list)
    llm_max_retries: int = 3
    llm_retry_base_delay: float = 1.0
    llm_retry_max_delay: float = 16.0
    llm_cb_failure_threshold: int = 3
    llm_cb_cooldown: float = 60.0

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> AgentConfig:
        load_dotenv(env_path)
        temp_raw = os.environ.get("OPENAI_TEMPERATURE", "0.2").strip()
        temperature = float(temp_raw) if temp_raw else None
        fb_raw = os.environ.get("OPENAI_FALLBACK_MODELS", "").strip()
        fallback_models = [m.strip() for m in fb_raw.split(",") if m.strip()]
        return cls(
            api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip(),
            temperature=temperature,
            timeout=float(os.environ.get("OPENAI_TIMEOUT", "60")),
            max_steps=int(os.environ.get("AGENT_MAX_STEPS", "10")),
            subagent_model=os.environ.get("SUBAGENT_MODEL", "").strip(),
            subagent_max_depth=max(1, int(os.environ.get("SUBAGENT_MAX_DEPTH", "1"))),
            subagent_max_steps=max(1, int(os.environ.get("SUBAGENT_MAX_STEPS", "20"))),
            fallback_models=fallback_models,
            llm_max_retries=max(0, int(os.environ.get("LLM_MAX_RETRIES", "3"))),
            llm_retry_base_delay=max(0.0, float(os.environ.get("LLM_RETRY_BASE_DELAY", "1.0"))),
            llm_retry_max_delay=max(0.0, float(os.environ.get("LLM_RETRY_MAX_DELAY", "16.0"))),
            llm_cb_failure_threshold=max(1, int(os.environ.get("LLM_CB_FAILURE_THRESHOLD", "3"))),
            llm_cb_cooldown=max(0.0, float(os.environ.get("LLM_CB_COOLDOWN", "60.0"))),
        )
