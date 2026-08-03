from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def _find_dotenv(start: Path | None = None) -> Path | None:
    if start is None:
        start = Path.cwd()
    if isinstance(start, str):
        start = Path(start)
    for parent in [start, *start.parents]:
        env_file = parent / ".env"
        if env_file.exists():
            return env_file
    return None


_DEFAULT_VALUES: dict[str, Any] = {
    "api_key": "",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini",
    "temperature": 0.7,
    "max_tokens": 4096,
    "debug": False,
    "trace_enabled": False,
    "trace_dir": "traces",
    "hook_timeout_seconds": 5.0,
    "max_concurrent_tools": 3,
    "enable_smart_compression": False,
    "summary_max_tokens": 800,
    "summary_temperature": 0.3,
    "retry_attempts": 3,
    "retry_backoff_seconds": 2.0,
    "request_timeout": 60.0,
    "auto_save_session": True,
    "provider": "openai",
    "log_file": "",
}

_VALUE_PARSERS: dict[type, Callable[[str], Any]] = {
    bool: lambda v: v.lower() in ("true", "1", "yes"),
    int: int,
    float: float,
    str: str,
}


@dataclass
class Config:
    api_key: str = _DEFAULT_VALUES["api_key"]
    base_url: str = _DEFAULT_VALUES["base_url"]
    model: str = _DEFAULT_VALUES["model"]
    temperature: float = _DEFAULT_VALUES["temperature"]
    max_tokens: int = _DEFAULT_VALUES["max_tokens"]
    debug: bool = _DEFAULT_VALUES["debug"]
    trace_enabled: bool = _DEFAULT_VALUES["trace_enabled"]
    trace_dir: str = _DEFAULT_VALUES["trace_dir"]
    hook_timeout_seconds: float = _DEFAULT_VALUES["hook_timeout_seconds"]
    max_concurrent_tools: int = _DEFAULT_VALUES["max_concurrent_tools"]
    enable_smart_compression: bool = _DEFAULT_VALUES["enable_smart_compression"]
    summary_max_tokens: int = _DEFAULT_VALUES["summary_max_tokens"]
    summary_temperature: float = _DEFAULT_VALUES["summary_temperature"]
    retry_attempts: int = _DEFAULT_VALUES["retry_attempts"]
    retry_backoff_seconds: float = _DEFAULT_VALUES["retry_backoff_seconds"]
    request_timeout: float = _DEFAULT_VALUES["request_timeout"]
    auto_save_session: bool = _DEFAULT_VALUES["auto_save_session"]
    provider: str = _DEFAULT_VALUES["provider"]
    log_file: str = _DEFAULT_VALUES["log_file"]

    _env_loaded: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self._load_from_env()

    def _load_from_env(self) -> None:
        if self._env_loaded:
            return

        load_dotenv(_find_dotenv(), override=False)

        for f in fields(self):
            if f.name.startswith("_"):
                continue
            env_key = f"LLM_{f.name.upper()}"
            env_val = os.getenv(env_key)
            if env_val is None:
                continue

            current = getattr(self, f.name)
            default = _DEFAULT_VALUES.get(f.name)
            if current != default:
                continue

            origin_type = type(getattr(self, f.name))
            parser: Callable[[str], Any] = _VALUE_PARSERS.get(origin_type, str)
            setattr(self, f.name, parser(env_val))

        self._env_loaded = True
