from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Config
from .message import Message


@dataclass
class SessionMeta:
    session_id: str
    saved_at: str
    agent_name: str = ""
    model: str = ""
    message_count: int = 0
    filename: str = ""


class SessionStore:
    def __init__(self, session_dir: str = "sessions") -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def _generate_session_id(self) -> str:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        suffix = os.urandom(2).hex()
        return f"s-{ts}-{suffix}"

    def save(
        self,
        history: list[Message],
        config: Config,
        session_name: str | None = None,
    ) -> str:
        session_id = self._generate_session_id()
        filename = f"{session_id}.json"
        filepath = self.session_dir / filename

        session_data: dict[str, Any] = {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "saved_at": datetime.now().isoformat(),
            "agent_name": "",
            "config": {
                "model": config.model,
                "base_url": config.base_url,
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
            },
            "history": [m.to_dict() for m in history],
        }

        temp_path = str(filepath) + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)
        os.replace(temp_path, str(filepath))

        if session_name:
            self._save_alias(session_name, filename)

        return str(filepath)

    def load(self, path: str) -> dict[str, Any] | None:
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def list_sessions(self) -> list[SessionMeta]:
        sessions: list[SessionMeta] = []
        for f in sorted(self.session_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if f.name.endswith(".alias"):
                continue
            data = self.load(str(f))
            if data:
                sessions.append(SessionMeta(
                    session_id=data.get("session_id", f.stem),
                    saved_at=data.get("saved_at", ""),
                    agent_name=data.get("agent_name", ""),
                    model=(data.get("config") or {}).get("model", ""),
                    message_count=len(data.get("history", [])),
                    filename=f.name,
                ))
        return sessions

    def delete(self, session_name: str) -> bool:
        filepath = self.session_dir / f"{session_name}.json"
        if not filepath.exists():
            alias = self.session_dir / f"{session_name}.alias"
            if alias.exists():
                with open(alias) as f:
                    filepath = self.session_dir / f.read().strip()
                alias.unlink(missing_ok=True)
        if filepath.exists():
            filepath.unlink()
            return True
        return False

    def check_config_consistency(self, saved: dict, current: Config) -> list[str]:
        saved_cfg = saved.get("config", {})
        warnings: list[str] = []
        if saved_cfg.get("model") != current.model:
            warnings.append(f"Model changed: {saved_cfg.get('model')} -> {current.model}")
        if saved_cfg.get("base_url") != current.base_url:
            warnings.append(f"Base URL changed: {saved_cfg.get('base_url')} -> {current.base_url}")
        return warnings

    def _save_alias(self, name: str, filename: str) -> None:
        alias_path = self.session_dir / f"{name}.alias"
        with open(alias_path, "w") as f:
            f.write(filename)
