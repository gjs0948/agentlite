import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from agentlite.core.config import Config
from agentlite.core.message import Message
from agentlite.core.session_store import SessionStore


class TestSessionStore:
    def test_save_and_load(self):
        with TemporaryDirectory() as tmp:
            store = SessionStore(session_dir=tmp)
            history = [
                Message.user("Hello"),
                Message.assistant("Hi there"),
            ]
            path = store.save(history=history, config=Config())
            assert os.path.exists(path)

            data = store.load(path)
            assert data is not None
            assert len(data["history"]) == 2
            assert data["history"][0]["role"] == "user"

    def test_list_sessions(self):
        with TemporaryDirectory() as tmp:
            store = SessionStore(session_dir=tmp)
            store.save(history=[Message.user("test")], config=Config())
            store.save(history=[Message.user("test2")], config=Config())
            sessions = store.list_sessions()
            assert len(sessions) == 2

    def test_delete_session(self):
        with TemporaryDirectory() as tmp:
            store = SessionStore(session_dir=tmp)
            path = store.save(history=[Message.user("x")], config=Config())
            sessions = store.list_sessions()
            assert len(sessions) == 1
            store.delete(sessions[0].filename.replace(".json", ""))
            assert len(store.list_sessions()) == 0

    def test_config_consistency_warnings(self):
        store = SessionStore()
        saved = {"config": {"model": "gpt-4", "base_url": "https://old/v1"}}
        with patch("agentlite.core.config.load_dotenv"):
            current = Config(model="custom-model", base_url="https://new/v1")
            warnings = store.check_config_consistency(saved, current)
            assert len(warnings) == 2

    def test_config_consistency_no_warnings(self):
        store = SessionStore()
        saved = {"config": {"model": "x", "base_url": "https://x/v1"}}
        with patch("agentlite.core.config.load_dotenv"):
            current = Config(model="x", base_url="https://x/v1")
            warnings = store.check_config_consistency(saved, current)
            assert len(warnings) == 0
