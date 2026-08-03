import json
import os
from tempfile import TemporaryDirectory

import pytest
from agentlite.core.trace_logger import TraceLogger


class TestTraceLogger:
    def test_basic_logging(self):
        with TemporaryDirectory() as tmp:
            logger = TraceLogger(output_dir=tmp)
            logger.log_event("session_start", {"agent": "test"})
            logger.log_event("tool_call", {"tool_name": "calc", "args": {"x": 1}})
            logger.finalize()

            assert os.path.exists(logger._jsonl_path)
            assert os.path.exists(logger._html_path)

            with open(logger._jsonl_path) as f:
                lines = f.readlines()
                assert len(lines) == 2
                first = json.loads(lines[0])
                assert first["event"] == "session_start"

    def test_sanitize_api_key(self):
        with TemporaryDirectory() as tmp:
            logger = TraceLogger(output_dir=tmp, sanitize=True)
            logger.log_event("error", {"message": "Failed with key sk-abc123def456ghi789jkl"})
            logger.finalize()

            with open(logger._jsonl_path) as f:
                line = json.loads(f.readlines()[0])
                assert "sk-***REDACTED***" in line["payload"]["message"]
                assert "sk-abc123def" not in line["payload"]["message"]

    def test_context_manager(self):
        with TemporaryDirectory() as tmp:
            with TraceLogger(output_dir=tmp) as logger:
                logger.log_event("test", {})
            assert os.path.exists(logger._jsonl_path)

    def test_context_manager_on_exception(self):
        with TemporaryDirectory() as tmp:
            try:
                with TraceLogger(output_dir=tmp) as logger:
                    logger.log_event("start", {})
                    raise ValueError("test error")
            except ValueError:
                pass
            with open(logger._jsonl_path) as f:
                lines = f.readlines()
                events = [json.loads(l) for l in lines]
                assert any(e["event"] == "error" for e in events)

    def test_stats_computation(self):
        with TemporaryDirectory() as tmp:
            logger = TraceLogger(output_dir=tmp)
            logger.log_event("tool_call", {"tool_name": "calc"})
            logger.log_event("tool_call", {"tool_name": "calc"})
            logger.log_event("tool_call", {"tool_name": "weather"})
            logger.log_event("model_output", {"usage": {"total_tokens": 150}})
            logger.log_event("model_output", {"usage": {"total_tokens": 50}})
            stats = logger._compute_stats()
            logger.finalize()
            assert stats["total_tokens"] == 200
            assert stats["tool_calls"]["calc"] == 2
            assert stats["tool_calls"]["weather"] == 1
            assert stats["total_events"] == 5
