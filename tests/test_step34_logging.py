import logging

import pytest
from agentlite.core.logging import get_logger, setup_logging


class TestLogging:
    def test_get_logger(self):
        logger = get_logger("agentlite.test")
        assert logger.name == "agentlite.test"

    def test_setup_sets_level(self):
        setup_logging(logging.DEBUG)
        assert get_logger("agentlite").level <= logging.DEBUG

    def test_agent_debug_logs_to_caplog(self, caplog):
        import logging as _logging
        caplog.set_level(_logging.DEBUG, logger="agentlite")
        from unittest.mock import MagicMock, patch
        from agentlite.core.agent import SimpleAgent
        from agentlite.core.config import Config

        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {"content": "", "tool_calls": [
                    {"id": "c1", "name": "calculator", "arguments": '{"expression": "1+1"}'},
                ]},
                {"content": "2", "tool_calls": []},
            ]
            from agentlite.tools.builtin.calculator import CalculatorTool
            from agentlite.tools.registry import ToolRegistry
            registry = ToolRegistry()
            registry.register(CalculatorTool())
            agent = SimpleAgent(
                llm=mock_llm, tool_registry=registry,
                config=Config(api_key="k", debug=True),
            )
            agent.run("1+1")
            assert "[Tool] calculator" in caplog.text
