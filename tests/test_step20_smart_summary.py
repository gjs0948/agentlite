from unittest.mock import MagicMock, patch

import pytest
from agentlite.context.memory import Memory
from agentlite.core.message import Message


class TestSmartSummary:
    def test_smart_summary_prompt_used(self):
        mem = Memory(smart_compression=True)
        mem.add(Message.user("Hello"))
        mem.add(Message.assistant("Hi there"))

        def fake_chat(messages):
            prompt = messages[0].content
            assert "任务目标" in prompt
            assert "关键决策" in prompt
            assert "已完成事项" in prompt
            assert "待办事项" in prompt
            assert "重要发现" in prompt
            return "智能摘要结果"

        result = mem._generate_summary(mem.get_messages(), fake_chat)
        assert result == "智能摘要结果"

    def test_simple_summary_prompt_used(self):
        mem = Memory(smart_compression=False)
        mem.add(Message.user("Hello"))

        def fake_chat(messages):
            prompt = messages[0].content
            assert "Summarize the following conversation" in prompt
            return "simple"

        result = mem._generate_summary(mem.get_messages(), fake_chat)
        assert result == "simple"

    def test_fallback_on_exception(self):
        mem = Memory(smart_compression=True)
        mem.add(Message.user("Hi"))

        def broken_chat(messages):
            raise RuntimeError("llm down")

        result = mem._generate_summary(mem.get_messages(), broken_chat)
        assert result == ""
