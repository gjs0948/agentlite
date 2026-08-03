from unittest.mock import MagicMock, patch

import pytest
from agentlite.context.memory import Memory
from agentlite.context.token_counter import TokenCounter
from agentlite.core.message import Message


class TestTokenCounter:
    def test_count_english(self):
        counter = TokenCounter()
        tokens = counter.count_text("Hello world, how are you?")
        assert tokens > 4

    def test_count_chinese(self):
        counter = TokenCounter()
        tokens = counter.count_text("你好世界")
        assert tokens >= 4

    def test_count_mixed(self):
        counter = TokenCounter()
        tokens = counter.count_text("Hello 你好 World 世界")
        assert tokens > 5

    def test_count_messages(self):
        counter = TokenCounter()
        msgs = [
            Message.user("Hello"),
            Message.assistant("Hi there"),
        ]
        tokens = counter.count_messages(msgs)
        assert tokens > 0

    def test_empty_string(self):
        counter = TokenCounter()
        assert counter.count_text("") == 0

    def test_cache_hits(self):
        counter = TokenCounter()
        msg = Message.user("hello world")
        counter.count_message(msg)
        counter.count_message(msg)
        stats = counter.get_cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1


class TestMemory:
    def test_add_and_get(self):
        mem = Memory()
        mem.add(Message.user("hello"))
        assert len(mem.get_messages()) == 1

    def test_add_messages(self):
        mem = Memory()
        mem.add_messages([
            Message.user("hi"),
            Message.assistant("hello"),
        ])
        assert len(mem.get_messages()) == 2

    def test_clear(self):
        mem = Memory()
        mem.add(Message.user("test"))
        mem.clear()
        assert len(mem.get_messages()) == 0
        assert mem._summary == ""

    def test_needs_compression_small(self):
        mem = Memory(max_tokens=10000)
        mem.add(Message.user("hi"))
        assert not mem.needs_compression()

    def test_needs_compression(self):
        mem = Memory(max_tokens=100, compression_threshold=0.1)
        long_text = "A" * 2000
        mem.add(Message.user(long_text))
        assert mem.needs_compression()

    def test_no_compression_below_min_rounds(self):
        mem = Memory(max_tokens=100, compression_threshold=0.1, min_retain_rounds=5)
        long_text = "A" * 2000
        mem.add(Message.user(long_text))
        assert mem._get_rounds() == 1
        mem.build_compressible_messages(None)
        assert len(mem.get_messages()) == 1

    def test_build_messages_without_summary(self):
        mem = Memory()
        mem.add(Message.user("hi"))
        sys_msg = Message.system("You are helpful.")
        result = mem.build_messages(sys_msg)
        assert len(result) == 2
        assert result[0].role == "system"

    def test_build_messages_with_summary(self):
        mem = Memory()
        mem._summary = "Previously discussed calculus."
        mem.add(Message.user("new question"))
        sys_msg = Message.system("You are helpful.")
        result = mem.build_messages(sys_msg)
        assert len(result) == 3
        assert "Previously discussed calculus" in result[1].content

    def test_token_count_property(self):
        mem = Memory()
        mem.add(Message.user("Hello"))
        assert mem.token_count > 0


class TestSimpleAgentMemory:
    def test_history_property(self):
        with patch("agentlite.core.agent.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }
            mock_cls.return_value = mock_llm

            agent = __import__("agentlite.core.agent", fromlist=["SimpleAgent"]).SimpleAgent(llm=mock_llm)
            agent.run("Hi")
            assert len(agent.history) == 2

    def test_clear_history(self):
        with patch("agentlite.core.agent.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }
            mock_cls.return_value = mock_llm

            agent = __import__("agentlite.core.agent", fromlist=["SimpleAgent"]).SimpleAgent(llm=mock_llm)
            agent.run("Hello")
            assert len(agent.history) > 0
            agent.clear_history()
            assert len(agent.history) == 0

    def test_compression_not_triggered_for_short_conversation(self):
        with patch("agentlite.core.agent.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }
            mock_cls.return_value = mock_llm

            agent = __import__("agentlite.core.agent", fromlist=["SimpleAgent"]).SimpleAgent(llm=mock_llm)
            agent.run("Hi")
            assert agent.memory._summary == ""
