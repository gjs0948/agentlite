import pytest
from agentlite import Message, MessageRole


class TestMessage:
    def test_create_system_message(self):
        msg = Message.system("You are a helpful assistant.")
        assert msg.role == MessageRole.SYSTEM
        assert msg.content == "You are a helpful assistant."

    def test_create_user_message(self):
        msg = Message.user("Hello!")
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello!"

    def test_create_assistant_message(self):
        msg = Message.assistant("Hi there!")
        assert msg.role == MessageRole.ASSISTANT
        assert msg.content == "Hi there!"
        assert msg.tool_calls is None

    def test_create_assistant_with_tool_calls(self):
        tool_calls = [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "calc", "arguments": '{"expr": "1+1"}'},
        }]
        msg = Message.assistant("", tool_calls=tool_calls)
        assert msg.tool_calls == tool_calls

    def test_create_tool_message(self):
        msg = Message.tool(content="42", tool_call_id="call_123", name="calculator")
        assert msg.role == MessageRole.TOOL
        assert msg.content == "42"
        assert msg.tool_call_id == "call_123"
        assert msg.name == "calculator"

    def test_to_dict_basic(self):
        msg = Message.user("Hello!")
        d = msg.to_dict()
        assert d == {"role": "user", "content": "Hello!"}

    def test_to_dict_with_tool_call_id(self):
        msg = Message.tool(content="42", tool_call_id="call_123")
        d = msg.to_dict()
        assert d["tool_call_id"] == "call_123"

    def test_to_dict_with_name(self):
        msg = Message(role="system", content="prompt", name="instructions")
        d = msg.to_dict()
        assert d["name"] == "instructions"

    def test_to_dict_with_tool_calls(self):
        tool_calls = [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "calc", "arguments": '{"expr": "1+1"}'},
        }]
        msg = Message.assistant("", tool_calls=tool_calls)
        d = msg.to_dict()
        assert d["tool_calls"] == tool_calls
        assert d["content"] == ""
