from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..context.memory import Memory
from ..context.truncator import ObservationTruncator
from ..tools.base import Tool
from ..tools.filter import ToolFilter
from ..tools.registry import ToolRegistry
from ..tools.response import ToolResponse
from .config import Config
from .lifecycle import AgentEvent, EventType, LifecycleHook
from .llm import LLMClient
from .logging import get_logger, setup_logging
from .message import Message
from .session_store import SessionStore
from .streaming import StreamEvent, StreamEventType
from .trace_logger import TraceLogger


def _safe_print(*args: Any, **kwargs: Any) -> None:
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = [
            str(a).encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
            if isinstance(a, str) else a
            for a in args
        ]
        print(*safe_args, **kwargs)


def _to_openai_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for tc in tool_calls:
        result.append({
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": tc["arguments"],
            },
        })
    return result


class SimpleAgent:
    def __init__(
        self,
        name: str = "assistant",
        llm: LLMClient | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_tool_iterations: int = 5,
    ) -> None:
        self.name = name
        self.config = config or Config()
        self.llm = llm or LLMClient(self.config)
        self.tool_registry = tool_registry or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_tool_iterations = max_tool_iterations

        self._system_message = Message.system(system_prompt)
        self.memory = Memory(smart_compression=self.config.enable_smart_compression)
        self.truncator = ObservationTruncator()
        self.session_store = SessionStore()
        setup_logging(
            level=logging.DEBUG if self.config.debug else logging.INFO,
            log_file=self.config.log_file,
        )
        self._log = get_logger(f"agentlite.{self.name}")

    def _create_trace(self) -> TraceLogger | None:
        if not self.config.trace_enabled:
            return None
        return TraceLogger(output_dir=self.config.trace_dir)

    def run(self, user_input: str) -> str:
        try:
            return self._run_impl(user_input)
        except Exception:
            if self.config.auto_save_session:
                try:
                    path = self.save_session(session_name="autosave")
                    self._log.warning("Session auto-saved before error: %s", path)
                except Exception:
                    pass
            raise

    def _run_impl(self, user_input: str) -> str:
        self.memory.build_compressible_messages(self.llm.chat)

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        trace = self._create_trace()
        if trace:
            trace.log_event("session_start", {"agent": self.name, "model": self.config.model})
            trace.log_event("message_written", {"role": "user", "content": user_input})

        messages = self.memory.build_messages(self._system_message)

        tool_schemas = self.tool_registry.get_schemas()
        has_tools = len(tool_schemas) > 0

        for _ in range(self.max_tool_iterations):
            if has_tools:
                response = self.llm.chat_with_tools(messages, tools=tool_schemas)
            else:
                response = self.llm.chat_with_tools(messages)

            if trace:
                trace.log_event("model_output", {
                    "content": response["content"][:500],
                    "tool_calls": [tc["name"] for tc in response["tool_calls"]],
                    "usage": response.get("usage"),
                })

            if response["tool_calls"]:
                tool_results = self._execute_tool_calls(response["tool_calls"], trace)
                openai_tool_calls = _to_openai_tool_calls(response["tool_calls"])
                assistant_msg = Message.assistant(
                    content=response["content"] or "",
                    tool_calls=openai_tool_calls,
                )
                self.memory.add(assistant_msg)
                messages.append(assistant_msg)

                for tool_result in tool_results:
                    self.memory.add(tool_result)
                    messages.append(tool_result)
            else:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                if trace:
                    trace.log_event("session_end", {"status": "success", "answer_preview": final[:300]})
                    trace.finalize()
                return final

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        if trace:
            trace.log_event("session_end", {"status": "max_iterations", "answer_preview": final[:300]})
            trace.finalize()
        return final

    def run_stream(self, user_input: str) -> Iterator[str]:
        """Sync streaming. Yields LLM content deltas as they arrive,
        then the final answer as the last item."""
        self.memory.build_compressible_messages(self.llm.chat)
        user_msg = Message.user(user_input)
        self.memory.add(user_msg)
        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self.tool_registry.get_schemas()

        for _ in range(self.max_tool_iterations):
            response: dict[str, Any] = {"content": "", "tool_calls": []}
            for ev in self.llm.stream_invoke(messages, tools=tool_schemas or None):
                if ev["type"] == "delta":
                    yield ev["content"]
                else:
                    response = ev

            if response["tool_calls"]:
                tool_results = self._execute_tool_calls(response["tool_calls"])
                assistant_msg = Message.assistant(
                    content=response["content"] or "",
                    tool_calls=_to_openai_tool_calls(response["tool_calls"]),
                )
                self.memory.add(assistant_msg)
                messages.append(assistant_msg)
                for tool_result in tool_results:
                    self.memory.add(tool_result)
                    messages.append(tool_result)
                continue

            final = response["content"]
            self.memory.add(Message.assistant(final))
            yield final
            return

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        yield final

    def _execute_tool_calls(
        self, tool_calls: list[dict], trace: TraceLogger | None = None
    ) -> list[Message]:
        results: list[Message] = []
        for tc in tool_calls:
            name = tc["name"]
            args = json.loads(tc["arguments"])
            self._log.debug("[Tool] %s(%s)", name, args)
            if trace:
                trace.log_event("tool_call", {"tool_name": name, "arguments": args})
            tool_resp = self.tool_registry.execute(name, **args)
            if tool_resp.is_success:
                trunc = self.truncator.truncate(name, tool_resp.text)
                if trunc.truncated:
                    tool_resp = ToolResponse.partial(trunc.preview)
            result_text = tool_resp.format_for_llm()
            self._log.debug("[Tool Result] %s", result_text[:200])
            if trace:
                trace.log_event("tool_result", {
                    "tool_name": name,
                    "status": tool_resp.status,
                    "result_preview": result_text[:200],
                })
            results.append(
                Message.tool(
                    content=result_text,
                    tool_call_id=tc["id"],
                    name=name,
                )
            )
        return results

    def clear_history(self) -> None:
        self.memory.clear()

    def save_session(self, session_name: str | None = None) -> str:
        return self.session_store.save(
            history=self.memory.get_messages(),
            config=self.config,
            session_name=session_name,
        )

    def load_session(self, path: str) -> bool:
        data = self.session_store.load(path)
        if data is None:
            return False
        warnings = self.session_store.check_config_consistency(data, self.config)
        for w in warnings:
            self._log.warning("Session warning: %s", w)
        history_data = data.get("history", [])
        self.memory.clear()
        for mdict in history_data:
            self.memory.add(Message(
                role=mdict["role"],
                content=mdict["content"],
                name=mdict.get("name"),
                tool_call_id=mdict.get("tool_call_id"),
                tool_calls=mdict.get("tool_calls"),
            ))
        return True

    @property
    def history(self) -> list[Message]:
        return self.memory.get_messages()

    def run_as_subagent(self, task: str, tool_filter: ToolFilter | None = None) -> Message:
        saved_tools: dict[str, Tool] = {}
        if tool_filter and self.tool_registry:
            allowed = tool_filter.filter(list(self.tool_registry._tools.keys()))
            for name in list(self.tool_registry._tools.keys()):
                if name not in allowed:
                    saved_tools[name] = self.tool_registry._tools.pop(name)

        saved_memory: list[Message] = []
        saved_system = self._system_message
        try:
            saved_memory = list(self.memory._messages)
            self.memory.clear()
            self._system_message = Message.system(self.system_prompt)

            result = self.run(task)

            return Message.assistant(result)
        finally:
            self.memory._messages = saved_memory
            self._system_message = saved_system
            if tool_filter:
                self.tool_registry._tools.update(saved_tools)

    async def _emit_event(
        self,
        event_type: EventType,
        hook: LifecycleHook,
        **data: Any,
    ) -> None:
        if hook is None:
            return
        event = AgentEvent.create(event_type, self.name, **data)
        try:
            await asyncio.wait_for(
                hook(event),
                timeout=self.config.hook_timeout_seconds,
            )
        except TimeoutError:
            self._log.warning("Hook %s timed out after %ss", event_type.value, self.config.hook_timeout_seconds)
        except Exception as e:
            self._log.warning("Hook %s error: %s", event_type.value, e)

    async def arun(
        self,
        user_input: str,
        on_start: LifecycleHook = None,
        on_step: LifecycleHook = None,
        on_finish: LifecycleHook = None,
        on_error: LifecycleHook = None,
    ) -> str:
        await self._emit_event(EventType.AGENT_START, on_start, input_text=user_input)
        try:
            result = await self._arun_impl(user_input, on_step=on_step)
            await self._emit_event(EventType.AGENT_FINISH, on_finish, result=result)
            return result
        except Exception as e:
            await self._emit_event(
                EventType.AGENT_ERROR, on_error, error=str(e), error_type=type(e).__name__
            )
            raise

    async def _arun_impl(self, user_input: str, on_step: LifecycleHook = None) -> str:
        self.memory.build_compressible_messages(self.llm.chat)

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        trace = self._create_trace()
        if trace:
            trace.log_event("session_start", {"agent": self.name, "model": self.config.model})
            trace.log_event("message_written", {"role": "user", "content": user_input})

        messages = self.memory.build_messages(self._system_message)

        tool_schemas = self.tool_registry.get_schemas()
        has_tools = len(tool_schemas) > 0

        for _ in range(self.max_tool_iterations):
            if has_tools:
                response = await self.llm.achat_with_tools(messages, tools=tool_schemas)
            else:
                response = await self.llm.achat_with_tools(messages)

            if trace:
                trace.log_event("model_output", {
                    "content": response["content"][:500],
                    "tool_calls": [tc["name"] for tc in response["tool_calls"]],
                    "usage": response.get("usage"),
                })

            if response["tool_calls"]:
                if on_step:
                    await self._emit_event(
                        EventType.TOOL_CALL, on_step,
                        tool_names=[tc["name"] for tc in response["tool_calls"]],
                    )
                tool_results = await self._aexecute_tool_calls(response["tool_calls"], trace)
                openai_tool_calls = _to_openai_tool_calls(response["tool_calls"])
                assistant_msg = Message.assistant(
                    content=response["content"] or "",
                    tool_calls=openai_tool_calls,
                )
                self.memory.add(assistant_msg)
                messages.append(assistant_msg)

                for tool_result in tool_results:
                    self.memory.add(tool_result)
                    messages.append(tool_result)
            else:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                if trace:
                    trace.log_event("session_end", {"status": "success", "answer_preview": final[:300]})
                    trace.finalize()
                return final

        final = await self.llm.achat(messages)
        self.memory.add(Message.assistant(final))
        if trace:
            trace.log_event("session_end", {"status": "max_iterations", "answer_preview": final[:300]})
            trace.finalize()
        return final

    async def _aexecute_tool_calls(
        self, tool_calls: list[dict], trace: TraceLogger | None = None
    ) -> list[Message]:
        results: list[Message] = []
        for tc in tool_calls:
            name = tc["name"]
            args = json.loads(tc["arguments"])
            if trace:
                trace.log_event("tool_call", {"tool_name": name, "arguments": args})
            tool_resp = self.tool_registry.execute(name, **args)
            if tool_resp.is_success:
                trunc = self.truncator.truncate(name, tool_resp.text)
                if trunc.truncated:
                    tool_resp = ToolResponse.partial(trunc.preview)
            result_text = tool_resp.format_for_llm()
            if trace:
                trace.log_event("tool_result", {
                    "tool_name": name, "status": tool_resp.status, "result_preview": result_text[:200],
                })
            results.append(Message.tool(content=result_text, tool_call_id=tc["id"], name=name))
        return results

    async def arun_stream(
        self,
        user_input: str,
        include_types: set[StreamEventType] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        def _wanted(t: StreamEventType) -> bool:
            return include_types is None or t in include_types

        yield StreamEvent.create(StreamEventType.AGENT_START, self.name, input_text=user_input)

        self.memory.build_compressible_messages(self.llm.chat)
        user_msg = Message.user(user_input)
        self.memory.add(user_msg)
        messages = self.memory.build_messages(self._system_message)

        tool_schemas = self.tool_registry.get_schemas()
        final_content = ""

        try:
            response: dict[str, Any] = {"content": "", "tool_calls": []}
            if tool_schemas:
                async for ev in self.llm.astream_invoke(messages, tools=tool_schemas):
                    if ev["type"] == "delta":
                        if _wanted(StreamEventType.LLM_CHUNK):
                            yield StreamEvent.create(StreamEventType.LLM_CHUNK, self.name, chunk=ev["content"])
                    elif ev["type"] == "thinking":
                        if _wanted(StreamEventType.THINKING):
                            yield StreamEvent.create(StreamEventType.THINKING, self.name, reasoning=ev["content"])
                    else:
                        response = ev
            else:
                async for ev in self.llm.astream_invoke(messages):
                    if ev["type"] == "delta":
                        if _wanted(StreamEventType.LLM_CHUNK):
                            yield StreamEvent.create(StreamEventType.LLM_CHUNK, self.name, chunk=ev["content"])
                    elif ev["type"] == "thinking":
                        if _wanted(StreamEventType.THINKING):
                            yield StreamEvent.create(StreamEventType.THINKING, self.name, reasoning=ev["content"])
                    else:
                        response = ev

            final_content = response["content"]

            if response["tool_calls"]:
                for tc in response["tool_calls"]:
                    if _wanted(StreamEventType.TOOL_CALL_START):
                        yield StreamEvent.create(StreamEventType.TOOL_CALL_START, self.name, tool_name=tc["name"])
                    args = json.loads(tc["arguments"])
                    tool_resp = self.tool_registry.execute(tc["name"], **args)
                    result_text = tool_resp.format_for_llm()
                    if _wanted(StreamEventType.TOOL_CALL_FINISH):
                        yield StreamEvent.create(
                            StreamEventType.TOOL_CALL_FINISH, self.name,
                            tool_name=tc["name"], result=result_text[:300],
                        )
                    messages.append(Message.assistant(
                        content="", tool_calls=_to_openai_tool_calls(response["tool_calls"]),
                    ))
                    messages.append(Message.tool(content=result_text, tool_call_id=tc["id"], name=tc["name"]))
                    self.memory.add(Message.user("(tool execution)"))

                final_content = await self.llm.achat(messages)

            self.memory.add(Message.assistant(final_content))
            if _wanted(StreamEventType.AGENT_FINISH):
                yield StreamEvent.create(StreamEventType.AGENT_FINISH, self.name, result=final_content)
        except Exception as e:
            if _wanted(StreamEventType.ERROR):
                yield StreamEvent.create(StreamEventType.ERROR, self.name, error=str(e), error_type=type(e).__name__)
            raise
