from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, AsyncIterator, Iterator, Optional

from ..core.agent import SimpleAgent
from ..core.config import Config
from ..core.lifecycle import EventType, LifecycleHook
from ..core.llm import LLMClient
from ..core.message import Message, MessageRole
from ..core.streaming import StreamEvent, StreamEventType
from ..core.trace_logger import TraceLogger
from ..tools.registry import ToolRegistry
from ..tools.response import ToolResponse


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


class ReActAgent(SimpleAgent):
    THOUGHT_TOOL_NAME = "thought"
    FINISH_TOOL_NAME = "finish"

    _THOUGHT_SCHEMA = {
        "type": "function",
        "function": {
            "name": THOUGHT_TOOL_NAME,
            "description": (
                "Record your reasoning process. Use this to think through "
                "the problem step by step before taking action. "
                "You can call this multiple times to refine your thinking."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Your step-by-step reasoning about the problem.",
                    }
                },
                "required": ["reasoning"],
            },
        },
    }

    _FINISH_SCHEMA = {
        "type": "function",
        "function": {
            "name": FINISH_TOOL_NAME,
            "description": (
                "Return the final answer to the user. Call this when you "
                "have a complete answer or when you determine the task "
                "cannot be completed with available tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The final answer to present to the user.",
                    }
                },
                "required": ["answer"],
            },
        },
    }

    def __init__(
        self,
        name: str = "assistant",
        llm: LLMClient | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_steps: int = 10,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            config=config,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
        )
        self.max_steps = max_steps
        self._thoughts: list[str] = []

        self._thought_required = False
        if self.config.debug:
            self._thought_required = True
            self._system_message = Message.system(
                system_prompt
                + "\n\n"
                "IMPORTANT: You MUST follow the Thought → Action → Observation cycle. "
                "Before calling ANY tool (get_weather, get_tourist_attractions, calculator, etc.), "
                "ALWAYS first call `thought` to explain your reasoning. "
                "You may NOT call an action tool without preceding it with `thought`."
            )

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
        self._thoughts.clear()

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        trace = self._create_trace()
        if trace:
            trace.log_event("session_start", {"agent": self.name, "model": self.config.model})
            trace.log_event("message_written", {"role": "user", "content": user_input})

        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self._all_schemas()

        for step in range(self.max_steps):
            if self.config.debug:
                self._log.debug("--- Step %s/%s ---", step + 1, self.max_steps)

            response = self.llm.chat_with_tools(messages, tools=tool_schemas)

            if trace:
                trace.log_event("model_output", {
                    "content": response["content"][:500],
                    "tool_calls": [tc["name"] for tc in response["tool_calls"]],
                    "usage": response.get("usage"),
                })

            if not response["tool_calls"]:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                if trace:
                    trace.log_event("session_end", {"status": "success", "answer_preview": final[:300]})
                    trace.finalize()
                return final

            openai_tool_calls = _to_openai_tool_calls(response["tool_calls"])
            new_messages: list[Message] = []
            handled_finish = False
            had_thought = False

            for tc in response["tool_calls"]:
                name = tc["name"]

                if name == self.THOUGHT_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    reasoning = args.get("reasoning", "")
                    self._thoughts.append(reasoning)
                    had_thought = True
                    if self.config.debug:
                        self._log.debug("[Thought] %s", reasoning[:200])
                    if trace:
                        trace.log_event("tool_call", {"tool_name": "thought", "reasoning": reasoning[:300]})
                    new_messages.append(
                        Message.tool(
                            content="Thought recorded.",
                            tool_call_id=tc["id"],
                            name=self.THOUGHT_TOOL_NAME,
                        )
                    )

                elif name == self.FINISH_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    answer = args.get("answer", "")
                    if self.config.debug:
                        self._log.debug("[Finish] %s", answer[:200])
                    if trace:
                        trace.log_event("tool_call", {"tool_name": "finish", "answer_preview": answer[:300]})
                        trace.log_event("session_end", {"status": "success", "answer_preview": answer[:300]})
                        trace.finalize()
                    self.memory.add(Message.assistant(answer))
                    return answer

                else:
                    if self._thought_required and not had_thought:
                        auto_reasoning = f"I need to call {name} to help answer the user's question."
                        self._thoughts.append(auto_reasoning)
                        if self.config.debug:
                            self._log.debug("[Thought] %s", auto_reasoning)
                    args = json.loads(tc["arguments"])
                    if self.config.debug:
                        self._log.debug("[Action] %s(%s)", name, args)
                    if trace:
                        trace.log_event("tool_call", {"tool_name": name, "arguments": args})
                    tool_resp = self.tool_registry.execute(name, **args)
                    if tool_resp.is_success:
                        trunc = self.truncator.truncate(name, tool_resp.text)
                        if trunc.truncated:
                            tool_resp = ToolResponse.partial(trunc.preview)
                    result_text = tool_resp.format_for_llm()
                    if self.config.debug:
                        self._log.debug("[Observation] %s", result_text[:200])
                    if trace:
                        trace.log_event("tool_result", {
                            "tool_name": name,
                            "status": tool_resp.status,
                            "result_preview": result_text[:200],
                        })
                    new_messages.append(
                        Message.tool(
                            content=result_text,
                            tool_call_id=tc["id"],
                            name=name,
                        )
                    )

            assistant_msg = Message.assistant(
                content=response["content"] or "",
                tool_calls=openai_tool_calls,
            )
            self.memory.add(assistant_msg)
            messages.append(assistant_msg)

            self.memory.add_messages(new_messages)
            messages.extend(new_messages)

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        if trace:
            trace.log_event("session_end", {"status": "max_steps", "answer_preview": final[:300]})
            trace.finalize()
        return final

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
        self._thoughts.clear()

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        trace = self._create_trace()
        if trace:
            trace.log_event("session_start", {"agent": self.name, "model": self.config.model})
            trace.log_event("message_written", {"role": "user", "content": user_input})

        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self._all_schemas()

        for step in range(self.max_steps):
            if on_step:
                await self._emit_event(EventType.STEP_START, on_step, step=step + 1, max_steps=self.max_steps)
            response = await self.llm.achat_with_tools(messages, tools=tool_schemas)

            if trace:
                trace.log_event("model_output", {
                    "content": response["content"][:500],
                    "tool_calls": [tc["name"] for tc in response["tool_calls"]],
                    "usage": response.get("usage"),
                })

            if not response["tool_calls"]:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                if trace:
                    trace.log_event("session_end", {"status": "success", "answer_preview": final[:300]})
                    trace.finalize()
                return final

            openai_tool_calls = _to_openai_tool_calls(response["tool_calls"])
            new_messages: list[Message] = []
            had_thought = False
            user_calls: list[dict] = []

            for tc in response["tool_calls"]:
                name = tc["name"]
                if name == self.THOUGHT_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    self._thoughts.append(args.get("reasoning", ""))
                    had_thought = True
                    new_messages.append(Message.tool(
                        content="Thought recorded.", tool_call_id=tc["id"], name=self.THOUGHT_TOOL_NAME,
                    ))
                elif name == self.FINISH_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    answer = args.get("answer", "")
                    if trace:
                        trace.log_event("session_end", {"status": "success", "answer_preview": answer[:300]})
                        trace.finalize()
                    self.memory.add(Message.assistant(answer))
                    return answer
                else:
                    user_calls.append(tc)

            async def _run_user_tool(tc: dict) -> Message:
                args = json.loads(tc["arguments"])
                tool_resp = self.tool_registry.execute(tc["name"], **args)
                if tool_resp.is_success:
                    trunc = self.truncator.truncate(tc["name"], tool_resp.text)
                    if trunc.truncated:
                        tool_resp = ToolResponse.partial(trunc.preview)
                return Message.tool(
                    content=tool_resp.format_for_llm(),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                )

            if user_calls:
                task_results = await asyncio.gather(*[_run_user_tool(tc) for tc in user_calls])
                new_messages.extend(task_results)

            assistant_msg = Message.assistant(
                content=response["content"] or "",
                tool_calls=openai_tool_calls,
            )
            self.memory.add(assistant_msg)
            messages.append(assistant_msg)
            self.memory.add_messages(new_messages)
            messages.extend(new_messages)

        final = await self.llm.achat(messages)
        self.memory.add(Message.assistant(final))
        if trace:
            trace.log_event("session_end", {"status": "max_steps", "answer_preview": final[:300]})
            trace.finalize()
        return final

    def run_stream(self, user_input: str) -> Iterator[str]:
        """Sync streaming. Yields reasoning/action/observation markers and
        LLM content deltas, ending with the final answer."""
        self.memory.build_compressible_messages(self.llm.chat)
        self._thoughts.clear()
        user_msg = Message.user(user_input)
        self.memory.add(user_msg)
        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self._all_schemas()

        for _ in range(self.max_steps):
            response: dict[str, Any] = {"content": "", "tool_calls": []}
            for ev in self.llm.stream_invoke(messages, tools=tool_schemas):
                if ev["type"] == "delta":
                    yield ev["content"]
                else:
                    response = ev

            if not response["tool_calls"]:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                yield final
                return

            new_messages: list[Message] = []
            for tc in response["tool_calls"]:
                name = tc["name"]
                if name == self.THOUGHT_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    reasoning = args.get("reasoning", "")
                    self._thoughts.append(reasoning)
                    yield f"[Thought] {reasoning}"
                    new_messages.append(Message.tool(content="Thought recorded.", tool_call_id=tc["id"], name=name))
                elif name == self.FINISH_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    answer = args.get("answer", "")
                    self.memory.add(Message.assistant(answer))
                    yield answer
                    return
                else:
                    args = json.loads(tc["arguments"])
                    yield f"[Action] {name}({args})"
                    tool_resp = self.tool_registry.execute(name, **args)
                    if tool_resp.is_success:
                        trunc = self.truncator.truncate(name, tool_resp.text)
                        if trunc.truncated:
                            tool_resp = ToolResponse.partial(trunc.preview)
                    result_text = tool_resp.format_for_llm()
                    yield f"[Observation] {result_text[:200]}"
                    new_messages.append(Message.tool(content=result_text, tool_call_id=tc["id"], name=name))

            assistant_msg = Message.assistant(
                content=response["content"] or "",
                tool_calls=_to_openai_tool_calls(response["tool_calls"]),
            )
            self.memory.add(assistant_msg)
            messages.append(assistant_msg)
            self.memory.add_messages(new_messages)
            messages.extend(new_messages)

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        yield final

    def _all_schemas(self) -> list[dict]:
        schemas = [self._THOUGHT_SCHEMA, self._FINISH_SCHEMA]
        schemas.extend(self.tool_registry.get_schemas())
        return schemas

    async def arun_stream(
        self,
        user_input: str,
        include_types: set[StreamEventType] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        def _wanted(t: StreamEventType) -> bool:
            return include_types is None or t in include_types

        yield StreamEvent.create(StreamEventType.AGENT_START, self.name, input_text=user_input)

        self.memory.build_compressible_messages(self.llm.chat)
        self._thoughts.clear()
        user_msg = Message.user(user_input)
        self.memory.add(user_msg)
        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self._all_schemas()

        try:
            for step in range(self.max_steps):
                if _wanted(StreamEventType.STEP_START):
                    yield StreamEvent.create(StreamEventType.STEP_START, self.name, step=step + 1)

                response: dict[str, Any] = {"content": "", "tool_calls": []}
                async for ev in self.llm.astream_invoke(messages, tools=tool_schemas):
                    if ev["type"] == "delta":
                        if _wanted(StreamEventType.LLM_CHUNK):
                            yield StreamEvent.create(StreamEventType.LLM_CHUNK, self.name, chunk=ev["content"])
                    elif ev["type"] == "thinking":
                        if _wanted(StreamEventType.THINKING):
                            yield StreamEvent.create(StreamEventType.THINKING, self.name, reasoning=ev["content"])
                    else:
                        response = ev

                if not response["tool_calls"]:
                    final = response["content"]
                    self.memory.add(Message.assistant(final))
                    if _wanted(StreamEventType.AGENT_FINISH):
                        yield StreamEvent.create(StreamEventType.AGENT_FINISH, self.name, result=final)
                    return

                new_messages: list[Message] = []
                for tc in response["tool_calls"]:
                    name = tc["name"]
                    if name == self.THOUGHT_TOOL_NAME:
                        args = json.loads(tc["arguments"])
                        reasoning = args.get("reasoning", "")
                        self._thoughts.append(reasoning)
                        if _wanted(StreamEventType.THINKING):
                            yield StreamEvent.create(StreamEventType.THINKING, self.name, reasoning=reasoning[:300])
                        new_messages.append(Message.tool(content="Thought recorded.", tool_call_id=tc["id"], name=name))
                    elif name == self.FINISH_TOOL_NAME:
                        args = json.loads(tc["arguments"])
                        answer = args.get("answer", "")
                        self.memory.add(Message.assistant(answer))
                        if _wanted(StreamEventType.AGENT_FINISH):
                            yield StreamEvent.create(StreamEventType.AGENT_FINISH, self.name, result=answer)
                        return
                    else:
                        if _wanted(StreamEventType.TOOL_CALL_START):
                            yield StreamEvent.create(StreamEventType.TOOL_CALL_START, self.name, tool_name=name)
                        args = json.loads(tc["arguments"])
                        tool_resp = self.tool_registry.execute(name, **args)
                        result_text = tool_resp.format_for_llm()
                        if _wanted(StreamEventType.TOOL_CALL_FINISH):
                            yield StreamEvent.create(
                                StreamEventType.TOOL_CALL_FINISH, self.name, tool_name=name, result=result_text[:300],
                            )
                        new_messages.append(Message.tool(content=result_text, tool_call_id=tc["id"], name=name))

                assistant_msg = Message.assistant(
                    content=response["content"] or "",
                    tool_calls=_to_openai_tool_calls(response["tool_calls"]),
                )
                self.memory.add(assistant_msg)
                messages.append(assistant_msg)
                self.memory.add_messages(new_messages)
                messages.extend(new_messages)

                if _wanted(StreamEventType.STEP_FINISH):
                    yield StreamEvent.create(StreamEventType.STEP_FINISH, self.name, step=step + 1)

            final = await self.llm.achat(messages)
            self.memory.add(Message.assistant(final))
            if _wanted(StreamEventType.AGENT_FINISH):
                yield StreamEvent.create(StreamEventType.AGENT_FINISH, self.name, result=final)
        except Exception as e:
            if _wanted(StreamEventType.ERROR):
                yield StreamEvent.create(StreamEventType.ERROR, self.name, error=str(e), error_type=type(e).__name__)
            raise

    @property
    def thoughts(self) -> list[str]:
        return list(self._thoughts)
