# agentlite

从零构建的轻量级 Agent 框架 —— 学习 Agent 系统基本架构与设计模式的实验项目。

参考 [HelloAgents](https://github.com/datawhalechina/hello-agents) 的架构设计，用最小的代码量（约 2000 行）覆盖 15+ 种设计模式与 4 种 Agent 范式。

## 特性

- **4 种 Agent 范式**：SimpleAgent（工具调用循环）、ReActAgent（思考-行动-观察）、ReflectionAgent（执行-反思-改进）、PlanSolveAgent（规划-执行）
- **工厂模式**：`create_agent("react")` 一行创建任意类型 Agent + 默认子代理工厂
- **多 Provider**：OpenAI 兼容（默认）+ Anthropic + Gemini，通过 `Config(provider=...)` 切换
- **结构化输出**：`chat_json()` / `achat_json()` 强制 JSON 返回；`tool_choice` 强制工具调用
- **完整工具基础设施**：Tool 基类 + 注册中心、ToolResponse 协议（SUCCESS/PARTIAL/ERROR）、观察截断、熔断器、工具权限过滤
- **上下文工程**：tiktoken 精确计数、历史压缩（简单/智能摘要）、会话持久化
- **可观测性**：TraceLogger（JSONL + HTML）、Lifecycle Hooks、流式输出（SSE/JSON）
- **异步支持**：`arun()` / `arun_stream()` / 并行工具执行 / 多 Agent 并发（`run_concurrently`）
- **可靠性**：LLM 调用指数退避重试（429/5xx）、超时控制、异常时自动保存会话
- **成本可见**：每次 LLM 调用的 token 用量自动写入 trace 统计
- **双通道流式**：同步 `run_stream()` + 异步 `arun_stream()`
- **工程化**：标准 logging、ruff + mypy 全绿、交互式 REPL（`uv run agentlite`）
- **知识系统**：Skills 渐进式披露（元数据 → 正文 → 资源）
- **子代理委派**：TaskTool 隔离上下文 + 工具权限控制

## 安装

```bash
uv sync                    # 安装依赖
cp .env.example .env       # 配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
```

## 交互式 REPL

```bash
uv run agentlite --agent react --debug
# You> 帮我计算 15 * 27
```

## 快速开始

```python
from agentlite import ReActAgent, LLMClient, ToolRegistry, CalculatorTool

registry = ToolRegistry()
registry.register(CalculatorTool())

agent = ReActAgent(
    llm=LLMClient(),
    tool_registry=registry,
    config=Config(debug=True),   # debug 模式输出 Thought→Action→Observation
)
print(agent.run("What is 15 * 27?"))
```

## 架构总览

```
agentlite/
├── core/          # 核心层
│   ├── message.py        Message 消息对象 (Value Object)
│   ├── config.py         Config 配置管理 (Options Pattern)
│   ├── llm.py            LLMClient 统一接口 + 思考模型支持 (Facade)
│   ├── agent.py          SimpleAgent 核心循环 (Orchestrator)
│   ├── lifecycle.py      AgentEvent / LifecycleHook (Observer)
│   ├── streaming.py      StreamEvent / SSE 转换 (Producer-Consumer)
│   ├── trace_logger.py   JSONL+HTML 双格式追踪 (Event Sourcing)
│   └── session_store.py  会话持久化 (Memento)
├── tools/         # 工具层
│   ├── base.py           Tool 基类 + 参数描述 (Command)
│   ├── registry.py       注册中心 + 熔断集成 (Registry)
│   ├── response.py       ToolResponse 三态协议 (Result Monad)
│   ├── circuit_breaker.py 熔断状态机 (State Machine)
│   ├── filter.py         ReadOnly/FullAccess/Custom 过滤器 (Proxy)
│   └── builtin/          Calculator / TodoWrite / Skill / Task
├── context/       # 上下文层
│   ├── token_counter.py  tiktoken 计数 + 缓存
│   ├── memory.py         历史存储 + 压缩 (Repository)
│   └── truncator.py      观察截断三种策略 (Strategy)
├── agents/        # 范式层
│   ├── react_agent.py      Thought→Action→Observation (Template Method)
│   ├── reflection_agent.py 执行→反思→改进 (Self-Critique)
│   └── plan_solve_agent.py Planner+Executor (Composite)
└── skills/        # 知识层
    └── loader.py         渐进式披露加载器
```

## 设计模式速查

| 模式 | 位置 |
|------|------|
| Agent Loop / Orchestrator | `core/agent.py` |
| Command Pattern | `tools/base.py` |
| Registry Pattern | `tools/registry.py` |
| Result Monad / Protocol | `tools/response.py` |
| State Machine | `tools/circuit_breaker.py` |
| Strategy Pattern | `context/truncator.py` (head/tail/head_tail) |
| Observer Pattern | `core/lifecycle.py` |
| Producer-Consumer | `core/streaming.py` |
| Memento / Repository | `core/session_store.py` |
| Template Method | `agents/react_agent.py` |
| Self-Critique | `agents/reflection_agent.py` |
| Composite | `agents/plan_solve_agent.py` |
| Proxy (Access Control) | `tools/filter.py` |
| Progressive Disclosure | `skills/loader.py` |
| Facade / Adapter | `core/llm.py` |

## 异步 + 流式

```python
import asyncio
from agentlite import ReActAgent, LLMClient
from agentlite.core.streaming import StreamEventType, stream_to_sse

agent = ReActAgent(llm=LLMClient())

async def main():
    async for line in stream_to_sse(agent.arun_stream("hello", include_types={StreamEventType.LLM_CHUNK})):
        print(line, end="")

asyncio.run(main())
```

## Lifecycle Hooks

```python
async def on_start(event):  # event.type, event.agent_name, event.data
    print(f"[START] {event.data['input_text']}")

result = await agent.arun("question", on_start=on_start, on_finish=on_finish)
```

## 测试

```bash
uv run pytest tests/ -q
```

150+ 个测试覆盖所有模块，每个 Step 对应一个测试文件，方便按学习进度验证。
