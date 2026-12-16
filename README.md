# small-agent

一个**零第三方依赖、分层清晰、易于扩展**的极简 Python Agent 学习项目，直接对接 OpenAI 兼容接口（OpenAI / DeepSeek / 通义千问 / OpenRouter / Ollama 等）。

## 目录结构

```text
small-agent/
├── cli.py                       # 终端入口（交互 REPL / 单轮执行 / --demo 离线演示）
├── web.py                       # 极简 Web UI 入口（HTTP + SSE 流式前端 / 实时任务板 / 浏览器审批）
├── .env.example                 # 环境变量配置模板
├── mcp_servers.example.json     # 标准 MCP Server 配置模板（兼容 Claude Desktop / Cursor 格式）
├── policy.example.json          # 自定义安全策略模板（扩展 Allow / Ask / Deny 规则）
├── mcp_examples/
│   ├── demo_server.py           # 纯标准库 Stdio MCP Server 演示（calculate / get_weather）
│   └── demo_http_server.py      # 纯标准库 Streamable HTTP MCP Server 演示（JSON + SSE + Session）
├── skills/                      # 内置示例 Skills（遵循 SKILL.md 渐进式加载规范）
│   ├── code-review/             # 代码审查 Skill + references/owasp_quick_check.md (Tier 3)
│   └── unit-test-writer/        # Python unittest 编写规范 Skill
├── small_agent/
│   ├── schema.py                # 统一协议层：Message, ToolCall, StreamEvent, ToolCallStreamAssembler
│   ├── config.py                # 环境变量与轻量 .env 加载
│   ├── llm/
│   │   ├── base.py              # BaseLLMClient 抽象基类（chat + chat_stream）
│   │   ├── openai_compat.py     # OpenAI 兼容客户端（阻塞 + SSE 流式与增量 tool_calls 拼接）
│   │   └── resilient.py         # ResilientLLMClient（指数退避 + Jitter + 降级 + 线程安全三态熔断）
│   ├── tools/
│   │   ├── base.py              # BaseTool / FunctionTool / ToolRegistry（安全执行、并发标注与大输出落盘卸载）
│   │   ├── builtin.py           # 内置工具：list_dir, find_files, grep_search, read_file, write_file, edit_file, run_shell
│   │   ├── planning.py          # PlanStore / UpdatePlanTool（显式任务规划与动态重规划）
│   │   └── mcp.py               # StdioMCPClient / StreamableHTTPMCPClient / MCPTool / MCPManager
│   ├── skills/
│   │   └── loader.py            # SkillRegistry / LoadSkillTool（3 级渐进式加载 + 路径越界防护）
│   ├── memory/
│   │   ├── session.py           # BaseMemory / SessionMemory（滑动窗口 + 动态上下文注入 + JSON 持久化）
│   │   ├── compacting.py        # CompactingMemory（按 Token 预算自动摘要压缩 + 手动 /compact）
│   │   └── long_term.py         # LongTermMemoryStore + 长期记忆工具（remember / recall / forget）
│   ├── core/
│   │   ├── hooks.py             # AgentHooks 生命周期钩子（ConsoleLogger / Approval / Trace / LoopGuardHook）
│   │   ├── permissions.py       # PermissionPolicy 分级权限引擎（Deny -> Allow -> Ask，防命令拼接绕过）
│   │   ├── checkpoints.py       # CheckpointManager / CheckpointHook（文件修改快照与 /undo 回滚）
│   │   ├── subagent.py          # SubAgentSpec / DelegateTaskTool（上下文隔离的多 Agent 委派）
│   │   ├── trace_viewer.py      # Trace JSONL -> 单文件交互式 HTML 瀑布流时间线渲染器
│   │   └── agent.py             # Agent 主循环引擎（ReAct Loop + 并行批处理 + 优雅取消）
│   └── web/
│       ├── server.py            # 零依赖 HTTP/SSE 后端（WebSessionService / WebEventHook / WebApprovalHook）
│       └── index.html           # 零构建单页前端（流式气泡 / 工具卡片 / 实时任务板 / 审批交互）
├── docs/
│   └── ARCHITECTURE_AND_EVOLUTION.md  # 项目从 0 到当前版本的完整演进与技术实现总结
├── evals/
│   └── run_live_eval.py         # 真实模型评测套件（11 类核心场景 + Pass@k + Trace 落盘）
└── tests/
    ├── test_agent_e2e.py        # 端到端测试（MockLLM + 协议序列化 + 错误自愈 + Hook 拦截）
    ├── test_memory.py           # 记忆层测试（摘要压缩边界安全 + 跨会话长期记忆）
    ├── test_streaming.py        # SSE 流式解析、增量 tool_calls 拼接与 TTFT 测试
    ├── test_mcp.py              # Stdio & Streamable HTTP MCP 握手、工具发现、调用与错误恢复测试
    ├── test_planning_and_subagents.py  # 任务规划动态注入、子 Agent 权限/上下文隔离与嵌套深度测试
    ├── test_skills.py           # Skills 3 级渐进式加载、目录覆盖优先级与路径穿越防护测试
    ├── test_coding_tools_and_parallel.py  # find_files / grep_search / edit_file 与并行工具执行测试
    ├── test_resilient_llm.py    # 指数退避、Retry-After、模型降级、三态熔断与流式断流保护测试
    ├── test_guards_and_offloading.py  # LoopGuardHook 防死循环与大工具输出落盘卸载测试
    ├── test_trace_viewer.py     # Trace JSONL 解析与单文件 HTML 瀑布流渲染测试
    ├── test_web_server.py       # Web UI SSE 流式推送、浏览器审批与会话管理测试
    └── test_safety_and_control.py  # 分级权限引擎、流式优雅取消与文件 Checkpoint 回滚测试
```

## 快速开始

### 1. 先离线跑通演示（无需 API Key）

```bash
python3 cli.py --demo
```

### 2. 运行端到端测试

```bash
python3 -m unittest discover -s tests -v
```

### 3. 对接真实 OpenAI 兼容模型

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL

# 交互式对话（主模型 + 备选降级模型 + 子 Agent 独立模型）
python3 cli.py --model deepseek-v4-pro --fallback-model deepseek-flash --subagent-model deepseek-flash --subagent-max-depth 2 --subagent-max-steps 20

# 单次任务（带高危工具人工确认 + 录制 JSONL Trace，含 TTFT 首字延迟）
python3 cli.py --approve --trace traces/run.jsonl -p "列出当前目录并总结 README.md"

# 启用内置安全策略 + 审批模式（可选通过 --policy-file 加载自定义规则）
python3 cli.py --approve
python3 cli.py --approve --policy-file policy.example.json

# 挂载外部 Stdio / Streamable HTTP MCP Server
python3 cli.py --mcp-config mcp_servers.example.json

# 体验 Streamable HTTP 远程传输：先在终端 1 启动本地 HTTP MCP 服务
python3 mcp_examples/demo_http_server.py --port 8765
# 再把 mcp_servers.example.json 中 remote_demo 的 "disabled": true 去掉后运行 cli.py

# 启动极简 Web UI（浏览器打开 http://127.0.0.1:8080，支持离线 --demo 与浏览器 --approve 审批）
python3 web.py --demo
python3 web.py --model deepseek-flash --approve --port 8080
```

### 4. 运行真实模型评测集（Eval）

```bash
# 查看全部 11 个评测用例
python3 evals/run_live_eval.py --list

# 离线先验证评测框架本身（不消耗 Token）
python3 evals/run_live_eval.py --mock --no-trace

# 使用 .env 中的真实模型跑完整评测（加 --stream 测试流式，加 --html 自动生成可视化报告）
python3 evals/run_live_eval.py --model deepseek-flash --stream --html

# 单独将任意 Trace JSONL 或目录渲染成可离线打开的 HTML 瀑布流时间线
python3 small_agent/core/trace_viewer.py traces/run.jsonl
python3 small_agent/core/trace_viewer.py traces/eval_20261211_124040/

# 对比不同模型或跑多次看 Pass@k 稳定性
python3 evals/run_live_eval.py --model deepseek-flash --repeat 3
python3 evals/run_live_eval.py --case error_self_correction --verbose
```

## 如何在此基础上做扩展

### 扩展 1：新增自定义工具

```python
from small_agent import BaseTool, ToolRegistry

class CalculatorTool(BaseTool):
    name = "add"
    description = "计算两个数的和"
    parameters = {
        "type": "object",
        "properties": {
            "a": {"type": "number"},
            "b": {"type": "number"},
        },
        "required": ["a", "b"],
    }

    def execute(self, a: float, b: float) -> str:
        return str(a + b)
```

### 扩展 2：用 Hook 添加观测或权限控制

继承 `AgentHooks`，覆写 `on_step_start` / `before_llm_call` / `after_llm_call` / `before_tool_call` / `after_tool_call`。
其中 `before_tool_call` 返回 `False` 即可拦截本次工具调用并把拒绝原因反馈给模型。

### 扩展 3：替换模型或记忆策略

- **换模型 / 接流式**：继承 `BaseLLMClient` 实现 `chat()`。
- **上下文压缩 / RAG**：继承 `BaseMemory` 实现 `add()` / `get_messages()` / `clear()`。
- **接 MCP / Sub-Agent**：把 MCP 工具或子 Agent 的 `run()` 包装成 `BaseTool` 注册进 `ToolRegistry` 即可。
