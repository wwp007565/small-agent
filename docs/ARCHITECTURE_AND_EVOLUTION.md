# small-agent 架构演进与技术实现全纪录

> 本文档完整总结 `small-agent` 从 0 开始到当前版本的全部功能迭代、架构分层与核心技术实现方案，便于复习 Agent 工程原理与后续持续扩展。

---

## 一、项目定位与核心设计原则

`small-agent` 是一个**零第三方依赖（纯 Python 3.9+ 标准库）**、分层清晰、贴近生产级 Coding Agent 实践的教学与实验框架，直接对接 OpenAI 兼容协议（OpenAI / DeepSeek / 通义千问 / OpenRouter / Ollama / vLLM 等）。

贯穿全项目的 **5 条核心设计原则**：
1. **统一内部协议，隔离厂商 SDK**：所有模块只依赖自建的 `Message`、`ToolCall`、`LLMResponse`、`StreamEvent`，随时可替换底层模型提供商。
2. **一切能力皆可 Tool 化**：文件读写、长期记忆、任务规划、MCP 外部工具、Skills 加载、甚至整个 Sub-Agent 都统一抽象为 `BaseTool`，核心循环几乎零侵入。
3. **Hook 切面解耦横切关注点**：日志打印、Token 统计、JSONL Trace + TTFT 录制、高危操作人工审批全部通过 `AgentHooks` 外挂，不污染执行引擎。
4. **错误即观察（Error as Observation）**：工具异常、JSON 解析失败、MCP 报错、Hook 拒绝均不崩溃进程，而是转为 `ToolResult(is_error=True)` 反馈给模型触发自纠错。
5. **确定性单测 + 真实评测双轨验证**：离线单测用 Mock / 假时钟 / 假 `sleep` 毫秒级跑完（当前 **65 个单元测试**）；真实模型行为用隔离临时目录的评测套件按状态与轨迹自动判分（当前 **11 类评测场景**）。

---

## 二、当前整体分层架构

```mermaid
flowchart TD
    CLI["入口层: cli.py (REPL / 单轮 / Demo / Slash 命令)"]
    EVAL["评测层: evals/run_live_eval.py (11 类隔离评测 + Pass@k)"]

    subgraph Core["核心引擎层 small_agent/core/"]
        AGENT["Agent (ReAct 循环 + 只读并行批处理 + 因果屏障)"]
        HOOKS["AgentHooks (ConsoleLogger / Approval / TraceHook)"]
        SUB["DelegateTaskTool (多 Agent 委派 + 嵌套 depth + 权限隔离)"]
    end

    subgraph LLM["模型与韧性层 small_agent/llm/"]
        RESILIENT["ResilientLLMClient (指数退避 + 降级 + 三态熔断)"]
        OPENAI["OpenAICompatClient (阻塞 + SSE 流式 + 增量 tool_calls)"]
    end

    subgraph Memory["记忆与动态上下文层 small_agent/memory/"]
        SESSION["SessionMemory (滑动窗口 + 动态上下文注入 + JSON 持久化)"]
        COMPACT["CompactingMemory (Token 估算 + 自动/手动摘要压缩)"]
        LTM["LongTermMemoryStore (跨会话持久记忆 + remember/recall/forget)"]
    end

    subgraph Capabilities["能力插件层 small_agent/tools/ & skills/"]
        REG["ToolRegistry (统一注册、安全调度与输出截断)"]
        BUILTIN["Built-in Coding Tools (list_dir / find_files / grep_search / read_file / write_file / edit_file / run_shell)"]
        PLAN["PlanStore & UpdatePlanTool (显式任务板)"]
        MCP["MCPManager (Stdio + Streamable HTTP JSON-RPC 2.0)"]
        SKILLS["SkillRegistry & LoadSkillTool (3 级渐进式 SKILL.md 加载)"]
    end

    CLI --> AGENT
    EVAL --> AGENT
    AGENT --> HOOKS
    AGENT --> RESILIENT
    RESILIENT --> OPENAI
    AGENT --> COMPACT
    COMPACT --> SESSION
    AGENT --> REG
    REG --> BUILTIN
    REG --> PLAN
    REG --> LTM
    REG --> MCP
    REG --> SKILLS
    REG --> SUB
    SUB -.创建独立隔离实例.-> AGENT
```

---

## 三、从 0 到现在的完整版本演进与技术方案

### Stage 1（v0.1）：极简可扩展 Agent 骨架

- **目标**：不依赖重型黑盒框架，用清晰的分层跑通完整的 ReAct（Reason → Act → Observe）工具调用闭环。
- **核心模块**：
  - `small_agent/schema.py`：定义 `Message`、`ToolCall`、`ToolResult`、`Usage`、`LLMResponse`。`ToolCall.from_openai_dict()` 内置 JSON 参数容错解析，解析失败时记录 `parse_error` 而不抛异常中断。
  - `small_agent/llm/base.py` & `openai_compat.py`：基于标准库 `urllib.request` 直接调用 `/chat/completions`，透明呈现底层请求/响应协议。
  - `small_agent/tools/base.py` & `builtin.py`：`BaseTool`、`FunctionTool` 与 `ToolRegistry`（自动捕获工具异常、输出超 `8000` 字符截断）；首批内置 `list_dir`、`read_file`、`write_file`、`run_shell`，全部强制 `_resolve_in_workspace()` 防止路径穿越。
  - `small_agent/memory/session.py`：`BaseMemory` 抽象与 `SessionMemory`，将 `system_prompt` 与消息列表分离存储；滑动窗口裁剪时自动剔除头部孤立的 `role="tool"` 消息，避免触发 OpenAI 兼容接口 HTTP 400；支持 `/save` 与 `/load` JSON 持久化。
  - `small_agent/core/hooks.py` & `agent.py`：`AgentHooks`（`on_step_start`、`before_llm_call`、`after_llm_call`、`before_tool_call`、`after_tool_call`），内置 `ConsoleLoggerHook` 与高危操作人工审批 `ApprovalHook`；主循环带 `max_steps` 护栏。
  - `cli.py` & `tests/test_agent_e2e.py`：提供交互式 REPL、单轮 `-p`、审批 `--approve` 与无需 API Key 的 `--demo` 离线演示。

---

### Stage 2（v0.2）：真实模型评测体系与全链路 Trace

- **解决的问题**：接入真实大模型（如 DeepSeek）后，输出具有非确定性且存在磁盘副作用，传统精准字符串断言失效。
- **技术方案**：
  - **轨迹录制器 `TraceHook`**（`small_agent/core/hooks.py`）：在内存中保存 `events`、`tool_calls`、`tool_results`、`tool_names` 及每步 `latency_ms`，并支持实时按行追加 JSONL 文件（CLI 新增 `--trace <path>`）。
  - **隔离评测框架**（`evals/run_live_eval.py`）：
    - 每个用例运行在独立的 `tempfile.TemporaryDirectory()` 临时工作区，互不污染。
    - 判分采用**环境状态断言**（例如独立执行 Agent 生成的 `calc.py` 校验 stdout）+ **轨迹断言**（核查是否真的调用了 `read_file` 而非靠猜、简单问答是否没滥用工具）。
    - 支持 `--repeat N`（Pass@k 稳定性统计）、`--model` 横向对比、`--mock` 离线自检，并自动将每条 Trace 落盘至 `traces/eval_<timestamp>/`。

---

### Stage 3（v0.3）：记忆系统升级（自动摘要压缩 + 跨会话长期记忆）

- **解决的问题**：固定条数滑动窗口既无法感知单条消息的 Token 体积，又会在截断时彻底丢失早期上下文；关掉进程后 Agent 会忘记用户偏好与项目背景。
- **技术方案**：
  1. **Token 感知自动摘要压缩 `CompactingMemory`**（`small_agent/memory/compacting.py`）：
     - 继承 `SessionMemory`，对 `Agent` 完全透明。
     - 内置中英文兼容的零依赖 Token 估算（`estimate_tokens`：ASCII 按 ~4 字符/token，CJK 按 ~1.5 字符/token）。
     - 当估算 Token 超过 `max_tokens`（CLI 默认 `6000`，可用 `--compact-tokens` 调整）时，调用 LLM 将早期对话与已有 `summary` 合并压缩；切分点自动跳过 `role="tool"` 消息，确保不拆散 `assistant(tool_calls)` 与 `tool` 配对；摘要调用失败时静默降级不中断主流程。
     - 支持手动 `/compact` 命令，且 `/save` / `/load` 一并持久化 `summary`。
  2. **跨会话长期记忆 `LongTermMemoryStore`**（`small_agent/memory/long_term.py`）：
     - 本地 JSON 持久化（默认 `<workspace>/.small_agent/memory.json`），支持中英文关键词 + 中文二元组（bigram）匹配打分检索。
     - 封装为标准工具 `remember`、`recall`、`forget` 注册进 `ToolRegistry`，并支持启动新会话时把已保存主题索引注入上下文。
  - **测试覆盖**：`tests/test_memory.py` + 评测用例 `cross_session_ltm`。

---

### Stage 4（v0.4）：SSE 流式输出与增量 `tool_calls` 拼接

- **解决的问题**：阻塞模式下用户需要等待整段回复生成完毕，交互体验差；而流式模式下 `tool_calls` 的 `id`、`name`、`arguments` JSON 会被拆成多个增量片段且可能并行交错到达。
- **技术方案**：
  - **统一流式协议**（`small_agent/schema.py`）：定义 `StreamEvent`（`text_delta`、`reasoning_delta`、`tool_call_delta`、`done`）与 `ToolCallStreamAssembler`（按 `index` 缓冲并增量拼接 `id`、`function.name` 和 `function.arguments`，流结束时统一走 `ToolCall.from_openai_dict()` 解析并保留残缺 JSON 的 `parse_error` 自纠错能力）。
  - **SSE 客户端**（`small_agent/llm/openai_compat.py`）：
    - `BaseLLMClient.chat_stream()` 提供默认降级实现，确保既有 Mock 客户端向后兼容。
    - `OpenAICompatClient.chat_stream()` 逐行解析 `text/event-stream`，跳过空行与 `: keep-alive` 注释，兼容 DeepSeek `reasoning_content`、尾包 `choices: []` 携带的 `usage`；若遇网关 HTTP 400 拒绝 `stream_options`，自动降级重试一次并缓存开关。
  - **引擎与可观测性联动**：`Agent(stream=True)` 将流式事件派发至 `hook.on_llm_stream_event(event)`；`ConsoleLoggerHook(stream=True)` 实现实时逐字打印与 `[Streaming Tool]` 进度提示；`TraceHook` 新增 **TTFT（Time To First Token，`ttft_ms`）** 指标采集。
  - **测试覆盖**：`tests/test_streaming.py` + `evals/run_live_eval.py --stream`。

---

### Stage 5（v0.5）：MCP 外部协议接入（Stdio + Streamable HTTP）

- **解决的问题**：避免每接入一个外部服务都要手写专属 `BaseTool`，通过标准 Model Context Protocol（JSON-RPC 2.0）动态发现并复用外部工具生态。
- **技术方案**（`small_agent/tools/mcp.py`）：
  - **协议层与传输层解耦**：抽象 `BaseMCPClient` 复用公共 JSON-RPC 2.0 逻辑（`initialize` 握手、`notifications/initialized`、`tools/list` 分页、`tools/call` 多类型内容块解析），子类仅实现传输细节：
    1. **`StdioMCPClient`**：通过 `subprocess.Popen` 经 `stdin`/`stdout` 按行通信，结合 `select.select` 实现超时保护，自动跳过服务端推送的无 `id` 通知，退出时优雅关闭子进程防僵尸进程。
    2. **`StreamableHTTPMCPClient`**（遵循 MCP `2025-03-26` 规范）：`POST <url>` 自动携带 `Accept: application/json, text/event-stream`、`MCP-Protocol-Version` 与自定义鉴权头；自动捕获并透传 `Mcp-Session-Id`；同时解析 `application/json`（含 batch）和 `text/event-stream` SSE 响应；通知兼容 `HTTP 202`，`close()` 发送 `HTTP DELETE` 释放远端 Session。
  - **桥接与配置管理**：
    - `MCPTool(BaseTool)` 将外部 `inputSchema` 直接映射为 `BaseTool.parameters`，自动加 `<server>__<tool>` 前缀并清洗非法字符以满足 OpenAI/DeepSeek 函数名正则要求；服务端 `isError=True` 转为 `MCPError` 触发自纠错。
    - `MCPManager` 解析标准 `{"mcpServers": {...}}` 配置（兼容 Claude Desktop / Cursor 格式），按 `command` / `url` 自动路由传输客户端。
  - **内置演示服务与测试**：`mcp_examples/demo_server.py`（Stdio）、`mcp_examples/demo_http_server.py`（Streamable HTTP，同时演示 JSON、SSE 通知+结果、Bearer 鉴权与 Session 清理）、`mcp_servers.example.json`、`tests/test_mcp.py` 与评测用例 `mcp_tool_call`。

---

### Stage 6（v0.6）：显式任务规划与多 Agent 嵌套委派

- **解决的问题**：复杂多步任务容易中途跑偏；单 Agent 调研大量文件会把数万 Token 中间日志塞进主对话导致上下文退化。
- **技术方案**：
  1. **显式任务板 + 动态上下文常驻**（`small_agent/tools/planning.py` & `memory/session.py`）：
     - `PlanStore` + `UpdatePlanTool`（`update_plan`）维护 `pending / in_progress / done / blocked` 结构化步骤，支持执行中途动态重规划。
     - 在 `SessionMemory` / `CompactingMemory` 引入 `dynamic_context_provider`，每步调用模型前自动将最新任务板（及长期记忆主题、Skills 目录）拼入 System Prompt；即使发生上下文摘要压缩，当前计划依然不会丢失。
  2. **Sub-Agent 工具化与真嵌套委派**（`small_agent/core/subagent.py`）：
     - `DelegateTaskTool(BaseTool)` 将子 Agent 包装成 `delegate_task(role, task, context)` 工具，内置只读调研员 `researcher` 与执行员 `coder`。
     - **四重隔离**：独立 `SessionMemory`（上下文隔离，仅回传精炼结论）、角色白名单 `ToolRegistry`（权限隔离，禁止覆盖主计划）、可选独立模型 `SUBAGENT_MODEL` / `--subagent-model`（成本隔离：主控用强模型、调研用快模型）、递归深度护栏 `max_depth`。
     - **真嵌套深度递增**（Commit `4b236bd`）：配置项暴露为 `SUBAGENT_MAX_DEPTH` / `--subagent-max-depth`（默认 `1`）和 `SUBAGENT_MAX_STEPS` / `--subagent-max-steps`（默认调宽至 `20`）。当 `current_depth + 1 < max_depth` 且角色允许委派（`allow_delegation=True`）时，自动构造 `current_depth + 1` 的子 `DelegateTaskTool` 并共享 `runs` 与线程锁，实现跨层级 Token 精确汇总（无重复计费）和按深度缩进的终端日志。
  - **CLI 与测试**：新增 `/plan`、`/subagents` 命令、`tests/test_planning_and_subagents.py` 与评测用例 `plan_and_delegate`。

---

### Stage 7（v0.7）：Skills 3 级渐进式加载系统

- **解决的问题**：随着领域 SOP（代码审查、写单测、SQL 排查等）增多，全部塞进 System Prompt 会导致 Token 暴涨和指令冲突。
- **技术方案**（`small_agent/skills/loader.py`，Commit `96263ad`）：
  - **零依赖 YAML Frontmatter 解析器** `parse_frontmatter()`：支持标量、引号、多行折叠块（`>` / `|`）、行内数组与 `- ` 列表。
  - **3 级渐进式披露（Progressive Disclosure）**：
    - **Tier 1 目录索引**：`SkillRegistry` 扫描 `<workspace>/skills/` 及 `--skills-dir`（后者同名覆盖前者），仅将 `name + description` 通过 `dynamic_context_provider` 注入上下文（每条 ~30~50 Token）。
    - **Tier 2 正文按需加载**：模型判断任务匹配后调用 `load_skill(name)` 读取完整 `SKILL.md` 正文及附带资源清单。
    - **Tier 3 配套资源按需加载**：调用 `load_skill(name, resource="references/...")` 读取技能目录内的参考文档/模板，严格校检路径防穿越。
  - **内置示例 Skills**：`skills/code-review/SKILL.md`（含 Tier 3 文档 `references/owasp_quick_check.md`）与 `skills/unit-test-writer/SKILL.md`。
  - **联动与测试**：主 Agent 与默认子 Agent 均可使用 `load_skill`；CLI 新增 `/skills` 与 `--skills-dir`；新增 `tests/test_skills.py` 与评测用例 `progressive_skill_load`。

---

### Stage 8（v0.8）：Coding Agent 三大核心工具与安全并行执行

- **解决的问题**：缺少代码库检索工具时模型会盲目翻目录；修改大文件时整文件覆写 `write_file` 极易丢代码；单轮多个只读工具串行执行导致延迟叠加。
- **技术方案**（Commit `6d718b4`）：
  1. **三大核心工具**（`small_agent/tools/builtin.py`）：
     - `find_files`：递归通配符查文件，自动忽略 `.git`、`__pycache__`、`node_modules`、`traces` 等目录。
     - `grep_search`：支持字面量/正则、大小写、文件过滤，跳过二进制与 >2MB 文件，输出紧凑 `path:line: content`。
     - `edit_file`：精确 Search/Replace 局部编辑；默认要求 `old_text` 唯一匹配，多处命中时返回全部匹配行号引导模型消歧（或 `replace_all=true`）；已加入 `ApprovalHook` 默认敏感工具列表。
  2. **并行工具执行 + 因果屏障**（`small_agent/tools/base.py`、`core/agent.py`、`core/subagent.py`）：
     - `BaseTool` 新增 `is_read_only` 与 `is_concurrency_safe(arguments)`；所有只读工具以及只读角色的 `delegate_task`（如并发双 `researcher`）均可并发执行。
     - `Agent._execute_tool_calls()` 先在主线程顺序跑 `before_tool_call` Hook（防止 `ApprovalHook` 输入竞态），再将连续只读调用打包进 `ThreadPoolExecutor` 并发执行；遇到写操作（`edit_file` / `write_file` / `run_shell`）或被拒绝调用时自动形成**串行因果屏障**；最终按原始 `tool_calls` 顺序触发 `after_tool_call` 并回填 `memory`。
  - **测试覆盖**：`tests/test_coding_tools_and_parallel.py`（实测耗时验证并发加速、因果屏障与并行双 `researcher`）+ 评测用例 `coding_tools_bugfix`。

---

### Stage 9（v0.9）：LLM 韧性层（指数退避、模型降级与三态熔断）

- **解决的问题**：真实 API 调用存在 429 限流、5xx 瞬时故障和网络抖动；多步 ReAct 任务中若主模型持续不可用，没有熔断会导致每一步都白等超时与重试。
- **技术方案**（`small_agent/llm/openai_compat.py` & `resilient.py`，Commit `0154830`）：
  - **结构化错误分类**：`LLMError` 携带 `status_code`、`retry_after`（解析 `Retry-After` 响应头）、`is_retryable`（`408/429/5xx`/网络异常可重试，`400/401/403` 不重试）与 `partial_stream`。
  - **装饰器中间件 `ResilientLLMClient(BaseLLMClient)`**：透明包裹多模型链（如 `deepseek-v4-pro` → `deepseek-flash`），不改动 `Agent` 与 `OpenAICompatClient`。
  - **指数退避 + Equal Jitter**：$\text{delay} = \min(\text{max\_delay},\ \text{base\_delay} \times 2^{\text{attempt}}) \times U(0.5,\ 1.0)$，结合服务端 `Retry-After` 防惊群效应。
  - **线程安全三态熔断器 `CircuitBreaker`**（`closed` / `open` / `half_open`）：
    - 按模型独立计数，带 `threading.Lock` 适配并发子 Agent；半开状态严格只放行 1 个并发探测请求。
    - **有备选时无缝切流**：主模型熔断后在冷却期内 0 延迟直接跳过走备选模型，**不中断当前任务**。
    - **全熔断 / 单模型兜底放行**：所有模型均 Open 时挑选冷却剩余最短的模型尝试探测，避免本地交互式 CLI 被死锁 60 秒。
  - **流式重试安全边界**：收到首个 delta 之前报错可透明重试/降级；一旦已吐出部分字符/工具片段（`partial_stream=True`），立即中断抛出异常，绝不静默重放造成终端重复输出。
  - **配置与测试**：支持 `.env`（`OPENAI_FALLBACK_MODELS`、`LLM_MAX_RETRIES`、`LLM_CB_*`）与 CLI（`--fallback-model`、`--max-retries`）；新增 `tests/test_resilient_llm.py`。

---

### Stage 10（v0.10）：防死循环 Hook 与大工具输出落盘卸载

- **解决的问题**：模型遇错重复调用相同工具或 `A ↔ B` 乒乓震荡导致空烧 Token；超长命令/日志输出若直接截断尾部会丢失关键异常堆栈，若全量塞入上下文则会瞬间撑爆窗口。
- **技术方案**：
  1. **大工具输出落盘卸载（Observation Offloading）**（`small_agent/tools/base.py` & `builtin.py`）：
     - `ToolRegistry` 新增 `offload_dir`（默认 `<workspace>/.small_agent/tool_outputs/`）、`preview_head_chars`、`preview_tail_chars` 与 `max_offload_files`（默认保留最近 50 个，自动清理旧文件）。
     - 输出超过 `max_output_chars` 时线程安全地落盘保存完整内容，向 LLM 返回 **头部预览 + 省略统计 + 落盘文件路径指引 + 尾部预览（保留异常堆栈）**；模型可直接使用 `read_file` 或 `grep_search` 精读任意行段，且主/子 Agent 自动共享该能力。
  2. **防死循环 Hook（`LoopGuardHook`）**（`small_agent/core/hooks.py` & `core/agent.py`）：
     - 扩展 `AgentHooks.before_tool_call() -> bool | str`，支持返回自定义拒绝文案直接反馈给模型（向后兼容 `ApprovalHook`）。
     - `LoopGuardHook` 基于归一化 `(tool_name, sorted_args)` 签名在滑动窗口内同时检测**连续重复调用**（默认 3 次）与 **2 周期乒乓震荡**（`A → B → A → B`），并在每轮新对话（`step == 1`）自动重置状态。
     - **分级干预**：首次命中软拦截并返回纠偏提示引导模型换思路；屡教不改（`strikes >= max_strikes`）抛出 `LoopAbortError`，`Agent.run()` 捕获后自动补齐对应 `role="tool"` 消息保持上下文协议合法，并提前优雅结束返回 `stopped_reason="loop_detected"`。
  - **测试覆盖**：新增 `tests/test_guards_and_offloading.py`。

---

### Stage 11（v0.11）：Trace HTML 可视化时间线

- **解决的问题**：原始 `traces/*.jsonl` 难以直观定位单步耗时瓶颈（TTFT vs 生成 vs 工具执行）、并行工具是否重叠执行以及每步 `prompt_tokens` 的膨胀拐点。
- **技术方案**（`small_agent/core/trace_viewer.py`）：
  - **多轮 & 并发 Span 聚合**（`parse_trace_jsonl`）：自动识别多轮会话 Turn/Step、按 `tool_call_id` 精确配对并行工具 Span、汇总平均 TTFT 与 Token 分布。
  - **零依赖单文件 HTML 渲染**（`render_trace_html` / `render_trace_file` / `render_trace_dir`）：内联 CSS + 原生 JS + 内联 SVG，包含顶部总览指标卡、按时间轴绘制的瀑布流（LLM 条内拆分 TTFT 等待段与生成段，工具报错标红）、筛选胶囊（All/LLM/Tools/Errors）、每步 Token 堆叠柱状图以及点击展开的 Span 详情检查器（含完整 `messages` 折叠面板与 `</script>` 防注入转义）。
  - **CLI 与评测联动**：支持 `python3 -m small_agent.core.trace_viewer <file_or_dir>` 一键生成单文件或目录汇总 `index.html`；`evals/run_live_eval.py --html` 跑完评测后自动生成全套可视化报告。
  - **测试覆盖**：新增 `tests/test_trace_viewer.py`。

---

### Stage 12（v0.12）：极简 Web UI（零依赖 HTTP + SSE 流式前端）

- **解决的问题**：验证 `Agent` 内核与终端 CLI 完全解耦，提供更直观的流式气泡、可折叠工具调用卡片、实时任务板与浏览器内人工审批交互。
- **技术方案**（`small_agent/web/server.py`、`small_agent/web/index.html`、`web.py`）：
  - **Hook 桥接队列**：`WebEventHook` 将 `Agent` 生命周期事件（`step_start`、`reasoning_delta`、`text_delta`、`tool_call`、`tool_result`、`plan_update`、`done`）推入线程安全 `queue.Queue`，HTTP 线程实时以标准 SSE 帧（`event: ...\ndata: ...\n\n` + `: keep-alive` 心跳）流式刷给浏览器，`Agent.run()` 零改动。
  - **浏览器人工审批**：`WebApprovalHook` 拦截敏感工具时通过 SSE 推送 `approval_request` 并阻塞等待 `threading.Event`；用户在前端点击 Allow / Reject 调用 `POST /api/approve` 立即解除阻塞（带超时防挂死）。
  - **零构建单页前端**：纯 HTML/CSS/JS 使用 `fetch` + `ReadableStream` 逐帧解析 SSE，支持思考过程折叠、工具执行状态卡片（Running/OK/Error）、右侧实时任务板/Skills/长期记忆/工具侧边栏，以及顶部手动 `Compact` 与 `Clear` 按钮。
  - **测试覆盖**：新增 `tests/test_web_server.py`。

---

### Stage 13（v0.13）：生产级安全与交互控制（权限引擎 + 优雅取消 + 文件回滚）

- **解决的问题**：一刀切审批会导致只读命令频频弹窗；长流式输出或失控任务无法中途优雅终止；Coding Agent 改坏文件后缺少一键撤回保障。
- **技术方案**：
  1. **分级权限引擎 `PermissionPolicy`**（`small_agent/core/permissions.py`）：
     - 严格按 **Deny → Allow → Ask** 优先级评估每次工具调用，CLI `ApprovalHook` 与 Web `WebApprovalHook` 共用同一引擎（支持 `--policy-file` 加载自定义 JSON 规则）。
     - **Deny 始终生效**（即使未开 `--approve`）：硬拦截 `.env` / SSH 密钥 / `.pem` 等敏感文件读写与高危 Shell 模式（`rm -rf /`、`curl | bash` 等）。
     - **Allow 自动放行**：只读工具与未含拼接/重定向符号（`;`、`&&`、`||`、`|`、`>`、`$(`）的安全只读命令（如 `git status`、`python3 -m unittest`）免弹窗。
  2. **优雅取消 / 中途打断**（`small_agent/core/agent.py`、`web/server.py`、`web/index.html`）：
     - `Agent.run(user_input, cancel_event=...)` 在步前、流式逐 chunk、工具批处理前检测取消信号，并捕获 CLI `Ctrl+C`；取消时保留已输出部分文本并自动补齐挂起 `tool_calls` 的 `role="tool"` 记录，确保后续轮次可继续正常对话。
     - Web UI 新增 `POST /api/cancel` 与红色 **停止** 按钮，点击时同步唤醒阻塞中的 `WebApprovalHook`。
  3. **文件快照与一键回滚 `CheckpointManager` / `CheckpointHook`**（`small_agent/core/checkpoints.py`）：
     - 挂载在权限与防死循环 Hook **之后**，仅在已放行的 `write_file` / `edit_file` 执行前自动捕获原文件快照（记录是否存在与原始字节）。
     - CLI 新增 `/checkpoints` 与 `/undo [id]`；Web UI 新增 `POST /api/undo` 与右侧 Checkpoints 卡片（一键 Undo Last Edit），新建文件撤回时自动删除，修改文件撤回时逐字节还原。
  - **测试覆盖**：新增 `tests/test_safety_and_control.py`（全量单测增至 **65 个**）。

---

## 四、Git 里程碑与代码模块索引

### Git 提交历史

| Commit | 日期 | 里程碑内容 |
| :--- | :--- | :--- |
| `9211b42` | 2026-12-10 | 初始完整框架：ReAct 引擎、SSE 流式与增量 `tool_calls`、自动压缩与长期记忆、Stdio & Streamable HTTP MCP、任务规划与 Sub-Agent、9 类评测与 25 个单测 |
| `4b236bd` | 2026-12-11 | 可配置子 Agent `max_depth` / `max_steps` 与真嵌套深度递增委派（单测增至 28） |
| `96263ad` | 2026-12-11 | Skills 3 级渐进式加载系统 + 内置 `code-review` / `unit-test-writer` 示例（评测 10、单测 33） |
| `6d718b4` | 2026-12-11 | Coding Agent 核心工具（`find_files`、`grep_search`、`edit_file`）+ 只读工具并行执行与因果屏障（评测 11、单测 39） |
| `0154830` | 2026-12-11 | LLM 指数退避重试、模型降级、线程安全三态熔断与流式断流保护（单测增至 47） |

### 核心文件职责速查

| 模块路径 | 核心类 / 函数 | 职责摘要 |
| :--- | :--- | :--- |
| `small_agent/schema.py` | `Message`, `ToolCall`, `StreamEvent`, `ToolCallStreamAssembler` | 厂商无关的数据协议与流式工具参数增量拼接 |
| `small_agent/config.py` | `AgentConfig`, `load_dotenv` | 轻量 `.env` 与环境变量配置中心 |
| `small_agent/llm/openai_compat.py` | `OpenAICompatClient`, `LLMError` | 纯标准库 OpenAI 兼容阻塞 + SSE 客户端与错误分类 |
| `small_agent/llm/resilient.py` | `ResilientLLMClient`, `RetryPolicy`, `CircuitBreaker` | 指数退避、模型降级、三态熔断与流式首包前重试 |
| `small_agent/memory/session.py` | `BaseMemory`, `SessionMemory` | 滑动窗口（防孤立 `tool`）、动态上下文注入、JSON 持久化 |
| `small_agent/memory/compacting.py` | `CompactingMemory`, `estimate_tokens` | Token 估算、工具配对安全的自动/手动摘要压缩 |
| `small_agent/memory/long_term.py` | `LongTermMemoryStore`, `RememberTool`, `RecallTool`, `ForgetTool` | 跨会话持久化长期记忆与中英文检索工具 |
| `small_agent/tools/base.py` | `BaseTool`, `FunctionTool`, `ToolRegistry` | 工具抽象、并发安全标注、异常捕获自愈与截断 |
| `small_agent/tools/builtin.py` | `ListDirTool`, `FindFilesTool`, `GrepSearchTool`, `ReadFileTool`, `WriteFileTool`, `EditFileTool`, `RunShellTool` | 7 个工作区安全内置 Coding Agent 工具 |
| `small_agent/tools/planning.py` | `PlanStore`, `UpdatePlanTool` | 显式任务板状态管理与动态重规划 |
| `small_agent/tools/mcp.py` | `BaseMCPClient`, `StdioMCPClient`, `StreamableHTTPMCPClient`, `MCPTool`, `MCPManager` | Stdio & Streamable HTTP MCP 协议桥接 |
| `small_agent/skills/loader.py` | `SkillRegistry`, `LoadSkillTool`, `parse_frontmatter` | `SKILL.md` 3 级渐进式按需加载与资源越界防护 |
| `small_agent/core/hooks.py` | `AgentHooks`, `ConsoleLoggerHook`, `ApprovalHook`, `TraceHook` | 生命周期钩子、流式渲染、人工审批、JSONL Trace & TTFT |
| `small_agent/core/subagent.py` | `SubAgentSpec`, `DelegateTaskTool`, `SubAgentConsoleHook` | 上下文/权限/模型隔离的多 Agent 嵌套委派 |
| `small_agent/core/agent.py` | `Agent`, `AgentResult` | ReAct 主循环、流式事件分发、并行只读批处理与因果屏障 |
| `cli.py` | `CLIRuntime`, `build_agent`, `handle_slash_command` | 交互式 REPL、单轮执行、离线 Demo 与全部命令入口 |
| `evals/run_live_eval.py` | `EvalCase`, `run_single_case`, `print_summary` | 11 类隔离场景真实模型评测与 Pass@k 报告 |

---

## 五、后续演进蓝图（已规划待实现方向）

以下方向可按需逐步迭代为 v1.0+：

1. **安全策略升级与优雅中断**
   - `ApprovalHook` 支持只读命令白名单与危险命令黑名单；REPL 中 `Ctrl+C` 仅取消当前轮次而非退出会话。
2. **Trace HTML 可视化 & LLM-as-a-Judge 评测**
   - 将 `traces/*.jsonl` 渲染为单文件 HTML 瀑布流时间线；为开放式问答/代码审查任务引入裁判模型打分器。
3. **长期记忆语义检索 & 极简 Web UI**
   - 引入标准库 `sqlite3` FTS5 全文检索或 `/embeddings` 混合召回；基于 `StreamEvent` 暴露 HTTP SSE 后端与单文件 Web 聊天页（展示流式气泡、工具卡片、侧边任务板与审批弹窗）。
