#!/usr/bin/env python3
"""Command-line interface for small-agent.

Usage:
    # 1. Offline demo (no API key required)
    python3 cli.py --demo

    # 2. Interactive REPL (requires .env or OPENAI_API_KEY env var)
    python3 cli.py

    # 3. One-shot prompt with tool approval hook
    python3 cli.py --approve -p "列出当前目录并阅读 README.md 做个总结"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from small_agent import (
    Agent,
    ApprovalHook,
    BaseLLMClient,
    CheckpointHook,
    CheckpointManager,
    CompactingMemory,
    ConsoleLoggerHook,
    DelegateTaskTool,
    LLMResponse,
    LoadSkillTool,
    LongTermMemoryStore,
    LoopGuardHook,
    MCPError,
    MCPManager,
    Message,
    OpenAICompatClient,
    PermissionPolicy,
    PlanStore,
    ResilientLLMClient,
    RetryPolicy,
    SessionMemory,
    SkillRegistry,
    StreamEvent,
    ToolCall,
    ToolCallStreamAssembler,
    TraceHook,
    UpdatePlanTool,
    Usage,
    create_default_subagent_specs,
    register_memory_tools,
)
from small_agent.config import AgentConfig
from small_agent.core.agent import DEFAULT_SYSTEM_PROMPT
from small_agent.llm.openai_compat import LLMError
from small_agent.tools.builtin import create_default_registry


class DemoLLMClient(BaseLLMClient):
    """Deterministic local mock LLM that walks through a real multi-step ReAct loop."""

    def __init__(self) -> None:
        self._step = 0

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self._step += 1

        if self._step == 1:
            return LLMResponse(
                content="先查看当前工作区有哪些文件。",
                tool_calls=[
                    ToolCall(
                        id="call_demo_1",
                        name="list_dir",
                        arguments={"path": "."},
                    )
                ],
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=180, completion_tokens=28, total_tokens=208),
            )

        if self._step == 2:
            return LLMResponse(
                content="尝试读取一个不存在的文件，演示工具报错后的自我纠错机制。",
                tool_calls=[
                    ToolCall(
                        id="call_demo_2",
                        name="read_file",
                        arguments={"path": "NON_EXISTENT.md"},
                    )
                ],
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=260, completion_tokens=30, total_tokens=290),
            )

        if self._step == 3:
            return LLMResponse(
                content="上一步文件不存在，改为读取真实的 README.md 前 40 行。",
                tool_calls=[
                    ToolCall(
                        id="call_demo_3",
                        name="read_file",
                        arguments={"path": "README.md", "start_line": 1, "end_line": 40},
                    )
                ],
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=340, completion_tokens=34, total_tokens=374),
            )

        last_tool_output = next(
            (m.content for m in reversed(messages) if m.role == "tool"), ""
        )
        first_lines = "\n".join(last_tool_output.splitlines()[:6])
        return LLMResponse(
            content=(
                "已完成离线 ReAct 演示闭环：\n"
                "1. 调用 `list_dir` 扫描了当前项目目录；\n"
                "2. 尝试读取不存在的文件并捕获错误反馈给模型，触发自纠错；\n"
                "3. 改读 `README.md` 成功获取项目说明。\n\n"
                f"读取片段预览：\n{first_lines}"
            ),
            tool_calls=[],
            finish_reason="stop",
            usage=Usage(prompt_tokens=490, completion_tokens=85, total_tokens=575),
        )

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        """Simulate incremental SSE text chunks and fragmented tool_calls assembly."""
        full = self.chat(messages=messages, tools=tools)
        chunk_size = 12
        for i in range(0, len(full.content), chunk_size):
            yield StreamEvent(type="text_delta", text=full.content[i : i + chunk_size])

        assembler = ToolCallStreamAssembler()
        for idx, tc in enumerate(full.tool_calls):
            args_str = json.dumps(tc.arguments, ensure_ascii=False)
            yield assembler.feed(
                {
                    "index": idx,
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": ""},
                }
            )
            for j in range(0, len(args_str), 8):
                yield assembler.feed(
                    {
                        "index": idx,
                        "function": {"arguments": args_str[j : j + 8]},
                    }
                )

        yield StreamEvent(
            type="done",
            response=LLMResponse(
                content=full.content,
                tool_calls=assembler.build(),
                finish_reason=full.finish_reason,
                usage=full.usage,
            ),
        )


def _print_compact_notice(before_tokens: int, after_tokens: int, _summary: str) -> None:
    print(
        f"\033[35m[Memory Compacted]\033[0m ~{before_tokens} -> ~{after_tokens} est. tokens"
    )


def _print_retry_notice(
    model: str, attempt: int, max_retries: int, delay: float, exc: Exception
) -> None:
    print(
        f"\033[33m[LLM Retry]\033[0m {model} failed ({exc}), "
        f"retrying in {delay:.1f}s ({attempt}/{max_retries})...",
        file=sys.stderr,
        flush=True,
    )


def _print_fallback_notice(from_model: str, to_model: str, exc: Exception) -> None:
    print(
        f"\033[35m[LLM Fallback]\033[0m {from_model} -> {to_model} ({exc})",
        file=sys.stderr,
        flush=True,
    )


def _print_circuit_skip_notice(model: str, remaining: float) -> None:
    print(
        f"\033[90m[LLM Circuit Open]\033[0m skipping {model} "
        f"(cooldown {remaining:.0f}s left)",
        file=sys.stderr,
        flush=True,
    )


@dataclass
class CLIRuntime:
    agent: Agent
    ltm_store: LongTermMemoryStore | None
    mcp_manager: MCPManager | None
    plan_store: PlanStore | None
    delegate_tool: DelegateTaskTool | None
    skill_registry: SkillRegistry | None
    checkpoint_manager: CheckpointManager | None
    policy: PermissionPolicy | None
    dynamic_context_provider: Callable[[], str] | None


def build_agent(args: argparse.Namespace) -> CLIRuntime:
    workspace = Path(args.workspace).resolve()
    config = AgentConfig.from_env(args.env_file)

    subagent_llm: BaseLLMClient | None = None
    if args.demo:
        llm: BaseLLMClient = DemoLLMClient()
    else:
        api_key = config.api_key
        base_url = args.base_url or config.base_url
        model = args.model or config.model
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            print(
                "Error: OPENAI_API_KEY is not set.\n"
                "Copy .env.example to .env and fill in your key, or run `python3 cli.py --demo`.",
                file=sys.stderr,
            )
            sys.exit(1)
        max_retries = (
            args.max_retries if args.max_retries is not None else config.llm_max_retries
        )
        retry_policy = RetryPolicy(
            max_retries=max(0, max_retries),
            base_delay=config.llm_retry_base_delay,
            max_delay=config.llm_retry_max_delay,
        )

        primary_client = OpenAICompatClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=config.temperature,
            timeout=config.timeout,
        )
        fallback_names = args.fallback_model if args.fallback_model else config.fallback_models
        llm_chain: list[BaseLLMClient] = [primary_client]
        for fb_model in fallback_names:
            if fb_model and fb_model != model:
                llm_chain.append(
                    OpenAICompatClient(
                        api_key=api_key,
                        base_url=base_url,
                        model=fb_model,
                        temperature=config.temperature,
                        timeout=config.timeout,
                    )
                )

        if len(llm_chain) > 1 or retry_policy.max_retries > 0:
            llm = ResilientLLMClient(
                clients=llm_chain,
                retry_policy=retry_policy,
                failure_threshold=config.llm_cb_failure_threshold,
                cooldown_seconds=config.llm_cb_cooldown,
                on_retry=_print_retry_notice,
                on_fallback=_print_fallback_notice,
                on_circuit_skip=_print_circuit_skip_notice,
            )
        else:
            llm = primary_client

        subagent_model = args.subagent_model or config.subagent_model
        if subagent_model:
            sub_primary = OpenAICompatClient(
                api_key=api_key,
                base_url=base_url,
                model=subagent_model,
                temperature=config.temperature,
                timeout=config.timeout,
            )
            if retry_policy.max_retries > 0:
                subagent_llm = ResilientLLMClient(
                    clients=[sub_primary],
                    retry_policy=retry_policy,
                    on_retry=_print_retry_notice,
                )
            else:
                subagent_llm = sub_primary

    tools = create_default_registry(workspace_dir=workspace)
    system_prompt = DEFAULT_SYSTEM_PROMPT

    mcp_manager: MCPManager | None = None
    if args.mcp_config:
        try:
            mcp_manager = MCPManager.from_config_file(args.mcp_config, base_dir=workspace)
            mounted = mcp_manager.connect_and_register(tools)
            for server_name, tool_names in mounted.items():
                print(
                    f"\033[36m[MCP Connected]\033[0m {server_name} -> "
                    f"{', '.join(tool_names) or '(no tools)'}"
                )
        except (MCPError, OSError, json.JSONDecodeError) as exc:
            if mcp_manager is not None:
                mcp_manager.close()
            print(f"\033[31m[MCP Error]\033[0m {exc}", file=sys.stderr)
            sys.exit(1)

    ltm_store: LongTermMemoryStore | None = None
    if not args.demo and not args.no_long_term_memory:
        ltm_path = (
            Path(args.long_term_memory)
            if args.long_term_memory
            else workspace / ".small_agent" / "memory.json"
        )
        ltm_store = LongTermMemoryStore(ltm_path)
        register_memory_tools(tools, ltm_store)

    plan_store: PlanStore | None = None
    if not args.demo:
        plan_store = PlanStore()
        tools.register(UpdatePlanTool(plan_store))

    skill_registry: SkillRegistry | None = None
    if not args.demo and not args.no_skills:
        skill_dirs: list[Path] = [workspace / "skills"]
        if args.skills_dir:
            skill_dirs.extend(Path(d) for d in args.skills_dir)
        skill_registry = SkillRegistry()
        discovered = skill_registry.discover(skill_dirs)
        if discovered:
            tools.register(LoadSkillTool(skill_registry))

    policy: PermissionPolicy | None = None
    if not args.demo:
        policy_file = getattr(args, "policy_file", None)
        policy = PermissionPolicy.from_json_file(policy_file) if policy_file else PermissionPolicy()

    checkpoint_manager: CheckpointManager | None = None
    if not args.demo:
        checkpoint_manager = CheckpointManager(workspace_dir=workspace)

    delegate_tool: DelegateTaskTool | None = None
    if not args.demo and not args.no_subagents:
        subagent_max_depth = (
            args.subagent_max_depth
            if args.subagent_max_depth is not None
            else config.subagent_max_depth
        )
        subagent_max_steps = (
            args.subagent_max_steps
            if args.subagent_max_steps is not None
            else config.subagent_max_steps
        )
        specs = create_default_subagent_specs(
            researcher_llm=subagent_llm,
            coder_llm=subagent_llm,
            max_steps=subagent_max_steps,
        )
        sub_hooks: list[Any] = [ApprovalHook(policy=policy, require_approval=args.approve)]
        if checkpoint_manager is not None:
            sub_hooks.append(CheckpointHook(checkpoint_manager))
        delegate_tool = DelegateTaskTool(
            default_llm=llm,
            parent_tools=tools,
            specs=specs,
            max_depth=subagent_max_depth,
            log_to_console=True,
            extra_hooks=sub_hooks,
        )
        tools.register(delegate_tool)

    def _dynamic_context() -> str:
        blocks: list[str] = []
        if skill_registry is not None:
            catalog = skill_registry.format_catalog_hint()
            if catalog:
                blocks.append(catalog)
        if ltm_store is not None:
            hint = ltm_store.format_topics_hint()
            if hint:
                blocks.append(hint)
        if plan_store is not None:
            plan_hint = plan_store.format_context_hint()
            if plan_hint:
                blocks.append(plan_hint)
        return "\n\n".join(blocks)

    dynamic_provider = (
        _dynamic_context if (skill_registry or ltm_store or plan_store) else None
    )

    if not args.demo and args.compact_tokens > 0:
        memory: SessionMemory = CompactingMemory(
            llm=llm,
            system_prompt=system_prompt,
            max_tokens=args.compact_tokens,
            keep_recent=8,
            on_compact=_print_compact_notice,
            dynamic_context_provider=dynamic_provider,
        )
    else:
        memory = SessionMemory(
            system_prompt=system_prompt,
            max_messages=40,
            dynamic_context_provider=dynamic_provider,
        )

    stream_enabled = not args.no_stream
    hooks: list[Any] = [ConsoleLoggerHook(stream=stream_enabled)]
    if not args.demo and not args.no_loop_guard:
        hooks.append(LoopGuardHook())
    if args.trace:
        hooks.append(TraceHook(trace_path=args.trace, record_messages=True))
    if policy is not None:
        hooks.append(ApprovalHook(policy=policy, require_approval=args.approve))
    elif args.approve:
        hooks.append(ApprovalHook())
    if checkpoint_manager is not None:
        # Mount CheckpointHook AFTER policy/approval/loop-guard hooks
        hooks.append(CheckpointHook(checkpoint_manager))

    agent = Agent(
        llm=llm,
        tools=tools,
        memory=memory,
        hooks=hooks,
        max_steps=args.max_steps or config.max_steps,
        stream=stream_enabled,
        parallel_tool_calls=not args.no_parallel_tools,
    )
    return CLIRuntime(
        agent=agent,
        ltm_store=ltm_store,
        mcp_manager=mcp_manager,
        plan_store=plan_store,
        delegate_tool=delegate_tool,
        skill_registry=skill_registry,
        checkpoint_manager=checkpoint_manager,
        policy=policy,
        dynamic_context_provider=dynamic_provider,
    )


def handle_slash_command(cmd: str, rt: CLIRuntime) -> bool:
    """Handle interactive CLI commands. Returns False to exit REPL."""
    agent = rt.agent
    parts = cmd.strip().split(maxsplit=1)
    action = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if action in ("/exit", "/quit"):
        return False
    if action == "/help":
        print(
            "Commands:\n"
            "  /tools          List registered tools\n"
            "  /skills         List discovered skills (Tier 1 catalog & loaded status)\n"
            "  /plan           Show current task plan & progress\n"
            "  /checkpoints    List recorded file edit checkpoints\n"
            "  /undo [id]      Undo last file edit (or roll back through checkpoint id)\n"
            "  /subagents      Show available sub-agent roles & delegation stats\n"
            "  /mcp            List connected MCP servers and their tools\n"
            "  /history        Show message count & estimated tokens in current session\n"
            "  /compact        Summarize older turns now (CompactingMemory)\n"
            "  /memories       List cross-session long-term memories\n"
            "  /clear          Clear session history and active plan\n"
            "  /save <path>    Save session history (and summary) to JSON\n"
            "  /load <path>    Load session history from JSON\n"
            "  /exit           Quit"
        )
    elif action == "/tools":
        print("Registered tools:", ", ".join(agent.tools.list_names()))
    elif action == "/skills":
        if rt.skill_registry is None:
            print("Skills are disabled (remove --no-skills to enable).")
        else:
            skills = rt.skill_registry.list_skills()
            if not skills:
                print("No skills discovered. Add `<name>/SKILL.md` under ./skills/.")
            else:
                loaded_set = set(rt.skill_registry.loaded_skills)
                print(f"Discovered skills ({len(skills)}):")
                for s in skills:
                    badge = "[loaded]" if s.name in loaded_set else "[catalog]"
                    res_hint = f" resources={s.resources}" if s.resources else ""
                    print(f"  - {s.name} {badge}: {s.description}{res_hint}")
    elif action == "/plan":
        if rt.plan_store is None:
            print("Planning is disabled.")
        else:
            print(rt.plan_store.format_markdown())
    elif action == "/checkpoints":
        if rt.checkpoint_manager is None:
            print("Checkpoints are disabled.")
        else:
            cps = rt.checkpoint_manager.list_checkpoints()
            if not cps:
                print("No file edit checkpoints recorded yet.")
            else:
                print(f"Checkpoints ({len(cps)}):")
                for cp in cps:
                    kind = "modified" if cp["existed"] else "created"
                    print(f"  #{cp['id']} [{cp['tool_name']}] {cp['path']} ({kind})")
    elif action == "/undo":
        if rt.checkpoint_manager is None:
            print("Checkpoints are disabled.")
        else:
            try:
                res = (
                    rt.checkpoint_manager.restore_to(int(arg))
                    if arg
                    else rt.checkpoint_manager.undo_last()
                )
                print("Undone:", ", ".join(res["actions"]))
            except (ValueError, IndexError, KeyError) as exc:
                print(f"Undo failed: {exc}")
    elif action == "/subagents":
        if rt.delegate_tool is None:
            print("Sub-agents are disabled (remove --no-subagents to enable).")
        else:
            roles_summary = ", ".join(
                f"{r}(max_steps={s.max_steps})" for r, s in rt.delegate_tool.specs.items()
            )
            print(
                f"Roles: {roles_summary} | max_depth={rt.delegate_tool.max_depth}"
            )
            if not rt.delegate_tool.runs:
                print("No sub-agent runs yet in this session.")
            else:
                total_u = rt.delegate_tool.total_usage
                print(
                    f"Runs: {len(rt.delegate_tool.runs)} | "
                    f"subagent_tokens={total_u.total_tokens}"
                )
                for idx, rec in enumerate(rt.delegate_tool.runs, start=1):
                    tools_used = ", ".join(rec.tool_names) or "(none)"
                    print(
                        f"  {idx}. [{rec.role} d={rec.depth}] steps={rec.steps} "
                        f"tokens={rec.usage.total_tokens} tools=[{tools_used}] "
                        f"task={rec.task[:60]!r}"
                    )
    elif action == "/mcp":
        if rt.mcp_manager is None or not rt.mcp_manager.registered_tools:
            print("No MCP servers connected. Start with --mcp-config mcp_servers.example.json.")
        else:
            for server_name, names in rt.mcp_manager.registered_tools.items():
                client = rt.mcp_manager.clients.get(server_name)
                transport = client.config.resolved_transport if client else "?"
                print(f"  - {server_name} [{transport}]: {', '.join(names) or '(no tools)'}")
    elif action == "/history":
        msgs = agent.memory.get_messages()
        if isinstance(agent.memory, CompactingMemory):
            print(
                f"Messages in context (including system): {len(msgs)} | "
                f"est_tokens~={agent.memory.estimated_tokens()}/{agent.memory.max_tokens} | "
                f"compactions={agent.memory.compaction_count}"
            )
            if agent.memory.summary:
                print(f"\n[Current Summary]\n{agent.memory.summary}")
        else:
            print(f"Messages in context (including system): {len(msgs)}")
    elif action == "/compact":
        if not isinstance(agent.memory, CompactingMemory):
            print("Compaction is disabled (start without --compact-tokens 0 to enable).")
        elif agent.memory.compact_now(force=True):
            print(f"[Summary]\n{agent.memory.summary}")
        else:
            print("Nothing to compact yet (need more than 2 messages).")
    elif action == "/memories":
        if rt.ltm_store is None:
            print("Long-term memory is disabled.")
        else:
            entries = rt.ltm_store.list_all()
            if not entries:
                print(f"No long-term memories yet ({rt.ltm_store.store_path}).")
            else:
                print(f"Long-term memories ({rt.ltm_store.store_path}):")
                for e in entries:
                    tag_str = f" tags={e.tags}" if e.tags else ""
                    print(f"  - [{e.topic}]{tag_str}: {e.content}")
    elif action == "/clear":
        agent.memory.clear()
        if rt.plan_store is not None:
            rt.plan_store.clear()
        print("Session history and active plan cleared.")
    elif action == "/save":
        if not arg:
            print("Usage: /save session.json")
        elif isinstance(agent.memory, SessionMemory):
            agent.memory.save(arg)
            print(f"Saved session to {arg}")
    elif action == "/load":
        if not arg:
            print("Usage: /load session.json")
        elif isinstance(agent.memory, CompactingMemory):
            agent.memory = CompactingMemory.load_with_llm(
                arg,
                llm=agent.llm,
                max_tokens=agent.memory.max_tokens,
                keep_recent=agent.memory.keep_recent,
                on_compact=_print_compact_notice,
                dynamic_context_provider=rt.dynamic_context_provider,
            )
            print(f"Loaded session (with summary) from {arg}")
        else:
            loaded = SessionMemory.load(arg, max_messages=40)
            loaded.dynamic_context_provider = rt.dynamic_context_provider
            agent.memory = loaded
            print(f"Loaded session from {arg}")
    else:
        print(f"Unknown command: {action}. Type /help for options.")
    return True


def run_once(agent: Agent, prompt: str) -> None:
    try:
        result = agent.run(prompt)
    except LLMError as exc:
        print(f"\n\033[31m[LLM Error]\033[0m {exc}", file=sys.stderr)
        sys.exit(1)

    if not agent.stream or result.stopped_reason or not result.content:
        print(f"\n\033[1;34m[Assistant]\033[0m\n{result.content}")
    reason_suffix = f", stopped_reason={result.stopped_reason}" if result.stopped_reason else ""
    print(
        f"\n\033[90m(steps={result.steps}, total_tokens={result.usage.total_tokens}, "
        f"max_steps_reached={result.stopped_by_max_steps}{reason_suffix})\033[0m"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="small-agent CLI")
    parser.add_argument("-p", "--prompt", help="Run a single prompt and exit.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run an offline simulated multi-step ReAct demo (no API key needed).",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Enable ApprovalHook to confirm before run_shell / write_file.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Workspace directory tools are allowed to access (default: current dir).",
    )
    parser.add_argument("--base-url", help="Override OPENAI_BASE_URL.")
    parser.add_argument("--model", help="Override OPENAI_MODEL.")
    parser.add_argument(
        "--fallback-model",
        action="append",
        help="Fallback model name when primary fails (can be repeated; overrides OPENAI_FALLBACK_MODELS).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        help="Max exponential-backoff retries per model on transient errors (default: LLM_MAX_RETRIES or 3).",
    )
    parser.add_argument("--max-steps", type=int, help="Override AGENT_MAX_STEPS.")
    parser.add_argument(
        "--trace",
        help="Write structured execution trace to a JSONL file (e.g. traces/run.jsonl).",
    )
    parser.add_argument(
        "--compact-tokens",
        type=int,
        default=6000,
        help="Auto-compact older turns when estimated tokens exceed this threshold (0 disables).",
    )
    parser.add_argument(
        "--long-term-memory",
        help="Path to long-term memory JSON file (default: <workspace>/.small_agent/memory.json).",
    )
    parser.add_argument(
        "--no-long-term-memory",
        action="store_true",
        help="Disable cross-session long-term memory tools.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming and use blocking /chat/completions calls.",
    )
    parser.add_argument(
        "--mcp-config",
        help="Path to mcp_servers.json to connect external Stdio / Streamable HTTP MCP servers.",
    )
    parser.add_argument(
        "--subagent-model",
        help="Optional separate model name for delegated sub-agents (e.g. deepseek-flash).",
    )
    parser.add_argument(
        "--subagent-max-depth",
        type=int,
        help="Maximum nested sub-agent delegation depth (default: SUBAGENT_MAX_DEPTH or 1).",
    )
    parser.add_argument(
        "--subagent-max-steps",
        type=int,
        help="Maximum steps per sub-agent run (default: SUBAGENT_MAX_STEPS or 20).",
    )
    parser.add_argument(
        "--no-subagents",
        action="store_true",
        help="Disable `delegate_task` multi-agent tool.",
    )
    parser.add_argument(
        "--skills-dir",
        action="append",
        help="Additional directory to scan for `*/SKILL.md` skills (can be repeated).",
    )
    parser.add_argument(
        "--no-skills",
        action="store_true",
        help="Disable progressive-disclosure Skills system.",
    )
    parser.add_argument(
        "--no-parallel-tools",
        action="store_true",
        help="Disable concurrent execution of read-only tool calls.",
    )
    parser.add_argument(
        "--no-loop-guard",
        action="store_true",
        help="Disable LoopGuardHook repetitive/ping-pong loop detection.",
    )
    parser.add_argument(
        "--policy-file",
        help="Optional JSON file extending Allow/Ask/Deny PermissionPolicy rules.",
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env file.")
    args = parser.parse_args()

    rt = build_agent(args)
    agent = rt.agent

    try:
        if args.demo:
            prompt = args.prompt or "帮我检查当前目录并读取 README.md 了解项目结构"
            print(f"\033[1m[Demo User]\033[0m {prompt}")
            run_once(agent, prompt)
            return

        if args.prompt:
            run_once(agent, args.prompt)
            return

        print("small-agent interactive REPL. Type /help for commands, /exit to quit.")
        while True:
            try:
                user_input = input("\n\033[1mYou>\033[0m ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_input:
                continue
            if user_input.startswith("/"):
                if not handle_slash_command(user_input, rt):
                    print("Bye!")
                    break
                continue
            try:
                result = agent.run(user_input)
                if not agent.stream or result.stopped_reason or not result.content:
                    print(f"\n\033[1;34mAssistant>\033[0m\n{result.content}")
                sub_tokens = (
                    rt.delegate_tool.total_usage.total_tokens
                    if rt.delegate_tool is not None
                    else 0
                )
                sub_suffix = f", subagent_tokens_total={sub_tokens}" if sub_tokens else ""
                reason_suffix = f", stopped_reason={result.stopped_reason}" if result.stopped_reason else ""
                print(
                    f"\033[90m(steps={result.steps}, total_tokens={result.usage.total_tokens}"
                    f"{sub_suffix}{reason_suffix})\033[0m"
                )
            except LLMError as exc:
                print(f"\n\033[31m[LLM Error]\033[0m {exc}")
    finally:
        if rt.mcp_manager is not None:
            rt.mcp_manager.close()


if __name__ == "__main__":
    main()
