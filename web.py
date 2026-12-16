#!/usr/bin/env python3
"""Minimal zero-dependency Web UI launcher for small-agent (HTTP + SSE).

Usage:
    # 1. Offline streaming demo in browser (no API key required)
    python3 web.py --demo

    # 2. Real model Web UI with live SSE streaming, task board & optional approval UI
    python3 web.py --model deepseek-flash --port 8080
    python3 web.py --model deepseek-v4-pro --fallback-model deepseek-flash --approve
"""

from __future__ import annotations

import argparse

import cli as cli_mod
from small_agent.core.checkpoints import CheckpointHook
from small_agent.core.hooks import ApprovalHook, ConsoleLoggerHook
from small_agent.web import AgentWebHTTPServer, WebSessionService


def main() -> None:
    parser = argparse.ArgumentParser(description="small-agent minimal Web UI (HTTP + SSE)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with offline simulated streaming DemoLLMClient (no API key needed).",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Require browser Allow/Reject confirmation before run_shell / write_file / edit_file.",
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
        help="Fallback model name when primary fails (can be repeated).",
    )
    parser.add_argument("--max-retries", type=int, help="Override LLM_MAX_RETRIES.")
    parser.add_argument("--max-steps", type=int, help="Override AGENT_MAX_STEPS.")
    parser.add_argument(
        "--trace",
        help="Write structured execution trace to a JSONL file (e.g. traces/web_run.jsonl).",
    )
    parser.add_argument(
        "--compact-tokens",
        type=int,
        default=6000,
        help="Auto-compact older turns when estimated tokens exceed this threshold (0 disables).",
    )
    parser.add_argument("--long-term-memory", help="Path to long-term memory JSON file.")
    parser.add_argument("--no-long-term-memory", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--mcp-config", help="Path to mcp_servers.json.")
    parser.add_argument("--subagent-model", help="Optional model for sub-agents.")
    parser.add_argument("--subagent-max-depth", type=int)
    parser.add_argument("--subagent-max-steps", type=int)
    parser.add_argument("--no-subagents", action="store_true")
    parser.add_argument("--skills-dir", action="append")
    parser.add_argument("--no-skills", action="store_true")
    parser.add_argument("--no-parallel-tools", action="store_true")
    parser.add_argument("--no-loop-guard", action="store_true")
    parser.add_argument(
        "--policy-file",
        help="Optional JSON file extending Allow/Ask/Deny PermissionPolicy rules.",
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env file.")
    args = parser.parse_args()

    # Reuse cli.build_agent for full wiring, but replace terminal hooks with Web UI hooks
    require_web_approval = args.approve
    args.approve = False
    rt = cli_mod.build_agent(args)
    rt.agent.hooks = [
        h
        for h in rt.agent.hooks
        if not isinstance(h, (ConsoleLoggerHook, ApprovalHook, CheckpointHook))
    ]
    if rt.delegate_tool is not None:
        rt.delegate_tool.log_to_console = False

    model_label = "demo-stream" if args.demo else getattr(rt.agent.llm, "model", "llm")
    service = WebSessionService(
        agent=rt.agent,
        model_label=model_label,
        demo_mode=args.demo,
        require_approval=require_web_approval,
        policy=rt.policy,
        checkpoint_manager=rt.checkpoint_manager,
        plan_store=rt.plan_store,
        ltm_store=rt.ltm_store,
        skill_registry=rt.skill_registry,
        mcp_manager=rt.mcp_manager,
        delegate_tool=rt.delegate_tool,
    )

    httpd = AgentWebHTTPServer((args.host, args.port), service=service)
    print(f"small-agent Web UI listening on http://{args.host}:{args.port}", flush=True)
    if args.demo:
        print("Mode: OFFLINE DEMO (send any message in the browser to watch live SSE streaming)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web UI...")
    finally:
        httpd.server_close()
        if rt.mcp_manager is not None:
            rt.mcp_manager.close()


if __name__ == "__main__":
    main()
