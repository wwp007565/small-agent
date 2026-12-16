"""Zero-dependency HTTP + SSE Web UI server for small-agent.

Decouples web transport (`ThreadingHTTPServer`) from session orchestration
(`WebSessionService`) so the full SSE streaming, tool cards, live plan updates,
and interactive browser approval flow are cleanly testable without sockets.
"""

from __future__ import annotations

import json
import queue
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Iterator

from small_agent.core.agent import Agent
from small_agent.core.checkpoints import CheckpointHook, CheckpointManager
from small_agent.core.hooks import AgentHooks
from small_agent.core.permissions import PermissionPolicy
from small_agent.core.subagent import DelegateTaskTool
from small_agent.llm.openai_compat import LLMError
from small_agent.memory.compacting import CompactingMemory
from small_agent.memory.long_term import LongTermMemoryStore
from small_agent.schema import LLMResponse, StreamEvent, ToolCall, ToolResult
from small_agent.skills.loader import SkillRegistry
from small_agent.tools.mcp import MCPManager
from small_agent.tools.planning import PlanStore

STATIC_HTML_PATH = Path(__file__).resolve().parent / "index.html"


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Events frame."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@dataclass
class PendingApproval:
    approval_id: str
    tool_name: str
    arguments: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


class WebEventHook(AgentHooks):
    """Pushes live Agent lifecycle & streaming events onto a per-request queue."""

    def __init__(
        self,
        event_queue: queue.Queue[tuple[str, dict[str, Any]] | None],
        plan_store: PlanStore | None = None,
    ) -> None:
        self._queue = event_queue
        self._plan_store = plan_store
        self._announced_tools: set[int] = set()

    def _push(self, event_type: str, payload: dict[str, Any]) -> None:
        self._queue.put((event_type, payload))

    def on_step_start(self, step: int) -> None:
        self._announced_tools.clear()
        self._push("step_start", {"step": step})

    def on_llm_stream_event(self, event: StreamEvent) -> None:
        if event.type == "reasoning_delta" and event.text:
            self._push("reasoning_delta", {"text": event.text})
        elif event.type == "text_delta" and event.text:
            self._push("text_delta", {"text": event.text})
        elif event.type == "tool_call_delta":
            if (
                event.tool_index is not None
                and event.tool_name
                and event.tool_index not in self._announced_tools
            ):
                self._announced_tools.add(event.tool_index)
                self._push(
                    "tool_streaming",
                    {"index": event.tool_index, "name": event.tool_name},
                )

    def after_llm_call(self, response: LLMResponse) -> None:
        if response.usage.total_tokens > 0:
            self._push(
                "usage",
                {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            )

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        self._push(
            "tool_call",
            {
                "id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
            },
        )
        return True

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        self._push(
            "tool_result",
            {
                "id": result.tool_call_id,
                "name": result.name,
                "output": result.output,
                "is_error": result.is_error,
            },
        )
        if tool_call.name == "update_plan" and self._plan_store is not None:
            self._push("plan_update", _serialize_plan(self._plan_store))


class WebApprovalHook(AgentHooks):
    """Policy-aware browser human-in-the-loop gate paired with POST /api/approve."""

    def __init__(
        self,
        event_queue: queue.Queue[tuple[str, dict[str, Any]] | None],
        pending_map: dict[str, PendingApproval],
        pending_lock: threading.Lock,
        sensitive_tools: Iterable[str] = ("run_shell", "write_file", "edit_file"),
        policy: PermissionPolicy | None = None,
        require_approval: bool = True,
        cancel_event: threading.Event | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._queue = event_queue
        self._pending_map = pending_map
        self._pending_lock = pending_lock
        self.sensitive_tools = set(sensitive_tools)
        self.policy = policy
        self.require_approval = require_approval
        self.cancel_event = cancel_event
        self.timeout = timeout

    def before_tool_call(self, tool_call: ToolCall) -> bool | str:
        if self.policy is not None:
            verdict = self.policy.evaluate(tool_call)
            if verdict.decision == "deny":
                return f"Denied by security policy: {verdict.reason}"
            if verdict.decision == "allow":
                return True
            if not self.require_approval:
                return True
        else:
            if not self.require_approval or tool_call.name not in self.sensitive_tools:
                return True

        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        pending = PendingApproval(
            approval_id=approval_id,
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
        )
        with self._pending_lock:
            self._pending_map[approval_id] = pending

        self._queue.put(
            (
                "approval_request",
                {
                    "approval_id": approval_id,
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                },
            )
        )

        decided = pending.event.wait(timeout=self.timeout)
        with self._pending_lock:
            self._pending_map.pop(approval_id, None)

        if self.cancel_event is not None and self.cancel_event.is_set():
            return "[Cancelled by user]"
        if not decided:
            return f"Tool call '{tool_call.name}' timed out waiting for Web UI approval."
        if not pending.approved:
            return f"Tool call '{tool_call.name}' was rejected by the user in Web UI."
        return True


def _serialize_plan(plan_store: PlanStore | None) -> dict[str, Any]:
    if plan_store is None:
        return {"goal": "", "steps": []}
    return {
        "goal": plan_store.goal,
        "steps": [
            {
                "id": s.id,
                "title": s.title,
                "status": s.status,
                "note": s.note,
            }
            for s in plan_store.steps
        ],
    }


class WebSessionService:
    """Stateful controller backing the HTTP/SSE endpoints for a single Agent workspace."""

    def __init__(
        self,
        agent: Agent,
        *,
        model_label: str = "",
        demo_mode: bool = False,
        require_approval: bool = False,
        approval_timeout: float = 120.0,
        policy: PermissionPolicy | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        plan_store: PlanStore | None = None,
        ltm_store: LongTermMemoryStore | None = None,
        skill_registry: SkillRegistry | None = None,
        mcp_manager: MCPManager | None = None,
        delegate_tool: DelegateTaskTool | None = None,
    ) -> None:
        self.agent = agent
        self.model_label = model_label or getattr(agent.llm, "model", agent.llm.__class__.__name__)
        self.demo_mode = demo_mode
        self.require_approval = require_approval
        self.approval_timeout = approval_timeout
        self.policy = policy
        self.checkpoint_manager = checkpoint_manager
        self.plan_store = plan_store
        self.ltm_store = ltm_store
        self.skill_registry = skill_registry
        self.mcp_manager = mcp_manager
        self.delegate_tool = delegate_tool

        self._run_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_approvals: dict[str, PendingApproval] = {}
        self._active_cancel: threading.Event | None = None
        self._base_hooks = list(agent.hooks)

    def get_state(self) -> dict[str, Any]:
        msgs = self.agent.memory.get_messages()
        est_tokens = (
            self.agent.memory.estimated_tokens()
            if isinstance(self.agent.memory, CompactingMemory)
            else None
        )
        max_tokens = (
            self.agent.memory.max_tokens
            if isinstance(self.agent.memory, CompactingMemory)
            else None
        )
        compactions = (
            self.agent.memory.compaction_count
            if isinstance(self.agent.memory, CompactingMemory)
            else 0
        )

        skills_info: list[dict[str, Any]] = []
        if self.skill_registry is not None:
            loaded = set(self.skill_registry.loaded_skills)
            for s in self.skill_registry.list_skills():
                skills_info.append(
                    {
                        "name": s.name,
                        "description": s.description,
                        "loaded": s.name in loaded,
                        "resources": list(s.resources),
                    }
                )

        memories_info: list[dict[str, Any]] = []
        if self.ltm_store is not None:
            for e in self.ltm_store.list_all():
                memories_info.append(
                    {"topic": e.topic, "content": e.content, "tags": list(e.tags)}
                )

        mcp_info: dict[str, list[str]] = (
            dict(self.mcp_manager.registered_tools) if self.mcp_manager is not None else {}
        )
        subagent_info = (
            {
                "roles": list(self.delegate_tool.specs.keys()),
                "max_depth": self.delegate_tool.max_depth,
                "runs": len(self.delegate_tool.runs),
                "total_tokens": self.delegate_tool.total_usage.total_tokens,
            }
            if self.delegate_tool is not None
            else None
        )

        return {
            "model": self.model_label,
            "demo_mode": self.demo_mode,
            "stream": self.agent.stream,
            "require_approval": self.require_approval,
            "busy": self._run_lock.locked(),
            "message_count": len(msgs),
            "est_tokens": est_tokens,
            "max_tokens": max_tokens,
            "compactions": compactions,
            "tools": self.agent.tools.list_names(),
            "plan": _serialize_plan(self.plan_store),
            "skills": skills_info,
            "memories": memories_info,
            "mcp": mcp_info,
            "subagents": subagent_info,
            "checkpoints": (
                self.checkpoint_manager.list_checkpoints()
                if self.checkpoint_manager is not None
                else []
            ),
        }

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        with self._pending_lock:
            pending = self._pending_approvals.get(approval_id)
        if pending is None:
            return False
        pending.approved = bool(approved)
        pending.event.set()
        return True

    def cancel_active_run(self) -> bool:
        """Signal the currently running Agent turn to stop gracefully."""
        cancel_ev = self._active_cancel
        if cancel_ev is None or not self._run_lock.locked():
            return False
        cancel_ev.set()
        # Unblock any pending browser approval gate immediately
        with self._pending_lock:
            for pending in self._pending_approvals.values():
                pending.approved = False
                pending.event.set()
        return True

    def undo_checkpoint(self, checkpoint_id: int | None = None) -> dict[str, Any]:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Cannot undo while an agent turn is running.")
        try:
            if self.checkpoint_manager is None:
                raise RuntimeError("Checkpoints are disabled.")
            result = (
                self.checkpoint_manager.restore_to(int(checkpoint_id))
                if checkpoint_id is not None
                else self.checkpoint_manager.undo_last()
            )
            result["state"] = self.get_state()
            return result
        finally:
            self._run_lock.release()

    def clear_session(self) -> dict[str, Any]:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Cannot clear while an agent turn is running.")
        try:
            self.agent.memory.clear()
            if self.plan_store is not None:
                self.plan_store.clear()
            return self.get_state()
        finally:
            self._run_lock.release()

    def compact_session(self) -> dict[str, Any]:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Cannot compact while an agent turn is running.")
        try:
            if not isinstance(self.agent.memory, CompactingMemory):
                return {"compacted": False, "message": "CompactingMemory is disabled.", "state": self.get_state()}
            before = self.agent.memory.estimated_tokens()
            ok = self.agent.memory.compact_now(force=True)
            after = self.agent.memory.estimated_tokens()
            return {
                "compacted": ok,
                "before_tokens": before,
                "after_tokens": after,
                "summary": self.agent.memory.summary,
                "state": self.get_state(),
            }
        finally:
            self._run_lock.release()

    def stream_chat(
        self, user_message: str, heartbeat_sec: float = 15.0
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run one Agent turn in a background thread and yield `(event_name, payload)` pairs."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Another turn is currently in progress.")

        ev_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        cancel_ev = threading.Event()
        self._active_cancel = cancel_ev
        event_hook = WebEventHook(ev_queue, plan_store=self.plan_store)
        run_hooks: list[AgentHooks] = [*self._base_hooks, event_hook]
        if self.require_approval or self.policy is not None:
            run_hooks.append(
                WebApprovalHook(
                    event_queue=ev_queue,
                    pending_map=self._pending_approvals,
                    pending_lock=self._pending_lock,
                    policy=self.policy,
                    require_approval=self.require_approval,
                    cancel_event=cancel_ev,
                    timeout=self.approval_timeout,
                )
            )
        if self.checkpoint_manager is not None:
            # Mount CheckpointHook AFTER approval/policy/loop-guard hooks
            run_hooks.append(CheckpointHook(self.checkpoint_manager))

        def _worker() -> None:
            self.agent.hooks = run_hooks
            try:
                result = self.agent.run(user_message, cancel_event=cancel_ev)
                ev_queue.put(
                    (
                        "done",
                        {
                            "content": result.content,
                            "steps": result.steps,
                            "stopped_by_max_steps": result.stopped_by_max_steps,
                            "stopped_reason": result.stopped_reason,
                            "usage": {
                                "prompt_tokens": result.usage.prompt_tokens,
                                "completion_tokens": result.usage.completion_tokens,
                                "total_tokens": result.usage.total_tokens,
                            },
                            "state": self.get_state(),
                        },
                    )
                )
            except LLMError as exc:
                ev_queue.put(("error", {"message": str(exc), "kind": "llm_error"}))
            except Exception as exc:
                ev_queue.put(("error", {"message": str(exc), "kind": "internal_error"}))
            finally:
                self.agent.hooks = self._base_hooks
                self._active_cancel = None
                self._run_lock.release()
                ev_queue.put(None)

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        def _iter_events() -> Iterator[tuple[str, dict[str, Any]]]:
            while True:
                try:
                    item = ev_queue.get(timeout=heartbeat_sec)
                except queue.Empty:
                    yield ("heartbeat", {})
                    continue
                if item is None:
                    break
                yield item

        return _iter_events()


class AgentWebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: WebSessionService,
        html_path: Path = STATIC_HTML_PATH,
    ) -> None:
        super().__init__(server_address, _AgentWebHandler)
        self.service = service
        self.html_path = html_path


class _AgentWebHandler(BaseHTTPRequestHandler):
    server: AgentWebHTTPServer  # type: ignore[assignment]

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return None
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = self.server.html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/state":
            self._send_json(200, self.server.service.get_state())
            return

        self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]

        if path == "/api/approve":
            body = self._read_json_body()
            if body is None:
                return
            approval_id = str(body.get("approval_id", "")).strip()
            approved = bool(body.get("approved", False))
            ok = self.server.service.resolve_approval(approval_id, approved)
            if not ok:
                self._send_json(404, {"error": f"Unknown or expired approval_id: {approval_id}"})
                return
            self._send_json(200, {"ok": True, "approval_id": approval_id, "approved": approved})
            return

        if path == "/api/cancel":
            cancelled = self.server.service.cancel_active_run()
            self._send_json(200, {"ok": True, "cancelled": cancelled})
            return

        if path == "/api/undo":
            body = self._read_json_body()
            if body is None:
                return
            cp_id = body.get("checkpoint_id")
            try:
                result = self.server.service.undo_checkpoint(
                    int(cp_id) if cp_id is not None else None
                )
            except (IndexError, KeyError) as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, {"ok": True, **result})
            return

        if path == "/api/clear":
            try:
                state = self.server.service.clear_session()
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, {"ok": True, "state": state})
            return

        if path == "/api/compact":
            try:
                result = self.server.service.compact_session()
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        if path == "/api/chat":
            body = self._read_json_body()
            if body is None:
                return
            message = str(body.get("message", "")).strip()
            if not message:
                self._send_json(400, {"error": "`message` must not be empty"})
                return

            try:
                stream_iter = self.server.service.stream_chat(message)
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                for ev_name, payload in stream_iter:
                    if ev_name == "heartbeat":
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        self.wfile.write(format_sse(ev_name, payload).encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self._send_json(404, {"error": f"Not found: {path}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return
