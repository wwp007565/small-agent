"""Tests for TraceHook JSONL parsing and single-file HTML waterfall rendering."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from small_agent import (
    parse_trace_jsonl,
    render_trace_dir,
    render_trace_file,
    render_trace_html,
)


def _sample_events() -> list[dict]:
    return [
        {"ts": "2026-12-11T00:00:00.000+00:00", "event": "step_start", "step": 1},
        {
            "ts": "2026-12-11T00:00:00.010+00:00",
            "event": "llm_request",
            "message_count": 2,
            "messages": [{"role": "user", "content": "check </script> safety"}],
        },
        {
            "ts": "2026-12-11T00:00:00.510+00:00",
            "event": "llm_response",
            "latency_ms": 500.0,
            "ttft_ms": 120.0,
            "finish_reason": "tool_calls",
            "content": "Checking files",
            "tool_calls": [
                {"id": "tc1", "name": "read_file", "arguments": {"path": "a.py"}},
                {"id": "tc2", "name": "read_file", "arguments": {"path": "missing.py"}},
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        },
        {
            "ts": "2026-12-11T00:00:00.520+00:00",
            "event": "tool_call",
            "tool_call_id": "tc1",
            "name": "read_file",
            "arguments": {"path": "a.py"},
        },
        {
            "ts": "2026-12-11T00:00:00.525+00:00",
            "event": "tool_call",
            "tool_call_id": "tc2",
            "name": "read_file",
            "arguments": {"path": "missing.py"},
        },
        {
            "ts": "2026-12-11T00:00:00.560+00:00",
            "event": "tool_result",
            "tool_call_id": "tc2",
            "name": "read_file",
            "is_error": True,
            "latency_ms": 35.0,
            "output": "File not found: missing.py",
        },
        {
            "ts": "2026-12-11T00:00:00.580+00:00",
            "event": "tool_result",
            "tool_call_id": "tc1",
            "name": "read_file",
            "is_error": False,
            "latency_ms": 60.0,
            "output": "print('ok')",
        },
        # Second turn (step resets to 1)
        {"ts": "2026-12-11T00:00:01.000+00:00", "event": "step_start", "step": 1},
        {"ts": "2026-12-11T00:00:01.010+00:00", "event": "llm_request", "message_count": 5},
        {
            "ts": "2026-12-11T00:00:01.410+00:00",
            "event": "llm_response",
            "latency_ms": 400.0,
            "ttft_ms": 80.0,
            "finish_reason": "stop",
            "content": "All done.",
            "tool_calls": [],
            "usage": {"prompt_tokens": 220, "completion_tokens": 20, "total_tokens": 240},
        },
    ]


class TestTraceViewer(unittest.TestCase):
    def test_parse_multi_turn_parallel_tools_and_render_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "sample.jsonl"
            jsonl_path.write_text(
                "\n".join(json.dumps(ev) for ev in _sample_events()) + "\n",
                encoding="utf-8",
            )

            data = parse_trace_jsonl(jsonl_path)
            summary = data["summary"]
            self.assertEqual(summary["total_turns"], 2)
            self.assertEqual(summary["total_steps"], 2)
            self.assertEqual(summary["llm_calls"], 2)
            self.assertEqual(summary["tool_calls"], 2)
            self.assertEqual(summary["tool_errors"], 1)
            self.assertEqual(summary["total_tokens"], 370)
            self.assertEqual(summary["avg_ttft_ms"], 100.0)

            tool_spans = [s for s in data["spans"] if s["kind"] == "tool"]
            self.assertEqual(len(tool_spans), 2)
            by_id = {s["tool_call_id"]: s for s in tool_spans}
            self.assertFalse(by_id["tc1"]["is_error"])
            self.assertEqual(by_id["tc1"]["duration_ms"], 60.0)
            self.assertTrue(by_id["tc2"]["is_error"])
            self.assertEqual(by_id["tc2"]["duration_ms"], 35.0)

            html_str = render_trace_html(data)
            self.assertIn("small-agent Trace Timeline", html_str)
            # Raw `</script>` inside payload must be escaped as `<\/script>`
            self.assertNotIn("check </script> safety", html_str)
            self.assertIn("check <\\/script> safety", html_str)

            out_path = render_trace_file(jsonl_path)
            self.assertEqual(out_path, jsonl_path.with_suffix(".html"))
            self.assertTrue(out_path.is_file())

    def test_render_trace_dir_generates_index_and_per_file_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.jsonl", "b.jsonl"):
                (root / name).write_text(
                    "\n".join(json.dumps(ev) for ev in _sample_events()) + "\n",
                    encoding="utf-8",
                )

            index_path = render_trace_dir(root)
            self.assertTrue(index_path.is_file())
            self.assertTrue((root / "a.html").is_file())
            self.assertTrue((root / "b.html").is_file())
            index_html = index_path.read_text(encoding="utf-8")
            self.assertIn("a.html", index_html)
            self.assertIn("b.html", index_html)


if __name__ == "__main__":
    unittest.main()
