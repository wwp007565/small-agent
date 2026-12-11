"""Zero-dependency Trace JSONL -> interactive single-file HTML Waterfall Timeline viewer.

Usage:
    # Render a single JSONL trace file
    python3 small_agent/core/trace_viewer.py traces/run.jsonl

    # Render to a specific HTML path
    python3 small_agent/core/trace_viewer.py traces/run.jsonl -o /tmp/trace.html

    # Render every *.jsonl inside a directory + generate an index.html overview
    python3 small_agent/core/trace_viewer.py traces/eval_20261211_124040/
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def _parse_iso_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp() * 1000.0
    except ValueError:
        return None


def parse_trace_jsonl(trace_path: str | Path) -> dict[str, Any]:
    """Parse a TraceHook JSONL file into a normalized timeline model."""
    path = Path(trace_path)
    raw_events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                raw_events.append(obj)
        except json.JSONDecodeError:
            continue

    timestamps = [ts for ev in raw_events if (ts := _parse_iso_ts(ev.get("ts"))) is not None]
    t0_ms = min(timestamps) if timestamps else 0.0

    def _rel_ms(ev: dict[str, Any]) -> float:
        ts = _parse_iso_ts(ev.get("ts"))
        if ts is None:
            return 0.0
        return max(0.0, round(ts - t0_ms, 2))

    spans: list[dict[str, Any]] = []
    open_llm: dict[str, Any] | None = None
    open_tools: dict[str, dict[str, Any]] = {}

    turn = 1
    current_step = 0
    saw_any_step = False
    span_seq = 0

    for ev in raw_events:
        etype = ev.get("event")
        rel = _rel_ms(ev)

        if etype == "step_start":
            step_num = int(ev.get("step", 0) or 0)
            if saw_any_step and step_num == 1:
                turn += 1
            saw_any_step = True
            current_step = step_num

        elif etype == "llm_request":
            span_seq += 1
            open_llm = {
                "id": f"span_{span_seq}",
                "kind": "llm",
                "turn": turn,
                "step": current_step,
                "label": f"LLM (T{turn}·S{current_step})",
                "start_ms": rel,
                "duration_ms": 0.0,
                "ttft_ms": None,
                "is_error": False,
                "message_count": ev.get("message_count", 0),
                "messages": ev.get("messages"),
                "content": "",
                "finish_reason": None,
                "tool_calls": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        elif etype == "llm_response":
            if open_llm is None:
                span_seq += 1
                open_llm = {
                    "id": f"span_{span_seq}",
                    "kind": "llm",
                    "turn": turn,
                    "step": current_step,
                    "label": f"LLM (T{turn}·S{current_step})",
                    "start_ms": rel,
                    "duration_ms": 0.0,
                    "ttft_ms": None,
                    "is_error": False,
                    "message_count": 0,
                    "messages": None,
                    "content": "",
                    "finish_reason": None,
                    "tool_calls": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }

            lat = ev.get("latency_ms")
            duration = (
                float(lat)
                if lat is not None
                else max(0.0, round(rel - open_llm["start_ms"], 2))
            )
            open_llm["duration_ms"] = round(max(0.0, duration), 2)
            if ev.get("ttft_ms") is not None:
                open_llm["ttft_ms"] = round(float(ev["ttft_ms"]), 2)
            open_llm["finish_reason"] = ev.get("finish_reason")
            open_llm["content"] = ev.get("content") or ""
            open_llm["tool_calls"] = ev.get("tool_calls") or []
            raw_usage = ev.get("usage") or {}
            open_llm["usage"] = {
                "prompt_tokens": int(raw_usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(raw_usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(raw_usage.get("total_tokens", 0) or 0),
            }
            spans.append(open_llm)
            open_llm = None

        elif etype == "tool_call":
            span_seq += 1
            tc_id = str(ev.get("tool_call_id") or f"tc_{span_seq}")
            name = str(ev.get("name") or "tool")
            span = {
                "id": f"span_{span_seq}",
                "kind": "tool",
                "turn": turn,
                "step": current_step,
                "label": name,
                "tool_call_id": tc_id,
                "name": name,
                "start_ms": rel,
                "duration_ms": 0.0,
                "arguments": ev.get("arguments") or {},
                "output": "",
                "is_error": False,
            }
            open_tools[tc_id] = span
            spans.append(span)

        elif etype == "tool_result":
            tc_id = str(ev.get("tool_call_id") or "")
            span = open_tools.pop(tc_id, None)
            if span is None:
                span_seq += 1
                name = str(ev.get("name") or "tool")
                span = {
                    "id": f"span_{span_seq}",
                    "kind": "tool",
                    "turn": turn,
                    "step": current_step,
                    "label": name,
                    "tool_call_id": tc_id,
                    "name": name,
                    "start_ms": rel,
                    "duration_ms": 0.0,
                    "arguments": {},
                    "output": "",
                    "is_error": False,
                }
                spans.append(span)

            lat = ev.get("latency_ms")
            duration = (
                float(lat)
                if lat is not None
                else max(0.0, round(rel - span["start_ms"], 2))
            )
            span["duration_ms"] = round(max(0.0, duration), 2)
            span["output"] = str(ev.get("output") or "")
            span["is_error"] = bool(ev.get("is_error", False))

    if open_llm is not None:
        spans.append(open_llm)

    max_end_ms = 0.0
    for s in spans:
        end = s["start_ms"] + s["duration_ms"]
        if end > max_end_ms:
            max_end_ms = end
    if timestamps:
        wall_ms = round(max(timestamps) - t0_ms, 2)
        total_duration_ms = round(max(max_end_ms, wall_ms), 2)
    else:
        total_duration_ms = round(max_end_ms, 2)

    llm_spans = [s for s in spans if s["kind"] == "llm"]
    tool_spans = [s for s in spans if s["kind"] == "tool"]
    ttfts = [s["ttft_ms"] for s in llm_spans if s.get("ttft_ms") is not None]

    summary = {
        "source_file": path.name,
        "event_count": len(raw_events),
        "total_turns": turn if saw_any_step else 0,
        "total_steps": len({(s["turn"], s["step"]) for s in spans if s["step"] > 0}),
        "total_duration_ms": total_duration_ms,
        "llm_calls": len(llm_spans),
        "tool_calls": len(tool_spans),
        "tool_errors": sum(1 for s in tool_spans if s["is_error"]),
        "llm_time_ms": round(sum(s["duration_ms"] for s in llm_spans), 1),
        "tool_time_ms": round(sum(s["duration_ms"] for s in tool_spans), 1),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
        "total_prompt_tokens": sum(s["usage"]["prompt_tokens"] for s in llm_spans),
        "total_completion_tokens": sum(s["usage"]["completion_tokens"] for s in llm_spans),
        "total_tokens": sum(s["usage"]["total_tokens"] for s in llm_spans),
    }

    return {"summary": summary, "spans": spans}


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #162033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --llm: #6366f1;
    --ttft: #f59e0b;
    --tool: #10b981;
    --err: #ef4444;
    --accent: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    padding: 18px 24px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: var(--panel-2);
  }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; }
  header .sub { font-size: 13px; color: var(--muted); }
  .container { padding: 20px 24px; max-width: 1440px; margin: 0 auto; }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .card .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .card .val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .card .hint { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .err-text { color: #f87171; }
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(320px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .main-grid { grid-template-columns: 1fr; }
  }
  .box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .box-head {
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--panel-2);
  }
  .box-head h2 { margin: 0; font-size: 14px; font-weight: 600; }
  .filters { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    cursor: pointer;
  }
  .pill.active { background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }
  .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); align-items: center; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; vertical-align: middle; }
  .waterfall { padding: 8px 0; max-height: 540px; overflow-y: auto; }
  .wf-row {
    display: grid;
    grid-template-columns: 185px 1fr 78px;
    align-items: center;
    gap: 10px;
    padding: 7px 14px;
    cursor: pointer;
    border-bottom: 1px solid rgba(51, 65, 85, 0.45);
    font-size: 13px;
  }
  .wf-row:hover { background: rgba(56, 189, 248, 0.08); }
  .wf-row.selected { background: rgba(56, 189, 248, 0.16); }
  .wf-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; display: flex; align-items: center; gap: 6px; }
  .badge {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 600;
    flex-shrink: 0;
  }
  .badge-llm { background: rgba(99, 102, 241, 0.25); color: #a5b4fc; }
  .badge-tool { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }
  .badge-err { background: rgba(239, 68, 68, 0.25); color: #fca5a5; }
  .track {
    position: relative;
    height: 18px;
    background: rgba(15, 23, 42, 0.7);
    border-radius: 4px;
    overflow: hidden;
  }
  .bar {
    position: absolute;
    top: 2px;
    height: 14px;
    border-radius: 3px;
    min-width: 3px;
    display: flex;
    overflow: hidden;
  }
  .bar-llm { background: var(--llm); }
  .bar-ttft { background: var(--ttft); height: 100%; }
  .bar-tool { background: var(--tool); }
  .bar-err { background: var(--err); }
  .wf-dur { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 12px; }
  .chart-wrap { padding: 14px 16px; border-top: 1px solid var(--border); }
  .chart-title { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
  .inspector { padding: 14px 16px; max-height: 680px; overflow-y: auto; font-size: 13px; }
  .meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 12px;
    font-size: 12px;
  }
  .meta-item { background: var(--panel-2); padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); }
  .meta-item span { display: block; color: var(--muted); font-size: 11px; }
  pre {
    background: #0b1220;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 12px;
    margin: 6px 0 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  .sec-title { font-size: 12px; color: var(--accent); font-weight: 600; margin-top: 10px; }
  details { margin-top: 8px; }
  summary { cursor: pointer; color: var(--accent); font-size: 12px; font-weight: 600; }
  .empty { padding: 28px; text-align: center; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <h1>small-agent Trace Timeline</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="legend">
    <span><i class="dot" style="background:var(--ttft)"></i>TTFT 等待</span>
    <span><i class="dot" style="background:var(--llm)"></i>LLM 生成</span>
    <span><i class="dot" style="background:var(--tool)"></i>Tool 成功</span>
    <span><i class="dot" style="background:var(--err)"></i>Tool 报错</span>
  </div>
</header>

<div class="container">
  <div class="cards" id="cards"></div>

  <div class="main-grid">
    <div class="box">
      <div class="box-head">
        <h2>Waterfall Timeline</h2>
        <div class="filters" id="filters">
          <button class="pill active" data-filter="all">All</button>
          <button class="pill" data-filter="llm">LLM</button>
          <button class="pill" data-filter="tool">Tools</button>
          <button class="pill" data-filter="error">Errors</button>
        </div>
      </div>
      <div class="waterfall" id="waterfall"></div>
      <div class="chart-wrap">
        <div class="chart-title">Per-Call Token Usage (Prompt + Completion)</div>
        <div id="token-chart"></div>
      </div>
    </div>

    <div class="box">
      <div class="box-head">
        <h2 id="inspector-title">Span Inspector</h2>
      </div>
      <div class="inspector" id="inspector">
        <div class="empty">点击左侧任意 LLM 或 Tool 条目查看详情</div>
      </div>
    </div>
  </div>
</div>

<script>
const TRACE_DATA = __TRACE_JSON__;

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "-";
  if (ms >= 1000) return (ms / 1000).toFixed(2) + "s";
  return Math.round(ms) + "ms";
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function renderSummary() {
  const s = TRACE_DATA.summary;
  document.getElementById("subtitle").textContent =
    `${s.source_file}  ·  ${s.event_count} events  ·  ${s.total_turns} turn(s)`;

  const cards = document.getElementById("cards");
  const items = [
    { label: "Total Duration", val: fmtMs(s.total_duration_ms), hint: `LLM ${fmtMs(s.llm_time_ms)} · Tools ${fmtMs(s.tool_time_ms)}` },
    { label: "Steps / LLM Calls", val: `${s.total_steps} / ${s.llm_calls}`, hint: `Avg TTFT: ${fmtMs(s.avg_ttft_ms)}` },
    { label: "Total Tokens", val: s.total_tokens.toLocaleString(), hint: `Prompt ${s.total_prompt_tokens.toLocaleString()} · Comp ${s.total_completion_tokens.toLocaleString()}` },
    { label: "Tool Calls", val: `${s.tool_calls}`, hint: s.tool_errors > 0 ? `${s.tool_errors} error(s)` : "0 errors", err: s.tool_errors > 0 },
  ];
  for (const item of items) {
    const c = el("div", "card");
    c.appendChild(el("div", "label", item.label));
    c.appendChild(el("div", item.err ? "val err-text" : "val", item.val));
    c.appendChild(el("div", "hint", item.hint));
    cards.appendChild(c);
  }
}

let activeFilter = "all";
let selectedId = null;

function renderWaterfall() {
  const wf = document.getElementById("waterfall");
  wf.innerHTML = "";
  const totalMs = Math.max(1, TRACE_DATA.summary.total_duration_ms || 1);
  const filtered = TRACE_DATA.spans.filter((sp) => {
    if (activeFilter === "llm") return sp.kind === "llm";
    if (activeFilter === "tool") return sp.kind === "tool";
    if (activeFilter === "error") return sp.is_error;
    return true;
  });

  if (!filtered.length) {
    wf.appendChild(el("div", "empty", "没有匹配的 Span"));
    return;
  }

  for (const sp of filtered) {
    const row = el("div", "wf-row" + (sp.id === selectedId ? " selected" : ""));
    row.onclick = () => {
      selectedId = sp.id;
      renderWaterfall();
      renderInspector(sp);
    };

    const nameCell = el("div", "wf-name");
    const badgeCls = sp.kind === "llm" ? "badge badge-llm" : (sp.is_error ? "badge badge-err" : "badge badge-tool");
    const badgeTxt = sp.kind === "llm" ? "LLM" : (sp.is_error ? "ERR" : "TOOL");
    nameCell.appendChild(el("span", badgeCls, badgeTxt));
    nameCell.appendChild(el("span", "", sp.label));
    row.appendChild(nameCell);

    const track = el("div", "track");
    const leftPct = Math.min(99, (sp.start_ms / totalMs) * 100);
    const widthPct = Math.max(0.6, Math.min(100 - leftPct, (sp.duration_ms / totalMs) * 100));
    const barCls = sp.kind === "llm" ? "bar bar-llm" : (sp.is_error ? "bar bar-err" : "bar bar-tool");
    const bar = el("div", barCls);
    bar.style.left = leftPct.toFixed(2) + "%";
    bar.style.width = widthPct.toFixed(2) + "%";

    if (sp.kind === "llm" && sp.ttft_ms !== null && sp.duration_ms > 0) {
      const ttftPct = Math.min(100, (sp.ttft_ms / sp.duration_ms) * 100);
      const ttftEl = el("div", "bar-ttft");
      ttftEl.style.width = ttftPct.toFixed(1) + "%";
      bar.appendChild(ttftEl);
    }
    track.appendChild(bar);
    row.appendChild(track);

    row.appendChild(el("div", "wf-dur", fmtMs(sp.duration_ms)));
    wf.appendChild(row);
  }
}

function renderInspector(sp) {
  const title = document.getElementById("inspector-title");
  const box = document.getElementById("inspector");
  title.textContent = `Span Inspector — ${sp.label}`;
  box.innerHTML = "";

  const meta = el("div", "meta-grid");
  const pairs = [
    ["Kind", sp.kind.toUpperCase()],
    ["Turn / Step", `Turn ${sp.turn} · Step ${sp.step}`],
    ["Offset / Duration", `+${fmtMs(sp.start_ms)} / ${fmtMs(sp.duration_ms)}`],
  ];
  if (sp.kind === "llm") {
    pairs.push(["TTFT / Finish", `${fmtMs(sp.ttft_ms)} / ${sp.finish_reason || "-"}`]);
    pairs.push(["Tokens", `prompt=${sp.usage.prompt_tokens}, comp=${sp.usage.completion_tokens}, total=${sp.usage.total_tokens}`]);
    pairs.push(["Context Messages", `${sp.message_count}`]);
  } else {
    pairs.push(["Status", sp.is_error ? "ERROR" : "OK"]);
    pairs.push(["Tool Call ID", sp.tool_call_id || "-"]);
  }
  for (const [k, v] of pairs) {
    const item = el("div", "meta-item");
    item.appendChild(el("span", "", k));
    item.appendChild(document.createTextNode(v));
    meta.appendChild(item);
  }
  box.appendChild(meta);

  if (sp.kind === "llm") {
    if (sp.content) {
      box.appendChild(el("div", "sec-title", "Assistant Content"));
      box.appendChild(el("pre", "", sp.content));
    }
    if (sp.tool_calls && sp.tool_calls.length) {
      box.appendChild(el("div", "sec-title", `Requested Tool Calls (${sp.tool_calls.length})`));
      box.appendChild(el("pre", "", JSON.stringify(sp.tool_calls, null, 2)));
    }
    if (sp.messages && sp.messages.length) {
      const det = el("details");
      det.appendChild(el("summary", "", `Full Prompt Messages (${sp.messages.length})`));
      det.appendChild(el("pre", "", JSON.stringify(sp.messages, null, 2)));
      box.appendChild(det);
    }
  } else {
    box.appendChild(el("div", "sec-title", "Tool Arguments"));
    box.appendChild(el("pre", "", JSON.stringify(sp.arguments, null, 2)));
    box.appendChild(el("div", "sec-title", sp.is_error ? "Tool Error Output" : "Tool Output"));
    box.appendChild(el("pre", "", sp.output || "(empty)"));
  }
}

function renderTokenChart() {
  const wrap = document.getElementById("token-chart");
  const llmSpans = TRACE_DATA.spans.filter((s) => s.kind === "llm");
  if (!llmSpans.length || TRACE_DATA.summary.total_tokens === 0) {
    wrap.appendChild(el("div", "empty", "无 Token 统计数据"));
    return;
  }
  const maxTok = Math.max(...llmSpans.map((s) => s.usage.total_tokens || 1));
  const barW = 36;
  const gap = 14;
  const height = 110;
  const padBottom = 22;
  const svgW = Math.max(260, llmSpans.length * (barW + gap) + 20);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "100%");
  svg.setAttribute("viewBox", `0 0 ${svgW} ${height + padBottom}`);

  llmSpans.forEach((sp, idx) => {
    const x = 10 + idx * (barW + gap);
    const total = sp.usage.total_tokens || 0;
    const pH = (sp.usage.prompt_tokens / maxTok) * (height - 16);
    const cH = (sp.usage.completion_tokens / maxTok) * (height - 16);

    const g = document.createElementNS(ns, "g");
    const tip = document.createElementNS(ns, "title");
    tip.textContent = `${sp.label}: prompt=${sp.usage.prompt_tokens}, completion=${sp.usage.completion_tokens}, total=${total}`;
    g.appendChild(tip);

    const rPrompt = document.createElementNS(ns, "rect");
    rPrompt.setAttribute("x", x);
    rPrompt.setAttribute("y", height - pH);
    rPrompt.setAttribute("width", barW);
    rPrompt.setAttribute("height", Math.max(1, pH));
    rPrompt.setAttribute("rx", 3);
    rPrompt.setAttribute("fill", "#6366f1");
    g.appendChild(rPrompt);

    const rComp = document.createElementNS(ns, "rect");
    rComp.setAttribute("x", x);
    rComp.setAttribute("y", height - pH - cH);
    rComp.setAttribute("width", barW);
    rComp.setAttribute("height", Math.max(0, cH));
    rComp.setAttribute("rx", 3);
    rComp.setAttribute("fill", "#38bdf8");
    g.appendChild(rComp);

    const lbl = document.createElementNS(ns, "text");
    lbl.setAttribute("x", x + barW / 2);
    lbl.setAttribute("y", height + 15);
    lbl.setAttribute("text-anchor", "middle");
    lbl.setAttribute("fill", "#94a3b8");
    lbl.setAttribute("font-size", "11");
    lbl.textContent = `L${idx + 1}`;
    g.appendChild(lbl);

    const val = document.createElementNS(ns, "text");
    val.setAttribute("x", x + barW / 2);
    val.setAttribute("y", Math.max(11, height - pH - cH - 4));
    val.setAttribute("text-anchor", "middle");
    val.setAttribute("fill", "#cbd5e1");
    val.setAttribute("font-size", "10");
    val.textContent = total >= 1000 ? (total / 1000).toFixed(1) + "k" : String(total);
    g.appendChild(val);

    svg.appendChild(g);
  });
  wrap.appendChild(svg);
}

document.getElementById("filters").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-filter]");
  if (!btn) return;
  activeFilter = btn.dataset.filter;
  document.querySelectorAll("#filters .pill").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  renderWaterfall();
});

renderSummary();
renderWaterfall();
renderTokenChart();
if (TRACE_DATA.spans.length > 0) {
  selectedId = TRACE_DATA.spans[0].id;
  renderWaterfall();
  renderInspector(TRACE_DATA.spans[0]);
}
</script>
</body>
</html>
"""


def render_trace_html(trace_data: dict[str, Any], title: str | None = None) -> str:
    """Render parsed trace data into a self-contained HTML string."""
    page_title = title or f"Trace — {trace_data['summary'].get('source_file', 'small-agent')}"
    # Prevent `</script>` inside trace content from prematurely closing the script tag
    safe_json = json.dumps(trace_data, ensure_ascii=False).replace("</", "<\\/")
    return (
        _HTML_TEMPLATE.replace("__TITLE__", html.escape(page_title))
        .replace("__TRACE_JSON__", safe_json)
    )


def render_trace_file(
    jsonl_path: str | Path, output_html: str | Path | None = None
) -> Path:
    """Convert one `.jsonl` trace file to an interactive `.html` file."""
    src = Path(jsonl_path)
    dst = Path(output_html) if output_html is not None else src.with_suffix(".html")
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = parse_trace_jsonl(src)
    dst.write_text(render_trace_html(data), encoding="utf-8")
    return dst


def render_trace_dir(trace_dir: str | Path) -> Path:
    """Render every `.jsonl` in `trace_dir` to `.html` and generate an `index.html`."""
    root = Path(trace_dir)
    jsonl_files = sorted(root.glob("*.jsonl"))
    rows: list[str] = []
    for jf in jsonl_files:
        data = parse_trace_jsonl(jf)
        html_path = jf.with_suffix(".html")
        html_path.write_text(render_trace_html(data), encoding="utf-8")
        s = data["summary"]
        err_badge = (
            f"<span style='color:#f87171'>{s['tool_errors']} err</span>"
            if s["tool_errors"]
            else "<span style='color:#34d399'>0 err</span>"
        )
        rows.append(
            "<tr>"
            f"<td><a href='{html.escape(html_path.name)}'>{html.escape(jf.name)}</a></td>"
            f"<td>{s['total_steps']}</td>"
            f"<td>{s['llm_calls']}</td>"
            f"<td>{s['tool_calls']} ({err_badge})</td>"
            f"<td>{s['total_tokens']:,}</td>"
            f"<td>{s['total_duration_ms']:.0f}ms</td>"
            "</tr>"
        )

    index_html = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>Traces Index — {html.escape(root.name)}</title>"
        "<style>"
        "body{font-family:-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;}"
        "h1{font-size:20px;margin:0 0 16px;} a{color:#38bdf8;text-decoration:none;}"
        "a:hover{text-decoration:underline;}"
        "table{width:100%;border-collapse:collapse;background:#1e293b;border-radius:8px;overflow:hidden;}"
        "th,td{padding:10px 14px;border-bottom:1px solid #334155;text-align:left;font-size:14px;}"
        "th{background:#162033;color:#94a3b8;font-size:12px;text-transform:uppercase;}"
        "</style></head><body>"
        f"<h1>Trace Reports — {html.escape(root.name)} ({len(jsonl_files)} files)</h1>"
        "<table><thead><tr>"
        "<th>Trace File</th><th>Steps</th><th>LLM Calls</th><th>Tools</th><th>Total Tokens</th><th>Duration</th>"
        "</tr></thead><tbody>"
        + ("\n".join(rows) if rows else "<tr><td colspan='6'>No .jsonl files found.</td></tr>")
        + "</tbody></table></body></html>"
    )
    index_path = root / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render small-agent TraceHook JSONL files into interactive HTML timelines."
    )
    parser.add_argument(
        "target",
        help="Path to a .jsonl trace file or a directory containing .jsonl trace files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional output .html path (only used when target is a single file).",
    )
    args = parser.parse_args()

    target = Path(args.target)
    if target.is_dir():
        index_path = render_trace_dir(target)
        print(f"Rendered trace directory index: {index_path}")
    elif target.is_file():
        out_path = render_trace_file(target, args.output)
        print(f"Rendered trace timeline HTML: {out_path}")
    else:
        print(f"Error: Path not found: {target}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
