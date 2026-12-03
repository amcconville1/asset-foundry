"""What a run cost, read from the agent's transcript.

`stream-json` is one JSON object per line: assistant messages with tool calls and token
usage, tool results, and a final `result` line with totals. Anything else is `none`: only
the wall-clock time from the runner is known.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def empty() -> dict:
    return {"finished": False, "cost_usd": None, "seconds": None, "api_seconds": None, "turns": None,
            "tokens": {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0, "total": 0},
            "tool_calls": {}, "tool_errors": 0, "looks": 0, "forbidden": []}


def _tokens(u: dict) -> dict:
    t = {"input": u.get("input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
         "cache_read": u.get("cache_read_input_tokens", 0), "output": u.get("output_tokens", 0)}
    t["total"] = sum(t.values())
    return t


def parse_stream_json(path: Path, forbid: list[str] | None = None) -> dict:
    """Totals, tool calls, failed tool calls, image looks and forbidden-tool hits."""
    rep = empty()
    calls: Counter = Counter()
    per_message: dict[str, dict] = {}
    forbid = [f.lower() for f in (forbid or [])]
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue  # a truncated last line after a kill
        kind = d.get("type")
        msg = d.get("message") if isinstance(d.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        if kind == "assistant":
            if msg.get("id") and msg.get("usage"):
                per_message[msg["id"]] = msg["usage"]  # repeated per content block: keep the last
            for c in content:
                if c.get("type") != "tool_use":
                    continue
                calls[c.get("name", "?")] += 1
                inp = c.get("input") or {}
                target = str(inp.get("file_path", ""))
                if c.get("name") == "Read" and target.lower().endswith(IMAGE_SUFFIXES):
                    rep["looks"] += 1
                if c.get("name") not in ("Write", "Edit"):  # what an agent writes in its own notes is not a call
                    text = json.dumps(inp).lower()
                    rep["forbidden"] += [f for f in forbid if f in text]
        elif kind == "user":
            rep["tool_errors"] += sum(1 for c in content if c.get("type") == "tool_result" and c.get("is_error"))
        elif kind == "result":
            rep["finished"] = not d.get("is_error", False)
            rep["cost_usd"] = d.get("total_cost_usd")
            rep["seconds"] = round(d["duration_ms"] / 1000, 1) if d.get("duration_ms") is not None else None
            rep["api_seconds"] = round(d["duration_api_ms"] / 1000, 1) if d.get("duration_api_ms") is not None else None
            rep["turns"] = d.get("num_turns")
            if d.get("usage"):
                rep["tokens"] = _tokens(d["usage"])
    if not rep["tokens"]["total"] and per_message:  # no result line: add up what was seen
        summed = Counter()
        for u in per_message.values():
            summed.update(_tokens(u))
        rep["tokens"] = dict(summed)
    rep["tool_calls"] = dict(calls)
    rep["forbidden"] = sorted(set(rep["forbidden"]))
    return rep


def parse_json_stats(path: Path) -> dict:
    """A CLI that prints one JSON object at the end with `stats.models.<name>.tokens`
    (prompt, candidates, cached, thoughts) and `stats.tools` (totalCalls, totalFail, byName).
    No money and no per-call detail in this format, so cost and forbidden-call checks stay empty."""
    rep = empty()
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    start = text.find("{")
    try:
        data = json.loads(text[start:]) if start != -1 else {}
    except json.JSONDecodeError:
        return rep
    stats = data.get("stats") if isinstance(data, dict) else None
    if not isinstance(stats, dict):
        return rep
    tok = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    api_ms = 0
    for model in (stats.get("models") or {}).values():
        t = model.get("tokens") or {}
        cached = t.get("cached", 0)
        tok["cache_read"] += cached
        tok["input"] += max(t.get("prompt", 0) - cached, 0)
        tok["output"] += t.get("candidates", 0) + t.get("thoughts", 0)
        api_ms += (model.get("api") or {}).get("totalLatencyMs", 0)
    tok["total"] = sum(tok.values())
    tools = stats.get("tools") or {}
    rep.update(finished="error" not in data, tokens=tok, turns=None,
               api_seconds=round(api_ms / 1000, 1) if api_ms else None,
               tool_errors=tools.get("totalFail", 0),
               tool_calls={k: v.get("count", 0) for k, v in (tools.get("byName") or {}).items()})
    return rep


def parse_agy_stream_json(path: Path, forbid: list[str] | None = None) -> dict:
    """Antigravity CLI (`--output-format stream-json`): `step_update` and `result` NDJSON events."""
    rep = empty()
    calls: Counter = Counter()
    forbid = [f.lower() for f in (forbid or [])]
    tok = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    turns = 0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = d.get("event")
        if ev == "step_update":
            su = d.get("step_update") or {}
            st = su.get("step_type")
            if su.get("state") != "DONE":
                continue
            if st == "agent_response":
                turns += 1
                u = su.get("usage") or {}
                tok["input"] += int(u.get("input_tokens") or 0)
                tok["cache_read"] += int(u.get("cache_read_tokens") or 0)
                tok["output"] += int(u.get("output_tokens") or 0)
            elif st == "tool":
                tname = su.get("tool_name") or "?"
                calls[tname] += 1
                ti = su.get("tool_info") or {}
                params = ti.get("parameters") or {}
                if tname in ("read_file", "view_file"):
                    target = str(params.get("Path") or params.get("path") or "")
                    if target.lower().endswith(IMAGE_SUFFIXES):
                        rep["looks"] += 1
                if tname not in ("write_file", "edit_file", "write_to_file", "replace_file_content"):
                    text = json.dumps(params).lower()
                    rep["forbidden"] += [f for f in forbid if f in text]
                out_str = str(ti.get("output") or "")
                if "exited with code 1" in out_str or "Encountered error" in out_str:
                    rep["tool_errors"] += 1
        elif ev == "result":
            res = d.get("result") or {}
            rep["finished"] = res.get("status") == "SUCCESS"
            if res.get("duration_seconds") is not None:
                rep["seconds"] = round(float(res["duration_seconds"]), 1)
    tok["total"] = sum(tok.values())
    rep["tokens"] = tok
    rep["turns"] = turns or None
    rep["tool_calls"] = dict(calls)
    rep["forbidden"] = sorted(set(rep["forbidden"]))
    return rep


def _is_agy(path: Path) -> bool:
    """An Antigravity transcript: its first line is an object keyed by `event`, with no `type`.
    A `type` transcript may carry an `event` field too, so looking for the word is not enough."""
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        first = f.readline()
    try:
        d = json.loads(first)
    except json.JSONDecodeError:
        return False
    return isinstance(d, dict) and "event" in d and "type" not in d


def parse(kind: str, path: Path, forbid: list[str] | None = None) -> dict:
    if not Path(path).is_file():
        return empty()
    if kind == "agy-stream-json" or (kind in ("stream-json", "json-stats") and _is_agy(path)):
        return parse_agy_stream_json(path, forbid)
    if kind == "stream-json":
        return parse_stream_json(path, forbid)
    if kind == "json-stats":
        return parse_json_stats(path)
    return empty()


def friction(notes_path: Path) -> str:
    """The text under the notes file's Friction heading: the agent's own account of what cost it turns."""
    if not Path(notes_path).is_file():
        return ""
    keep, level = [], None
    for line in Path(notes_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            depth = len(line) - len(line.lstrip("#"))
            if level is None and "friction" in line.lower():
                level = depth
                continue
            if level is not None and depth <= level:
                break
        if level is not None:
            keep.append(line)
    return "\n".join(keep).strip()
