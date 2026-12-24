"""GitHub Copilot CLI (`~/.copilot/session-state/**/events.jsonl` & `*.jsonl`) trace parser."""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session, run_rust_parser_mode, scandir_files_with_stat

# High-volume telemetry / full-context snapshot events in Copilot CLI JSONLs
FAST_SKIP_MARKERS = (
    '"type":"model.messages_snapshot"',
    '"type":"model.model_call_success"',
    '"type":"model.captured_assignment_context"',
    '"type":"session.usage_checkpoint"',
)


def discover_copilot_entries(root_dir: str) -> List[Tuple[str, int, int]]:
    if not os.path.isdir(root_dir):
        return []
    state_dir = os.path.join(root_dir, "session-state")
    search_root = state_dir if os.path.isdir(state_dir) else root_dir

    # Prefer `<uuid>/events.jsonl` when both `<uuid>/events.jsonl` and `<uuid>.jsonl` exist
    by_sid: Dict[str, Tuple[str, int, int]] = {}
    for p, mtime_ns, size_b in scandir_files_with_stat(search_root, suffix=".jsonl"):
        base = os.path.basename(p)
        if base == "events.jsonl":
            sid = os.path.basename(os.path.dirname(p))
            by_sid[sid] = (p, mtime_ns, size_b)
        else:
            sid = os.path.splitext(base)[0]
            if sid not in by_sid or size_b > by_sid[sid][2]:
                by_sid[sid] = (p, mtime_ns, size_b)
    return sorted(by_sid.values(), key=lambda x: x[0])


def discover_copilot_files(root_dir: str) -> List[str]:
    return [p for p, _, _ in discover_copilot_entries(root_dir)]


def _extract_result_text(result_obj: Any) -> str:
    if isinstance(result_obj, str):
        return result_obj
    if isinstance(result_obj, dict):
        c = result_obj.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            return "\n".join(parts)
        return json.dumps(result_obj, ensure_ascii=False)
    if result_obj is None:
        return ""
    return json.dumps(result_obj, ensure_ascii=False)


def parse_copilot_file(path: str) -> List[NormalizedSession]:
    return run_rust_parser_mode(
        "copilot-cli",
        path,
        "parse_copilot_file_json",
        (path,),
        {},
        lambda: _parse_copilot_file_py(path),
    )


def _parse_copilot_file_py(path: str) -> List[NormalizedSession]:
    base = os.path.basename(path)
    if base == "events.jsonl":
        session_id = os.path.basename(os.path.dirname(path))
    else:
        session_id = os.path.splitext(base)[0]

    cwd = ""
    models: Counter = Counter()
    current_model = ""
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    in_tok = out_tok = 0

    raw_messages: List[Dict[str, Any]] = []

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if any(m in line for m in FAST_SKIP_MARKERS):
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                ts = obj.get("timestamp")
                if isinstance(ts, str) and ts:
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts

                etype = obj.get("type")
                data = obj.get("data")
                if not isinstance(data, dict):
                    continue

                if etype == "session.start":
                    sid = data.get("sessionId")
                    if isinstance(sid, str) and sid:
                        session_id = sid
                    sel_m = data.get("selectedModel")
                    if isinstance(sel_m, str) and sel_m:
                        current_model = sel_m
                        models[sel_m] += 1
                    ctx = data.get("context")
                    if isinstance(ctx, dict):
                        raw_cwd = ctx.get("cwd") or ctx.get("gitRoot")
                        if isinstance(raw_cwd, str) and raw_cwd and not cwd:
                            cwd = raw_cwd

                elif etype == "session.model_change":
                    nm = data.get("newModel")
                    if isinstance(nm, str) and nm:
                        current_model = nm
                        models[nm] += 1

                elif etype == "session.shutdown":
                    cm = data.get("currentModel")
                    if isinstance(cm, str) and cm:
                        models[cm] += 1
                    td = data.get("tokenDetails")
                    if isinstance(td, dict):
                        in_tok = max(in_tok, int(td.get("inputTokens") or td.get("promptTokens") or 0))
                        out_tok = max(out_tok, int(td.get("outputTokens") or td.get("completionTokens") or 0))

                elif etype == "user.message":
                    txt = str(data.get("content") or "").strip()
                    if txt:
                        raw_messages.append({"role": "user", "content": txt})

                elif etype == "assistant.message":
                    m_name = data.get("model") or current_model
                    if isinstance(m_name, str) and m_name:
                        models[m_name] += 1
                    content = str(data.get("content") or "").strip()
                    reasoning = str(data.get("reasoningText") or "").strip()
                    treqs = data.get("toolRequests") or []
                    tcalls: List[Dict[str, Any]] = []
                    for idx, tr in enumerate(treqs):
                        if not isinstance(tr, dict):
                            continue
                        tname = str(tr.get("name") or tr.get("toolName") or "").strip()
                        if not tname:
                            continue
                        cid = str(tr.get("toolCallId") or tr.get("id") or f"cp_call_{len(raw_messages)}_{idx}")
                        raw_args = tr.get("arguments")
                        if isinstance(raw_args, str):
                            args_str = raw_args
                        else:
                            args_str = json.dumps(raw_args if isinstance(raw_args, dict) else {}, ensure_ascii=False)
                        tcalls.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        })

                    am: Dict[str, Any] = {"role": "assistant", "content": content}
                    if reasoning:
                        am["reasoning_content"] = reasoning
                    if tcalls:
                        am["tool_calls"] = tcalls
                    if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
                        raw_messages.append(am)

                elif etype == "tool.execution_complete":
                    cid = str(data.get("toolCallId") or "").strip()
                    if not cid:
                        continue
                    is_err = data.get("success") is False
                    out_str = _extract_result_text(data.get("result"))
                    raw_messages.append({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": out_str,
                        "is_error": is_err,
                    })
    except OSError:
        return []

    norm = finalize_session(
        agent="copilot-cli",
        raw_session_id=session_id,
        source_key=path,
        raw_messages=raw_messages,
        raw_cwd=cwd,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )
    return [norm] if norm else []
