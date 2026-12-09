"""Codex CLI (`~/.codex/sessions/**/*.jsonl` & `~/.codex/archived_sessions/**/*.jsonl`) rollout parser."""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

from . import NormalizedSession, finalize_session

FAST_SKIP_MARKERS = (
    '"type":"world_state"',
    '"type": "world_state"',
    '"type":"event_msg"',
)


def discover_codex_files(root_dir: str) -> List[str]:
    if not os.path.isdir(root_dir):
        return []
    files: List[str] = []
    for sub in ("sessions", "archived_sessions"):
        sub_dir = os.path.join(root_dir, sub)
        if os.path.isdir(sub_dir):
            files.extend(
                p for p in glob.glob(os.path.join(sub_dir, "**", "*.jsonl"), recursive=True)
                if os.path.isfile(p)
            )
    return sorted(set(files))


def _extract_codex_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                bt = item.get("type")
                if bt in ("input_text", "output_text", "text", "summary_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _normalize_codex_tool_def(tool_obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(tool_obj, dict):
        return None
    fn = tool_obj.get("function") if isinstance(tool_obj.get("function"), dict) else tool_obj
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    params = fn.get("parameters")
    if not isinstance(params, dict) or params.get("type") != "object":
        params = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": str(fn.get("description") or f"Execute {name}."),
            "parameters": params,
        },
    }


def parse_codex_file(path: str) -> List[NormalizedSession]:
    base_name = os.path.splitext(os.path.basename(path))[0]
    session_id = base_name
    cwd = ""
    models: Counter = Counter()
    current_model = ""
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    in_tok = out_tok = cr_tok = 0
    seen_resp_ids = set()
    captured_tools: Dict[str, Dict[str, Any]] = {}

    raw_messages: List[Dict[str, Any]] = []
    pending_reasoning: List[str] = []
    pending_calls: List[Dict[str, Any]] = []
    pending_text: List[str] = []

    def flush_assistant_step() -> None:
        nonlocal pending_reasoning, pending_calls, pending_text
        if not (pending_calls or pending_text or pending_reasoning):
            return
        am: Dict[str, Any] = {
            "role": "assistant",
            "content": "\n\n".join(pending_text).strip(),
        }
        if pending_reasoning:
            am["reasoning_content"] = "\n\n".join(pending_reasoning)
        if pending_calls:
            am["tool_calls"] = list(pending_calls)
        if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
            raw_messages.append(am)
        pending_reasoning = []
        pending_calls = []
        pending_text = []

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

                rtype = obj.get("type")
                payload = obj.get("payload")
                if not isinstance(payload, dict):
                    continue

                if rtype == "session_meta":
                    sid = payload.get("session_id") or payload.get("id")
                    if isinstance(sid, str) and sid:
                        session_id = sid
                    if isinstance(payload.get("cwd"), str) and not cwd:
                        cwd = payload["cwd"]
                    for dt in payload.get("dynamic_tools") or []:
                        td = _normalize_codex_tool_def(dt)
                        if td:
                            captured_tools[td["function"]["name"]] = td

                elif rtype == "turn_context":
                    m = payload.get("model")
                    if isinstance(m, str) and m:
                        current_model = m
                        models[m] += 1
                    if isinstance(payload.get("cwd"), str) and not cwd:
                        cwd = payload["cwd"]

                elif rtype == "token_usage_record":
                    rid = str(payload.get("response_id") or "")
                    usage = payload.get("usage") or {}
                    if isinstance(usage, dict) and (not rid or rid not in seen_resp_ids):
                        if rid:
                            seen_resp_ids.add(rid)
                        in_tok += int(usage.get("input_tokens") or 0)
                        out_tok += int(usage.get("output_tokens") or 0)
                        details = usage.get("input_tokens_details") or {}
                        if isinstance(details, dict):
                            cr_tok += int(details.get("cached_tokens") or 0)

                elif rtype == "response_item":
                    ptype = payload.get("type")
                    if ptype == "additional_tools":
                        for t in payload.get("tools") or []:
                            td = _normalize_codex_tool_def(t)
                            if td:
                                captured_tools[td["function"]["name"]] = td

                    elif ptype == "reasoning":
                        summary = _extract_codex_content_text(payload.get("summary")).strip()
                        if summary:
                            pending_reasoning.append(summary)

                    elif ptype == "message":
                        role = payload.get("role")
                        text = _extract_codex_content_text(payload.get("content")).strip()
                        if not text:
                            continue
                        if role == "user":
                            # Skip injected AGENTS.md / environment_context blocks if wrapped
                            if text.startswith(("<environment_context>", "<permissions instructions>", "# AGENTS.md instructions")):
                                continue
                            flush_assistant_step()
                            raw_messages.append({"role": "user", "content": text})
                        elif role == "assistant":
                            if current_model:
                                models[current_model] += 1
                            if pending_calls:
                                # Previous tool calls finished; start fresh message
                                flush_assistant_step()
                            pending_text.append(text)
                            flush_assistant_step()

                    elif ptype in ("function_call", "custom_tool_call"):
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("call_id") or payload.get("id") or f"call_{len(raw_messages)}_{len(pending_calls)}")
                        name = str(payload.get("name") or "")
                        args = payload.get("arguments") if ptype == "function_call" else json.dumps({"input": payload.get("input", "")})
                        if not isinstance(args, str):
                            args = json.dumps(args or {}, ensure_ascii=False)
                        if name:
                            pending_calls.append({
                                "id": cid,
                                "type": "function",
                                "function": {"name": name, "arguments": args},
                            })

                    elif ptype in ("function_call_output", "custom_tool_call_output"):
                        flush_assistant_step()
                        cid = str(payload.get("call_id") or "")
                        raw_out = payload.get("output")
                        if isinstance(raw_out, str):
                            out_str = raw_out
                        else:
                            out_str = json.dumps(raw_out if raw_out is not None else "", ensure_ascii=False)
                        is_err = '"exit_code":' in out_str[:300] and '"exit_code":0' not in out_str[:300].replace(" ", "")
                        if cid:
                            raw_messages.append({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out_str,
                                "is_error": is_err,
                            })
    except OSError:
        return []

    flush_assistant_step()

    norm = finalize_session(
        agent="codex",
        raw_session_id=session_id,
        source_key=path,
        raw_messages=raw_messages,
        raw_cwd=cwd,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        captured_tools=list(captured_tools.values()),
    )
    return [norm] if norm else []
