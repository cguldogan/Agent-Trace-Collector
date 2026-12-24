"""Oh-My-Pi / Pi (`~/.omp/agent/sessions/**/*.jsonl`) session parser."""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session, run_rust_parser_mode, scandir_files_with_stat


def discover_omp_entries(root_dir: str) -> List[Tuple[str, int, int]]:
    if not os.path.isdir(root_dir):
        return []
    sessions_dir = os.path.join(root_dir, "agent", "sessions")
    search_root = sessions_dir if os.path.isdir(sessions_dir) else root_dir
    return scandir_files_with_stat(search_root, suffix=".jsonl", exclude_basenames=("changes.jsonl",))


def discover_omp_files(root_dir: str) -> List[str]:
    return [p for p, _, _ in discover_omp_entries(root_dir)]


def _extract_omp_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                parts.append(b["text"])
        return "\n".join(parts)
    return ""


def parse_omp_file(path: str) -> List[NormalizedSession]:
    return run_rust_parser_mode(
        "omp",
        path,
        "parse_omp_file_json",
        (path,),
        {},
        lambda: _parse_omp_file_py(path),
    )


def _parse_omp_file_py(path: str) -> List[NormalizedSession]:
    session_id = os.path.splitext(os.path.basename(path))[0]
    parent_session_id: Optional[str] = None
    is_subagent = False
    cwd = ""
    title = ""
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    models: Counter = Counter()
    in_tok = out_tok = cr_tok = cw_tok = 0

    nodes: Dict[str, Dict[str, Any]] = {}
    parent_map: Dict[str, Optional[str]] = {}
    order: List[str] = []
    active_leaf_id: Optional[str] = None

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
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
                nid = obj.get("id")
                # Record `id -> parentId` bridge for EVERY event with an `id` (`model_usage`, `custom`,
                # `model_change`, `session_init`, `message`) so intermediate non-message nodes never break the DAG!
                if isinstance(nid, str) and nid and etype != "session":
                    pid = obj.get("parentId")
                    parent_map[nid] = pid if isinstance(pid, str) and pid else None

                if etype == "session":
                    if isinstance(obj.get("id"), str) and obj["id"]:
                        session_id = obj["id"]
                    if isinstance(obj.get("cwd"), str) and obj["cwd"]:
                        cwd = obj["cwd"]
                    if isinstance(obj.get("title"), str) and obj["title"].strip() and not title:
                        title = obj["title"].strip()
                    psess = obj.get("parentSession")
                    if isinstance(psess, str) and psess.strip():
                        is_subagent = True
                        parent_session_id = f"omp:{os.path.splitext(os.path.basename(psess.strip()))[0]}"
                    continue
                if etype in ("title", "title_change") and isinstance(obj.get("title"), str):
                    title = obj["title"].strip()
                    continue
                if etype == "model_change":
                    m_val = obj.get("model")
                    if isinstance(m_val, str) and m_val:
                        # Strip provider prefix like `openai/GLM-5.3` only if needed, or keep informative label
                        models[m_val] += 1
                    continue
                if etype == "model_usage":
                    if isinstance(obj.get("activeLeafId"), str) and obj["activeLeafId"]:
                        active_leaf_id = obj["activeLeafId"]
                    continue

                if isinstance(nid, str) and nid:
                    nodes[nid] = obj
                    order.append(nid)
    except OSError:
        return []

    if not order:
        return []

    # Reconstruct active id -> parentId branch (bridging across `model_usage` / `model_change` / `custom` nodes)
    leaf = active_leaf_id if (active_leaf_id and (active_leaf_id in nodes or active_leaf_id in parent_map)) else order[-1]
    chain_ids: List[str] = []
    visited = set()
    cur: Optional[str] = leaf
    while cur and cur not in visited:
        visited.add(cur)
        if cur in nodes:
            chain_ids.append(cur)
        cur = parent_map.get(cur)
    chain_ids.reverse()

    has_u = any(nodes[i].get("type") == "message" and (nodes[i].get("message") or {}).get("role") == "user" for i in chain_ids)
    has_a = any(nodes[i].get("type") == "message" and (nodes[i].get("message") or {}).get("role") == "assistant" for i in chain_ids)
    if (len(chain_ids) < 2 or not (has_u and has_a)) and len(order) >= 2:
        chain_ids = order

    raw_messages: List[Dict[str, Any]] = []
    for nid in chain_ids:
        node = nodes[nid]
        if node.get("type") != "message":
            continue
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")

        if role == "user":
            txt = _extract_omp_text(msg.get("content")).strip()
            if txt:
                raw_messages.append({"role": "user", "content": txt})

        elif role == "assistant":
            model = msg.get("model")
            if isinstance(model, str) and model:
                models[model] += 1
            usage = msg.get("usage")
            if isinstance(usage, dict):
                in_tok += int(usage.get("input") or usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                out_tok += int(usage.get("output") or usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                cr_tok += int(usage.get("cacheRead") or usage.get("cache_read_input_tokens") or 0)
                cw_tok += int(usage.get("cacheWrite") or usage.get("cache_creation_input_tokens") or 0)

            content = msg.get("content")
            think_parts: List[str] = []
            text_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []

            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "thinking" and isinstance(b.get("thinking"), str) and b["thinking"].strip():
                        think_parts.append(b["thinking"].strip())
                    elif bt == "text" and isinstance(b.get("text"), str) and b["text"].strip():
                        text_parts.append(b["text"])
                    elif bt in ("toolCall", "tool_use", "function") or ("name" in b and "arguments" in b):
                        cid = str(b.get("id") or f"call_{len(tool_calls)}")
                        tname = str(b.get("name") or "")
                        args = b.get("arguments")
                        if not isinstance(args, str):
                            args = json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)
                        if tname:
                            tool_calls.append({
                                "id": cid,
                                "type": "function",
                                "function": {"name": tname, "arguments": args},
                            })

            am: Dict[str, Any] = {"role": "assistant", "content": "\n\n".join(text_parts).strip()}
            if think_parts:
                am["reasoning_content"] = "\n\n".join(think_parts)
            if tool_calls:
                am["tool_calls"] = tool_calls
            if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
                raw_messages.append(am)

        elif role == "toolResult":
            cid = str(msg.get("toolCallId") or "")
            txt = _extract_omp_text(msg.get("content"))
            if cid:
                raw_messages.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": txt,
                    "is_error": bool(msg.get("isError")),
                })

    norm = finalize_session(
        agent="omp",
        raw_session_id=session_id,
        source_key=path,
        raw_messages=raw_messages,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        raw_cwd=cwd,
        raw_title=title,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
    )
    return [norm] if norm else []
