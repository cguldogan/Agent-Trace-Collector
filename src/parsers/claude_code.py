"""Claude Code CLI (`~/.claude/projects/**/*.jsonl`) trace parser.

Handles:
- Top-level sessions (`<project>/<session-uuid>.jsonl`)
- Nested subagent sessions (`<project>/<parent-uuid>/subagents/agent-*.jsonl`)
- Fast line pre-filtering (skips huge `api-request-blob`, `data-flow-records`, `attachment` blobs
  so 180+ MB files stream in <0.5s with bounded memory)
- Partial trailing line tolerance (safe while an active session is mid-write)
- `uuid` -> `parentUuid` branch reconstruction (ignores rewound/abandoned branches)
- Merging streamed assistant content blocks (`thinking`, `text`, `tool_use`) sharing `message.id`
- Pairing `user` `tool_result` blocks (`tool_use_id`, `is_error`, `content`) into `role: "tool"` turns
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session

# High-volume non-conversation event types in Claude Code JSONLs
FAST_SKIP_MARKERS = (
    '"type":"api-request-blob"',
    '"type": "api-request-blob"',
    '"type":"api-request"',
    '"type": "api-request"',
    '"type":"data-flow-records"',
    '"type":"attachment"',
    '"type":"file-history-snapshot"',
    '"type":"queue-operation"',
    '"type":"atis-latch"',
    '"type":"bridge-session"',
)


def discover_claude_files(root_dir: str) -> List[str]:
    if not os.path.isdir(root_dir):
        return []
    return sorted(
        p for p in glob.glob(os.path.join(root_dir, "**", "*.jsonl"), recursive=True)
        if os.path.isfile(p)
    )


def _flatten_tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = item.get("type")
                if btype == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif btype == "image":
                    parts.append("[IMAGE_CONTENT]")
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _detect_subagent_lineage(path: str) -> Tuple[bool, Optional[str]]:
    norm = path.replace("\\", "/")
    parts = norm.split("/")
    if "subagents" in parts:
        idx = parts.index("subagents")
        if idx >= 1:
            parent_uuid = parts[idx - 1]
            return True, f"claude-code:{parent_uuid}"
        return True, None
    return False, None


def parse_claude_file(path: str) -> List[NormalizedSession]:
    is_subagent, parent_id = _detect_subagent_lineage(path)
    base_id = os.path.splitext(os.path.basename(path))[0]

    nodes: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    seen_usage_ids = set()
    models: Counter = Counter()
    in_tok = out_tok = cr_tok = cw_tok = 0
    cwd = ""
    ai_title = ""
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    session_id = base_id

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if any(marker in line for marker in FAST_SKIP_MARKERS):
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # Tolerates half-flushed trailing line on an actively running session
                    continue
                if not isinstance(obj, dict):
                    continue

                etype = obj.get("type")
                ts = obj.get("timestamp")
                if isinstance(ts, str) and ts:
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts

                if not is_subagent and obj.get("sessionId") and session_id == base_id:
                    session_id = str(obj["sessionId"])
                if obj.get("cwd") and not cwd:
                    cwd = str(obj["cwd"])

                if etype == "ai-title" and isinstance(obj.get("aiTitle"), str):
                    ai_title = obj["aiTitle"].strip()
                    continue

                if etype not in ("user", "assistant"):
                    continue

                # Accumulate token usage once per unique assistant API message.id
                if etype == "assistant":
                    msg = obj.get("message") or {}
                    mid = msg.get("id")
                    model = msg.get("model")
                    usage = msg.get("usage")
                    if model and model != "<synthetic>":
                        models[str(model)] += 1
                    if mid and usage and model != "<synthetic>" and mid not in seen_usage_ids:
                        seen_usage_ids.add(mid)
                        in_tok += int(usage.get("input_tokens") or 0)
                        out_tok += int(usage.get("output_tokens") or 0)
                        cr_tok += int(usage.get("cache_read_input_tokens") or 0)
                        cw_tok += int(usage.get("cache_creation_input_tokens") or 0)

                uid = obj.get("uuid")
                if not isinstance(uid, str) or not uid:
                    uid = f"_anon_{len(order)}"
                nodes[uid] = obj
                order.append(uid)
    except OSError:
        return []

    if not nodes:
        return []

    # Reconstruct active branch via uuid -> parentUuid from latest eligible leaf
    # For top-level sessions, prefer non-sidechain leaf; for subagent files, sidechain=True is normal.
    leaf_uid: Optional[str] = None
    for uid in reversed(order):
        node = nodes[uid]
        if not is_subagent and node.get("isSidechain") is True:
            continue
        leaf_uid = uid
        break
    if leaf_uid is None:
        leaf_uid = order[-1]

    chain_uids: List[str] = []
    visited = set()
    cur = leaf_uid
    while cur and cur in nodes and cur not in visited:
        visited.add(cur)
        chain_uids.append(cur)
        parent_uid = nodes[cur].get("parentUuid")
        cur = parent_uid if isinstance(parent_uid, str) else None
    chain_uids.reverse()

    # If parentUuid chain was disconnected (e.g. compaction reset parentUuid=None mid-file),
    # prepend earlier non-sidechain segments if chain is tiny compared to file
    if len(chain_uids) < 2 and len(order) >= 2:
        chain_uids = [u for u in order if is_subagent or not nodes[u].get("isSidechain")]

    raw_messages: List[Dict[str, Any]] = []
    pending_assistant: Optional[Dict[str, Any]] = None
    pending_mid: Optional[str] = None

    def flush_assistant() -> None:
        nonlocal pending_assistant, pending_mid
        if not pending_assistant:
            return
        blocks = sorted(pending_assistant["blocks"], key=lambda b: b[0])
        think_parts: List[str] = []
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for _idx, b in blocks:
            bt = b.get("type")
            if bt == "thinking":
                t = b.get("thinking") or b.get("text") or ""
                if isinstance(t, str) and t.strip():
                    think_parts.append(t.strip())
            elif bt == "text":
                t = b.get("text") or ""
                if isinstance(t, str) and t.strip():
                    text_parts.append(t)
            elif bt == "tool_use":
                cid = str(b.get("id") or f"call_{len(tool_calls)}")
                name = str(b.get("name") or "")
                inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                if name:
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(inp, ensure_ascii=False),
                        },
                    })
        am: Dict[str, Any] = {
            "role": "assistant",
            "content": "\n\n".join(text_parts).strip(),
        }
        if think_parts:
            am["reasoning_content"] = "\n\n".join(think_parts)
        if tool_calls:
            am["tool_calls"] = tool_calls
        if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
            raw_messages.append(am)
        pending_assistant = None
        pending_mid = None

    for uid in chain_uids:
        node = nodes[uid]
        etype = node.get("type")
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue

        if etype == "assistant":
            if msg.get("model") == "<synthetic>":
                continue
            mid = str(msg.get("id") or uid)
            b_idx = int(node.get("apiBlockIndex") or 0)
            content_list = msg.get("content") if isinstance(msg.get("content"), list) else []
            if pending_mid and pending_mid == mid and pending_assistant is not None:
                for offset, b in enumerate(content_list):
                    if isinstance(b, dict):
                        pending_assistant["blocks"].append((b_idx * 100 + offset, b))
            else:
                flush_assistant()
                pending_mid = mid
                pending_assistant = {
                    "blocks": [
                        (b_idx * 100 + offset, b)
                        for offset, b in enumerate(content_list)
                        if isinstance(b, dict)
                    ]
                }

        elif etype == "user":
            flush_assistant()
            content = msg.get("content")
            is_meta = bool(node.get("isMeta"))
            if isinstance(content, str):
                stripped = content.strip()
                if is_meta or stripped.startswith(("<local-command-", "<command-name>", "<system-reminder>")):
                    continue
                if stripped:
                    raw_messages.append({"role": "user", "content": stripped})
            elif isinstance(content, list):
                user_texts: List[str] = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "tool_result":
                        cid = str(b.get("tool_use_id") or "")
                        if cid:
                            raw_messages.append({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": _flatten_tool_result_content(b.get("content")),
                                "is_error": bool(b.get("is_error")),
                            })
                    elif bt == "text" and not is_meta:
                        t = str(b.get("text") or "").strip()
                        if t and not t.startswith(("<local-command-", "<command-name>", "<system-reminder>")):
                            user_texts.append(t)
                if user_texts:
                    raw_messages.append({"role": "user", "content": "\n\n".join(user_texts)})

    flush_assistant()

    norm = finalize_session(
        agent="claude-code",
        raw_session_id=f"{session_id}:{base_id}" if is_subagent and session_id != base_id else session_id,
        source_key=path,
        raw_messages=raw_messages,
        parent_session_id=parent_id,
        is_subagent=is_subagent,
        raw_cwd=cwd,
        raw_title=ai_title,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
    )
    return [norm] if norm else []
