#!/usr/bin/env python3
"""Remote laptop push agent — pushes Claude Code trajectories to agent-trace-collector over Tailscale.

Features:
- Incremental file tracking (`~/.trace-push-agent/state.json`) checkpointed after every accepted chunk.
- Recursive subagent discovery (`~/.claude/projects/**/*.jsonl`).
- Active DAG branch reconstruction (`uuid -> parentUuid`, ignoring `isSidechain`) + token usage capture.
- Bounded gzipped chunk uploads (`Content-Encoding: gzip`, default <=15 sessions / <=8 MB uncompressed per POST)
  so initial syncs never trip the server's 64 MB HTTP 413 limit or lose progress on network drops.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

HOME = os.path.expanduser("~")
STATE_PATH = os.path.join(HOME, ".trace-push-agent", "state.json")


def load_state(state_path: str = STATE_PATH) -> Dict[str, Any]:
    try:
        with open(state_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return data
    except Exception:
        pass
    return {"files": {}}


def save_state(state: Dict[str, Any], state_path: str = STATE_PATH) -> None:
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, state_path)


def _discover_claude_jsonl_entries(root_dir: str) -> List[Tuple[str, int, int]]:
    if not os.path.isdir(root_dir):
        return []
    out: List[Tuple[str, int, int]] = []
    stack = [root_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=True) and entry.name.endswith(".jsonl"):
                            st = entry.stat(follow_symlinks=True)
                            out.append((entry.path, st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    out.sort(key=lambda item: item[0])
    return out


def extract_claude_minimal(path: str) -> Optional[Dict[str, Any]]:
    sid = os.path.splitext(os.path.basename(path))[0]
    parent_sid: Optional[str] = None
    is_subagent = False
    norm_p = path.replace("\\", "/")
    if "/subagents/" in norm_p:
        is_subagent = True
        parent_sid = os.path.basename(os.path.dirname(os.path.dirname(path)))

    cwd = ""
    model = "unknown"
    started_at: Optional[str] = None
    updated_at: Optional[str] = None
    in_tok = 0
    out_tok = 0

    records: List[Dict[str, Any]] = []
    by_uuid: Dict[str, Dict[str, Any]] = {}
    last_active_uuid: Optional[str] = None

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"type":"api-request' in line or '"type":"progress"' in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            if d.get("isSidechain"):
                continue
            cwd = d.get("cwd") or cwd
            ts = d.get("timestamp")
            if isinstance(ts, str) and ts:
                if not started_at:
                    started_at = ts
                updated_at = ts
            u = d.get("uuid")
            if isinstance(u, str) and u:
                by_uuid[u] = d
                if d.get("type") in ("user", "assistant"):
                    last_active_uuid = u
            records.append(d)

    # Reconstruct active DAG branch when uuid/parentUuid links exist
    ordered: List[Dict[str, Any]]
    if last_active_uuid and by_uuid:
        chain: List[Dict[str, Any]] = []
        seen_u: set[str] = set()
        cur_u: Optional[str] = last_active_uuid
        while cur_u and cur_u not in seen_u and cur_u in by_uuid:
            seen_u.add(cur_u)
            node = by_uuid[cur_u]
            chain.append(node)
            cur_u = node.get("parentUuid") or node.get("logicalParentUuid")
        chain.reverse()
        ordered = chain
    else:
        ordered = records

    msgs: List[Dict[str, Any]] = []
    seen_msg_usage: set[str] = set()
    for d in ordered:
        t = d.get("type")
        m = d.get("message") or {}
        if not isinstance(m, dict):
            continue
        if t == "user":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                msgs.append({"role": "user", "content": c.strip()})
            elif isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        msgs.append({
                            "role": "tool",
                            "tool_call_id": str(b.get("tool_use_id") or ""),
                            "content": str(b.get("content") or ""),
                            "is_error": bool(b.get("is_error")),
                        })
        elif t == "assistant" and isinstance(m.get("content"), list):
            model = m.get("model") or model
            mid = str(m.get("id") or "")
            usage = m.get("usage")
            if isinstance(usage, dict) and (not mid or mid not in seen_msg_usage):
                if mid:
                    seen_msg_usage.add(mid)
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0)
            text = []
            think = []
            calls = []
            for b in m["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text"):
                    text.append(b["text"])
                elif b.get("type") == "thinking" and b.get("thinking"):
                    think.append(b["thinking"])
                elif b.get("type") == "tool_use" and b.get("name"):
                    calls.append({
                        "id": str(b.get("id") or ""),
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})},
                    })
            am: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text)}
            if think:
                am["reasoning_content"] = "\n".join(think)
            if calls:
                am["tool_calls"] = calls
            if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
                msgs.append(am)
    if not msgs:
        return None
    out_item: Dict[str, Any] = {
        "agent": "claude-code",
        "raw_session_id": sid,
        "cwd": cwd,
        "model": model,
        "messages": msgs,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }
    if started_at:
        out_item["started_at"] = started_at
    if updated_at:
        out_item["updated_at"] = updated_at
    if is_subagent:
        out_item["is_subagent"] = True
        if parent_sid:
            out_item["parent_session_id"] = parent_sid
    return out_item


def post_ingest_chunk(
    url: str,
    token: str,
    sessions: List[Dict[str, Any]],
    *,
    device_id: str = "",
    use_gzip: bool = True,
    timeout: int = 120,
) -> Dict[str, Any]:
    payload_obj: Dict[str, Any] = {"sessions": sessions}
    if device_id:
        payload_obj["device_id"] = device_id
    raw_bytes = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    body = raw_bytes
    if use_gzip and len(raw_bytes) >= 512:
        body = gzip.compress(raw_bytes, compresslevel=5)
        headers["Content-Encoding"] = "gzip"
    req = urllib.request.Request(
        url.rstrip("/") + "/api/ingest",
        data=body,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Push local Claude Code traces to agent-trace-collector in gzipped chunks")
    ap.add_argument("--url", required=True, help="e.g. http://100.x.y.z:8430")
    ap.add_argument("--token", required=True, help="INGEST_TOKEN from server .env")
    ap.add_argument("--device-id", default=socket.gethostname().split(".")[0], help="Device namespace prefix")
    ap.add_argument("--claude-dir", default=os.path.join(HOME, ".claude", "projects"), help="Claude projects directory")
    ap.add_argument("--state-path", default=STATE_PATH, help="Checkpoint state file path")
    ap.add_argument("--batch-sessions", type=int, default=15, help="Max sessions per HTTP POST chunk")
    ap.add_argument("--batch-mb", type=float, default=8.0, help="Max uncompressed MB per HTTP POST chunk")
    ap.add_argument("--no-gzip", action="store_true", help="Disable gzip request compression")
    args = ap.parse_args(argv)

    max_sessions = max(1, int(args.batch_sessions))
    max_chunk_bytes = max(256 * 1024, int(float(args.batch_mb) * 1024 * 1024))
    state = load_state(args.state_path)
    entries = _discover_claude_jsonl_entries(args.claude_dir)

    chunk_items: List[Dict[str, Any]] = []
    chunk_sigs: Dict[str, List[int]] = {}
    chunk_est_bytes = 0
    total_accepted = 0
    chunks_sent = 0

    def _flush() -> None:
        nonlocal chunk_items, chunk_sigs, chunk_est_bytes, total_accepted, chunks_sent
        if not chunk_items:
            return
        res = post_ingest_chunk(
            args.url,
            args.token,
            chunk_items,
            device_id=args.device_id,
            use_gzip=not args.no_gzip,
        )
        total_accepted += int(res.get("accepted") or 0)
        chunks_sent += 1
        state["files"].update(chunk_sigs)
        save_state(state, args.state_path)
        chunk_items = []
        chunk_sigs = {}
        chunk_est_bytes = 0

    for p, mtime_ns, size_b in entries:
        sig = [mtime_ns, size_b]
        if state["files"].get(p) == sig:
            continue
        item = extract_claude_minimal(p)
        if not item:
            state["files"][p] = sig
            continue
        est_sz = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        if chunk_items and (len(chunk_items) >= max_sessions or (chunk_est_bytes + est_sz) > max_chunk_bytes):
            _flush()
        chunk_items.append(item)
        chunk_sigs[p] = sig
        chunk_est_bytes += est_sz

    _flush()
    if chunks_sent == 0:
        save_state(state, args.state_path)
        print("0 new/updated sessions")
    else:
        print(f"pushed {total_accepted} session(s) in {chunks_sent} chunk(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
