#!/usr/bin/env python3
"""Remote laptop push agent — pushes Claude Code / Codex / OMP trajectories to agent-trace-collector over Tailscale.

Only sends new or grown files (tracked in ~/.trace-push-agent/state.json).
Note: To accept remote pushes, set BIND_HOST=0.0.0.0 (or your Tailscale IP) in .env on the Mac server.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import urllib.request
from typing import Any, Dict, List

HOME = os.path.expanduser("~")
STATE_PATH = os.path.join(HOME, ".trace-push-agent", "state.json")


def load_state() -> Dict[str, Any]:
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {"files": {}}


def save_state(state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, STATE_PATH)


def extract_claude_minimal(path: str) -> Dict[str, Any] | None:
    sid = os.path.splitext(os.path.basename(path))[0]
    cwd = ""
    model = "unknown"
    msgs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"type":"api-request' in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            cwd = d.get("cwd") or cwd
            t = d.get("type")
            m = d.get("message") or {}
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
    return {"agent": "claude-code", "raw_session_id": sid, "cwd": cwd, "model": model, "messages": msgs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="e.g. http://100.x.y.z:8430")
    ap.add_argument("--token", required=True, help="INGEST_TOKEN from server .env")
    args = ap.parse_args()

    state = load_state()
    batch = []
    sigs = {}
    for p in glob.glob(os.path.join(HOME, ".claude", "projects", "*", "*.jsonl")):
        st = os.stat(p)
        sig = [st.st_mtime_ns, st.st_size]
        if state["files"].get(p) == sig:
            continue
        item = extract_claude_minimal(p)
        if item:
            batch.append(item)
            sigs[p] = sig

    if not batch:
        print("0 new/updated sessions")
        return 0

    req = urllib.request.Request(
        args.url.rstrip("/") + "/api/ingest",
        data=json.dumps({"sessions": batch}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.token}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    state["files"].update(sigs)
    save_state(state)
    print(f"pushed {res.get('accepted', 0)} session(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
