"""Codex CLI (`~/.codex/sessions/**/*.jsonl` & `~/.codex/archived_sessions/**/*.jsonl`) rollout parser."""

from __future__ import annotations

import glob
import json
import os
import shutil
import sqlite3
import tempfile
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session

FAST_SKIP_MARKERS = (
    '"type":"world_state"',
    '"type": "world_state"',
    '"type":"event_msg"',
)

_STATE_CACHE_LOCK = threading.Lock()
_STATE_CACHE: Dict[str, Tuple[int, Dict[str, Dict[str, Any]]]] = {}


def _find_codex_root(rollout_path: str) -> Optional[str]:
    norm = rollout_path.replace("\\", "/")
    for marker in ("/sessions/", "/archived_sessions/"):
        idx = norm.find(marker)
        if idx > 0:
            return norm[:idx]
    return None


def _load_codex_state_threads(codex_root: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Load thread metadata (`model`, `model_provider`, `title`, `cwd`, `parent_id`) from `state_*.sqlite`
    if present in `~/.codex`, cached by `(db_path, combined_mtime_ns)` across parallel rollout workers."""
    if not codex_root or not os.path.isdir(codex_root):
        return {}
    candidates = sorted(
        p for p in glob.glob(os.path.join(codex_root, "state_*.sqlite"))
        if os.path.isfile(p)
    )
    if not candidates:
        return {}
    db_path = candidates[-1]
    mtime_ns = 0
    for suf in ("", "-wal"):
        try:
            mtime_ns = max(mtime_ns, os.stat(db_path + suf).st_mtime_ns)
        except OSError:
            pass

    with _STATE_CACHE_LOCK:
        cached = _STATE_CACHE.get(db_path)
        if cached and cached[0] == mtime_ns:
            return cached[1]

    threads: Dict[str, Dict[str, Any]] = {}
    tmpdir: Optional[str] = None
    try:
        wal_p = db_path + "-wal"
        if os.path.isfile(wal_p) and os.path.getsize(wal_p) > 0:
            tmpdir = tempfile.mkdtemp(prefix="codex_state_ro_")
            dst = os.path.join(tmpdir, os.path.basename(db_path))
            shutil.copy2(db_path, dst)
            shutil.copy2(wal_p, dst + "-wal")
            if os.path.isfile(db_path + "-shm"):
                shutil.copy2(db_path + "-shm", dst + "-shm")
            con = sqlite3.connect(dst)
        else:
            con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        con.row_factory = sqlite3.Row
        cols = {r["name"] for r in con.execute("PRAGMA table_info(threads)").fetchall()}
        if "id" in cols:
            sel_cols = [c for c in ("id", "model", "model_provider", "cwd", "title", "attached_thread_parent_id") if c in cols]
            for row in con.execute(f"SELECT {', '.join(sel_cols)} FROM threads"):
                rd = dict(row)
                tid = str(rd.get("id") or "")
                if tid:
                    threads[tid] = rd
        con.close()
    except Exception:
        pass
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    with _STATE_CACHE_LOCK:
        _STATE_CACHE[db_path] = (mtime_ns, threads)
    return threads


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
    raw_title = ""
    parent_session_id: Optional[str] = None
    is_subagent = False
    model_provider = ""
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
                    if isinstance(payload.get("model"), str) and payload["model"]:
                        current_model = payload["model"]
                        models[current_model] += 1
                    if isinstance(payload.get("model_provider"), str) and payload["model_provider"]:
                        model_provider = payload["model_provider"]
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

    # Enrich model, title, cwd, and subagent parent lineage from `state_*.sqlite` when available
    state_threads = _load_codex_state_threads(_find_codex_root(path))
    tmeta = state_threads.get(session_id) or {}
    if not models and isinstance(tmeta.get("model"), str) and tmeta["model"]:
        models[tmeta["model"]] += 1
    if not model_provider and isinstance(tmeta.get("model_provider"), str):
        model_provider = tmeta["model_provider"]
    if not models and model_provider:
        models[f"{model_provider}-codex"] += 1
    if not cwd and isinstance(tmeta.get("cwd"), str) and tmeta["cwd"]:
        cwd = tmeta["cwd"]
    if isinstance(tmeta.get("title"), str) and tmeta["title"].strip():
        raw_title = tmeta["title"].strip().splitlines()[0][:140]
    if isinstance(tmeta.get("attached_thread_parent_id"), str) and tmeta["attached_thread_parent_id"]:
        is_subagent = True
        parent_session_id = f"codex:{tmeta['attached_thread_parent_id']}"

    norm = finalize_session(
        agent="codex",
        raw_session_id=session_id,
        source_key=path,
        raw_messages=raw_messages,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        raw_cwd=cwd,
        raw_title=raw_title,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        captured_tools=list(captured_tools.values()),
    )
    return [norm] if norm else []
