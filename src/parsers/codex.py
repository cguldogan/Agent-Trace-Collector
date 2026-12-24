"""Codex CLI (`~/.codex/sessions/**/*.jsonl` & `~/.codex/archived_sessions/**/*.jsonl`) rollout parser."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session, run_rust_parser_mode, scandir_files_with_stat

ROLLOUT_UUID_RE = re.compile(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")

FAST_SKIP_MARKERS = (
    '"type":"world_state"',
    '"type": "world_state"',
)

_CODEX_JSON_EXIT_ERR_RE = re.compile(r'"exit_code"\s*:\s*-?[1-9]\d*')
_CODEX_TEXT_EXIT_ERR_RE = re.compile(
    r"(?im)^(?:process\s+exited\s+with\s+code|exit\s+code)\s*[:=]?\s*-?[1-9]\d*\b"
)
_CODEX_DATA_IMAGE_RE = re.compile(r"data:image/[^;\s\"']+;base64,[A-Za-z0-9+/=\s]+")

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
            wanted = (
                "id",
                "model",
                "model_provider",
                "cwd",
                "title",
                "attached_thread_parent_id",
                "source",
                "thread_source",
                "agent_nickname",
                "agent_path",
            )
            sel_cols = [c for c in wanted if c in cols]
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


def discover_codex_entries(root_dir: str) -> List[Tuple[str, int, int]]:
    if not os.path.isdir(root_dir):
        return []
    seen: Dict[str, Tuple[str, int, int]] = {}
    for sub in ("sessions", "archived_sessions"):
        sub_dir = os.path.join(root_dir, sub)
        if os.path.isdir(sub_dir):
            for entry in scandir_files_with_stat(sub_dir, suffix=".jsonl"):
                seen[entry[0]] = entry
    return sorted(seen.values(), key=lambda x: x[0])


def discover_codex_files(root_dir: str) -> List[str]:
    return [p for p, _, _ in discover_codex_entries(root_dir)]


def _extract_codex_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                bt = item.get("type")
                if bt in ("input_text", "output_text", "text", "summary_text", "reasoning_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            elif isinstance(item, str) and item:
                parts.append(item)
        return "\n".join(parts)
    return ""


def _ensure_json_obj_str(val: Any) -> str:
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return "{}"
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
            return json.dumps({"input": parsed}, ensure_ascii=False)
        except json.JSONDecodeError:
            return json.dumps({"raw": stripped}, ensure_ascii=False)
    if val is None:
        return "{}"
    return json.dumps({"input": val}, ensure_ascii=False)


def _is_codex_tool_output_error(payload: Dict[str, Any], raw_out: Any, out_str: str) -> bool:
    if payload.get("status") == "failed" or payload.get("is_error"):
        return True
    if isinstance(raw_out, dict):
        ec = raw_out.get("exit_code")
        if ec is None and isinstance(raw_out.get("metadata"), dict):
            ec = raw_out["metadata"].get("exit_code")
        if isinstance(ec, int) and not isinstance(ec, bool) and ec != 0:
            return True
    if not out_str:
        return False
    head = out_str[:500]
    tail = out_str[-300:] if len(out_str) > 500 else ""
    if _CODEX_JSON_EXIT_ERR_RE.search(head) or (tail and _CODEX_JSON_EXIT_ERR_RE.search(tail)):
        return True
    if _CODEX_TEXT_EXIT_ERR_RE.search(head[:300]):
        return True
    return False


def _format_computer_call_output(raw_out: Any) -> str:
    if raw_out is None:
        return "[SCREENSHOT]"
    if isinstance(raw_out, str):
        cleaned = _CODEX_DATA_IMAGE_RE.sub("[SCREENSHOT]", raw_out)
        return cleaned or "[SCREENSHOT]"
    if isinstance(raw_out, dict):
        otype = str(raw_out.get("type") or "").lower()
        if otype in ("computer_screenshot", "screenshot", "image", "input_image") or "image_url" in raw_out or "screenshot" in raw_out:
            cur_url = raw_out.get("current_url")
            return f"[SCREENSHOT] ({cur_url})" if isinstance(cur_url, str) and cur_url.strip() else "[SCREENSHOT]"
        return _CODEX_DATA_IMAGE_RE.sub("[SCREENSHOT]", json.dumps(raw_out, ensure_ascii=False))
    if isinstance(raw_out, list):
        parts = [_format_computer_call_output(item) for item in raw_out]
        return "\n".join(p for p in parts if p) or "[SCREENSHOT]"
    return str(raw_out)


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


def _extract_subagent_lineage(
    *,
    session_id: str,
    parent_thread_id: Any = None,
    thread_source: Any = None,
    source_val: Any = None,
    attached_parent_id: Any = None,
) -> Tuple[bool, Optional[str], str]:
    """Detect Codex subagent threads (`thread_spawn`, `guardian_review`, or `attached_thread_parent_id`)
    and return `(is_subagent, parent_raw_id, subagent_kind)`."""
    is_sub = False
    parent_raw: Optional[str] = None
    sub_kind = ""

    tsrc = str(thread_source or "").strip()
    if tsrc in ("subagent", "guardian_review"):
        is_sub = True
        sub_kind = tsrc

    src_obj = source_val
    if isinstance(src_obj, str) and src_obj.lstrip().startswith("{"):
        try:
            src_obj = json.loads(src_obj)
        except Exception:
            src_obj = None
    if isinstance(src_obj, dict) and isinstance(src_obj.get("subagent"), dict):
        is_sub = True
        sub_d = src_obj["subagent"]
        if isinstance(sub_d.get("thread_spawn"), dict):
            sub_kind = sub_kind or "thread_spawn"
            pt = sub_d["thread_spawn"].get("parent_thread_id")
            if isinstance(pt, str) and pt and pt != session_id:
                parent_raw = pt
        elif sub_d.get("other"):
            sub_kind = sub_kind or str(sub_d["other"])

    for cand in (parent_thread_id, attached_parent_id):
        if isinstance(cand, str) and cand.strip() and cand.strip() != session_id:
            is_sub = True
            if not parent_raw:
                parent_raw = cand.strip()

    return is_sub, parent_raw, sub_kind


def parse_codex_file(path: str) -> List[NormalizedSession]:
    return run_rust_parser_mode(
        "codex",
        path,
        "parse_codex_file_json",
        (path,),
        {},
        lambda: _parse_codex_file_py(path),
    )


def _parse_codex_file_py(path: str) -> List[NormalizedSession]:
    base_name = os.path.splitext(os.path.basename(path))[0]
    m_uuid = ROLLOUT_UUID_RE.search(base_name)
    session_id = m_uuid.group(1) if m_uuid else base_name
    cwd = ""
    raw_title = ""
    parent_session_id: Optional[str] = None
    is_subagent = False
    subagent_kind = ""
    agent_nickname = ""
    agent_path = ""
    root_cli_session_id = ""
    model_provider = ""
    models: Counter = Counter()
    current_model = ""
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    in_tok = out_tok = cr_tok = reasoning_tok = 0
    service_tier = ""
    harness_version = ""
    native_system_prompt = ""
    turn_metrics: List[Dict[str, Any]] = []
    fallback_total_usage: Optional[Dict[str, Any]] = None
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
                if ('"type":"event_msg"' in line or '"type": "event_msg"' in line) and '"token_count"' not in line:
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
                    # `id` is this thread's unique UUID (critical for spawned subagents!), whereas
                    # `session_id` is the root CLI session UUID shared with the parent thread.
                    sid = payload.get("id") or payload.get("session_id")
                    if isinstance(sid, str) and sid:
                        session_id = sid
                    if isinstance(payload.get("session_id"), str) and payload["session_id"]:
                        root_cli_session_id = payload["session_id"]
                    if isinstance(payload.get("agent_nickname"), str) and payload["agent_nickname"]:
                        agent_nickname = payload["agent_nickname"]
                    if isinstance(payload.get("agent_path"), str) and payload["agent_path"]:
                        agent_path = payload["agent_path"]
                    sub_flag, p_raw, s_kind = _extract_subagent_lineage(
                        session_id=session_id,
                        parent_thread_id=payload.get("parent_thread_id") or (
                            root_cli_session_id if root_cli_session_id and root_cli_session_id != session_id else None
                        ),
                        thread_source=payload.get("thread_source"),
                        source_val=payload.get("source"),
                    )
                    if sub_flag:
                        is_subagent = True
                        subagent_kind = s_kind or subagent_kind
                        if p_raw:
                            parent_session_id = f"codex:{p_raw}"
                    if isinstance(payload.get("cwd"), str) and not cwd:
                        cwd = payload["cwd"]
                    if isinstance(payload.get("model"), str) and payload["model"]:
                        current_model = payload["model"]
                        models[current_model] += 1
                    if isinstance(payload.get("model_provider"), str) and payload["model_provider"]:
                        model_provider = payload["model_provider"]
                    if not harness_version and isinstance(payload.get("cli_version"), str) and payload["cli_version"].strip():
                        harness_version = payload["cli_version"].strip()[:40]
                    if not native_system_prompt:
                        bi = payload.get("base_instructions")
                        if isinstance(bi, dict) and isinstance(bi.get("text"), str) and bi["text"].strip():
                            native_system_prompt = bi["text"].strip()[:24000]
                        elif isinstance(bi, str) and bi.strip():
                            native_system_prompt = bi.strip()[:24000]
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
                        if len(turn_metrics) < 200:
                            turn_metrics.append({
                                "timestamp": ts if isinstance(ts, str) else None,
                                "input_tokens": int(usage.get("input_tokens") or 0),
                                "output_tokens": int(usage.get("output_tokens") or 0),
                                "cache_read_tokens": int((details or {}).get("cached_tokens") or 0) if isinstance(details, dict) else 0,
                            })
                        out_details = usage.get("output_tokens_details") or {}
                        if isinstance(out_details, dict):
                            reasoning_tok += int(out_details.get("reasoning_tokens") or 0)
                        st = obj.get("service_tier") or payload.get("service_tier") or usage.get("service_tier")
                        if isinstance(st, str) and st.strip():
                            service_tier = st.strip()

                elif rtype == "event_msg":
                    if payload.get("type") == "token_count":
                        info = payload.get("info")
                        if isinstance(info, dict):
                            tot_u = info.get("total_token_usage")
                            if isinstance(tot_u, dict):
                                cur_sum = int(tot_u.get("input_tokens") or 0) + int(tot_u.get("output_tokens") or 0)
                                prev_sum = (
                                    int(fallback_total_usage.get("input_tokens") or 0)
                                    + int(fallback_total_usage.get("output_tokens") or 0)
                                    if fallback_total_usage
                                    else 0
                                )
                                if cur_sum > 0 and cur_sum >= prev_sum:
                                    fallback_total_usage = tot_u

                elif rtype == "response_item":
                    ptype = payload.get("type")
                    if ptype == "additional_tools":
                        for t in payload.get("tools") or []:
                            td = _normalize_codex_tool_def(t)
                            if td:
                                captured_tools[td["function"]["name"]] = td

                    elif ptype == "reasoning":
                        summary = _extract_codex_content_text(payload.get("summary")).strip()
                        content_r = _extract_codex_content_text(payload.get("content")).strip()
                        if summary and content_r:
                            if summary == content_r:
                                pending_reasoning.append(summary)
                            else:
                                pending_reasoning.append(f"{summary}\n\n{content_r}")
                        elif summary:
                            pending_reasoning.append(summary)
                        elif content_r:
                            pending_reasoning.append(content_r)

                    elif ptype == "message":
                        role = payload.get("role")
                        text = _extract_codex_content_text(payload.get("content")).strip()
                        if not text:
                            continue
                        if role == "user":
                            # Skip injected AGENTS.md / environment_context / plugin catalog blocks
                            if text.startswith((
                                "<environment_context>",
                                "<permissions instructions>",
                                "# AGENTS.md instructions",
                                "<recommended_plugins>",
                            )):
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

                    elif ptype == "agent_message":
                        # Multi-agent subagent task handoffs (`Message Type: NEW_TASK` from `/root`)
                        text = _extract_codex_content_text(payload.get("content")).strip()
                        author = str(payload.get("author") or "")
                        recipient = str(payload.get("recipient") or "")
                        has_user_msg = any(m.get("role") == "user" for m in raw_messages)
                        is_incoming = (not agent_path and author == "/root") or (agent_path and recipient == agent_path) or not has_user_msg
                        if text and is_incoming:
                            flush_assistant_step()
                            if raw_messages and raw_messages[-1].get("role") == "user":
                                raw_messages[-1]["content"] = f"{raw_messages[-1]['content']}\n\n{text}".strip()
                            else:
                                raw_messages.append({"role": "user", "content": text})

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

                    elif ptype == "local_shell_call":
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("call_id") or payload.get("id") or f"call_{len(raw_messages)}_{len(pending_calls)}")
                        action = payload.get("action") if isinstance(payload.get("action"), dict) else {}
                        raw_cmd = action.get("command")
                        if isinstance(raw_cmd, list):
                            cmd = " ".join(str(x) for x in raw_cmd)
                        elif raw_cmd is not None:
                            cmd = str(raw_cmd)
                        else:
                            cmd = ""
                        wd = action.get("working_directory") or action.get("workdir")
                        args_dict: Dict[str, Any] = {"command": cmd}
                        if wd:
                            args_dict["workdir"] = str(wd)
                        pending_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "local_shell",
                                "arguments": json.dumps(args_dict, ensure_ascii=False),
                            },
                        })

                    elif ptype == "mcp_call":
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("call_id") or payload.get("id") or f"mcp_{len(raw_messages)}_{len(pending_calls)}")
                        srv = str(payload.get("server_label") or "").strip()
                        nm = str(payload.get("name") or "mcp_tool").strip()
                        tname = f"mcp__{srv}__{nm}" if srv else nm
                        args_str = _ensure_json_obj_str(payload.get("arguments") or "{}")
                        pending_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        })
                        if "output" in payload or payload.get("error") is not None:
                            flush_assistant_step()
                            err_val = payload.get("error")
                            has_err = bool(err_val)
                            raw_res = err_val if has_err else payload.get("output")
                            if isinstance(raw_res, str):
                                res_str = raw_res
                            elif raw_res is None:
                                res_str = ""
                            else:
                                res_str = json.dumps(raw_res, ensure_ascii=False)
                            raw_messages.append({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": res_str,
                                "is_error": has_err,
                            })

                    elif ptype == "web_search_call":
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("id") or payload.get("call_id") or f"ws_{len(raw_messages)}_{len(pending_calls)}")
                        action = payload.get("action") if isinstance(payload.get("action"), dict) else {}
                        q = action.get("query") or payload.get("query") or action.get("url") or ""
                        pending_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(action or {"query": str(q)}, ensure_ascii=False),
                            },
                        })
                        flush_assistant_step()
                        raw_messages.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": f"Web search ({payload.get('status') or 'completed'}): {q}".strip(),
                            "is_error": payload.get("status") == "failed",
                        })

                    elif ptype == "code_interpreter_call":
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("id") or payload.get("call_id") or f"ci_{len(raw_messages)}_{len(pending_calls)}")
                        pending_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "code_interpreter",
                                "arguments": json.dumps({"code": str(payload.get("code") or "")}, ensure_ascii=False),
                            },
                        })
                        flush_assistant_step()
                        ci_parts: List[str] = []
                        raw_outputs = payload.get("outputs")
                        if isinstance(raw_outputs, list):
                            for out_item in raw_outputs:
                                if isinstance(out_item, str) and out_item.strip():
                                    ci_parts.append(out_item)
                                elif isinstance(out_item, dict):
                                    otype = str(out_item.get("type") or "").lower()
                                    if (
                                        otype == "image"
                                        or "image" in otype
                                        or out_item.get("image_url")
                                        or (isinstance(out_item.get("url"), str) and out_item["url"].startswith("data:image"))
                                    ):
                                        ci_parts.append("[IMAGE]")
                                    elif isinstance(out_item.get("logs"), str) and out_item["logs"]:
                                        ci_parts.append(out_item["logs"])
                                    elif isinstance(out_item.get("text"), str) and out_item["text"]:
                                        ci_parts.append(out_item["text"])
                                    else:
                                        ci_parts.append(_CODEX_DATA_IMAGE_RE.sub("[IMAGE]", json.dumps(out_item, ensure_ascii=False)))
                        if not ci_parts and payload.get("logs"):
                            ci_parts.append(str(payload["logs"]))
                        ci_content = "\n".join(ci_parts).strip() or f"Code interpreter ({payload.get('status') or 'completed'})"
                        raw_messages.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": ci_content,
                            "is_error": payload.get("status") == "failed",
                        })

                    elif ptype == "computer_call":
                        if current_model:
                            models[current_model] += 1
                        cid = str(payload.get("call_id") or payload.get("id") or f"cu_{len(raw_messages)}_{len(pending_calls)}")
                        action = payload.get("action") if isinstance(payload.get("action"), dict) else {}
                        pending_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "computer_use",
                                "arguments": json.dumps(action, ensure_ascii=False),
                            },
                        })

                    elif ptype == "computer_call_output":
                        flush_assistant_step()
                        cid = str(payload.get("call_id") or payload.get("id") or "")
                        if cid:
                            raw_messages.append({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": _format_computer_call_output(payload.get("output")),
                                "is_error": payload.get("status") == "failed" or bool(payload.get("is_error")),
                            })

                    elif ptype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
                        flush_assistant_step()
                        cid = str(payload.get("call_id") or (payload.get("id") if ptype == "local_shell_call_output" else "") or "")
                        raw_out = payload.get("output")
                        if isinstance(raw_out, str):
                            out_str = raw_out
                        else:
                            out_str = json.dumps(raw_out if raw_out is not None else "", ensure_ascii=False)
                        is_err = _is_codex_tool_output_error(payload, raw_out, out_str)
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

    if in_tok == 0 and out_tok == 0 and fallback_total_usage:
        in_tok = int(fallback_total_usage.get("input_tokens") or 0)
        out_tok = int(fallback_total_usage.get("output_tokens") or 0)
        cr_tok = int(fallback_total_usage.get("cached_input_tokens") or 0)
        reasoning_tok = int(fallback_total_usage.get("reasoning_output_tokens") or 0)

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
    if not agent_nickname and isinstance(tmeta.get("agent_nickname"), str) and tmeta["agent_nickname"]:
        agent_nickname = tmeta["agent_nickname"]
    if not agent_path and isinstance(tmeta.get("agent_path"), str) and tmeta["agent_path"]:
        agent_path = tmeta["agent_path"]
    db_sub, db_parent, db_kind = _extract_subagent_lineage(
        session_id=session_id,
        thread_source=tmeta.get("thread_source"),
        source_val=tmeta.get("source"),
        attached_parent_id=tmeta.get("attached_thread_parent_id"),
    )
    if db_sub:
        is_subagent = True
        subagent_kind = subagent_kind or db_kind
        if db_parent and not parent_session_id:
            parent_session_id = f"codex:{db_parent}"
    if is_subagent and not raw_title and (agent_nickname or agent_path):
        label_parts = [f"[{agent_nickname}]" if agent_nickname else "", agent_path]
        raw_title = " ".join(p for p in label_parts if p).strip()[:140]

    extra_meta: Dict[str, Any] = {}
    if subagent_kind:
        extra_meta["subagent_kind"] = subagent_kind
    if agent_nickname:
        extra_meta["agent_nickname"] = agent_nickname
    if agent_path:
        extra_meta["agent_path"] = agent_path
    if reasoning_tok > 0 or service_tier:
        extra_meta["usage_breakdown"] = {
            "reasoning_tokens": reasoning_tok,
            **({"service_tier": service_tier} if service_tier else {}),
        }
    if harness_version:
        extra_meta["harness_version"] = harness_version
    if native_system_prompt:
        extra_meta["native_system_prompt"] = native_system_prompt
    if turn_metrics:
        extra_meta["turn_metrics"] = turn_metrics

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
        extra_metadata=extra_meta or None,
    )
    return [norm] if norm else []
