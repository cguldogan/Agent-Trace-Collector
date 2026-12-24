"""OpenCode (`~/.local/share/opencode/opencode.db`) SQLite parser.

Reads OpenCode sessions directly from SQLite (no `opencode` Node CLI needed inside Docker),
supporting both table generations found on disk:
1. `session` + `message` + `part` (v1 schema with `step-start`/`step-finish`, `text`, `reasoning`, `tool`)
2. `session_v2` + `session_message` + `session_part` (v2 schema)

Safely handles read-only (`:ro`) Docker volume mounts even when `opencode.db-wal` is present by
copying the DB (+ `-wal` if non-empty) into a temporary directory during extraction.

The same reader serves Kilo Code (`kilo.db`, an OpenCode fork with the same schema) via `db_filename`/`agent`.
A SQLite authorizer only lets the conversation tables be read, so OpenCode/Kilo's `credential` table
(plaintext provider keys) can never be queried.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session, parse_iso_ts, run_rust_parser_mode


# Tables the parser may read. Everything else (OpenCode/Kilo `credential` with plaintext provider keys,
# kilo_board*, account tables, ...) is denied by a SQLite authorizer, so it can never be queried by mistake.
_READABLE_TABLES = frozenset({
    "session", "message", "part", "session_v2", "session_message", "sqlite_master", "sqlite_schema",
})
# Session columns the converters use (selected explicitly: share_url, permission, metadata, ... are never loaded).
_SESSION_COLUMNS = (
    "id", "parent_id", "directory", "title", "model", "time_created", "time_updated",
    "tokens_input", "tokens_output", "tokens_reasoning", "tokens_cache_read", "tokens_cache_write",
)


def _authorizer(action: int, arg1: Optional[str], _arg2: Optional[str], _db: Optional[str], _trigger: Optional[str]) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if (arg1 or "") in _READABLE_TABLES else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "table_info":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _session_select(con: sqlite3.Connection, table: str) -> str:
    present = {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})")}
    cols = [c for c in _SESSION_COLUMNS if c in present] or ["id"]
    return f"SELECT {', '.join(cols)} FROM {table}"


def _model_name(raw: Any) -> Optional[str]:
    """session.model is a JSON string ({"id": "glm-5.3", "providerID": ...}) in newer OpenCode/Kilo builds."""
    if raw is None or raw == "":
        return None
    val: Any = raw
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        try:
            val = json.loads(raw)
        except Exception:
            return raw
    if isinstance(val, dict):
        name = val.get("id") or val.get("modelID")
        return str(name) if name else None
    return str(val)


def get_opencode_signature(root_dir: str, db_filename: str = "opencode.db") -> Optional[Tuple[str, int, int]]:
    """Return (db_path, combined_mtime_ns, combined_size_bytes) for incremental scan checks."""
    db_path = os.path.join(root_dir, db_filename)
    if not os.path.isfile(db_path):
        return None
    mtime_ns = 0
    size_bytes = 0
    for suffix in ("", "-wal"):
        p = db_path + suffix
        try:
            st = os.stat(p)
            mtime_ns = max(mtime_ns, st.st_mtime_ns)
            size_bytes += st.st_size
        except OSError:
            pass
    return db_path, mtime_ns, size_bytes


def _open_readonly_sqlite(db_path: str) -> Tuple[sqlite3.Connection, Optional[str]]:
    """Open SQLite safely from a `:ro` mount, snapshotting if `-wal` exists."""
    wal_path = db_path + "-wal"
    has_wal = os.path.isfile(wal_path) and os.path.getsize(wal_path) > 0
    if has_wal:
        tmpdir = tempfile.mkdtemp(prefix="opencode_ro_")
        dst = os.path.join(tmpdir, os.path.basename(db_path))
        shutil.copy2(db_path, dst)
        shutil.copy2(wal_path, dst + "-wal")
        if os.path.isfile(db_path + "-shm"):
            shutil.copy2(db_path + "-shm", dst + "-shm")
        con = sqlite3.connect(dst)
        con.set_authorizer(_authorizer)
        return con, tmpdir
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    con.set_authorizer(_authorizer)
    return con, None


def _is_router_alias(model_id: Optional[str]) -> bool:
    if not model_id:
        return True
    low = model_id.strip().lower()
    return low == "auto" or low.endswith("/auto")


def _format_media_placeholder(part: Dict[str, Any]) -> str:
    ptype = str(part.get("type") or "").lower()
    mime = str(part.get("mime") or part.get("mimeType") or part.get("mediaType") or "").strip()
    filename = str(part.get("filename") or part.get("name") or part.get("fileName") or "").strip()
    if not filename:
        url = part.get("url")
        if isinstance(url, str) and url and not url.startswith("data:"):
            filename = os.path.basename(url.split("?", 1)[0])
    if ptype == "image" or mime.startswith("image/"):
        return f"[IMAGE: {mime}]" if mime else "[IMAGE]"
    if ptype == "file":
        label = filename or mime or "attachment"
        return f"[FILE: {label}]"
    if filename:
        return f"[FILE: {filename}]"
    if mime:
        return f"[MEDIA: {mime}]"
    return "[MEDIA]"


def _serialize_opencode_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        if val and all(isinstance(item, dict) and "type" in item for item in val):
            parts: List[str] = []
            for item in val:
                it = item.get("type")
                if it == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif it in ("media", "image", "file"):
                    parts.append(_format_media_placeholder(item))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            return "\n".join(parts)
        return json.dumps(val, ensure_ascii=False)
    return json.dumps(val, ensure_ascii=False)


def _unwrap_opencode_tool_output(state_or_block: Dict[str, Any]) -> Tuple[str, bool]:
    """Extract `(output_text, is_error)` from OpenCode v1 `state` or v2 nested `result` dicts."""
    if not isinstance(state_or_block, dict):
        return "", False
    state = state_or_block.get("state") if isinstance(state_or_block.get("state"), dict) else state_or_block
    is_err = (
        state.get("status") == "error"
        or state_or_block.get("status") == "error"
        or bool(state_or_block.get("isError"))
        or bool(state_or_block.get("is_error"))
        or bool(state.get("isError"))
    )

    result = state_or_block.get("result") if "result" in state_or_block else state.get("result")
    if isinstance(result, dict) and ("type" in result or "value" in result):
        rtype = str(result.get("type") or "").lower()
        if rtype in ("error", "error-text", "error-json"):
            is_err = True
        if "value" in result:
            return _serialize_opencode_value(result.get("value")), is_err
        if rtype in ("json", "text", "content", "error", "error-text", "error-json"):
            return _serialize_opencode_value(result), is_err

    if is_err:
        err_val = state.get("error") if state.get("error") is not None else state_or_block.get("error")
        if err_val is not None:
            return _serialize_opencode_value(err_val), True

    for container in (state, state_or_block):
        if "output" in container and container["output"] is not None:
            out_val = container["output"]
            if (
                isinstance(out_val, dict)
                and str(out_val.get("type") or "").lower() in ("json", "text", "error", "content", "error-text", "error-json")
                and "value" in out_val
            ):
                if str(out_val.get("type") or "").lower().startswith("error"):
                    is_err = True
                return _serialize_opencode_value(out_val.get("value")), is_err
            return _serialize_opencode_value(out_val), is_err

    if result is not None:
        return _serialize_opencode_value(result), is_err

    if "content" in state_or_block and state_or_block["content"] is not None:
        return _serialize_opencode_value(state_or_block["content"]), is_err

    return "", is_err


def _convert_v1_session(
    srow: Dict[str, Any],
    messages_rows: List[Tuple[str, int, str]],
    parts_by_msg: Dict[str, List[Dict[str, Any]]],
    source_key: str,
    agent: str = "opencode",
) -> Optional[NormalizedSession]:
    sid = str(srow["id"])
    parent_id = f"{agent}:{srow['parent_id']}" if srow.get("parent_id") else None
    is_sub = bool(srow.get("parent_id"))
    assistant_models: Counter = Counter()
    fallback_models: Counter = Counter()
    session_model = _model_name(srow.get("model"))
    if session_model:
        fallback_models[session_model] += 1

    msg_tok_in = msg_tok_out = msg_tok_cr = msg_tok_cw = 0
    raw_messages: List[Dict[str, Any]] = []
    for mid, _tcreated, mdata_raw in messages_rows:
        try:
            minfo = json.loads(mdata_raw)
        except Exception:
            continue
        role = minfo.get("role")
        m_model = _model_name(minfo.get("modelID")) or _model_name(minfo.get("model"))
        if m_model:
            if role == "assistant" and not _is_router_alias(m_model):
                assistant_models[m_model] += 1
            else:
                fallback_models[m_model] += 1

        parts = parts_by_msg.get(mid, [])
        if role == "user":
            texts: List[str] = []
            for p in parts:
                pt = p.get("type")
                if pt == "text" and p.get("text"):
                    texts.append(str(p["text"]))
                elif pt in ("media", "image", "file"):
                    texts.append(_format_media_placeholder(p))
            if not texts:
                texts = [
                    str(p.get("prompt") or p.get("description") or "")
                    for p in parts
                    if p.get("type") == "subtask" and (p.get("prompt") or p.get("description"))
                ]
            joined = "\n\n".join(texts).strip()
            if joined:
                raw_messages.append({"role": "user", "content": joined})
            continue

        if role != "assistant":
            continue

        mtoks = minfo.get("tokens")
        if isinstance(mtoks, dict):
            msg_tok_in += int(mtoks.get("input") or 0)
            msg_tok_out += int(mtoks.get("output") or 0) + int(mtoks.get("reasoning") or 0)
            mcache = mtoks.get("cache")
            if isinstance(mcache, dict):
                msg_tok_cr += int(mcache.get("read") or 0)
                msg_tok_cw += int(mcache.get("write") or 0)

        text_buf: List[str] = []
        think_buf: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []

        def flush_step() -> None:
            nonlocal text_buf, think_buf, tool_calls, tool_results
            content = "\n\n".join(text_buf).strip()
            think = "\n\n".join(think_buf).strip()
            if content or think or tool_calls:
                am: Dict[str, Any] = {"role": "assistant", "content": content}
                if think:
                    am["reasoning_content"] = think
                if tool_calls:
                    am["tool_calls"] = list(tool_calls)
                raw_messages.append(am)
                raw_messages.extend(tool_results)
            text_buf = []
            think_buf = []
            tool_calls = []
            tool_results = []

        for part in parts:
            ptype = part.get("type")
            if ptype in ("step-start", "step-finish"):
                flush_step()
            elif ptype == "text" and part.get("text"):
                text_buf.append(str(part["text"]))
            elif ptype in ("media", "image", "file"):
                text_buf.append(_format_media_placeholder(part))
            elif ptype == "reasoning" and part.get("text"):
                think_buf.append(str(part["text"]))
            elif ptype == "tool":
                state = part.get("state") or {}
                status = state.get("status")
                if status not in ("completed", "error"):
                    continue
                cid = str(part.get("callID") or part.get("id") or f"call_{len(tool_calls)}")
                tname = str(part.get("tool") or "")
                inp = state.get("input") if isinstance(state.get("input"), dict) else {}
                out, is_err = _unwrap_opencode_tool_output(state)
                if tname:
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": tname, "arguments": json.dumps(inp, ensure_ascii=False)},
                    })
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": out,
                        "is_error": is_err,
                    })
        flush_step()

    chosen_models = assistant_models if assistant_models else fallback_models
    in_tok = int(srow.get("tokens_input") or 0) or msg_tok_in
    out_tok = (int(srow.get("tokens_output") or 0) + int(srow.get("tokens_reasoning") or 0)) or msg_tok_out
    cr_tok = int(srow.get("tokens_cache_read") or 0) or msg_tok_cr
    cw_tok = int(srow.get("tokens_cache_write") or 0) or msg_tok_cw

    return finalize_session(
        agent=agent,
        raw_session_id=sid,
        source_key=source_key,
        raw_messages=raw_messages,
        parent_session_id=parent_id,
        is_subagent=is_sub,
        raw_cwd=str(srow.get("directory") or ""),
        raw_title=str(srow.get("title") or ""),
        models_counter=dict(chosen_models),
        started_at=srow.get("time_created"),
        updated_at=srow.get("time_updated"),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
    )


def _convert_v2_session(
    srow: Dict[str, Any],
    msg_rows: List[Tuple[str, str, str]],
    source_key: str,
    agent: str = "opencode",
) -> Optional[NormalizedSession]:
    sid = str(srow["id"])
    parent_id = f"{agent}:{srow['parent_id']}" if srow.get("parent_id") else None
    is_sub = bool(srow.get("parent_id"))
    assistant_models: Counter = Counter()
    fallback_models: Counter = Counter()
    session_model = _model_name(srow.get("model"))
    if session_model:
        fallback_models[session_model] += 1

    msg_tok_in = msg_tok_out = msg_tok_cr = msg_tok_cw = 0
    raw_messages: List[Dict[str, Any]] = []
    for _mid, mtype, data_raw in msg_rows:
        try:
            d = json.loads(data_raw)
        except Exception:
            continue
        if mtype == "user":
            raw_content = d.get("content")
            if isinstance(raw_content, list):
                u_parts: List[str] = []
                for b in raw_content:
                    if isinstance(b, str) and b.strip():
                        u_parts.append(b.strip())
                    elif isinstance(b, dict):
                        bt = b.get("type")
                        if bt == "text" and b.get("text"):
                            u_parts.append(str(b["text"]))
                        elif bt in ("media", "image", "file"):
                            u_parts.append(_format_media_placeholder(b))
                txt = "\n\n".join(u_parts).strip()
            else:
                txt = str(d.get("text") or raw_content or d.get("prompt") or "").strip()
            if txt:
                raw_messages.append({"role": "user", "content": txt})
        elif mtype == "assistant":
            m_model = _model_name(d.get("modelID")) or _model_name(d.get("model"))
            if m_model:
                if not _is_router_alias(m_model):
                    assistant_models[m_model] += 1
                else:
                    fallback_models[m_model] += 1
            mtoks = d.get("tokens")
            if isinstance(mtoks, dict):
                msg_tok_in += int(mtoks.get("input") or 0)
                msg_tok_out += int(mtoks.get("output") or 0) + int(mtoks.get("reasoning") or 0)
            content = d.get("content")
            if isinstance(content, str) and content.strip():
                raw_messages.append({"role": "assistant", "content": content.strip()})
            elif isinstance(content, list):
                text_buf: List[str] = []
                think_buf: List[str] = []
                tcalls: List[Dict[str, Any]] = []
                tresults: List[Dict[str, Any]] = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text" and b.get("text"):
                        text_buf.append(str(b["text"]))
                    elif bt in ("media", "image", "file"):
                        text_buf.append(_format_media_placeholder(b))
                    elif bt in ("reasoning", "thinking") and (b.get("text") or b.get("thinking")):
                        think_buf.append(str(b.get("text") or b.get("thinking")))
                    elif bt in ("tool", "tool-call", "tool_use"):
                        cid = str(b.get("callID") or b.get("toolCallId") or b.get("id") or f"call_{len(tcalls)}")
                        tname = str(b.get("tool") or b.get("toolName") or b.get("name") or "")
                        state = b.get("state") if isinstance(b.get("state"), dict) else {}
                        inp = state.get("input") or b.get("input") or b.get("args") or {}
                        if not isinstance(inp, dict):
                            inp = {"value": inp}
                        if tname:
                            tcalls.append({
                                "id": cid,
                                "type": "function",
                                "function": {"name": tname, "arguments": json.dumps(inp, ensure_ascii=False)},
                            })
                            if "output" in state or "error" in state or "result" in state or "result" in b:
                                out, is_err = _unwrap_opencode_tool_output(b)
                                tresults.append({
                                    "role": "tool",
                                    "tool_call_id": cid,
                                    "content": out,
                                    "is_error": is_err,
                                })
                    elif bt in ("tool-result", "tool_result"):
                        cid = str(b.get("callID") or b.get("toolCallId") or b.get("tool_call_id") or "")
                        if cid:
                            out, is_err = _unwrap_opencode_tool_output(b)
                            tresults.append({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out,
                                "is_error": is_err,
                            })
                am: Dict[str, Any] = {"role": "assistant", "content": "\n\n".join(text_buf).strip()}
                if think_buf:
                    am["reasoning_content"] = "\n\n".join(think_buf)
                if tcalls:
                    am["tool_calls"] = tcalls
                if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
                    raw_messages.append(am)
                    raw_messages.extend(tresults)
        elif mtype in ("tool", "tool_result", "tool-result"):
            cid = str(d.get("callID") or d.get("toolCallId") or d.get("tool_call_id") or "")
            if cid:
                out, is_err = _unwrap_opencode_tool_output(d)
                raw_messages.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": out,
                    "is_error": is_err,
                })
            elif isinstance(d.get("content"), list):
                for b in d["content"]:
                    if isinstance(b, dict) and b.get("type") in ("tool-result", "tool_result"):
                        bcid = str(b.get("callID") or b.get("toolCallId") or b.get("tool_call_id") or "")
                        if bcid:
                            out, is_err = _unwrap_opencode_tool_output(b)
                            raw_messages.append({
                                "role": "tool",
                                "tool_call_id": bcid,
                                "content": out,
                                "is_error": is_err,
                            })

    chosen_models = assistant_models if assistant_models else fallback_models
    in_tok = int(srow.get("tokens_input") or 0) or msg_tok_in
    out_tok = (int(srow.get("tokens_output") or 0) + int(srow.get("tokens_reasoning") or 0)) or msg_tok_out
    cr_tok = int(srow.get("tokens_cache_read") or 0) or msg_tok_cr
    cw_tok = int(srow.get("tokens_cache_write") or 0) or msg_tok_cw

    return finalize_session(
        agent=agent,
        raw_session_id=sid,
        source_key=source_key,
        raw_messages=raw_messages,
        parent_session_id=parent_id,
        is_subagent=is_sub,
        raw_cwd=str(srow.get("directory") or ""),
        raw_title=str(srow.get("title") or ""),
        models_counter=dict(chosen_models),
        started_at=srow.get("time_created"),
        updated_at=srow.get("time_updated"),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
    )


def _chunked_ids(ids: List[str], chunk_size: int = 400) -> List[List[str]]:
    return [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]


def _session_needs_ingest(
    full_id: str,
    sdict: Dict[str, Any],
    known_sessions: Optional[Dict[str, Tuple[Optional[str], int]]],
) -> bool:
    if not known_sessions:
        return True
    prev = known_sessions.get(full_id)
    if prev is None:
        return True
    prev_upd_iso, prev_msg_cnt = prev
    if prev_msg_cnt <= 0:
        return True
    cur_upd_iso = parse_iso_ts(sdict.get("time_updated"))
    if not cur_upd_iso or not prev_upd_iso:
        return True
    return cur_upd_iso != prev_upd_iso


def parse_opencode_db(
    root_dir: str,
    *,
    db_filename: str = "opencode.db",
    agent: str = "opencode",
    known_sessions: Optional[Dict[str, Tuple[Optional[str], int]]] = None,
) -> List[NormalizedSession]:
    ks_json = (
        json.dumps({k: [v[0], int(v[1])] for k, v in known_sessions.items()})
        if known_sessions
        else None
    )
    return run_rust_parser_mode(
        agent,
        os.path.join(root_dir, db_filename),
        "parse_opencode_db_json",
        (root_dir,),
        {"db_filename": db_filename, "agent": agent, "known_sessions_json": ks_json},
        lambda: _parse_opencode_db_py(
            root_dir,
            db_filename=db_filename,
            agent=agent,
            known_sessions=known_sessions,
        ),
    )


def _parse_opencode_db_py(
    root_dir: str,
    *,
    db_filename: str = "opencode.db",
    agent: str = "opencode",
    known_sessions: Optional[Dict[str, Tuple[Optional[str], int]]] = None,
) -> List[NormalizedSession]:
    db_path = os.path.join(root_dir, db_filename)
    if not os.path.isfile(db_path):
        return []

    con, tmpdir = _open_readonly_sqlite(db_path)
    con.row_factory = sqlite3.Row
    emitted: Dict[str, NormalizedSession] = {}
    try:
        tables = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        if {"session", "message", "part"}.issubset(tables):
            v1_sessions: List[Dict[str, Any]] = []
            for srow in con.execute(_session_select(con, "session")):
                sdict = dict(srow)
                sid = str(sdict["id"])
                full_id = f"{agent}:{sid}"
                if _session_needs_ingest(full_id, sdict, known_sessions):
                    v1_sessions.append(sdict)

            if v1_sessions:
                changed_ids = [str(s["id"]) for s in v1_sessions]
                part_cols = {str(r[1]) for r in con.execute("PRAGMA table_info(part)")}
                msgs_by_ses: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
                parts_by_msg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

                if known_sessions:
                    for batch in _chunked_ids(changed_ids):
                        ph = ",".join("?" for _ in batch)
                        for mrow in con.execute(
                            f"SELECT id, session_id, time_created, data FROM message WHERE session_id IN ({ph}) ORDER BY time_created ASC, id ASC",
                            batch,
                        ):
                            msgs_by_ses[str(mrow["session_id"])].append(
                                (str(mrow["id"]), int(mrow["time_created"] or 0), str(mrow["data"]))
                            )
                        if "session_id" in part_cols:
                            p_sql = f"SELECT message_id, data FROM part WHERE session_id IN ({ph}) ORDER BY time_created ASC, id ASC"
                        else:
                            p_sql = f"SELECT message_id, data FROM part WHERE message_id IN (SELECT id FROM message WHERE session_id IN ({ph})) ORDER BY time_created ASC, id ASC"
                        for prow in con.execute(p_sql, batch):
                            try:
                                parts_by_msg[str(prow["message_id"])].append(json.loads(prow["data"]))
                            except Exception:
                                continue
                else:
                    for prow in con.execute("SELECT message_id, data FROM part ORDER BY time_created ASC, id ASC"):
                        try:
                            parts_by_msg[str(prow["message_id"])].append(json.loads(prow["data"]))
                        except Exception:
                            continue
                    for mrow in con.execute("SELECT id, session_id, time_created, data FROM message ORDER BY time_created ASC, id ASC"):
                        msgs_by_ses[str(mrow["session_id"])].append(
                            (str(mrow["id"]), int(mrow["time_created"] or 0), str(mrow["data"]))
                        )

                for sdict in v1_sessions:
                    sid = str(sdict["id"])
                    norm = _convert_v1_session(sdict, msgs_by_ses.get(sid, []), parts_by_msg, db_path, agent=agent)
                    if norm:
                        emitted[norm.id] = norm

        if {"session_v2", "session_message"}.issubset(tables):
            v2_sessions: List[Dict[str, Any]] = []
            for srow in con.execute(_session_select(con, "session_v2")):
                sdict = dict(srow)
                sid = str(sdict["id"])
                full_id = f"{agent}:{sid}"
                if _session_needs_ingest(full_id, sdict, known_sessions):
                    v2_sessions.append(sdict)

            if v2_sessions:
                v2_msgs: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
                if known_sessions:
                    changed_v2_ids = [str(s["id"]) for s in v2_sessions]
                    for batch in _chunked_ids(changed_v2_ids):
                        ph = ",".join("?" for _ in batch)
                        for mrow in con.execute(
                            f"SELECT id, session_id, type, data FROM session_message WHERE session_id IN ({ph}) ORDER BY seq ASC, time_created ASC",
                            batch,
                        ):
                            v2_msgs[str(mrow["session_id"])].append(
                                (str(mrow["id"]), str(mrow["type"]), str(mrow["data"]))
                            )
                else:
                    for mrow in con.execute("SELECT id, session_id, type, data FROM session_message ORDER BY seq ASC, time_created ASC"):
                        v2_msgs[str(mrow["session_id"])].append(
                            (str(mrow["id"]), str(mrow["type"]), str(mrow["data"]))
                        )

                for sdict in v2_sessions:
                    sid = str(sdict["id"])
                    full_id = f"{agent}:{sid}"
                    norm = _convert_v2_session(sdict, v2_msgs.get(sid, []), db_path, agent=agent)
                    if norm and (full_id not in emitted or norm.message_count > emitted[full_id].message_count):
                        emitted[full_id] = norm
    finally:
        con.close()
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    return list(emitted.values())
