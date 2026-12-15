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

from . import NormalizedSession, finalize_session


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
            texts = [str(p.get("text") or "") for p in parts if p.get("type") == "text" and p.get("text")]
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
                out = state.get("error") if status == "error" else state.get("output")
                if out is None:
                    out = state.get("output") or ""
                if not isinstance(out, str):
                    out = json.dumps(out, ensure_ascii=False)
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
                        "is_error": status == "error",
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
            txt = str(d.get("text") or d.get("content") or d.get("prompt") or "").strip()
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
                            if "output" in state or "error" in state or "result" in b:
                                is_err = state.get("status") == "error" or bool(b.get("isError"))
                                out = state.get("error") if is_err else (state.get("output") if "output" in state else b.get("result", ""))
                                if not isinstance(out, str):
                                    out = json.dumps(out, ensure_ascii=False)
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
        elif mtype in ("tool", "tool_result"):
            cid = str(d.get("callID") or d.get("toolCallId") or d.get("tool_call_id") or "")
            out = d.get("output") if "output" in d else d.get("content", "")
            if not isinstance(out, str):
                out = json.dumps(out, ensure_ascii=False)
            if cid:
                raw_messages.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": out,
                    "is_error": bool(d.get("isError") or d.get("status") == "error"),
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


def parse_opencode_db(
    root_dir: str, *, db_filename: str = "opencode.db", agent: str = "opencode"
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
            parts_by_msg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for prow in con.execute("SELECT message_id, data FROM part ORDER BY time_created ASC, id ASC"):
                try:
                    parts_by_msg[str(prow["message_id"])].append(json.loads(prow["data"]))
                except Exception:
                    continue

            msgs_by_ses: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
            for mrow in con.execute("SELECT id, session_id, time_created, data FROM message ORDER BY time_created ASC, id ASC"):
                msgs_by_ses[str(mrow["session_id"])].append((str(mrow["id"]), int(mrow["time_created"] or 0), str(mrow["data"])))

            for srow in con.execute(_session_select(con, "session")):
                sdict = dict(srow)
                sid = str(sdict["id"])
                norm = _convert_v1_session(sdict, msgs_by_ses.get(sid, []), parts_by_msg, db_path, agent=agent)
                if norm:
                    emitted[norm.id] = norm

        if {"session_v2", "session_message"}.issubset(tables):
            v2_msgs: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
            for mrow in con.execute("SELECT id, session_id, type, data FROM session_message ORDER BY seq ASC, time_created ASC"):
                v2_msgs[str(mrow["session_id"])].append((str(mrow["id"]), str(mrow["type"]), str(mrow["data"])))

            for srow in con.execute(_session_select(con, "session_v2")):
                sdict = dict(srow)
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
