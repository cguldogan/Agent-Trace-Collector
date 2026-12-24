"""Antigravity / Gemini CLI (`~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl`) parser."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import NormalizedSession, finalize_session, run_rust_parser_mode

USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*([\s\S]*?)\s*</USER_REQUEST>")
SYS_MSG_ENV_RE = re.compile(
    r"(?:^|\n)\[Message\]\s+timestamp=\S+\s+sender=([^\s]+)\s+priority=\S+\s+content=([\s\S]*)$"
)
NONZERO_EXIT_RE = re.compile(r"Command exited with code [1-9]\d*")


def _extract_system_message(raw_c: str) -> tuple[Optional[str], str]:
    """Extract `(sender_id, message_body)` from Antigravity `SYSTEM_MESSAGE` payloads
    (subagent `invoke_subagent`/`send_message` prompts, subagent replies, and async task wakeups).
    Note: Antigravity's preamble itself mentions `<SYSTEM_MESSAGE>` literally before the real block."""
    txt = raw_c or ""
    end_idx = txt.rfind("</SYSTEM_MESSAGE>")
    if end_idx != -1:
        start_idx = txt.rfind("<SYSTEM_MESSAGE>", 0, end_idx)
        if start_idx != -1:
            txt = txt[start_idx + len("<SYSTEM_MESSAGE>") : end_idx]
    inner = txt.strip()
    if not inner:
        return None, ""
    m_env = SYS_MSG_ENV_RE.search(inner)
    if m_env:
        return m_env.group(1).strip(), m_env.group(2).strip()
    return None, inner


def _append_user_turn(raw_messages: List[Dict[str, Any]], text: str) -> None:
    if not text:
        return
    if raw_messages and raw_messages[-1].get("role") == "user":
        raw_messages[-1]["content"] = f"{raw_messages[-1].get('content', '')}\n\n{text}".strip()
    else:
        raw_messages.append({"role": "user", "content": text})


def discover_antigravity_files(root_dir: str) -> List[str]:
    if not os.path.isdir(root_dir):
        return []
    found: List[str] = []
    try:
        entries = sorted(os.listdir(root_dir))
    except OSError:
        return []
    for conv_id in entries:
        logs_dir = os.path.join(root_dir, conv_id, ".system_generated", "logs")
        full_p = os.path.join(logs_dir, "transcript_full.jsonl")
        compact_p = os.path.join(logs_dir, "transcript.jsonl")
        if os.path.isfile(full_p):
            found.append(full_p)
        elif os.path.isfile(compact_p):
            found.append(compact_p)
    return found


def _clean_agy_arg_value(val: Any) -> Any:
    """Antigravity transcripts sometimes store stringified JSON values inside args dicts."""
    if isinstance(val, str) and len(val) >= 2:
        if (val[0] == '"' and val[-1] == '"') or (val[0] in "{[" and val[-1] in "}]"):
            try:
                return json.loads(val)
            except Exception:
                return val
    return val


def parse_antigravity_file(path: str) -> List[NormalizedSession]:
    return run_rust_parser_mode(
        "antigravity",
        path,
        "parse_antigravity_file_json",
        (path,),
        {},
        lambda: _parse_antigravity_file_py(path),
    )


def _parse_antigravity_file_py(path: str) -> List[NormalizedSession]:
    # Path shape: .../<conv_id>/.system_generated/logs/transcript_full.jsonl
    parts = path.replace("\\", "/").split("/")
    conv_id = parts[-4] if len(parts) >= 4 else os.path.splitext(os.path.basename(path))[0]

    models: Counter = Counter()
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None
    in_tok = out_tok = cr_tok = 0

    raw_messages: List[Dict[str, Any]] = []
    pending_calls: List[Tuple[str, str, str]] = []
    saw_user_input = False
    is_subagent = False
    parent_session_id: Optional[str] = None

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

                ts = obj.get("created_at")
                if isinstance(ts, str) and ts:
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts

                etype = obj.get("type")
                step_idx = obj.get("step_index", len(raw_messages))

                if etype == "USER_INPUT":
                    saw_user_input = True
                    is_subagent = False
                    parent_session_id = None
                    pending_calls.clear()
                    raw_c = str(obj.get("content") or "")
                    m = USER_REQ_RE.search(raw_c)
                    user_text = (m.group(1) if m else raw_c).strip()
                    _append_user_turn(raw_messages, user_text)

                elif etype == "SYSTEM_MESSAGE":
                    pending_calls.clear()
                    sender_raw, msg_body = _extract_system_message(str(obj.get("content") or ""))
                    if not saw_user_input and not raw_messages:
                        is_subagent = True
                        if sender_raw:
                            base_sender = sender_raw.split("/", 1)[0].strip()
                            if base_sender and base_sender != conv_id and len(base_sender) >= 8:
                                parent_session_id = f"antigravity:{base_sender}"
                    _append_user_turn(raw_messages, msg_body)

                elif etype == "PLANNER_RESPONSE":
                    pending_calls.clear()
                    model = obj.get("model")
                    if isinstance(model, str) and model:
                        models[model] += 1
                    in_tok += int(obj.get("input_tokens") or 0)
                    out_tok += int(obj.get("output_tokens") or 0)
                    cr_tok += int(obj.get("cache_read_tokens") or 0)

                    thinking = str(obj.get("thinking") or "").strip()
                    content = str(obj.get("content") or obj.get("response") or "").strip()
                    tcalls_raw = obj.get("tool_calls") or []
                    tcalls: List[Dict[str, Any]] = []
                    for idx, tc in enumerate(tcalls_raw):
                        if not isinstance(tc, dict) or not tc.get("name"):
                            continue
                        cid = f"call_{step_idx}_{idx}"
                        tname = str(tc["name"])
                        native_id = str(tc.get("id") or tc.get("call_id") or tc.get("tool_call_id") or "").strip()
                        raw_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                        clean_args = {k: _clean_agy_arg_value(v) for k, v in raw_args.items()}
                        tcalls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(clean_args, ensure_ascii=False),
                            },
                        })
                        pending_calls.append((cid, tname.lower(), native_id))

                    am: Dict[str, Any] = {"role": "assistant", "content": content}
                    if thinking:
                        am["reasoning_content"] = thinking
                    if tcalls:
                        am["tool_calls"] = tcalls
                    if am["content"] or am.get("reasoning_content") or am.get("tool_calls"):
                        raw_messages.append(am)

                elif etype in ("GENERIC", "TOOL_RESULT", "TOOL_RESPONSE") and pending_calls:
                    ev_cid = str(obj.get("tool_call_id") or obj.get("call_id") or obj.get("id") or "").strip()
                    ev_tname = str(obj.get("tool_name") or obj.get("tool") or obj.get("name") or "").strip().lower()
                    match_idx: Optional[int] = None
                    if ev_cid:
                        for i, (syn_cid, _tn, nat_id) in enumerate(pending_calls):
                            if (nat_id and nat_id == ev_cid) or syn_cid == ev_cid:
                                match_idx = i
                                break
                    if match_idx is None and ev_tname:
                        for i, (_syn_cid, tn, _nat_id) in enumerate(pending_calls):
                            if tn == ev_tname:
                                match_idx = i
                                break
                    if match_idx is None:
                        match_idx = 0
                    cid = pending_calls.pop(match_idx)[0]
                    out_str = str(obj.get("content") or "")
                    is_err = bool(NONZERO_EXIT_RE.search(out_str[:400])) or "Error:" in out_str[:200]
                    raw_messages.append({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": out_str,
                        "is_error": is_err,
                    })
    except OSError:
        return []

    norm = finalize_session(
        agent="antigravity",
        raw_session_id=conv_id,
        source_key=path,
        raw_messages=raw_messages,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        models_counter=dict(models),
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
    )
    return [norm] if norm else []
