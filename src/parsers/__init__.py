"""Common session model and post-parse normalization + SFT-safe privacy firewall."""

from __future__ import annotations

import getpass
import json as _json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import curation as _curation_mod
from ..curation import derive_outcome_and_verdict
from ..media import default_media_root, extract_media_from_messages, media_capture_enabled
from ..privacy import WORKSPACE, SessionPrivacyFirewall
from ..rust_bridge import get_native_module, get_rust_mode, log as _rust_log
from ..sft_pipeline import (
    _fast_msgs_chars,
    normalize_call_result_pairing,
    smart_truncate,
    synthesize_tool_schemas,
)
from .tool_catalog import get_known_harness_tools

# Generous per-tool-output archive cap (64 KB) before writing to Postgres TOAST,
# so a single 100 MB `cat bundle.min.js` does not bloat DB storage while keeping
# full stack traces and source files intact.
ARCHIVE_TOOL_OUTPUT_MAX_CHARS = 65536


@dataclass
class NormalizedSession:
    id: str
    agent: str
    raw_session_id: str
    source_key: str
    parent_session_id: Optional[str] = None
    is_subagent: bool = False
    project: str = ""
    cwd: str = ""
    title: str = ""
    primary_model: str = "unknown"
    models_used: List[str] = field(default_factory=list)
    started_at: Optional[str] = None
    updated_at: Optional[str] = None
    message_count: int = 0
    user_turn_count: int = 0
    assistant_turn_count: int = 0
    tool_call_count: int = 0
    tool_success_count: int = 0
    tool_error_count: int = 0
    has_thinking: bool = False
    has_verification: bool = False
    outcome: str = "unknown"
    heuristic_score: int = 3
    signals: List[str] = field(default_factory=list)
    privacy_quarantine: bool = False
    privacy_risk: str = "clean"
    judge: Dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    estimated_sft_tokens: int = 0
    tools_used: List[str] = field(default_factory=list)
    tool_definitions: List[Dict[str, Any]] = field(default_factory=list)
    tech_tags: Optional[List[str]] = None
    messages: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def scandir_files_with_stat(
    root_dir: str,
    *,
    suffix: str = ".jsonl",
    exclude_basenames: Tuple[str, ...] = (),
) -> List[Tuple[str, int, int]]:
    """Single-pass recursive `os.scandir` returning sorted `(path, mtime_ns, size_bytes)` tuples.
    Avoids 3x redundant VirtioFS `stat()` syscalls compared to `glob.glob` + `isfile` + `os.stat`."""
    if not root_dir or not os.path.isdir(root_dir):
        return []
    out: List[Tuple[str, int, int]] = []
    stack: List[str] = [root_dir]
    excl = set(exclude_basenames)
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=True):
                            if suffix and not name.endswith(suffix):
                                continue
                            if excl and name in excl:
                                continue
                            st = entry.stat(follow_symlinks=True)
                            out.append((entry.path, st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    out.sort(key=lambda item: item[0])
    return out


def parse_iso_ts(val: Any) -> Optional[str]:
    if not val:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        if v > 1e11:
            v /= 1000.0
        try:
            return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
        except Exception:
            return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except Exception:
            return None
    return None


def project_label_from_cwd(cwd: str, host_home: Optional[str] = None) -> str:
    """Turn a raw host path like /Users/jdoe/src/my-repo into a privacy-safe repo label (`my-repo`)."""
    if not cwd:
        return ""
    clean = cwd.rstrip("/")
    home = (host_home or os.environ.get("HOST_HOME") or "").rstrip("/")
    if home and clean.startswith(home + "/"):
        rel = clean[len(home) + 1 :]
        parts = [p for p in rel.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("src", "projects", "repos", "work", "code", "dev"):
            return "/".join(parts[1:3])
        return parts[-1] if parts else "home"
    base = os.path.basename(clean)
    return base or "workspace"


def should_ignore_project(cwd: str, project: str) -> bool:
    raw = os.environ.get("TRACE_IGNORE_PROJECTS", "").strip()
    if not raw:
        return False
    patterns = [p.strip().lower() for p in raw.split(",") if p.strip()]
    hay = f"{cwd} {project}".lower()
    return any(pat in hay for pat in patterns)


def finalize_session(
    *,
    agent: str,
    raw_session_id: str,
    source_key: str,
    raw_messages: List[Dict[str, Any]],
    parent_session_id: Optional[str] = None,
    is_subagent: bool = False,
    raw_cwd: str = "",
    raw_title: str = "",
    models_counter: Optional[Dict[str, int]] = None,
    started_at: Any = None,
    updated_at: Any = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    captured_tools: Sequence[Dict[str, Any]] = (),
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Optional[NormalizedSession]:
    """Normalize pairing, run SFT-Safe Privacy Firewall BEFORE DB storage, score quality, and assemble row."""
    project = project_label_from_cwd(raw_cwd)
    if should_ignore_project(raw_cwd, project):
        return None

    # 0. Optional multimodal media sidecar extraction (disabled by default via MEDIA_CAPTURE_ENABLED=false)
    media_manifest: List[Dict[str, Any]] = []
    if media_capture_enabled():
        raw_messages, media_manifest = extract_media_from_messages(raw_messages)

    # 1. Cap extreme multi-MB individual tool outputs before pairing/redaction
    for m in raw_messages:
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            if len(m["content"]) > ARCHIVE_TOOL_OUTPUT_MAX_CHARS:
                m["content"] = smart_truncate(m["content"], ARCHIVE_TOOL_OUTPUT_MAX_CHARS)

    # 2. Pair assistant tool_calls <-> tool results cleanly
    paired_messages, tool_outcomes = normalize_call_result_pairing(raw_messages)
    user_turns = sum(1 for m in paired_messages if m.get("role") == "user")
    assistant_turns = sum(1 for m in paired_messages if m.get("role") == "assistant")
    if user_turns == 0 or assistant_turns == 0:
        return None

    full_id = f"{agent}:{raw_session_id}"

    # 3. SFT-Safe Privacy Firewall (runs BEFORE writing to PostgreSQL!)
    fw = SessionPrivacyFirewall(session_id=full_id, cwd=raw_cwd)
    scrubbed_messages = fw.scrub_messages(paired_messages)

    # Derive title from first user message if missing, then scrub title & project
    title = raw_title.strip()
    if not title:
        first_user = next((m.get("content", "") for m in scrubbed_messages if m.get("role") == "user"), "")
        first_line = next((ln.strip() for ln in str(first_user).splitlines() if ln.strip() and not ln.strip().startswith("<")), "")
        title = first_line[:140]
    title = fw.scrub_text(title, is_assistant_target=False)[:160]
    safe_project = fw.scrub_text(project, is_assistant_target=False)[:120]

    # 4. Tool schemas (live captured_tools take priority; known harness catalog supplies required/descriptions)
    merged_tool_catalog = [*list(captured_tools or ()), *get_known_harness_tools(agent)]
    tool_defs = synthesize_tool_schemas(scrubbed_messages, merged_tool_catalog)
    tools_used = [t["function"]["name"] for t in tool_defs]

    # Preserve scrubbed native system prompt in metadata if present on raw messages or extra_metadata
    extra_meta_copy = dict(extra_metadata or {})
    if media_manifest:
        extra_meta_copy["media_manifest"] = media_manifest
    raw_sys_parts = [
        str(m.get("content") or "").strip()
        for m in scrubbed_messages
        if m.get("role") == "system" and str(m.get("content") or "").strip()
    ]
    if raw_sys_parts and not extra_meta_copy.get("native_system_prompt"):
        extra_meta_copy["native_system_prompt"] = "\n\n".join(raw_sys_parts)[:24000]
    elif isinstance(extra_meta_copy.get("native_system_prompt"), str) and extra_meta_copy["native_system_prompt"].strip():
        extra_meta_copy["native_system_prompt"] = fw.scrub_text(
            extra_meta_copy["native_system_prompt"].strip(), is_assistant_target=False
        )[:24000]

    # 5. Quality scoring, verification detection & trajectory signals (single pass — zero duplicate calls)
    turn_metrics_arg = extra_meta_copy.get("turn_metrics") if isinstance(extra_meta_copy.get("turn_metrics"), list) else None
    outcome, verif_info, verdict = derive_outcome_and_verdict(
        scrubbed_messages,
        tool_outcomes,
        tool_definitions=tool_defs,
        turn_metrics=turn_metrics_arg,
    )
    sig_info: Optional[Dict[str, Any]] = verdict.pop("_signals_detail", None)
    if sig_info is None:
        detect_fn = getattr(_curation_mod, "detect_trajectory_signals", None)
        if callable(detect_fn):
            sig_info = detect_fn(
                scrubbed_messages,
                tool_outcomes,
                verification_info=verif_info,
                tool_definitions=tool_defs,
                turn_metrics=turn_metrics_arg,
            )
    signals_list = list((sig_info or {}).get("flags") or verdict.get("signals") or [])
    if sig_info and sig_info.get("corrected_turns"):
        extra_meta_copy["corrected_turns"] = sig_info["corrected_turns"]

    has_thinking = bool(extra_meta_copy.get("has_redacted_thinking")) or any(
        bool(str(m.get("reasoning_content") or "").strip())
        for m in scrubbed_messages
        if m.get("role") == "assistant"
    )

    models_map = {k: v for k, v in (models_counter or {}).items() if k and k != "<synthetic>"}
    if models_map:
        ordered_models = [k for k, _ in sorted(models_map.items(), key=lambda kv: -kv[1])]
        primary_model = ordered_models[0]
    else:
        ordered_models = []
        primary_model = "unknown"

    est_tokens = _fast_msgs_chars(scrubbed_messages) // 4
    audit_dict = fw.audit.to_dict()
    computed_tech_tags: Optional[List[str]] = None
    try:
        from ..db import detect_tech_tags as _detect_tech_tags

        computed_tech_tags = _detect_tech_tags(
            scrubbed_messages,
            project=safe_project,
            title=title or f"{agent} session {raw_session_id[:8]}",
            cwd=WORKSPACE if raw_cwd else "",
        )
    except Exception:
        computed_tech_tags = None

    meta = {
        **extra_meta_copy,
        "verification": verif_info,
        "privacy": audit_dict,
    }
    if sig_info is not None:
        meta["signals_detail"] = sig_info

    now_iso = datetime.now(timezone.utc).isoformat()
    start_iso = parse_iso_ts(started_at) or now_iso
    end_iso = parse_iso_ts(updated_at) or start_iso

    return NormalizedSession(
        id=full_id,
        agent=agent,
        raw_session_id=raw_session_id,
        source_key=source_key,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        project=safe_project,
        cwd=WORKSPACE if raw_cwd else "",
        title=title or f"{agent} session {raw_session_id[:8]}",
        primary_model=primary_model,
        models_used=ordered_models,
        started_at=start_iso,
        updated_at=end_iso,
        message_count=len(scrubbed_messages),
        user_turn_count=user_turns,
        assistant_turn_count=assistant_turns,
        tool_call_count=len(tool_outcomes),
        tool_success_count=sum(1 for v in tool_outcomes.values() if v == "completed"),
        tool_error_count=sum(1 for v in tool_outcomes.values() if v == "error"),
        has_thinking=has_thinking,
        has_verification=bool(verif_info.get("has_verification")),
        outcome=outcome,
        heuristic_score=int(verdict["score"]),
        signals=signals_list,
        privacy_quarantine=bool(audit_dict["privacy_quarantine"]),
        privacy_risk=str(audit_dict["privacy_risk"]),
        judge=verdict,
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        cache_read_tokens=int(cache_read_tokens),
        cache_write_tokens=int(cache_write_tokens),
        estimated_sft_tokens=est_tokens,
        tools_used=tools_used,
        tool_definitions=tool_defs,
        tech_tags=computed_tech_tags,
        messages=scrubbed_messages,
        metadata=meta,
    )


def rust_parser_env_kwargs() -> Dict[str, Any]:
    """Collect current host/env settings so Rust parsers match Python defaults 1:1."""
    host_home = (os.environ.get("HOST_HOME") or os.path.expanduser("~")).rstrip("/")
    host_user = os.environ.get("HOST_USER")
    if not host_user:
        try:
            host_user = getpass.getuser()
        except Exception:
            host_user = ""
    salt = os.environ.get("REDACT_SALT") or "sft-surrogate-salt"
    m_enabled = media_capture_enabled()
    m_root = str(default_media_root()) if m_enabled else None
    ignore_proj = os.environ.get("TRACE_IGNORE_PROJECTS", "")
    return {
        "host_home": host_home or None,
        "host_user": host_user or None,
        "salt": salt,
        "media_enabled": m_enabled,
        "media_root": m_root,
        "ignore_projects": ignore_proj,
    }


def sessions_from_rust_json(raw_json: str) -> List[NormalizedSession]:
    """Reconstruct `List[NormalizedSession]` from the Rust PyO3 JSON array."""
    rows = _json.loads(raw_json)
    if not isinstance(rows, list):
        return []
    out: List[NormalizedSession] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        out.append(NormalizedSession(**item))
    return out


def _normalize_shadow_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ephemeral fallback timestamps only if close to wall-clock now."""
    out = dict(d)
    now = datetime.now(timezone.utc)
    for k in ("started_at", "updated_at"):
        v = out.get(k)
        if isinstance(v, str):
            try:
                dt = datetime.fromisoformat(v)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if abs((now - dt).total_seconds()) < 5.0:
                    out[k] = "<NOW>"
            except Exception:
                pass
    return out


def compare_shadow_sessions(
    agent: str,
    source_key: str,
    py_sessions: List[NormalizedSession],
    rs_sessions: List[NormalizedSession],
) -> None:
    """Log a warning if Python and Rust parser outputs diverge in `shadow` mode."""
    if len(py_sessions) != len(rs_sessions):
        _rust_log.warning(
            "ATC_RUST_PARSERS shadow count diff agent=%s source=%s py=%d rs=%d",
            agent,
            source_key,
            len(py_sessions),
            len(rs_sessions),
        )
        return
    for py_s, rs_s in zip(py_sessions, rs_sessions):
        py_d = _normalize_shadow_dict(asdict(py_s))
        rs_d = _normalize_shadow_dict(asdict(rs_s))
        if py_d != rs_d:
            diff_keys = [k for k in py_d if py_d.get(k) != rs_d.get(k)]
            _rust_log.warning(
                "ATC_RUST_PARSERS shadow diff agent=%s id=%s keys=%s",
                agent,
                py_s.id,
                diff_keys,
            )


def run_rust_parser_mode(
    agent: str,
    source_key: str,
    rust_fn_name: str,
    rust_args: Tuple[Any, ...],
    rust_kwargs: Dict[str, Any],
    py_runner: Any,
) -> List[NormalizedSession]:
    """Execute a parser under `ATC_RUST_PARSERS` (`off` | `shadow` | `on`)."""
    mode = get_rust_mode("ATC_RUST_PARSERS")
    if mode == "off":
        return py_runner()
    native = get_native_module()
    rust_fn = getattr(native, rust_fn_name, None) if native is not None else None
    if rust_fn is None:
        return py_runner()
    env_kw = rust_parser_env_kwargs()
    merged_kw = {**env_kw, **rust_kwargs}
    if mode == "on":
        return sessions_from_rust_json(rust_fn(*rust_args, **merged_kw))
    # shadow mode
    py_res = py_runner()
    try:
        rs_res = sessions_from_rust_json(rust_fn(*rust_args, **merged_kw))
        compare_shadow_sessions(agent, source_key, py_res, rs_res)
    except Exception as exc:
        _rust_log.warning("ATC_RUST_PARSERS shadow error agent=%s source=%s: %s", agent, source_key, exc)
    return py_res
