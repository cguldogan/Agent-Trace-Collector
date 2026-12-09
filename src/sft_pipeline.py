"""SFT Dataset Preparation, Smart Output Budgeting, Tool-Schema Synthesis, and Validation.

Adapted from opencode-export/scripts/trace_to_sft.py (`opencode-sft/v2` portable format)
so exported `train.jsonl` and `valid.jsonl` work out of the box with `mlx_lm.lora --data`
and standard OpenAI tool-calling trainers.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .privacy import SessionPrivacyFirewall, verify_zero_leaks

PORTABLE_SCHEMA_VERSION = "opencode-sft/v2"
PORTABLE_SYSTEM_MESSAGE = (
    "You are an expert software engineering agent. Explore the repository, use tools carefully, "
    "verify your changes with tests or builds when possible, and respond concisely."
)

HTML_TAG_RE = re.compile(r"<(?:!DOCTYPE|html|head|body|script|style|svg)\b[\s\S]*?>", re.IGNORECASE)
DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=]{120,}")
SVG_BLOCK_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
BINARY_NOISE_RE = re.compile(r"[\x00-\x08\x0e-\x1f]{8,}")
IMPORTANT_LINE_RE = re.compile(
    r"(?i)(?:\berror\b|\bfail(?:ed|ure)?\b|\bexception\b|\btraceback\b|\bwarning\b|^\s*File \"|exit code)"
)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")


@dataclass
class ExportLimits:
    student_context: int = 32768

    @property
    def scale(self) -> float:
        return max(0.5, self.student_context / 32768.0)

    @property
    def standard_output_chars(self) -> int:
        return int(8000 * self.scale)

    @property
    def error_output_chars(self) -> int:
        return int(16000 * self.scale)

    @property
    def html_output_chars(self) -> int:
        return int(2000 * self.scale)

    @property
    def session_tool_token_budget(self) -> int:
        return int(self.student_context * 0.75)


def smart_truncate(text: str, budget: int, stats: Optional[Counter] = None) -> str:
    """Budgeted 30% head + important middle lines + 20% tail truncation with explicit marker."""
    if len(text) <= budget:
        return text
    if stats is not None:
        stats["outputs_truncated"] += 1
    orig_len = len(text)
    head_len = int(budget * 0.35)
    tail_len = int(budget * 0.25)
    mid_budget = max(0, budget - head_len - tail_len - 120)

    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    middle = text[head_len : len(text) - tail_len]

    picked: List[str] = []
    used = 0
    for line in middle.splitlines():
        if IMPORTANT_LINE_RE.search(line):
            s = line[:240]
            if used + len(s) + 1 > mid_budget:
                break
            picked.append(s)
            used += len(s) + 1

    mid_section = ("\n" + "\n".join(picked) + "\n") if picked else "\n"
    marker = f"\n[Truncated from {orig_len} to ~{budget} chars]\n"
    result = head + marker + mid_section + tail
    return result[: budget + 80]


def sanitize_and_cap_messages(
    messages: List[Dict[str, Any]],
    limits: ExportLimits,
    stats: Counter,
) -> int:
    """Strip data URIs / SVGs / binary noise and apply category-aware output caps.
    Returns estimated tool output tokens (chars // 4)."""
    total_tool_chars = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        if "data:" in content:
            content, n = DATA_URI_RE.subn("[DATA_URI_OMITTED]", content)
            stats["data_uris_suppressed"] += n
        if "<svg" in content.lower():
            content, n = SVG_BLOCK_RE.subn("[SVG_OMITTED]", content)
            stats["svg_blocks_removed"] += n
        if BINARY_NOISE_RE.search(content):
            content = BINARY_NOISE_RE.sub("[BINARY_BYTES_OMITTED]", content)
            stats["binary_outputs_suppressed"] += 1

        if msg.get("role") == "tool":
            if HTML_TAG_RE.search(content):
                cap = limits.html_output_chars
            elif IMPORTANT_LINE_RE.search(content[:4000]):
                cap = limits.error_output_chars
            else:
                cap = limits.standard_output_chars
            content = smart_truncate(content, cap, stats)
            total_tool_chars += len(content)

        msg["content"] = content
    return total_tool_chars // 4


def infer_json_type(val: Any) -> Dict[str, Any]:
    if isinstance(val, bool):
        return {"type": "boolean"}
    if isinstance(val, int):
        return {"type": "integer"}
    if isinstance(val, float):
        return {"type": "number"}
    if isinstance(val, list):
        return {"type": "array"}
    if isinstance(val, dict):
        return {"type": "object"}
    return {"type": "string"}


def synthesize_tool_schemas(
    messages: List[Dict[str, Any]],
    existing_definitions: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    """Return one valid OpenAI function-tool definition per used tool in messages."""
    catalog: Dict[str, Dict[str, Any]] = {}
    for item in existing_definitions or ():
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name:
            if not isinstance(params, dict) or params.get("type") != "object":
                params = {"type": "object", "properties": {}}
            catalog[name] = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or f"Execute {name} tool."),
                    "parameters": params,
                },
            }

    used_order: List[str] = []
    observed_props: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            if name not in used_order:
                used_order.append(name)
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if isinstance(args, dict):
                props = observed_props.setdefault(name, {})
                for k, v in args.items():
                    if k not in props:
                        props[k] = infer_json_type(v)

    emitted: List[Dict[str, Any]] = []
    for name in used_order:
        if name in catalog:
            emitted.append(catalog[name])
        else:
            emitted.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Invoke {name}.",
                    "parameters": {
                        "type": "object",
                        "properties": observed_props.get(name, {}),
                    },
                },
            })
    return emitted


def apply_reasoning_mode(messages: List[Dict[str, Any]], reasoning_mode: str) -> List[Dict[str, Any]]:
    """Resolve `reasoning_content` into `drop` | `inline` (<think>) | `field`."""
    resolved: List[Dict[str, Any]] = []
    for raw in messages:
        m = dict(raw)
        m.pop("is_error", None)  # strip internal helper flag before OpenAI SFT serialization
        if m.get("role") != "assistant":
            resolved.append(m)
            continue

        rc = str(m.pop("reasoning_content", "") or "").strip()
        content = str(m.get("content") or "")
        # Strip existing <think> wrapper if any so we don't double-wrap
        if rc and THINK_BLOCK_RE.search(content):
            content = THINK_BLOCK_RE.sub("", content).strip()

        if reasoning_mode == "inline" and rc:
            content = f"<think>\n{rc}\n</think>\n{content}" if content else f"<think>\n{rc}\n</think>"
        elif reasoning_mode == "field" and rc:
            m["reasoning_content"] = rc

        m["content"] = content
        # Keep assistant message only if it has content, reasoning_content, or tool_calls
        if content.strip() or m.get("tool_calls") or m.get("reasoning_content"):
            resolved.append(m)
    return resolved


def normalize_call_result_pairing(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Ensure every assistant tool_call has a matching in-order tool result (and no orphaned tool results).
    Required by strict trainers (mlx_lm / HuggingFace chat templates) and opencode-sft/v2 validation."""
    cleaned: List[Dict[str, Any]] = []
    outcomes: Dict[str, str] = {}

    # Index all tool messages by tool_call_id first
    tool_by_id: Dict[str, Dict[str, Any]] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            cid = str(m["tool_call_id"])
            if cid not in tool_by_id:
                tool_by_id[cid] = m

    emitted_results = set()
    for m in messages:
        role = m.get("role")
        if role == "tool":
            continue  # emitted right after its assistant tool_calls in exact call order
        if role == "assistant" and m.get("tool_calls"):
            valid_calls = []
            paired_tools = []
            for idx, tc in enumerate(m.get("tool_calls") or []):
                fn = dict((tc.get("function") or {}))
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                cid = str(tc.get("id") or f"call_{len(outcomes)}_{idx}")
                if cid in emitted_results:
                    cid = f"{cid}_{idx}"
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        args_str = json.dumps(parsed if isinstance(parsed, dict) else {"value": parsed}, ensure_ascii=False)
                    except Exception:
                        args_str = json.dumps({"raw": raw_args}, ensure_ascii=False)
                else:
                    args_str = "{}"

                tmsg = tool_by_id.get(str(tc.get("id") or ""))
                if tmsg is None:
                    # Unanswered trailing/aborted tool call — skip dangling call so conversation stays valid
                    continue

                valid_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
                is_err = bool(tmsg.get("is_error"))
                outcomes[cid] = "error" if is_err else "completed"
                paired_tools.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": str(tmsg.get("content") if tmsg.get("content") is not None else ""),
                })
                emitted_results.add(cid)

            am = dict(m)
            if valid_calls:
                am["tool_calls"] = valid_calls
                cleaned.append(am)
                cleaned.extend(paired_tools)
            else:
                am.pop("tool_calls", None)
                if str(am.get("content") or "").strip() or str(am.get("reasoning_content") or "").strip():
                    cleaned.append(am)
        elif role in ("system", "user", "assistant"):
            content = str(m.get("content") or "")
            if content.strip() or (role == "assistant" and str(m.get("reasoning_content") or "").strip()):
                mc = dict(m)
                mc["content"] = content
                cleaned.append(mc)

    return cleaned, outcomes


def prepare_portable_record(
    session_row: Dict[str, Any],
    reasoning_mode: str = "drop",
    student_context: int = 32768,
    system_prompt: Optional[str] = None,
    stats: Optional[Counter] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Convert one stored PostgreSQL session row into a validated `opencode-sft/v2` record.
    Returns (record_or_None, error_reasons)."""
    stats = stats if stats is not None else Counter()
    limits = ExportLimits(student_context=student_context)

    # Extra defense-in-depth scrub pass during export
    fw = SessionPrivacyFirewall(
        session_id=str(session_row.get("id") or ""),
        cwd=session_row.get("cwd"),
    )
    raw_messages = json.loads(json.dumps(session_row.get("messages") or []))
    messages, outcomes = normalize_call_result_pairing(raw_messages)
    messages = fw.scrub_messages(messages)
    messages = apply_reasoning_mode(messages, reasoning_mode)

    # Replace/inject concise portable system prompt
    sys_text = (system_prompt or PORTABLE_SYSTEM_MESSAGE).strip()
    messages = [m for m in messages if m.get("role") != "system"]
    if not any(m.get("role") == "user" for m in messages) or not any(m.get("role") == "assistant" for m in messages):
        return None, ["missing_user_or_assistant_turns"]
    messages.insert(0, {"role": "system", "content": sys_text})

    total_tool_tokens = sanitize_and_cap_messages(messages, limits, stats)
    tools = synthesize_tool_schemas(messages, session_row.get("tool_definitions") or [])

    conv_hash = hashlib.sha256(
        f"{session_row.get('agent')}:{session_row.get('raw_session_id')}".encode("utf-8")
    ).hexdigest()

    payload_chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
    payload_tokens = payload_chars // 4

    record = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "messages": messages,
        "tools": tools,
        "metadata": {
            "conversation_id": conv_hash,
            "source_kind": f"{session_row.get('agent', 'agent')}-sft",
            "agent": session_row.get("agent") or "unknown",
            "model": session_row.get("primary_model") or "unknown",
            "is_subagent": bool(session_row.get("is_subagent")),
            "message_count": len(messages),
            "tool_call_count": len(outcomes),
            "tool_success_count": sum(1 for v in outcomes.values() if v == "completed"),
            "tool_error_count": sum(1 for v in outcomes.values() if v == "error"),
            "tool_outcomes": outcomes,
            "has_verification": bool(session_row.get("has_verification")),
            "total_tool_tokens": total_tool_tokens,
            "token_estimate": {
                "method": "characters_div_4",
                "payload_tokens": payload_tokens,
                "tool_tokens": total_tool_tokens,
            },
            "labels": {
                "outcome": session_row.get("outcome") or "unknown",
                "quality_score": int(session_row.get("effective_score") or session_row.get("heuristic_score") or 3),
            },
        },
    }

    errors = validate_record(record)
    serialized = json.dumps(record, ensure_ascii=False)
    leaks = verify_zero_leaks(serialized)
    if leaks:
        errors.extend(f"privacy_leak:{lk}" for lk in leaks)

    if errors:
        return None, errors
    return record, []


def validate_record(record: Dict[str, Any]) -> List[str]:
    """Validate OpenAI tool-call pairing, JSON arguments, and 100% tool-schema coverage."""
    errors: List[str] = []
    if record.get("schema_version") != PORTABLE_SCHEMA_VERSION:
        errors.append("bad_schema_version")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return ["too_few_messages"]

    defined_tools = {
        ((t.get("function") or {}).get("name"))
        for t in (record.get("tools") or [])
        if isinstance(t, dict) and t.get("type") == "function"
    }

    pending: List[str] = []
    seen_calls = set()
    for idx, m in enumerate(messages):
        role = m.get("role")
        if role != "tool" and pending:
            errors.append(f"unclosed_tool_calls_before_msg_{idx}")
            pending.clear()
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                cid = tc.get("id")
                fn = tc.get("function") or {}
                name = fn.get("name")
                args = fn.get("arguments")
                if not cid or cid in seen_calls:
                    errors.append(f"bad_or_dup_call_id:{cid}")
                seen_calls.add(cid)
                pending.append(cid)
                if name not in defined_tools:
                    errors.append(f"missing_tool_schema:{name}")
                try:
                    parsed = json.loads(args)
                    if not isinstance(parsed, dict):
                        errors.append(f"non_object_tool_args:{cid}")
                except Exception:
                    errors.append(f"invalid_json_tool_args:{cid}")
        elif role == "tool":
            cid = m.get("tool_call_id")
            if not pending or pending[0] != cid:
                errors.append(f"out_of_order_or_orphan_tool_result:{cid}")
            else:
                pending.pop(0)

    if pending:
        errors.append("dangling_tool_calls_at_end")
    return errors


def export_sft_dataset(
    session_rows: Sequence[Dict[str, Any]],
    output_dir: Path,
    reasoning_mode: str = "drop",
    student_context: int = 32768,
    valid_ratio: float = 0.05,
    seed: int = 42,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Prepare, validate, split into train.jsonl + valid.jsonl, and write report.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    prepared: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for row in session_rows:
        rec, errs = prepare_portable_record(
            row,
            reasoning_mode=reasoning_mode,
            student_context=student_context,
            system_prompt=system_prompt,
            stats=stats,
        )
        if rec is not None:
            prepared.append(rec)
        else:
            rejected.append({"id": row.get("id"), "errors": errs})

    rng = random.Random(seed)
    shuffled = list(prepared)
    rng.shuffle(shuffled)

    if len(shuffled) <= 1 or valid_ratio <= 0:
        valid_records: List[Dict[str, Any]] = []
        train_records = shuffled
    else:
        n_valid = max(1, min(len(shuffled) - 1, round(len(shuffled) * valid_ratio)))
        valid_records = shuffled[:n_valid]
        train_records = shuffled[n_valid:]

    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"
    report_path = output_dir / "report.json"

    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with valid_path.open("w", encoding="utf-8") as fh:
        for r in valid_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    token_estimates = [r["metadata"]["token_estimate"]["payload_tokens"] for r in prepared]
    token_estimates_sorted = sorted(token_estimates)
    by_agent = Counter(r["metadata"]["agent"] for r in prepared)
    by_model = Counter(r["metadata"]["model"] for r in prepared)
    by_outcome = Counter(r["metadata"]["labels"]["outcome"] for r in prepared)

    report = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reasoning_mode": reasoning_mode,
        "student_context": student_context,
        "split_seed": seed,
        "input_sessions": len(session_rows),
        "emitted_total": len(prepared),
        "train_records": len(train_records),
        "valid_records": len(valid_records),
        "rejected_records": len(rejected),
        "rejected_details": rejected[:50],
        "by_agent": dict(by_agent.most_common()),
        "by_model": dict(by_model.most_common()),
        "by_outcome": dict(by_outcome.most_common()),
        "estimated_tokens": {
            "total": sum(token_estimates),
            "median": token_estimates_sorted[len(token_estimates_sorted) // 2] if token_estimates_sorted else 0,
            "p95": token_estimates_sorted[int(len(token_estimates_sorted) * 0.95)] if token_estimates_sorted else 0,
        },
        "transform_counts": dict(stats),
        "validation": {"errors": 0, "zero_leak_verified": True},
        "files": {
            "train": str(train_path),
            "valid": str(valid_path),
            "report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
