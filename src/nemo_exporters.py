"""Modern NVIDIA-NeMo ecosystem dataset exporters & trainer config sidecars.

Covers the 2026 NVIDIA-NeMo post-training stack without modifying the canonical
PostgreSQL archive:
- `nemo_rl_preference`: Structured multi-turn `NeMo RL` `PreferenceDataset` (`context` + ranked `completions`)
- `nemo_gym_pivot`: `NeMo Gym` + `NeMo RL` Stage-1 PivotRL (`single_step_tool_use_with_argument_comparison`)
- `nemo_gym_turn_sim`: `NeMo Gym` whole-turn simulation (`agentic_turn_simulation`)
- `atif`: Strict `ATIF-v1.7` trajectory interchange format (`NeMo Gym`, `NeMo Compass`, `eval-author`, Harbor)
- `megatron_packed`: Offline greedy first-fit-decreasing `.jsonl.packed` (`NeMo RL` `megatron_sft_packed` / `Megatron-Bridge`)
- `tool_eval`: Step-level tool-call accuracy eval (`NeMo Automodel` `make_agent_chat_eval_samples`)
- `polar_trace`: Token-first `ProRL-Agent-Server` (Polar) `Trace` records (from capture proxy or offline traces)
- `nemo_energon`: Multimodal `NeMo RL` Energon manifest (`messages` with `media_index` + `media[]`)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .privacy import verify_zero_leaks

NEMO_DATASET_FORMATS = (
    "nemo_rl_preference",
    "nemo_gym_pivot",
    "nemo_gym_turn_sim",
    "atif",
    "megatron_packed",
    "tool_eval",
    "polar_trace",
    "nemo_energon",
)

_AGENT_TO_GYM_HARNESS: Dict[str, str] = {
    "claude-code": "claude_code",
    "claude_code": "claude_code",
    "opencode": "opencode",
    "kilo": "kilo_code",
    "kilo-code": "kilo_code",
    "codex": "codex",
    "omp": "omp",
    "antigravity": "antigravity",
    "copilot-cli": "copilot_cli",
}

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")
_THINK_CONTENT_RE = re.compile(r"<think>([\s\S]*?)</think>")
_WS_RE = re.compile(r"\s+")


def _parse_args_dict(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"__unparseable_arguments__": raw_args}
    return {}


def _parse_args_str(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return json.dumps(parsed if isinstance(parsed, dict) else {"value": parsed}, ensure_ascii=False)
        except Exception:
            return json.dumps({"__unparseable_arguments__": raw_args}, ensure_ascii=False)
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, ensure_ascii=False)
    return "{}"


def _extract_reasoning_and_clean_content(msg: Dict[str, Any]) -> Tuple[str, str]:
    """Extract (reasoning_text, visible_content) from an assistant message regardless of inline vs field mode."""
    rc_parts: List[str] = []
    rc_field = str(msg.get("reasoning_content") or "").strip()
    if rc_field:
        rc_parts.append(rc_field)
    raw = str(msg.get("content") or "")
    if "<think>" in raw:
        for m in _THINK_CONTENT_RE.finditer(raw):
            part = m.group(1).strip()
            if part and part not in rc_parts:
                rc_parts.append(part)
        clean = _THINK_BLOCK_RE.sub("", raw).strip()
    else:
        clean = raw.strip()
    return "\n\n".join(rc_parts).strip(), clean


def _to_flat_responses_tools(openai_tools: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI Chat Completions `tools` (`{type: function, function: {name, ...}}`)
    into flat OpenAI Responses API / NeMo Gym `tools` (`{type: function, name, description, parameters, strict}`)."""
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for t in openai_tools or ():
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        params = fn.get("parameters")
        if not isinstance(params, dict) or params.get("type") != "object":
            params = {"type": "object", "properties": {}}
        out.append({
            "type": "function",
            "name": name,
            "description": str(fn.get("description") or f"Invoke {name}."),
            "parameters": params,
            "strict": False,
        })
    return out


def _messages_to_responses_items(
    messages: Sequence[Dict[str, Any]],
    *,
    reasoning_prefix: str = "rs",
) -> Tuple[List[Dict[str, Any]], Dict[int, Tuple[int, int]]]:
    """Convert canonical OpenAI `messages` to OpenAI Responses API items (`message`, `reasoning`,
    `function_call`, `function_call_output`) as required by NeMo Gym (`single_step_tool_use` &
    `agentic_turn_simulation`).

    Returns `(items, msg_index_to_item_span)` where `msg_index_to_item_span[i] = (lo, hi)` is the
    half-open index span inside `items` emitted by `messages[i]`."""
    items: List[Dict[str, Any]] = []
    spans: Dict[int, Tuple[int, int]] = {}
    rs_counter = 0

    for idx, m in enumerate(messages):
        lo = len(items)
        role = m.get("role")
        if role in ("system", "user"):
            content = m.get("content")
            items.append({
                "type": "message",
                "role": role,
                "content": str(content if content is not None else ""),
            })
        elif role == "assistant":
            rc, clean = _extract_reasoning_and_clean_content(m)
            if rc:
                rs_counter += 1
                # NeMo Gym requires reasoning text inside `summary: [{"type": "summary_text", "text": ...}]`,
                # never `content` or `encrypted_content`.
                items.append({
                    "type": "reasoning",
                    "id": f"{reasoning_prefix}_{rs_counter}",
                    "summary": [{"type": "summary_text", "text": rc}],
                })
            if clean:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": clean,
                })
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                items.append({
                    "type": "function_call",
                    "call_id": str(tc.get("id") or f"call_{idx}"),
                    "name": name,
                    "arguments": _parse_args_str(fn.get("arguments", "{}")),
                })
        elif role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(m.get("tool_call_id") or ""),
                "output": str(m.get("content") if m.get("content") is not None else ""),
            })
        spans[idx] = (lo, len(items))

    return items, spans


def _normalize_assistant_msg_for_rl_pref(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean OpenAI assistant message dict preserving tool_calls & reasoning_content."""
    out: Dict[str, Any] = {"role": "assistant", "content": str(msg.get("content") or "")}
    if msg.get("reasoning_content"):
        out["reasoning_content"] = str(msg["reasoning_content"])
    if msg.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": str(tc.get("id") or ""),
                "type": "function",
                "function": {
                    "name": str((tc.get("function") or {}).get("name") or ""),
                    "arguments": _parse_args_str((tc.get("function") or {}).get("arguments", "{}")),
                },
            }
            for tc in (msg.get("tool_calls") or [])
        ]
    return out


# ---------------------------------------------------------------------------
# 1. NeMo RL Native PreferenceDataset (`nemo_rl_preference`)
# ---------------------------------------------------------------------------
def extract_nemo_rl_preference_records(
    sft_records_with_rows: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    negative_rows: Sequence[Dict[str, Any]] = (),
    *,
    is_tool_call_failed_fn: Any,
    estimate_messages_tokens_fn: Any,
    prepare_record_fn: Optional[Any] = None,
    prepare_kwargs: Optional[Dict[str, Any]] = None,
    stats: Optional[Counter] = None,
    skip_leak_check: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build structured multi-turn `NeMo RL` `PreferenceDataset` records:
    `{"context": [...messages], "completions": [{"rank": 0, "completion": [...]}, {"rank": 1, "completion": [...]}], "tools": [...], "task_name": ...}`.

    Mines authentic pairs from:
    1. In-trajectory error -> recovery (`error_recovery`)
    2. Explicit user-correction recovery (`user_correction`, when `corrected_turns` metadata is present)
    3. Cross-session retried-prompt contrast (`retried_prompt_contrast`, >=4★ vs <=2★)
    """
    stats = stats if stats is not None else Counter()
    records: List[Dict[str, Any]] = []
    rejected_log: List[Dict[str, Any]] = []
    seen_sigs: set = set()
    prep_kw = dict(prepare_kwargs or {})

    def _emit_pair(
        context_msgs: List[Dict[str, Any]],
        chosen_msg: Dict[str, Any],
        rejected_msg: Dict[str, Any],
        tools: List[Dict[str, Any]],
        meta_base: Dict[str, Any],
        pair_source: str,
        row_id: Any,
    ) -> None:
        if not context_msgs or not any(m.get("role") == "user" for m in context_msgs):
            return
        c_norm = _normalize_assistant_msg_for_rl_pref(chosen_msg)
        r_norm = _normalize_assistant_msg_for_rl_pref(rejected_msg)
        c_ser = json.dumps(c_norm, sort_keys=True, ensure_ascii=False)
        r_ser = json.dumps(r_norm, sort_keys=True, ensure_ascii=False)
        if c_ser == r_ser:
            return
        ctx_key = json.dumps(context_msgs[-2:], sort_keys=True, ensure_ascii=False)[:400]
        sig = hashlib.sha1(f"{ctx_key}|{c_ser[:300]}|{r_ser[:300]}".encode("utf-8")).hexdigest()
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)

        ptoks = estimate_messages_tokens_fn([*context_msgs, c_norm, r_norm], tools)
        rec = {
            "context": context_msgs,
            "completions": [
                {"rank": 0, "completion": [c_norm]},
                {"rank": 1, "completion": [r_norm]},
            ],
            "tools": tools,
            "task_name": f"agent_trace_collector/{meta_base.get('agent', 'agent')}",
            "metadata": {
                "conversation_id": meta_base.get("conversation_id"),
                "dataset_format": "nemo_rl_preference",
                "pair_source": pair_source,
                "agent": meta_base.get("agent") or "unknown",
                "project": meta_base.get("project") or "",
                "model": meta_base.get("model") or "unknown",
                "has_verification": bool(meta_base.get("has_verification")),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels") or {},
            },
        }
        if not skip_leak_check:
            leaks = verify_zero_leaks(json.dumps(rec, ensure_ascii=False))
            if leaks:
                rejected_log.append({"id": row_id, "errors": [f"privacy_leak:{lk}" for lk in leaks]})
                return
        stats[f"nemo_rl_pref_{pair_source}"] += 1
        records.append(rec)

    # 1 & 2. In-trajectory error_recovery + user_correction pairs
    for sft_rec, row in sft_records_with_rows:
        msgs = sft_rec.get("messages") or []
        tools = sft_rec.get("tools") or []
        meta_base = sft_rec.get("metadata") or {}
        outcomes = meta_base.get("tool_outcomes") or {}
        tool_content_by_id = {
            str(m.get("tool_call_id")): str(m.get("content") or "")
            for m in msgs
            if m.get("role") == "tool" and m.get("tool_call_id")
        }
        assistant_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]

        # Source 1: error_recovery
        for pos, a_idx in enumerate(assistant_indices):
            bad_msg = msgs[a_idx]
            tcs = bad_msg.get("tool_calls") or []
            if not tcs:
                continue
            step_failed = any(
                is_tool_call_failed_fn(
                    str(((tc.get("function") or {}).get("name")) or ""),
                    str(tc.get("id") or ""),
                    outcomes,
                    tool_content_by_id.get(str(tc.get("id") or ""), ""),
                )
                for tc in tcs
            )
            if not step_failed:
                continue

            good_msg: Optional[Dict[str, Any]] = None
            for next_a_idx in assistant_indices[pos + 1 : pos + 5]:
                if any(m.get("role") == "user" for m in msgs[a_idx + 1 : next_a_idx]):
                    break
                cand = msgs[next_a_idx]
                cand_tcs = cand.get("tool_calls") or []
                if cand_tcs:
                    cand_failed = any(
                        is_tool_call_failed_fn(
                            str(((tc.get("function") or {}).get("name")) or ""),
                            str(tc.get("id") or ""),
                            outcomes,
                            tool_content_by_id.get(str(tc.get("id") or ""), ""),
                        )
                        for tc in cand_tcs
                    )
                    if not cand_failed:
                        good_msg = cand
                        break
                elif len(str(cand.get("content") or "").strip()) >= 40:
                    good_msg = cand
                    break
            if good_msg is not None:
                _emit_pair(list(msgs[:a_idx]), good_msg, bad_msg, tools, meta_base, "error_recovery", row.get("id"))

        # Source 2: explicit user_correction (from Phase 3 signals / judge)
        row_signals_detail = ((row.get("judge") or {}).get("_signals_detail")) if isinstance(row.get("judge"), dict) else None
        corr_turns = (row_signals_detail or {}).get("corrected_turns") if isinstance(row_signals_detail, dict) else None
        if not corr_turns and isinstance(row.get("metadata"), dict):
            corr_turns = row["metadata"].get("corrected_turns")
        for ct in corr_turns or ():
            if not isinstance(ct, dict):
                continue
            rej_i = ct.get("rejected_assistant_idx")
            rec_i = ct.get("recovery_assistant_idx")
            if (
                isinstance(rej_i, int)
                and isinstance(rec_i, int)
                and 0 < rej_i < len(msgs)
                and 0 < rec_i < len(msgs)
                and msgs[rej_i].get("role") == "assistant"
                and msgs[rec_i].get("role") == "assistant"
            ):
                _emit_pair(list(msgs[:rej_i]), msgs[rec_i], msgs[rej_i], tools, meta_base, "user_correction", row.get("id"))

    # 3. Cross-session retried_prompt_contrast
    if negative_rows and callable(prepare_record_fn):
        high_by_prompt: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], int]] = {}
        for sft_rec, _row in sft_records_with_rows:
            msgs = sft_rec.get("messages") or []
            q_score = int((((sft_rec.get("metadata") or {}).get("labels") or {}).get("quality_score")) or 0)
            if q_score < 4:
                continue
            first_u_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "user" and len(str(m.get("content") or "").strip()) >= 20), None)
            if first_u_idx is None:
                continue
            first_a = next((m for m in msgs[first_u_idx + 1 :] if m.get("role") == "assistant"), None)
            if not first_a:
                continue
            norm_key = _WS_RE.sub(" ", str(msgs[first_u_idx].get("content") or "").lower()).strip()[:240]
            if norm_key not in high_by_prompt or q_score > high_by_prompt[norm_key][3]:
                high_by_prompt[norm_key] = (sft_rec, list(msgs[: first_u_idx + 1]), first_a, q_score)

        for neg_row in negative_rows:
            neg_score = int(neg_row.get("effective_score") or neg_row.get("heuristic_score") or 3)
            if neg_score > 2:
                continue
            neg_sft, _errs = prepare_record_fn(neg_row, **prep_kw)
            if not neg_sft:
                continue
            n_msgs = neg_sft.get("messages") or []
            first_u_idx = next((i for i, m in enumerate(n_msgs) if m.get("role") == "user" and len(str(m.get("content") or "").strip()) >= 20), None)
            if first_u_idx is None:
                continue
            norm_key = _WS_RE.sub(" ", str(n_msgs[first_u_idx].get("content") or "").lower()).strip()[:240]
            if norm_key not in high_by_prompt:
                continue
            pos_rec, pos_ctx, chosen_a, _pos_score = high_by_prompt[norm_key]
            rej_a = next((m for m in n_msgs[first_u_idx + 1 :] if m.get("role") == "assistant"), None)
            if rej_a is not None:
                _emit_pair(
                    pos_ctx,
                    chosen_a,
                    rej_a,
                    pos_rec.get("tools") or [],
                    pos_rec.get("metadata") or {},
                    "retried_prompt_contrast",
                    neg_row.get("id"),
                )

    return records, rejected_log


# ---------------------------------------------------------------------------
# 2. NeMo Gym PivotRL Single-Step Tool-Use (`nemo_gym_pivot`)
# ---------------------------------------------------------------------------
def extract_nemo_gym_pivot_records(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    *,
    is_tool_call_failed_fn: Any,
    estimate_text_tokens_fn: Any,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Expand a curated multi-turn trajectory into sandbox-free PivotRL single-step decision rows
    matching `NVIDIA-NeMo/Gym/resources_servers/single_step_tool_use_with_argument_comparison/task_data.py`.

    Each clean assistant decision step becomes a row with:
    - `responses_create_params`: `{"input": [...Responses items], "tools": [...flat tools]}`
    - `expected_action`: `message` | `function_call` | `function_call_batch` (parallel calls)
    """
    msgs = sft_rec.get("messages") or []
    meta_base = sft_rec.get("metadata") or {}
    outcomes = meta_base.get("tool_outcomes") or {}
    flat_tools = _to_flat_responses_tools(sft_rec.get("tools") or [])
    tool_content_by_id = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in msgs
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    conv_id = str(meta_base.get("conversation_id") or "")
    out: List[Dict[str, Any]] = []
    step_num = 0

    for idx, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        if not any(pm.get("role") == "user" for pm in msgs[:idx]):
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            # Only teach clean/valid actions in PivotRL (skip errored tool calls)
            if any(
                is_tool_call_failed_fn(
                    str(((tc.get("function") or {}).get("name")) or ""),
                    str(tc.get("id") or ""),
                    outcomes,
                    tool_content_by_id.get(str(tc.get("id") or ""), ""),
                )
                for tc in tcs
            ):
                if stats is not None:
                    stats["pivot_errored_steps_skipped"] += 1
                continue
            call_actions = [
                {
                    "type": "function_call",
                    "name": str((tc.get("function") or {}).get("name") or ""),
                    "arguments": _parse_args_str((tc.get("function") or {}).get("arguments", "{}")),
                }
                for tc in tcs
                if (tc.get("function") or {}).get("name")
            ]
            if not call_actions:
                continue
            if len(call_actions) == 1:
                expected_action: Dict[str, Any] = call_actions[0]
            else:
                expected_action = {"type": "function_call_batch", "calls": call_actions}
        else:
            _rc, clean = _extract_reasoning_and_clean_content(m)
            if len(clean) < 12:
                continue
            expected_action = {"type": "message", "content": clean}

        prefix_items, _ = _messages_to_responses_items(msgs[:idx])
        if not prefix_items:
            continue
        step_num += 1
        rcp = {"input": prefix_items, "tools": flat_tools}
        ptoks = estimate_text_tokens_fn(json.dumps(rcp, ensure_ascii=False)) + estimate_text_tokens_fn(
            json.dumps(expected_action, ensure_ascii=False)
        )
        out.append({
            "responses_create_params": rcp,
            "expected_action": expected_action,
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": f"{conv_id}:p{step_num}",
                "step_index": step_num,
                "dataset_format": "nemo_gym_pivot",
                "agent": meta_base.get("agent") or "unknown",
                "project": meta_base.get("project") or "",
                "model": meta_base.get("model") or "unknown",
                "has_verification": bool(meta_base.get("has_verification")),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels") or {},
            },
        })
        if stats is not None:
            stats[f"pivot_{expected_action['type']}_emitted"] += 1

    return out


# ---------------------------------------------------------------------------
# 3. NeMo Gym Whole-Turn Simulation (`nemo_gym_turn_sim`)
# ---------------------------------------------------------------------------
def extract_nemo_gym_turn_sim_records(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    *,
    estimate_text_tokens_fn: Any,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Build `NeMo Gym` `agentic_turn_simulation` rows (one row per substantive user request
    followed by a complete recorded assistant reply) matching `resources_servers/agentic_turn_simulation/docs/data.md`."""
    msgs = sft_rec.get("messages") or []
    meta_base = sft_rec.get("metadata") or {}
    row_meta = session_row.get("metadata") if isinstance(session_row.get("metadata"), dict) else {}
    flat_tools = _to_flat_responses_tools(sft_rec.get("tools") or [])
    agent_raw = str(meta_base.get("agent") or session_row.get("agent") or "generic").lower()
    harness = _AGENT_TO_GYM_HARNESS.get(agent_raw, "generic")
    harness_version = str(row_meta.get("harness_version") or "").strip() or None
    record_kind = "subagent" if bool(meta_base.get("is_subagent")) else "interactive"
    conv_id = str(meta_base.get("conversation_id") or "")
    task_type = str(session_row.get("task_type") or (session_row.get("judge") or {}).get("task_type") or "")

    # Optional user-correction mapping: correction_user_idx -> rejected_assistant_idx
    corr_map: Dict[int, int] = {}
    judge_obj = session_row.get("judge") if isinstance(session_row.get("judge"), dict) else {}
    sig_detail = judge_obj.get("_signals_detail") if isinstance(judge_obj.get("_signals_detail"), dict) else {}
    for ct in (sig_detail.get("corrected_turns") or row_meta.get("corrected_turns") or ()):
        if isinstance(ct, dict) and isinstance(ct.get("correction_user_idx"), int) and isinstance(ct.get("rejected_assistant_idx"), int):
            corr_map[ct["correction_user_idx"]] = ct["rejected_assistant_idx"]

    user_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    out: List[Dict[str, Any]] = []
    turn_num = 0

    for u_pos, u_idx in enumerate(user_indices):
        u_text = str(msgs[u_idx].get("content") or "").strip()
        if len(u_text) < 8:
            continue
        next_u_idx = user_indices[u_pos + 1] if (u_pos + 1) < len(user_indices) else len(msgs)
        reply_slice = msgs[u_idx + 1 : next_u_idx]
        if not reply_slice:
            continue
        # `complete_reference_turn` rule: reply must end on an assistant message with visible text
        last_reply = reply_slice[-1]
        if last_reply.get("role") != "assistant":
            continue
        _rc, last_clean = _extract_reasoning_and_clean_content(last_reply)
        if not last_clean:
            continue

        input_items, msg_spans = _messages_to_responses_items(msgs[: u_idx + 1])
        ref_turn_items, _ = _messages_to_responses_items(reply_slice, reasoning_prefix="rs_ref")
        if not input_items or not ref_turn_items:
            continue

        turn_num += 1
        row_id = f"{conv_id}:t{turn_num}"
        vmeta: Dict[str, Any] = {
            "harness": harness,
            "record_kind": record_kind,
            "session_id": conv_id,
            "row_id": row_id,
            "reference_turn": ref_turn_items,
        }
        if harness_version:
            vmeta["harness_version"] = harness_version
        if task_type:
            vmeta["categories"] = [task_type]
        if u_idx in corr_map and corr_map[u_idx] in msg_spans:
            lo, hi = msg_spans[corr_map[u_idx]]
            if hi > lo:
                vmeta["corrected_turn_item_range"] = {"steerability": [lo, hi]}

        rcp = {"input": input_items, "tools": flat_tools}
        ptoks = estimate_text_tokens_fn(json.dumps(rcp, ensure_ascii=False)) + estimate_text_tokens_fn(
            json.dumps(ref_turn_items, ensure_ascii=False)
        )
        out.append({
            "responses_create_params": rcp,
            "verifier_metadata": vmeta,
            "agent_ref": {
                "type": "responses_api_agents",
                "name": "agentic_turn_simulation_agent",
            },
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": row_id,
                "dataset_format": "nemo_gym_turn_sim",
                "agent": meta_base.get("agent") or "unknown",
                "project": meta_base.get("project") or "",
                "model": meta_base.get("model") or "unknown",
                "has_verification": bool(meta_base.get("has_verification")),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels") or {},
            },
        })
        if stats is not None:
            stats["turn_sim_rows_emitted"] += 1

    return out


# ---------------------------------------------------------------------------
# 4. Strict ATIF-v1.7 Trajectory Export (`atif`)
# ---------------------------------------------------------------------------
def build_atif_v1_7_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    *,
    estimate_text_tokens_fn: Any,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build a strict `ATIF-v1.7` trajectory record matching `NVIDIA-NeMo/Gym/nemo_gym/trajectory/atif_v1_7.py`
    and `NVIDIA-NeMo/nemo-compass/docs/sources/files.md` (`ConfigDict(extra='forbid', strict=True)`).

    Note: Collector metadata is placed in ATIF's official `extra` extension field (never top-level `metadata`)
    so strict Pydantic validators in Gym and Compass accept every line without error."""
    msgs = sft_rec.get("messages") or []
    meta_base = sft_rec.get("metadata") or {}
    row_meta = session_row.get("metadata") if isinstance(session_row.get("metadata"), dict) else {}
    outcomes = meta_base.get("tool_outcomes") or {}
    conv_id = str(meta_base.get("conversation_id") or "")
    agent_name = str(meta_base.get("agent") or session_row.get("agent") or "unknown")
    agent_version = str(row_meta.get("harness_version") or "unknown")
    model_name = str(meta_base.get("model") or session_row.get("primary_model") or "unknown")

    turn_metrics_list = row_meta.get("turn_metrics") if isinstance(row_meta.get("turn_metrics"), list) else []
    token_capture_calls = (
        (row_meta.get("token_capture") or {}).get("calls")
        if isinstance(row_meta.get("token_capture"), dict)
        else None
    )

    # Index tool results by tool_call_id so observations attach directly to the owning agent step
    tool_msg_by_id: Dict[str, Dict[str, Any]] = {}
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            tool_msg_by_id[str(m["tool_call_id"])] = m

    steps: List[Dict[str, Any]] = []
    asst_turn_counter = 0

    for m in msgs:
        role = m.get("role")
        if role == "tool":
            continue  # attached onto its owning `agent` step as `observation.results`
        step_id = len(steps) + 1
        if role == "system":
            steps.append({
                "step_id": step_id,
                "source": "system",
                "message": str(m.get("content") or ""),
            })
        elif role == "user":
            u_step: Dict[str, Any] = {
                "step_id": step_id,
                "source": "user",
                "message": str(m.get("content") or ""),
            }
            if isinstance(m.get("timestamp"), str) and m["timestamp"].strip():
                u_step["timestamp"] = m["timestamp"].strip()
            steps.append(u_step)
        elif role == "assistant":
            rc, clean = _extract_reasoning_and_clean_content(m)
            a_step: Dict[str, Any] = {
                "step_id": step_id,
                "source": "agent",
                "message": clean,
                "model_name": model_name,
            }
            if isinstance(m.get("timestamp"), str) and m["timestamp"].strip():
                a_step["timestamp"] = m["timestamp"].strip()
            if rc:
                a_step["reasoning_content"] = rc

            raw_tcs = m.get("tool_calls") or []
            if raw_tcs:
                atif_tcs: List[Dict[str, Any]] = []
                obs_results: List[Dict[str, Any]] = []
                for tc in raw_tcs:
                    cid = str(tc.get("id") or f"call_{step_id}")
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "").strip()
                    if not fname:
                        continue
                    atif_tcs.append({
                        "tool_call_id": cid,
                        "function_name": fname,
                        "arguments": _parse_args_dict(fn.get("arguments", "{}")),
                    })
                    if cid in tool_msg_by_id:
                        tmsg = tool_msg_by_id[cid]
                        is_err = outcomes.get(cid) == "error" or bool(tmsg.get("is_error"))
                        obs_item: Dict[str, Any] = {
                            "source_call_id": cid,
                            "content": str(tmsg.get("content") or ""),
                        }
                        if is_err:
                            obs_item["extra"] = {"is_error": True}
                        obs_results.append(obs_item)
                if atif_tcs:
                    a_step["tool_calls"] = atif_tcs
                if obs_results:
                    a_step["observation"] = {"results": obs_results}

            # Attach per-step token/cache metrics (and token IDs/logprobs from Phase 4 proxy when captured)
            step_metrics: Dict[str, Any] = {}
            if asst_turn_counter < len(turn_metrics_list) and isinstance(turn_metrics_list[asst_turn_counter], dict):
                tm = turn_metrics_list[asst_turn_counter]
                if isinstance(tm.get("input_tokens"), int) and tm["input_tokens"] >= 0:
                    step_metrics["prompt_tokens"] = tm["input_tokens"]
                if isinstance(tm.get("output_tokens"), int) and tm["output_tokens"] >= 0:
                    step_metrics["completion_tokens"] = tm["output_tokens"]
                if isinstance(tm.get("cache_read_tokens"), int) and tm["cache_read_tokens"] >= 0:
                    step_metrics["cached_tokens"] = tm["cache_read_tokens"]
                if isinstance(tm.get("timestamp"), str) and tm["timestamp"].strip() and "timestamp" not in a_step:
                    a_step["timestamp"] = tm["timestamp"].strip()
            if isinstance(token_capture_calls, list) and asst_turn_counter < len(token_capture_calls):
                tc_cap = token_capture_calls[asst_turn_counter]
                if isinstance(tc_cap, dict):
                    if isinstance(tc_cap.get("prompt_token_ids"), list):
                        step_metrics["prompt_token_ids"] = [int(x) for x in tc_cap["prompt_token_ids"]]
                    if isinstance(tc_cap.get("completion_token_ids"), list):
                        step_metrics["completion_token_ids"] = [int(x) for x in tc_cap["completion_token_ids"]]
                    if isinstance(tc_cap.get("logprobs"), list):
                        step_metrics["logprobs"] = [float(x) for x in tc_cap["logprobs"]]
            if step_metrics:
                a_step["metrics"] = step_metrics

            steps.append(a_step)
            asst_turn_counter += 1

    if not steps:
        return None, ["no_atif_steps"]

    final_metrics: Dict[str, Any] = {"total_steps": len(steps)}
    if isinstance(session_row.get("input_tokens"), int) and session_row["input_tokens"] >= 0:
        final_metrics["total_prompt_tokens"] = int(session_row["input_tokens"])
    if isinstance(session_row.get("output_tokens"), int) and session_row["output_tokens"] >= 0:
        final_metrics["total_completion_tokens"] = int(session_row["output_tokens"])
    if isinstance(session_row.get("cache_read_tokens"), int) and session_row["cache_read_tokens"] >= 0:
        final_metrics["total_cached_tokens"] = int(session_row["cache_read_tokens"])
    if isinstance(session_row.get("estimated_cost_usd"), (int, float)) and float(session_row["estimated_cost_usd"]) >= 0:
        final_metrics["total_cost_usd"] = round(float(session_row["estimated_cost_usd"]), 6)

    atif_agent: Dict[str, Any] = {
        "name": agent_name,
        "version": agent_version,
        "model_name": model_name,
    }
    if sft_rec.get("tools"):
        atif_agent["tool_definitions"] = sft_rec["tools"]

    payload_tokens = estimate_text_tokens_fn(json.dumps(steps, ensure_ascii=False))
    extra_meta = dict(meta_base)
    extra_meta["dataset_format"] = "atif"
    extra_meta["token_estimate"] = {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}

    atif_doc: Dict[str, Any] = {
        "schema_version": "ATIF-v1.7",
        "session_id": conv_id,
        "trajectory_id": f"atif-{conv_id[:16]}",
        "agent": atif_agent,
        "steps": steps,
        "final_metrics": final_metrics,
        "extra": extra_meta,
    }
    return atif_doc, []


# ---------------------------------------------------------------------------
# 5. Megatron-LM Offline-Packed SFT (`megatron_packed`)
# ---------------------------------------------------------------------------
def pack_records_for_megatron_sft(
    sft_records: Sequence[Dict[str, Any]],
    *,
    max_seq_length: int,
    estimate_messages_tokens_fn: Any,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Greedy first-fit-decreasing offline sequence packer matching `NeMo RL` `megatron_sft_packed`
    (`RL/docs/guides/sft.md#megatron-lm-offline-packed-datasets`).

    Each output row packs one or more text-only conversations (each starting with `role == 'system'`
    and ending with `role == 'assistant'`) into a single `messages` array <= `max_seq_length` tokens."""
    items: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any]]] = []
    for rec in sft_records:
        raw_msgs = rec.get("messages") or []
        if len(raw_msgs) < 3 or raw_msgs[0].get("role") != "system" or raw_msgs[-1].get("role") != "assistant":
            continue
        # Megatron offline-packed path is text-only: stringify any tool_calls onto assistant content cleanly
        text_msgs: List[Dict[str, str]] = []
        for m in raw_msgs:
            role = str(m.get("role") or "")
            content = str(m.get("content") or "")
            if role == "assistant":
                parts: List[str] = []
                rc = str(m.get("reasoning_content") or "").strip()
                if rc and "<think>" not in content:
                    parts.append(f"<think>\n{rc}\n</think>")
                if content.strip():
                    parts.append(content)
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    call_obj = {"name": fn.get("name") or "", "arguments": _parse_args_dict(fn.get("arguments", "{}"))}
                    parts.append(f"<tool_call>\n{json.dumps(call_obj, ensure_ascii=False)}\n</tool_call>")
                text_msgs.append({"role": "assistant", "content": "\n".join(parts).strip()})
            elif role == "tool":
                text_msgs.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
            elif role in ("system", "user"):
                text_msgs.append({"role": role, "content": content})
        if len(text_msgs) < 3 or text_msgs[0]["role"] != "system" or text_msgs[-1]["role"] != "assistant":
            continue
        toks = estimate_messages_tokens_fn(text_msgs, ())
        if toks > max_seq_length:
            continue
        items.append((toks, text_msgs, rec.get("metadata") or {}))

    # First-fit decreasing bin packing
    items.sort(key=lambda x: x[0], reverse=True)
    bins: List[Dict[str, Any]] = []
    for toks, text_msgs, meta in items:
        placed = False
        for b in bins:
            if b["tokens"] + toks <= max_seq_length:
                b["messages"].extend(text_msgs)
                b["tokens"] += toks
                b["source_count"] += 1
                b["source_ids"].append(str(meta.get("conversation_id") or ""))
                placed = True
                break
        if not placed:
            bins.append({
                "messages": list(text_msgs),
                "tokens": toks,
                "source_count": 1,
                "source_ids": [str(meta.get("conversation_id") or "")],
                "agent": meta.get("agent") or "mixed",
                "project": meta.get("project") or "",
                "model": meta.get("model") or "unknown",
                "labels": meta.get("labels") or {},
            })

    packed_out: List[Dict[str, Any]] = []
    for idx, b in enumerate(bins):
        pack_id = hashlib.sha256(f"pack:{idx}:{','.join(b['source_ids'][:8])}".encode("utf-8")).hexdigest()[:24]
        packed_out.append({
            "messages": b["messages"],
            "metadata": {
                "conversation_id": pack_id,
                "dataset_format": "megatron_packed",
                "packed_conversations": b["source_count"],
                "source_conversation_ids": b["source_ids"],
                "agent": b["agent"],
                "project": b["project"],
                "model": b["model"],
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": b["tokens"], "tool_tokens": 0},
                "labels": b["labels"],
            },
        })
    if stats is not None:
        stats["megatron_packed_bins"] += len(packed_out)
        stats["megatron_packed_conversations"] += sum(b["source_count"] for b in bins)
    return packed_out


# ---------------------------------------------------------------------------
# 6. NeMo Automodel Step-Level Tool-Call Eval (`tool_eval`)
# ---------------------------------------------------------------------------
def extract_tool_eval_samples(
    sft_rec: Dict[str, Any],
    *,
    is_tool_call_failed_fn: Any,
    estimate_messages_tokens_fn: Any,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Expand a trajectory into step-level tool-call evaluation samples matching
    `NVIDIA-NeMo/Automodel/nemo_automodel/components/datasets/llm/agent_chat.py:_extract_eval_samples_from_example`."""
    msgs = sft_rec.get("messages") or []
    tools = sft_rec.get("tools") or []
    meta_base = sft_rec.get("metadata") or {}
    outcomes = meta_base.get("tool_outcomes") or {}
    conv_id = str(meta_base.get("conversation_id") or "")
    tool_content_by_id = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in msgs
        if m.get("role") == "tool" and m.get("tool_call_id")
    }

    samples: List[Dict[str, Any]] = []
    turn_idx = 0
    for idx, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if not tcs:
            continue
        # Only benchmark against valid/clean ground-truth tool calls
        if any(
            is_tool_call_failed_fn(
                str(((tc.get("function") or {}).get("name")) or ""),
                str(tc.get("id") or ""),
                outcomes,
                tool_content_by_id.get(str(tc.get("id") or ""), ""),
            )
            for tc in tcs
        ):
            continue
        gt_calls = [
            {
                "name": str((tc.get("function") or {}).get("name") or ""),
                "arguments": _parse_args_dict((tc.get("function") or {}).get("arguments", "{}")),
            }
            for tc in tcs
            if (tc.get("function") or {}).get("name")
        ]
        if not gt_calls:
            continue
        prompt_msgs = list(msgs[:idx])
        ptoks = estimate_messages_tokens_fn(prompt_msgs, tools)
        samples.append({
            "prompt_messages": prompt_msgs,
            "tools": tools,
            "gt_tool_calls": gt_calls,
            "example_id": conv_id,
            "turn_index": turn_idx,
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": f"{conv_id}:eval{turn_idx}",
                "dataset_format": "tool_eval",
                "agent": meta_base.get("agent") or "unknown",
                "project": meta_base.get("project") or "",
                "model": meta_base.get("model") or "unknown",
                "has_verification": bool(meta_base.get("has_verification")),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels") or {},
            },
        })
        turn_idx += 1
        if stats is not None:
            stats["tool_eval_samples_emitted"] += 1

    return samples


# ---------------------------------------------------------------------------
# 7. ProRL-Agent-Server (Polar) Token-First Trace (`polar_trace`)
# ---------------------------------------------------------------------------
def build_polar_trace_records(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build `ProRL-Agent-Server` (Polar) `Trace` records (`prompt_ids`, `response_ids`, `loss_mask`,
    `response_logprobs`, `prompt_messages`, `response_messages`, `tools`, `finish_reason`, `engine_data`, `reward`).

    Uses real token-first capture arrays from `metadata.token_capture.traces` when recorded by the
    local Capture Proxy (`src/proxy.py`); otherwise emits message-level trace rows with scalar reward."""
    meta_base = sft_rec.get("metadata") or {}
    row_meta = session_row.get("metadata") if isinstance(session_row.get("metadata"), dict) else {}
    q_score = int(((meta_base.get("labels") or {}).get("quality_score")) or 3)
    has_verif = bool(meta_base.get("has_verification"))
    reward = 1.0 if (has_verif and q_score >= 4) else round((q_score - 1) / 4.0, 2)
    conv_id = str(meta_base.get("conversation_id") or "")

    tc = row_meta.get("token_capture") if isinstance(row_meta.get("token_capture"), dict) else {}
    captured_traces = tc.get("traces") if isinstance(tc.get("traces"), list) else []

    if captured_traces:
        out: List[Dict[str, Any]] = []
        for idx, tr in enumerate(captured_traces):
            if not isinstance(tr, dict):
                continue
            resp_ids = list(tr.get("response_ids") or [])
            loss_mask = list(tr.get("loss_mask") or [1] * len(resp_ids))
            resp_lps = list(tr.get("response_logprobs") or [0.0] * len(resp_ids))
            out.append({
                "prompt_ids": list(tr.get("prompt_ids") or []),
                "response_ids": resp_ids,
                "loss_mask": loss_mask,
                "response_logprobs": resp_lps,
                "prompt_messages": tr.get("prompt_messages") or [],
                "response_messages": tr.get("response_messages") or [],
                "tools": tr.get("tools") or sft_rec.get("tools") or [],
                "finish_reason": str(tr.get("finish_reason") or "stop"),
                "engine_data": tr.get("engine_data") or {},
                "reward": reward,
                "metadata": {
                    "parent_conversation_id": conv_id,
                    "conversation_id": f"{conv_id}:tr{idx}",
                    "dataset_format": "polar_trace",
                    "has_token_ids": bool(tr.get("prompt_ids") or resp_ids),
                    "agent": meta_base.get("agent") or "unknown",
                    "project": meta_base.get("project") or "",
                    "model": meta_base.get("model") or "unknown",
                    "token_estimate": {
                        "method": "exact_token_ids" if resp_ids else "bpe_calibrated_v2",
                        "payload_tokens": len(tr.get("prompt_ids") or []) + len(resp_ids) or int(((meta_base.get("token_estimate") or {}).get("payload_tokens")) or 0),
                        "tool_tokens": 0,
                    },
                    "labels": meta_base.get("labels") or {},
                },
            })
        if out:
            return out

    msgs = sft_rec.get("messages") or []
    first_asst = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
    return [{
        "prompt_ids": [],
        "response_ids": [],
        "loss_mask": [],
        "response_logprobs": [],
        "prompt_messages": list(msgs[:first_asst]),
        "response_messages": list(msgs[first_asst:]),
        "tools": sft_rec.get("tools") or [],
        "finish_reason": "stop",
        "engine_data": {},
        "reward": reward,
        "metadata": {
            "parent_conversation_id": conv_id,
            "conversation_id": conv_id,
            "dataset_format": "polar_trace",
            "has_token_ids": False,
            "agent": meta_base.get("agent") or "unknown",
            "project": meta_base.get("project") or "",
            "model": meta_base.get("model") or "unknown",
            "token_estimate": meta_base.get("token_estimate") or {"method": "bpe_calibrated_v2", "payload_tokens": 0, "tool_tokens": 0},
            "labels": meta_base.get("labels") or {},
        },
    }]


# ---------------------------------------------------------------------------
# 8. Auto-Generated NVIDIA-NeMo Trainer Config Sidecars
# ---------------------------------------------------------------------------
def write_nemo_config_sidecars(
    dataset_format: str,
    output_dir: Path,
    *,
    student_context: int = 32768,
    has_valid: bool = False,
    reasoning_mode: str = "field",
) -> Dict[str, str]:
    """Write ready-to-run NVIDIA-NeMo YAML / CLI config sidecars alongside exported JSONL splits.
    Returns a mapping of `{file_key: abs_path_str}` to merge into `report["files"]`."""
    emitted: Dict[str, str] = {}
    ds_name = output_dir.name
    train_ref = f"./data/{ds_name}/train.jsonl"
    valid_ref = f"./data/{ds_name}/valid.jsonl" if has_valid else "null"

    if dataset_format == "sft":
        rl_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL SFT\n"
            f"# Launch: uv run examples/run_sft.py --config nemo_rl_sft.yaml\n"
            f"data:\n"
            f"  max_input_seq_length: {student_context}\n"
            f"  train:\n"
            f"    dataset_name: openai_format\n"
            f"    data_path: {train_ref}\n"
            f"    chat_key: messages\n"
            f"    tool_key: tools\n"
            f"    use_preserving_dataset: true\n"
            f"  validation:\n"
            + (
                f"    dataset_name: openai_format\n"
                f"    data_path: {valid_ref}\n"
                f"    chat_key: messages\n"
                f"    tool_key: tools\n"
                f"    use_preserving_dataset: true\n"
                if has_valid
                else "    null\n"
            )
        )
        p_rl = output_dir / "nemo_rl_sft.yaml"
        p_rl.write_text(rl_yaml, encoding="utf-8")
        emitted["nemo_rl_config"] = str(p_rl)

        am_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/Automodel Agent SFT\n"
            f"# Uses make_agent_chat_dataset (answer_only_loss_mask=True, mask_generation_prompt=True)\n"
            f"dataset:\n"
            f"  _target_: nemo_automodel.components.datasets.llm.agent_chat.make_agent_chat_dataset\n"
            f"  path: {train_ref}\n"
            f"  seq_length: {student_context}\n"
            f"  truncation: true\n"
            f"  truncate_history: true\n"
            f"  mask_generation_prompt: true\n"
            f"  drop_history_reasoning_content: {'false' if reasoning_mode in ('inline', 'field') else 'true'}\n"
        )
        p_am = output_dir / "nemo_automodel_sft.yaml"
        p_am.write_text(am_yaml, encoding="utf-8")
        emitted["nemo_automodel_config"] = str(p_am)

    elif dataset_format == "nemo_rl_preference":
        dpo_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL DPO\n"
            f"# Launch: uv run examples/run_dpo.py --config nemo_rl_dpo.yaml\n"
            f"data:\n"
            f"  max_input_seq_length: {student_context}\n"
            f"  default:\n"
            f"    dataset_name: PreferenceDataset\n"
            f"  train:\n"
            f"    data_path: {train_ref}\n"
            + (f"  validation:\n    data_path: {valid_ref}\n" if has_valid else "")
        )
        p_dpo = output_dir / "nemo_rl_dpo.yaml"
        p_dpo.write_text(dpo_yaml, encoding="utf-8")
        emitted["nemo_rl_config"] = str(p_dpo)

    elif dataset_format in ("nemo_gym_pivot", "nemo_gym_turn_sim"):
        env_cfg = (
            "resources_servers/single_step_tool_use_with_argument_comparison/configs/swe_pivot_single_step_tool_use_with_argument_comparison.yaml"
            if dataset_format == "nemo_gym_pivot"
            else "resources_servers/agentic_turn_simulation/configs/agentic_turn_simulation.yaml"
        )
        gym_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL + NeMo Gym GRPO\n"
            f"# Launch: uv run --frozen ./examples/nemo_gym/run_grpo_nemo_gym.py --config nemo_rl_grpo_gym.yaml\n"
            f"env:\n"
            f"  should_use_nemo_gym: true\n"
            f"  nemo_gym:\n"
            f"    config_paths:\n"
            f"      - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml\n"
            f"      - {env_cfg}\n"
            f"data:\n"
            f"  train:\n"
            f"    dataset_name: NemoGymDataset\n"
            f"    data_path: {train_ref}\n"
            + (f"  validation:\n    dataset_name: NemoGymDataset\n    data_path: {valid_ref}\n" if has_valid else "")
        )
        p_gym = output_dir / "nemo_rl_grpo_gym.yaml"
        p_gym.write_text(gym_yaml, encoding="utf-8")
        emitted["nemo_rl_config"] = str(p_gym)

    elif dataset_format == "megatron_packed":
        mp_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL Megatron Offline-Packed SFT\n"
            f"data:\n"
            f"  max_input_seq_length: {student_context}\n"
            f"  train:\n"
            f"    dataset_name: megatron_sft_packed\n"
            f"    data_path: ./data/{ds_name}/train.jsonl.packed\n"
            f"    megatron_sft:\n"
            f"      prompt_format: identity\n"
            + (
                f"  validation:\n"
                f"    dataset_name: megatron_sft_packed\n"
                f"    data_path: ./data/{ds_name}/valid.jsonl.packed\n"
                f"    megatron_sft:\n"
                f"      prompt_format: identity\n"
                if has_valid
                else ""
            )
        )
        p_mp = output_dir / "nemo_rl_megatron_packed.yaml"
        p_mp.write_text(mp_yaml, encoding="utf-8")
        emitted["nemo_rl_config"] = str(p_mp)

    elif dataset_format == "atif":
        compass_yaml = (
            f"# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/nemo-compass\n"
            f"# Run: compass --config compass_config.yaml --max-tokens {student_context}\n"
            f"trace:\n"
            f"  atif:\n"
            f"    path: {train_ref}\n"
        )
        p_c = output_dir / "compass_config.yaml"
        p_c.write_text(compass_yaml, encoding="utf-8")
        emitted["compass_config"] = str(p_c)

    return emitted
