"""Optional Token-First Local Capture Proxy & ATIF-v1.7 Ingestor (`src/proxy.py`).

Modeled on `NVIDIA-NeMo/ProRL-Agent-Server` (Polar), `NeMo Gym` capture middleware,
and `Switchyard`:
- Transparently proxies OpenAI (`/proxy/v1/chat/completions`, `/proxy/v1/responses`),
  Anthropic (`/proxy/v1/messages`), and `/proxy/v1/models` to a configured local/upstream
  inference server (vLLM, SGLang, LiteLLM, MLX-LM, Switchyard).
- Captures exact offered `tools[]`, native `system` prompts, `prompt_token_ids`,
  `completion_token_ids`, `logprobs`, `nvext.engine_data` (routed experts / weight version),
  per-call TTFT/latency, and cache metrics without breaking streaming SSE clients.
- Runs append-only prefix-merging (`build_polar_traces_from_calls`) to build token-aligned
  `Trace` arrays (`prompt_ids`, `response_ids`, `loss_mask`, `response_logprobs`), automatically
  splitting new trace roots on context-compaction boundaries.
- Scrubs every captured trajectory through `SessionPrivacyFirewall` BEFORE persisting to Postgres.
- Disabled by default (`CAPTURE_PROXY_ENABLED=false`) so existing setups are 100% unaffected.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import threading
import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .parsers import NormalizedSession, finalize_session
from .privacy import SessionPrivacyFirewall


@dataclass
class ProxyConfig:
    enabled: bool = False
    upstream_url: str = "http://host.docker.internal:8000/v1"
    api_key: str = ""
    timeout_sec: int = 300

    @classmethod
    def from_env(cls) -> "ProxyConfig":
        raw_en = str(os.environ.get("CAPTURE_PROXY_ENABLED", "false")).strip().lower()
        enabled = raw_en in ("1", "true", "yes", "on")
        upstream = str(
            os.environ.get("CAPTURE_PROXY_UPSTREAM_URL")
            or os.environ.get("LLM_BASE_URL")
            or "http://host.docker.internal:8000/v1"
        ).strip().rstrip("/")
        api_key = str(os.environ.get("CAPTURE_PROXY_API_KEY") or "").strip()
        try:
            timeout = max(10, int(os.environ.get("CAPTURE_PROXY_TIMEOUT_SEC") or 300))
        except ValueError:
            timeout = 300
        return cls(enabled=enabled, upstream_url=upstream, api_key=api_key, timeout_sec=timeout)


@dataclass
class CapturedModelCall:
    call_id: str
    timestamp: str
    dialect: str  # "openai_chat" | "openai_responses" | "anthropic_messages"
    model: str
    request_messages: List[Dict[str, Any]]
    response_message: Dict[str, Any]
    tools: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_token_ids: List[int] = field(default_factory=list)
    completion_token_ids: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    engine_data: Dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ttft_ms: Optional[float] = None
    latency_total_ms: Optional[float] = None


def _normalize_openai_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(raw_tools, list):
        return out
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
        elif isinstance(t.get("name"), str) and t["name"].strip():
            # Flat Responses API or Anthropic tool schema
            params = t.get("parameters") or t.get("input_schema") or {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": t["name"].strip(),
                    "description": str(t.get("description") or f"Invoke {t['name']}."),
                    "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
                },
            })
    return out


def _extract_token_ids_and_logprobs(resp_obj: Dict[str, Any]) -> Tuple[List[int], List[int], List[float], Dict[str, Any]]:
    """Extract vLLM / SGLang / OpenAI token IDs, per-token logprobs, and `nvext.engine_data`."""
    p_ids: List[int] = []
    c_ids: List[int] = []
    lps: List[float] = []
    engine_data: Dict[str, Any] = {}

    raw_p = resp_obj.get("prompt_token_ids")
    if isinstance(raw_p, list):
        p_ids = [int(x) for x in raw_p if isinstance(x, int) and not isinstance(x, bool)]

    choices = resp_obj.get("choices")
    choice0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}

    raw_c = choice0.get("token_ids") or resp_obj.get("completion_token_ids") or resp_obj.get("generation_token_ids")
    if isinstance(raw_c, list):
        c_ids = [int(x) for x in raw_c if isinstance(x, int) and not isinstance(x, bool)]

    lp_obj = choice0.get("logprobs")
    if isinstance(lp_obj, dict):
        content_lps = lp_obj.get("content")
        if isinstance(content_lps, list):
            for entry in content_lps:
                if isinstance(entry, dict) and isinstance(entry.get("logprob"), (int, float)):
                    lps.append(float(entry["logprob"]))
        elif isinstance(lp_obj.get("token_logprobs"), list):
            for v in lp_obj["token_logprobs"]:
                if isinstance(v, (int, float)):
                    lps.append(float(v))
    elif isinstance(resp_obj.get("logprobs"), list):
        lps = [float(v) for v in resp_obj["logprobs"] if isinstance(v, (int, float))]

    nvext = resp_obj.get("nvext") or choice0.get("nvext")
    if isinstance(nvext, dict):
        ed = nvext.get("engine_data")
        if isinstance(ed, dict):
            engine_data = dict(ed)
    if isinstance(resp_obj.get("routed_experts"), list):
        engine_data["routed_experts"] = resp_obj["routed_experts"]

    return p_ids, c_ids, lps, engine_data


def _extract_openai_chat_call(
    req_body: Dict[str, Any],
    resp_obj: Dict[str, Any],
    *,
    ttft_ms: Optional[float],
    total_ms: Optional[float],
) -> CapturedModelCall:
    raw_msgs = req_body.get("messages") if isinstance(req_body.get("messages"), list) else []
    req_msgs = [dict(m) for m in raw_msgs if isinstance(m, dict)]
    choices = resp_obj.get("choices") if isinstance(resp_obj.get("choices"), list) else []
    c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
    asst_msg: Dict[str, Any] = {
        "role": "assistant",
        "content": str(msg.get("content") or ""),
    }
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(rc, str) and rc.strip():
        asst_msg["reasoning_content"] = rc.strip()
    if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
        asst_msg["tool_calls"] = msg["tool_calls"]

    usage = resp_obj.get("usage") if isinstance(resp_obj.get("usage"), dict) else {}
    p_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    p_ids, c_ids, lps, eng = _extract_token_ids_and_logprobs(resp_obj)
    return CapturedModelCall(
        call_id=str(resp_obj.get("id") or f"call_{int(time.time() * 1000)}"),
        timestamp=datetime.now(timezone.utc).isoformat(),
        dialect="openai_chat",
        model=str(resp_obj.get("model") or req_body.get("model") or "unknown"),
        request_messages=req_msgs,
        response_message=asst_msg,
        tools=_normalize_openai_tools(req_body.get("tools")),
        finish_reason=str(c0.get("finish_reason") or "stop"),
        prompt_token_ids=p_ids,
        completion_token_ids=c_ids,
        logprobs=lps,
        engine_data=eng,
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_tokens=int(p_details.get("cached_tokens") or usage.get("cache_read_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
        latency_ttft_ms=ttft_ms,
        latency_total_ms=total_ms,
    )


def _extract_anthropic_call(
    req_body: Dict[str, Any],
    resp_obj: Dict[str, Any],
    *,
    ttft_ms: Optional[float],
    total_ms: Optional[float],
) -> CapturedModelCall:
    req_msgs: List[Dict[str, Any]] = []
    sys_val = req_body.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        req_msgs.append({"role": "system", "content": sys_val.strip()})
    elif isinstance(sys_val, list):
        stxt = "\n".join(str(b.get("text") or "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text").strip()
        if stxt:
            req_msgs.append({"role": "system", "content": stxt})

    for m in req_body.get("messages") or ():
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, str):
            req_msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            texts: List[str] = []
            tcs: List[Dict[str, Any]] = []
            t_results: List[Dict[str, Any]] = []
            thinking_parts: List[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "text" and isinstance(blk.get("text"), str):
                    texts.append(blk["text"])
                elif bt == "thinking" and isinstance(blk.get("thinking"), str):
                    thinking_parts.append(blk["thinking"])
                elif bt == "tool_use":
                    tcs.append({
                        "id": str(blk.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name") or ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    })
                elif bt == "tool_result":
                    rc = blk.get("content")
                    if isinstance(rc, list):
                        rc = "\n".join(str(x.get("text") or "") for x in rc if isinstance(x, dict))
                    t_results.append({
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id") or ""),
                        "is_error": bool(blk.get("is_error")),
                        "content": str(rc or ""),
                    })
            if t_results:
                req_msgs.extend(t_results)
            if texts or tcs or thinking_parts:
                entry: Dict[str, Any] = {"role": role, "content": "\n".join(texts)}
                if thinking_parts:
                    entry["reasoning_content"] = "\n\n".join(thinking_parts)
                if tcs:
                    entry["tool_calls"] = tcs
                req_msgs.append(entry)

    out_texts: List[str] = []
    out_thinking: List[str] = []
    out_tcs: List[Dict[str, Any]] = []
    for blk in resp_obj.get("content") or ():
        if not isinstance(blk, dict):
            continue
        bt = blk.get("type")
        if bt == "text" and isinstance(blk.get("text"), str):
            out_texts.append(blk["text"])
        elif bt == "thinking" and isinstance(blk.get("thinking"), str):
            out_thinking.append(blk["thinking"])
        elif bt == "tool_use":
            out_tcs.append({
                "id": str(blk.get("id") or ""),
                "type": "function",
                "function": {
                    "name": str(blk.get("name") or ""),
                    "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                },
            })
    asst_msg: Dict[str, Any] = {"role": "assistant", "content": "\n".join(out_texts)}
    if out_thinking:
        asst_msg["reasoning_content"] = "\n\n".join(out_thinking)
    if out_tcs:
        asst_msg["tool_calls"] = out_tcs

    usage = resp_obj.get("usage") if isinstance(resp_obj.get("usage"), dict) else {}
    return CapturedModelCall(
        call_id=str(resp_obj.get("id") or f"msg_{int(time.time() * 1000)}"),
        timestamp=datetime.now(timezone.utc).isoformat(),
        dialect="anthropic_messages",
        model=str(resp_obj.get("model") or req_body.get("model") or "unknown"),
        request_messages=req_msgs,
        response_message=asst_msg,
        tools=_normalize_openai_tools(req_body.get("tools")),
        finish_reason=str(resp_obj.get("stop_reason") or "end_turn"),
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        latency_ttft_ms=ttft_ms,
        latency_total_ms=total_ms,
    )


def assemble_openai_sse_response(raw_sse: bytes) -> Dict[str, Any]:
    """Reassemble an OpenAI streaming SSE response body into a standard Chat Completions JSON dict
    including content, reasoning_content, tool_calls, usage, token_ids, and logprobs."""
    text = raw_sse.decode("utf-8", errors="replace")
    resp_id = ""
    model = ""
    finish_reason = "stop"
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_map: Dict[int, Dict[str, Any]] = {}
    usage: Dict[str, Any] = {}
    prompt_token_ids: List[int] = []
    completion_token_ids: List[int] = []
    logprobs_entries: List[Dict[str, Any]] = []

    for ln in text.splitlines():
        s = ln.strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except Exception:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("id") and not resp_id:
            resp_id = str(chunk["id"])
        if chunk.get("model") and not model:
            model = str(chunk["model"])
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        if isinstance(chunk.get("prompt_token_ids"), list) and not prompt_token_ids:
            prompt_token_ids = [int(x) for x in chunk["prompt_token_ids"] if isinstance(x, int)]

        for ch in chunk.get("choices") or ():
            if not isinstance(ch, dict):
                continue
            if ch.get("finish_reason"):
                finish_reason = str(ch["finish_reason"])
            if isinstance(ch.get("token_ids"), list):
                completion_token_ids.extend(int(x) for x in ch["token_ids"] if isinstance(x, int))
            lp_d = ch.get("logprobs")
            if isinstance(lp_d, dict) and isinstance(lp_d.get("content"), list):
                logprobs_entries.extend(x for x in lp_d["content"] if isinstance(x, dict))
            delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(rc, str):
                reasoning_parts.append(rc)
            for tc_delta in delta.get("tool_calls") or ():
                if not isinstance(tc_delta, dict):
                    continue
                idx = int(tc_delta.get("index") or 0)
                cur = tc_map.setdefault(idx, {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if tc_delta.get("id"):
                    cur["id"] = str(tc_delta["id"])
                fn_d = tc_delta.get("function") if isinstance(tc_delta.get("function"), dict) else {}
                if fn_d.get("name"):
                    cur["function"]["name"] += str(fn_d["name"])
                if fn_d.get("arguments"):
                    cur["function"]["arguments"] += str(fn_d["arguments"])

    msg: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tc_map:
        msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]

    choice_out: Dict[str, Any] = {"index": 0, "message": msg, "finish_reason": finish_reason}
    if completion_token_ids:
        choice_out["token_ids"] = completion_token_ids
    if logprobs_entries:
        choice_out["logprobs"] = {"content": logprobs_entries}

    out: Dict[str, Any] = {"id": resp_id, "model": model, "choices": [choice_out], "usage": usage}
    if prompt_token_ids:
        out["prompt_token_ids"] = prompt_token_ids
    return out


def build_polar_traces_from_calls(calls: Sequence[CapturedModelCall]) -> List[Dict[str, Any]]:
    """Prefix-merging trajectory builder modeled on `ProRL-Agent-Server` (`prefix_merging.py`)
    & `NeMo RL` Forest Training.

    - Merges consecutive append-only calls whose `prompt_token_ids` strictly start with the
      previous call's `prompt_ids + response_ids` (or message prefix when token IDs are absent).
    - Sets `loss_mask = 1` on sampled completion tokens and `0` on interstitial copied tokens,
      aligning `response_logprobs` with `0.0` placeholders on interstitial positions.
    - Starts a fresh trace root (`is_compaction_root = True`) whenever prefix continuity breaks
      (e.g. after harness context compaction)."""
    if not calls:
        return []

    traces: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    prev_full_ids: List[int] = []
    prev_msg_count = 0

    for call in calls:
        p_ids = list(call.prompt_token_ids)
        c_ids = list(call.completion_token_ids)
        lps = list(call.logprobs)
        if c_ids and len(lps) != len(c_ids):
            lps = (lps + [0.0] * len(c_ids))[: len(c_ids)]

        can_merge = False
        if cur is not None:
            if prev_full_ids and p_ids:
                # Strict token-prefix test (ProRL-Agent-Server `prefix_merging`)
                can_merge = len(p_ids) >= len(prev_full_ids) and p_ids[: len(prev_full_ids)] == prev_full_ids
            elif not prev_full_ids and not p_ids:
                # Message-level append-only fallback
                can_merge = len(call.request_messages) >= prev_msg_count

        if can_merge and cur is not None:
            if prev_full_ids and p_ids:
                interstitial = p_ids[len(prev_full_ids) :]
                cur["response_ids"].extend(interstitial)
                cur["loss_mask"].extend([0] * len(interstitial))
                cur["response_logprobs"].extend([0.0] * len(interstitial))
                cur["response_ids"].extend(c_ids)
                cur["loss_mask"].extend([1] * len(c_ids))
                cur["response_logprobs"].extend(lps)
                prev_full_ids = p_ids + c_ids
            new_obs = call.request_messages[prev_msg_count:]
            cur["response_messages"].extend(new_obs)
            cur["response_messages"].append(call.response_message)
            cur["finish_reason"] = call.finish_reason
            cur["engine_data"]["completions"].append(call.engine_data or {})
            prev_msg_count = len(call.request_messages) + 1
        else:
            is_compaction = cur is not None
            cur = {
                "prompt_ids": p_ids,
                "response_ids": list(c_ids),
                "loss_mask": [1] * len(c_ids),
                "response_logprobs": list(lps),
                "prompt_messages": list(call.request_messages),
                "response_messages": [call.response_message],
                "tools": list(call.tools),
                "finish_reason": call.finish_reason,
                "is_compaction_root": is_compaction,
                "engine_data": {"completions": [call.engine_data or {}]},
            }
            traces.append(cur)
            prev_full_ids = p_ids + c_ids
            prev_msg_count = len(call.request_messages) + 1

    return traces


class CaptureProxyStore:
    """Thread-safe in-memory call buffer that merges proxy calls into a `NormalizedSession`
    and flushes non-destructively to PostgreSQL via `SessionPrivacyFirewall`."""

    def __init__(self, upsert_callback: Optional[Callable[[NormalizedSession], None]] = None):
        self._lock = threading.Lock()
        self._sessions: Dict[str, List[CapturedModelCall]] = {}
        self._upsert_callback = upsert_callback

    def derive_session_id(self, headers: Dict[str, str], req_body: Dict[str, Any]) -> str:
        for hk in ("x-trace-session-id", "x-session-id", "x-conversation-id"):
            val = headers.get(hk)
            if isinstance(val, str) and val.strip():
                return val.strip()[:80]
        # Stable fallback key from system + first user message
        msgs = req_body.get("messages") if isinstance(req_body.get("messages"), list) else []
        first_u = next((str(m.get("content") or "")[:200] for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")
        sys_s = str(req_body.get("system") or "")[:120]
        return "px-" + hashlib.sha256(f"{sys_s}|{first_u}".encode("utf-8")).hexdigest()[:16]

    def record_call(
        self,
        session_id: str,
        call: CapturedModelCall,
        *,
        harness: str = "proxy",
        cwd: str = "",
    ) -> Optional[NormalizedSession]:
        with self._lock:
            calls = self._sessions.setdefault(session_id, [])
            calls.append(call)
            calls_snapshot = list(calls)

        # Build canonical messages from the latest full request + latest assistant response
        latest = calls_snapshot[-1]
        full_msgs = [*latest.request_messages, latest.response_message]
        models_cnt = Counter(c.model for c in calls_snapshot if c.model)
        in_tok = sum(c.input_tokens for c in calls_snapshot)
        out_tok = sum(c.output_tokens for c in calls_snapshot)
        cr_tok = sum(c.cache_read_tokens for c in calls_snapshot)
        cw_tok = sum(c.cache_write_tokens for c in calls_snapshot)
        all_tools: Dict[str, Dict[str, Any]] = {}
        for c in calls_snapshot:
            for t in c.tools:
                nm = str((t.get("function") or {}).get("name") or "")
                if nm:
                    all_tools[nm] = t

        traces = build_polar_traces_from_calls(calls_snapshot)
        agent_label = f"proxy:{harness}" if harness and harness != "proxy" else "proxy"
        # Scrub trace prompt_messages/response_messages before storing in metadata so zero PII ever enters Postgres!
        tr_fw = SessionPrivacyFirewall(session_id=f"{agent_label}:{session_id}", cwd=cwd or None)
        for tr in traces:
            if isinstance(tr.get("prompt_messages"), list):
                tr["prompt_messages"] = tr_fw.scrub_messages(tr["prompt_messages"])
            if isinstance(tr.get("response_messages"), list):
                tr["response_messages"] = tr_fw.scrub_messages(tr["response_messages"])
        turn_metrics = [
            {
                "timestamp": c.timestamp,
                "input_tokens": c.input_tokens,
                "output_tokens": c.output_tokens,
                "cache_read_tokens": c.cache_read_tokens,
                "cache_write_tokens": c.cache_write_tokens,
                "latency_ttft_ms": c.latency_ttft_ms,
                "latency_total_ms": c.latency_total_ms,
            }
            for c in calls_snapshot[-200:]
        ]
        token_capture_calls = [
            {
                "call_id": c.call_id,
                "prompt_token_ids": c.prompt_token_ids,
                "completion_token_ids": c.completion_token_ids,
                "logprobs": c.logprobs,
                "finish_reason": c.finish_reason,
                "engine_data": c.engine_data,
            }
            for c in calls_snapshot
        ]

        norm = finalize_session(
            agent=agent_label,
            raw_session_id=session_id,
            source_key=f"proxy://{agent_label}/{session_id}",
            raw_messages=full_msgs,
            raw_cwd=cwd,
            models_counter=dict(models_cnt),
            started_at=calls_snapshot[0].timestamp,
            updated_at=latest.timestamp,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cr_tok,
            cache_write_tokens=cw_tok,
            captured_tools=list(all_tools.values()),
            extra_metadata={
                "capture_source": "local_proxy",
                "turn_metrics": turn_metrics,
                "token_capture": {
                    "call_count": len(calls_snapshot),
                    "has_token_ids": any(bool(c.prompt_token_ids or c.completion_token_ids) for c in calls_snapshot),
                    "compaction_roots": sum(1 for tr in traces if tr.get("is_compaction_root")),
                    "calls": token_capture_calls,
                    "traces": traces,
                },
            },
        )
        if norm is not None and callable(self._upsert_callback):
            self._upsert_callback(norm)
        return norm


def forward_proxy_http_request(
    *,
    config: ProxyConfig,
    method: str,
    upstream_subpath: str,
    headers: Dict[str, str],
    raw_body: bytes,
    write_chunk_cb: Optional[Callable[[int, List[Tuple[str, str]], bytes], None]] = None,
) -> Tuple[int, List[Tuple[str, str]], bytes, Optional[float], float]:
    """Forward an HTTP request transparently to `config.upstream_url + upstream_subpath`.
    Returns `(status, resp_headers, full_body_bytes, ttft_ms, total_ms)`."""
    t0 = time.monotonic()
    parsed = urllib.parse.urlparse(config.upstream_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    full_path = f"{base_path}/{upstream_subpath.lstrip('/')}"

    fwd_headers: Dict[str, str] = {"Content-Type": headers.get("content-type", "application/json")}
    auth = headers.get("authorization")
    if auth:
        fwd_headers["Authorization"] = auth
    elif config.api_key:
        fwd_headers["Authorization"] = f"Bearer {config.api_key}"
    for passthrough in ("anthropic-version", "anthropic-beta", "x-api-key", "accept"):
        if headers.get(passthrough):
            fwd_headers[passthrough] = headers[passthrough]

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=config.timeout_sec, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=config.timeout_sec)

    ttft_ms: Optional[float] = None
    chunks: List[bytes] = []
    try:
        conn.request(method, full_path, body=raw_body if method != "GET" else None, headers=fwd_headers)
        resp = conn.getresponse()
        status = int(resp.status)
        resp_hdrs = [
            (k, v)
            for k, v in resp.getheaders()
            if k.lower() not in ("transfer-encoding", "connection", "keep-alive", "content-length")
        ]
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            if ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000.0, 2)
            chunks.append(chunk)
            if write_chunk_cb is not None:
                write_chunk_cb(status, resp_hdrs, chunk)
        total_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return status, resp_hdrs, b"".join(chunks), ttft_ms, total_ms
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# ATIF-v1.7 External Trajectory Ingestor (`POST /api/ingest/atif`)
# ---------------------------------------------------------------------------
def parse_atif_trajectory(atif_obj: Dict[str, Any], *, source_key: str = "atif://ingest") -> Optional[NormalizedSession]:
    """Convert an external `ATIF-v1.0`..`ATIF-v1.8` trajectory dict (e.g. from NeMo Gym,
    Harbor, Switchyard, or NeMo-Relay) into a privacy-scrubbed `NormalizedSession`."""
    if not isinstance(atif_obj, dict):
        return None
    steps = atif_obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return None

    agent_obj = atif_obj.get("agent") if isinstance(atif_obj.get("agent"), dict) else {}
    agent_name = str(agent_obj.get("name") or "atif").strip() or "atif"
    agent_ver = str(agent_obj.get("version") or "").strip()
    default_model = str(agent_obj.get("model_name") or "unknown").strip() or "unknown"
    captured_tools = _normalize_openai_tools(agent_obj.get("tool_definitions"))

    raw_messages: List[Dict[str, Any]] = []
    models: Counter = Counter()
    in_tok = out_tok = cr_tok = 0
    turn_metrics: List[Dict[str, Any]] = []
    token_capture_calls: List[Dict[str, Any]] = []
    min_ts: Optional[str] = None
    max_ts: Optional[str] = None

    for st in steps:
        if not isinstance(st, dict):
            continue
        src = str(st.get("source") or "").strip().lower()
        ts = st.get("timestamp")
        if isinstance(ts, str) and ts.strip():
            if min_ts is None or ts < min_ts:
                min_ts = ts
            if max_ts is None or ts > max_ts:
                max_ts = ts

        raw_msg = st.get("message")
        if isinstance(raw_msg, list):
            msg_text = "\n".join(
                str(p.get("text") or "")
                for p in raw_msg
                if isinstance(p, dict) and p.get("type") == "text"
            )
        else:
            msg_text = str(raw_msg or "")

        if src == "system":
            raw_messages.append({"role": "system", "content": msg_text})
        elif src == "user":
            raw_messages.append({"role": "user", "content": msg_text})
        elif src == "agent":
            st_model = str(st.get("model_name") or default_model)
            if st_model:
                models[st_model] += 1
            am: Dict[str, Any] = {"role": "assistant", "content": msg_text}
            if isinstance(st.get("reasoning_content"), str) and st["reasoning_content"].strip():
                am["reasoning_content"] = st["reasoning_content"].strip()

            tcs = st.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                am["tool_calls"] = [
                    {
                        "id": str(tc.get("tool_call_id") or f"call_{st.get('step_id')}_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(tc.get("function_name") or ""),
                            "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                            if isinstance(tc.get("arguments"), dict)
                            else str(tc.get("arguments") or "{}"),
                        },
                    }
                    for i, tc in enumerate(tcs)
                    if isinstance(tc, dict) and tc.get("function_name")
                ]
            raw_messages.append(am)

            obs = st.get("observation")
            if isinstance(obs, dict) and isinstance(obs.get("results"), list):
                for res in obs["results"]:
                    if not isinstance(res, dict):
                        continue
                    rc = res.get("content")
                    if isinstance(rc, list):
                        rc_txt = "\n".join(str(p.get("text") or "") for p in rc if isinstance(p, dict) and p.get("type") == "text")
                    else:
                        rc_txt = str(rc or "")
                    res_extra = res.get("extra") if isinstance(res.get("extra"), dict) else {}
                    is_err = bool(res.get("is_error") or res_extra.get("is_error"))
                    raw_messages.append({
                        "role": "tool",
                        "tool_call_id": str(res.get("source_call_id") or ""),
                        "is_error": is_err,
                        "content": rc_txt,
                    })

            met = st.get("metrics")
            if isinstance(met, dict):
                pt = int(met.get("prompt_tokens") or 0)
                ct = int(met.get("completion_tokens") or 0)
                crt = int(met.get("cached_tokens") or 0)
                in_tok += pt
                out_tok += ct
                cr_tok += crt
                turn_metrics.append({
                    "timestamp": ts if isinstance(ts, str) else None,
                    "input_tokens": pt,
                    "output_tokens": ct,
                    "cache_read_tokens": crt,
                })
                if isinstance(met.get("prompt_token_ids"), list) or isinstance(met.get("completion_token_ids"), list):
                    token_capture_calls.append({
                        "call_id": f"atif-step-{st.get('step_id')}",
                        "prompt_token_ids": [int(x) for x in (met.get("prompt_token_ids") or [])],
                        "completion_token_ids": [int(x) for x in (met.get("completion_token_ids") or [])],
                        "logprobs": [float(x) for x in (met.get("logprobs") or [])],
                    })

    fm = atif_obj.get("final_metrics") if isinstance(atif_obj.get("final_metrics"), dict) else {}
    in_tok = max(in_tok, int(fm.get("total_prompt_tokens") or 0))
    out_tok = max(out_tok, int(fm.get("total_completion_tokens") or 0))
    cr_tok = max(cr_tok, int(fm.get("total_cached_tokens") or 0))

    raw_sid = str(atif_obj.get("trajectory_id") or atif_obj.get("session_id") or "").strip()
    if not raw_sid:
        raw_sid = "atif-" + hashlib.sha256(json.dumps(atif_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    extra_meta: Dict[str, Any] = {
        "capture_source": "atif_ingest",
        "atif_schema_version": str(atif_obj.get("schema_version") or "ATIF-v1.7"),
    }
    if agent_ver:
        extra_meta["harness_version"] = agent_ver
    if turn_metrics:
        extra_meta["turn_metrics"] = turn_metrics
    if token_capture_calls:
        extra_meta["token_capture"] = {
            "call_count": len(token_capture_calls),
            "has_token_ids": True,
            "calls": token_capture_calls,
        }

    return finalize_session(
        agent=agent_name,
        raw_session_id=raw_sid,
        source_key=source_key,
        raw_messages=raw_messages,
        models_counter=dict(models) or {default_model: 1},
        started_at=min_ts,
        updated_at=max_ts,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        captured_tools=captured_tools,
        extra_metadata=extra_meta,
    )
