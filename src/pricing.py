"""Zero-dependency model pricing & cache-savings estimator for agent trajectories.

Estimates USD API cost, uncached baseline cost, prompt-cache savings, and cache hit
ratio across Anthropic, OpenAI/Codex, Google Gemini, DeepSeek, Qwen cloud models,
and local/quantized models ($0.00).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

LOCAL_MODEL_SUBSTRINGS: Tuple[str, ...] = (
    "glm",
    "-exl3",
    "-4bit",
    "-8bit",
    "-gguf",
    "-mlx",
    "-awq",
    "-free",
    ":free",
    "35b",
    "32b",
    "30b",
    "27b",
    "14b",
    "7b",
    "8b",
)

# Priority-ordered regex pricing table (USD per 1,000,000 tokens).
# More specific variants (e.g. opus-4-5/6, haiku-4, gpt-5-mini, o3-mini) MUST appear
# before broader family rules (e.g. opus-4, haiku, gpt-5, o3).
PRICING_TABLE: List[Dict[str, Any]] = [
    {
        "tier": "claude-opus-4.5",
        "pattern": re.compile(r"claude-opus-4[-.][56]|claude-opus-5", re.IGNORECASE),
        "in_rate": 5.00,
        "out_rate": 25.00,
        "cache_read_rate": 0.50,
        "cache_write_5m_rate": 6.25,
        "cache_write_1h_rate": 10.00,
    },
    {
        "tier": "claude-opus-4",
        "pattern": re.compile(r"claude-opus-4|claude-3-opus", re.IGNORECASE),
        "in_rate": 15.00,
        "out_rate": 75.00,
        "cache_read_rate": 1.50,
        "cache_write_5m_rate": 18.75,
        "cache_write_1h_rate": 30.00,
    },
    {
        "tier": "claude-sonnet",
        "pattern": re.compile(r"claude-sonnet|claude-fable|claude-3[-.][57]-sonnet", re.IGNORECASE),
        "in_rate": 3.00,
        "out_rate": 15.00,
        "cache_read_rate": 0.30,
        "cache_write_5m_rate": 3.75,
        "cache_write_1h_rate": 6.00,
        "above_200k": {
            "in_rate": 6.00,
            "out_rate": 22.50,
            "cache_read_rate": 0.60,
            "cache_write_5m_rate": 7.50,
            "cache_write_1h_rate": 12.00,
        },
    },
    {
        "tier": "claude-haiku-4",
        "pattern": re.compile(r"claude-haiku-4", re.IGNORECASE),
        "in_rate": 1.00,
        "out_rate": 5.00,
        "cache_read_rate": 0.10,
        "cache_write_5m_rate": 1.25,
        "cache_write_1h_rate": 2.00,
    },
    {
        "tier": "claude-haiku",
        "pattern": re.compile(r"claude-.*haiku", re.IGNORECASE),
        "in_rate": 0.80,
        "out_rate": 4.00,
        "cache_read_rate": 0.08,
        "cache_write_5m_rate": 1.00,
        "cache_write_1h_rate": 1.60,
    },
    {
        "tier": "gpt-5-mini",
        "pattern": re.compile(r"gpt-[56].*mini|codex-mini", re.IGNORECASE),
        "in_rate": 0.25,
        "out_rate": 2.00,
        "cache_read_rate": 0.025,
        "cache_write_5m_rate": 0.25,
        "cache_write_1h_rate": 0.25,
    },
    {
        "tier": "gpt-5",
        "pattern": re.compile(r"gpt-[56]|codex", re.IGNORECASE),
        "in_rate": 1.75,
        "out_rate": 14.00,
        "cache_read_rate": 0.175,
        "cache_write_5m_rate": 1.75,
        "cache_write_1h_rate": 1.75,
    },
    {
        "tier": "gpt-4.1-mini",
        "pattern": re.compile(r"gpt-4\.1-mini", re.IGNORECASE),
        "in_rate": 0.40,
        "out_rate": 1.60,
        "cache_read_rate": 0.10,
        "cache_write_5m_rate": 0.40,
        "cache_write_1h_rate": 0.40,
    },
    {
        "tier": "gpt-4.1",
        "pattern": re.compile(r"gpt-4\.1|gpt-4o", re.IGNORECASE),
        "in_rate": 2.00,
        "out_rate": 8.00,
        "cache_read_rate": 0.50,
        "cache_write_5m_rate": 2.00,
        "cache_write_1h_rate": 2.00,
    },
    {
        "tier": "o4-mini",
        "pattern": re.compile(r"\bo4-mini\b|\bo3-mini\b", re.IGNORECASE),
        "in_rate": 1.10,
        "out_rate": 4.40,
        "cache_read_rate": 0.275,
        "cache_write_5m_rate": 1.10,
        "cache_write_1h_rate": 1.10,
    },
    {
        "tier": "o3",
        "pattern": re.compile(r"\bo3\b", re.IGNORECASE),
        "in_rate": 2.00,
        "out_rate": 8.00,
        "cache_read_rate": 0.50,
        "cache_write_5m_rate": 2.00,
        "cache_write_1h_rate": 2.00,
    },
    {
        "tier": "gemini-pro",
        "pattern": re.compile(r"gemini-.*pro", re.IGNORECASE),
        "in_rate": 1.25,
        "out_rate": 10.00,
        "cache_read_rate": 0.125,
        "cache_write_5m_rate": 1.25,
        "cache_write_1h_rate": 1.25,
        "above_200k": {
            "in_rate": 2.50,
            "out_rate": 15.00,
            "cache_read_rate": 0.25,
            "cache_write_5m_rate": 2.50,
            "cache_write_1h_rate": 2.50,
        },
    },
    {
        "tier": "gemini-flash",
        "pattern": re.compile(r"gemini-.*flash", re.IGNORECASE),
        "in_rate": 0.30,
        "out_rate": 2.50,
        "cache_read_rate": 0.03,
        "cache_write_5m_rate": 0.30,
        "cache_write_1h_rate": 0.30,
    },
    {
        "tier": "deepseek",
        "pattern": re.compile(r"deepseek", re.IGNORECASE),
        "in_rate": 0.28,
        "out_rate": 0.42,
        "cache_read_rate": 0.028,
        "cache_write_5m_rate": 0.28,
        "cache_write_1h_rate": 0.28,
    },
    {
        "tier": "qwen-cloud",
        "pattern": re.compile(r"qwen.*max|qwen.*plus", re.IGNORECASE),
        "in_rate": 1.20,
        "out_rate": 6.00,
        "cache_read_rate": 0.24,
        "cache_write_5m_rate": 1.20,
        "cache_write_1h_rate": 1.20,
    },
]

DEFAULT_FRONTIER_RATES: Dict[str, Any] = {
    "tier": "frontier-fallback",
    "in_rate": 2.00,
    "out_rate": 10.00,
    "cache_read_rate": 0.20,
    "cache_write_5m_rate": 2.50,
    "cache_write_1h_rate": 2.50,
}

_OPENAI_MODEL_RE = re.compile(r"gpt-|(?:\bo[34]\b)|codex", re.IGNORECASE)
_RATE_KEYS = ("in_rate", "out_rate", "cache_read_rate", "cache_write_5m_rate", "cache_write_1h_rate")


def is_local_model(model_name: str) -> bool:
    """Return True if `model_name` represents an empty, unknown, or local/quantized student model."""
    norm = (model_name or "").strip().lower()
    if not norm or norm == "unknown" or norm.startswith("litellm/"):
        return True
    return any(tok in norm for tok in LOCAL_MODEL_SUBSTRINGS)


def _match_override(norm_model: str, overrides: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(overrides, dict) or not overrides:
        return None
    if any(k in overrides for k in _RATE_KEYS):
        return overrides
    for pat_key, val in overrides.items():
        if not isinstance(val, dict):
            continue
        pk = str(pat_key or "").strip().lower()
        if not pk:
            continue
        if pk == norm_model:
            return val
        try:
            if re.search(pk, norm_model, re.IGNORECASE):
                return val
        except re.error:
            continue
    return None


def _resolve_rates(model_name: str, overrides: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any]]:
    norm = (model_name or "").strip().lower()
    ov = _match_override(norm, overrides)
    if ov is not None:
        base = dict(DEFAULT_FRONTIER_RATES)
        base["tier"] = str(ov.get("tier") or "override")
        for k in _RATE_KEYS:
            if k in ov and ov[k] is not None:
                base[k] = float(ov[k])
        if isinstance(ov.get("above_200k"), dict):
            base["above_200k"] = dict(ov["above_200k"])
        is_loc = bool(ov.get("is_local", False))
        return is_loc, base

    if is_local_model(norm):
        return True, {
            "tier": "local",
            "in_rate": 0.0,
            "out_rate": 0.0,
            "cache_read_rate": 0.0,
            "cache_write_5m_rate": 0.0,
            "cache_write_1h_rate": 0.0,
        }

    for entry in PRICING_TABLE:
        if entry["pattern"].search(norm):
            return False, entry

    return False, DEFAULT_FRONTIER_RATES


def _service_tier_multiplier(usage_breakdown: Optional[Dict[str, Any]]) -> Tuple[str, float]:
    raw_tier = ""
    if isinstance(usage_breakdown, dict):
        raw_tier = str(usage_breakdown.get("service_tier") or "").strip().lower()
    if raw_tier in ("priority", "fast"):
        return raw_tier, 2.0
    if raw_tier == "flex":
        return "flex", 0.5
    return raw_tier or "standard", 1.0


def estimate_session_cost(
    model_name: str,
    *,
    agent: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    assistant_turn_count: int = 1,
    usage_breakdown: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Estimate USD session cost, uncached baseline cost, cache savings, and cache hit ratio."""
    import json as _json
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    rust_mode = get_rust_mode("ATC_RUST_PRICING")
    if rust_mode == "on":
        raw = get_native_module().estimate_session_cost_json(
            str(model_name or ""),
            str(agent or ""),
            int(input_tokens or 0),
            int(output_tokens or 0),
            int(cache_read_tokens or 0),
            int(cache_write_tokens or 0),
            int(assistant_turn_count or 1),
            _json.dumps(usage_breakdown) if isinstance(usage_breakdown, dict) else None,
            _json.dumps(overrides) if isinstance(overrides, dict) else None,
        )
        return _json.loads(raw)

    norm_model = (model_name or "").strip().lower()
    agent_low = (agent or "").strip().lower()
    ub = usage_breakdown if isinstance(usage_breakdown, dict) else {}

    inp = max(0, int(input_tokens or 0))
    outp = max(0, int(output_tokens or 0))
    cr = max(0, int(cache_read_tokens or 0))
    cw = max(0, int(cache_write_tokens or 0))
    turns = max(1, int(assistant_turn_count or 1))

    # 5m vs 1h cache creation split when supplied via usage_breakdown
    raw_cw1h = ub.get("cache_creation_1h_tokens")
    raw_cw5m = ub.get("cache_creation_5m_tokens")
    if raw_cw1h is not None or raw_cw5m is not None:
        cw1h_tok = max(0, int(raw_cw1h or 0))
        if cw == 0:
            cw5m_tok = max(0, int(raw_cw5m or 0))
        elif raw_cw5m is not None:
            cw5m_tok = max(0, int(raw_cw5m))
            if cw > cw1h_tok + cw5m_tok:
                cw5m_tok += cw - (cw1h_tok + cw5m_tok)
        else:
            cw1h_tok = min(cw, cw1h_tok)
            cw5m_tok = max(0, cw - cw1h_tok)
        cw_effective = cw1h_tok + cw5m_tok
    else:
        cw1h_tok = 0
        cw5m_tok = cw
        cw_effective = cw

    # Token accounting:
    # - OpenAI/Codex (`codex`, `copilot-cli`, or unspecified agent with OpenAI model & no cache writes):
    #   `input_tokens` ALREADY includes `cache_read_tokens`.
    # - Anthropic / Claude Code / OpenCode / Kilo / OMP / Antigravity:
    #   `input_tokens` is uncached-only, so total prompt is `input + cache_read + cache_write`.
    is_openai_model = bool(_OPENAI_MODEL_RE.search(norm_model))
    input_includes_cache_read = (
        agent_low in ("codex", "copilot-cli")
        or (agent_low == "" and is_openai_model and cw_effective == 0 and inp >= cr)
    )

    if input_includes_cache_read:
        uncached_in = max(0, inp - cr)
        total_prompt_tokens = max(inp, cr) + cw_effective
    else:
        uncached_in = inp
        total_prompt_tokens = uncached_in + cr + cw_effective

    cache_hit_ratio = round(cr / total_prompt_tokens, 4) if total_prompt_tokens > 0 else 0.0
    service_tier, multiplier = _service_tier_multiplier(ub)
    is_local, entry = _resolve_rates(model_name, overrides=overrides)

    if is_local:
        return {
            "model": model_name or "",
            "is_local": True,
            "pricing_tier": "local",
            "above_200k": False,
            "service_tier": service_tier,
            "service_tier_multiplier": multiplier,
            "estimated_cost_usd": 0.0,
            "uncached_cost_usd": 0.0,
            "cache_savings_usd": 0.0,
            "cache_hit_ratio": cache_hit_ratio,
            "total_prompt_tokens": total_prompt_tokens,
            "uncached_input_tokens": uncached_in,
            "output_tokens": outp,
            "cache_read_tokens": cr,
            "cache_write_tokens": cw_effective,
            "cache_write_5m_tokens": cw5m_tok,
            "cache_write_1h_tokens": cw1h_tok,
            "input_includes_cache_read": input_includes_cache_read,
            "rates_per_mtok": {k: 0.0 for k in _RATE_KEYS},
        }

    # Long-context >200k tier check using per-turn average prompt tokens
    avg_turn_prompt = total_prompt_tokens / turns
    above_200k_rates = entry.get("above_200k")
    is_above_200k = bool(isinstance(above_200k_rates, dict) and avg_turn_prompt > 200_000)
    active_rates = above_200k_rates if is_above_200k else entry
    pricing_tier = f"{entry['tier']}:above_200k" if is_above_200k else str(entry["tier"])

    in_rate = float(active_rates["in_rate"])
    out_rate = float(active_rates["out_rate"])
    cr_rate = float(active_rates["cache_read_rate"])
    cw5m_rate = float(active_rates["cache_write_5m_rate"])
    cw1h_rate = float(active_rates["cache_write_1h_rate"])

    per_million = 1_000_000.0
    raw_cost = (
        uncached_in * in_rate
        + outp * out_rate
        + cr * cr_rate
        + cw5m_tok * cw5m_rate
        + cw1h_tok * cw1h_rate
    ) / per_million
    raw_uncached = (total_prompt_tokens * in_rate + outp * out_rate) / per_million

    estimated_cost = raw_cost * multiplier
    uncached_cost = raw_uncached * multiplier
    cache_savings = max(0.0, uncached_cost - estimated_cost)

    py_res = {
        "model": model_name or "",
        "is_local": False,
        "pricing_tier": pricing_tier,
        "above_200k": is_above_200k,
        "service_tier": service_tier,
        "service_tier_multiplier": multiplier,
        "estimated_cost_usd": round(estimated_cost, 6),
        "uncached_cost_usd": round(uncached_cost, 6),
        "cache_savings_usd": round(cache_savings, 6),
        "cache_hit_ratio": cache_hit_ratio,
        "total_prompt_tokens": total_prompt_tokens,
        "uncached_input_tokens": uncached_in,
        "output_tokens": outp,
        "cache_read_tokens": cr,
        "cache_write_tokens": cw_effective,
        "cache_write_5m_tokens": cw5m_tok,
        "cache_write_1h_tokens": cw1h_tok,
        "input_includes_cache_read": input_includes_cache_read,
        "rates_per_mtok": {
            "in_rate": in_rate,
            "out_rate": out_rate,
            "cache_read_rate": cr_rate,
            "cache_write_5m_rate": cw5m_rate,
            "cache_write_1h_rate": cw1h_rate,
        },
    }
    if rust_mode == "shadow":
        try:
            rs_res = _json.loads(
                get_native_module().estimate_session_cost_json(
                    str(model_name or ""),
                    str(agent or ""),
                    int(input_tokens or 0),
                    int(output_tokens or 0),
                    int(cache_read_tokens or 0),
                    int(cache_write_tokens or 0),
                    int(assistant_turn_count or 1),
                    _json.dumps(usage_breakdown) if isinstance(usage_breakdown, dict) else None,
                    _json.dumps(overrides) if isinstance(overrides, dict) else None,
                )
            )
            if rs_res != py_res:
                _rust_log.warning("ATC_RUST_PRICING shadow diff model=%s py=%s rs=%s", model_name, py_res, rs_res)
        except Exception as exc:
            _rust_log.warning("ATC_RUST_PRICING shadow error: %s", exc)
    return py_res
