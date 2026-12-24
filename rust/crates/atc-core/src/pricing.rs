//! Zero-dependency model pricing & cache-savings estimator for agent trajectories.
//!
//! Faithful port of `src/pricing.py`.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

pub const LOCAL_MODEL_SUBSTRINGS: &[&str] = &[
    "glm", "-exl3", "-4bit", "-8bit", "-gguf", "-mlx", "-awq", "-free", ":free", "35b", "32b",
    "30b", "27b", "14b", "7b", "8b",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RatesPerMtok {
    pub in_rate: f64,
    pub out_rate: f64,
    pub cache_read_rate: f64,
    pub cache_write_5m_rate: f64,
    pub cache_write_1h_rate: f64,
}

#[derive(Debug, Clone)]
struct PricingTierEntry {
    tier: &'static str,
    pattern: Regex,
    rates: RatesPerMtok,
    above_200k: Option<RatesPerMtok>,
}

const DEFAULT_FRONTIER_RATES: RatesPerMtok = RatesPerMtok {
    in_rate: 2.00,
    out_rate: 10.00,
    cache_read_rate: 0.20,
    cache_write_5m_rate: 2.50,
    cache_write_1h_rate: 2.50,
};

static PRICING_TABLE: LazyLock<Vec<PricingTierEntry>> = LazyLock::new(|| {
    let mk = |tier: &'static str,
              pat: &str,
              rates: RatesPerMtok,
              above_200k: Option<RatesPerMtok>| PricingTierEntry {
        tier,
        pattern: Regex::new(&format!("(?i){pat}")).expect("valid pricing regex"),
        rates,
        above_200k,
    };
    vec![
        mk(
            "claude-opus-4.5",
            r"claude-opus-4[-.][56]|claude-opus-5",
            RatesPerMtok {
                in_rate: 5.00,
                out_rate: 25.00,
                cache_read_rate: 0.50,
                cache_write_5m_rate: 6.25,
                cache_write_1h_rate: 10.00,
            },
            None,
        ),
        mk(
            "claude-opus-4",
            r"claude-opus-4|claude-3-opus",
            RatesPerMtok {
                in_rate: 15.00,
                out_rate: 75.00,
                cache_read_rate: 1.50,
                cache_write_5m_rate: 18.75,
                cache_write_1h_rate: 30.00,
            },
            None,
        ),
        mk(
            "claude-sonnet",
            r"claude-sonnet|claude-fable|claude-3[-.][57]-sonnet",
            RatesPerMtok {
                in_rate: 3.00,
                out_rate: 15.00,
                cache_read_rate: 0.30,
                cache_write_5m_rate: 3.75,
                cache_write_1h_rate: 6.00,
            },
            Some(RatesPerMtok {
                in_rate: 6.00,
                out_rate: 22.50,
                cache_read_rate: 0.60,
                cache_write_5m_rate: 7.50,
                cache_write_1h_rate: 12.00,
            }),
        ),
        mk(
            "claude-haiku-4",
            r"claude-haiku-4",
            RatesPerMtok {
                in_rate: 1.00,
                out_rate: 5.00,
                cache_read_rate: 0.10,
                cache_write_5m_rate: 1.25,
                cache_write_1h_rate: 2.00,
            },
            None,
        ),
        mk(
            "claude-haiku",
            r"claude-.*haiku",
            RatesPerMtok {
                in_rate: 0.80,
                out_rate: 4.00,
                cache_read_rate: 0.08,
                cache_write_5m_rate: 1.00,
                cache_write_1h_rate: 1.60,
            },
            None,
        ),
        mk(
            "gpt-5-mini",
            r"gpt-[56].*mini|codex-mini",
            RatesPerMtok {
                in_rate: 0.25,
                out_rate: 2.00,
                cache_read_rate: 0.025,
                cache_write_5m_rate: 0.25,
                cache_write_1h_rate: 0.25,
            },
            None,
        ),
        mk(
            "gpt-5",
            r"gpt-[56]|codex",
            RatesPerMtok {
                in_rate: 1.75,
                out_rate: 14.00,
                cache_read_rate: 0.175,
                cache_write_5m_rate: 1.75,
                cache_write_1h_rate: 1.75,
            },
            None,
        ),
        mk(
            "gpt-4.1-mini",
            r"gpt-4\.1-mini",
            RatesPerMtok {
                in_rate: 0.40,
                out_rate: 1.60,
                cache_read_rate: 0.10,
                cache_write_5m_rate: 0.40,
                cache_write_1h_rate: 0.40,
            },
            None,
        ),
        mk(
            "gpt-4.1",
            r"gpt-4\.1|gpt-4o",
            RatesPerMtok {
                in_rate: 2.00,
                out_rate: 8.00,
                cache_read_rate: 0.50,
                cache_write_5m_rate: 2.00,
                cache_write_1h_rate: 2.00,
            },
            None,
        ),
        mk(
            "o4-mini",
            r"\bo4-mini\b|\bo3-mini\b",
            RatesPerMtok {
                in_rate: 1.10,
                out_rate: 4.40,
                cache_read_rate: 0.275,
                cache_write_5m_rate: 1.10,
                cache_write_1h_rate: 1.10,
            },
            None,
        ),
        mk(
            "o3",
            r"\bo3\b",
            RatesPerMtok {
                in_rate: 2.00,
                out_rate: 8.00,
                cache_read_rate: 0.50,
                cache_write_5m_rate: 2.00,
                cache_write_1h_rate: 2.00,
            },
            None,
        ),
        mk(
            "gemini-pro",
            r"gemini-.*pro",
            RatesPerMtok {
                in_rate: 1.25,
                out_rate: 10.00,
                cache_read_rate: 0.125,
                cache_write_5m_rate: 1.25,
                cache_write_1h_rate: 1.25,
            },
            Some(RatesPerMtok {
                in_rate: 2.50,
                out_rate: 15.00,
                cache_read_rate: 0.25,
                cache_write_5m_rate: 2.50,
                cache_write_1h_rate: 2.50,
            }),
        ),
        mk(
            "gemini-flash",
            r"gemini-.*flash",
            RatesPerMtok {
                in_rate: 0.30,
                out_rate: 2.50,
                cache_read_rate: 0.03,
                cache_write_5m_rate: 0.30,
                cache_write_1h_rate: 0.30,
            },
            None,
        ),
        mk(
            "deepseek",
            r"deepseek",
            RatesPerMtok {
                in_rate: 0.28,
                out_rate: 0.42,
                cache_read_rate: 0.028,
                cache_write_5m_rate: 0.28,
                cache_write_1h_rate: 0.28,
            },
            None,
        ),
        mk(
            "qwen-cloud",
            r"qwen.*max|qwen.*plus",
            RatesPerMtok {
                in_rate: 1.20,
                out_rate: 6.00,
                cache_read_rate: 0.24,
                cache_write_5m_rate: 1.20,
                cache_write_1h_rate: 1.20,
            },
            None,
        ),
    ]
});

static OPENAI_MODEL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)gpt-|(?:\bo[34]\b)|codex").expect("valid openai regex"));

const RATE_KEYS: &[&str] = &[
    "in_rate",
    "out_rate",
    "cache_read_rate",
    "cache_write_5m_rate",
    "cache_write_1h_rate",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CostEstimate {
    pub model: String,
    pub is_local: bool,
    pub pricing_tier: String,
    pub above_200k: bool,
    pub service_tier: String,
    pub service_tier_multiplier: f64,
    pub estimated_cost_usd: f64,
    pub uncached_cost_usd: f64,
    pub cache_savings_usd: f64,
    pub cache_hit_ratio: f64,
    pub total_prompt_tokens: u64,
    pub uncached_input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_5m_tokens: u64,
    pub cache_write_1h_tokens: u64,
    pub input_includes_cache_read: bool,
    pub rates_per_mtok: RatesPerMtok,
}

#[derive(Debug, Clone, Default)]
pub struct CostRequest<'a> {
    pub model_name: &'a str,
    pub agent: &'a str,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub assistant_turn_count: i64,
    pub usage_breakdown: Option<&'a Value>,
    pub overrides: Option<&'a Value>,
}

pub fn is_local_model(model_name: &str) -> bool {
    let norm = model_name.trim().to_ascii_lowercase();
    if norm.is_empty() || norm == "unknown" || norm.starts_with("litellm/") {
        return true;
    }
    LOCAL_MODEL_SUBSTRINGS.iter().any(|tok| norm.contains(tok))
}

fn round_dec(v: f64, decimals: u32) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return if v == 0.0 { 0.0 } else { v };
    }
    let formatted = format!("{v:.prec$}", prec = decimals as usize);
    let parsed = formatted.parse::<f64>().unwrap_or(v);
    if parsed == 0.0 {
        0.0
    } else {
        parsed
    }
}

fn value_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn value_as_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

static OVERRIDE_REGEX_CACHE: LazyLock<RwLock<HashMap<String, Option<Regex>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

#[inline]
fn is_plain_literal_pattern(pat: &str) -> bool {
    pat.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/' | b':' | b'@')
    })
}

fn override_pattern_matches(pk: &str, norm_model: &str) -> bool {
    if pk == norm_model {
        return true;
    }
    if is_plain_literal_pattern(pk) {
        return norm_model.contains(pk);
    }
    if let Ok(guard) = OVERRIDE_REGEX_CACHE.read() {
        if let Some(cached) = guard.get(pk) {
            return cached.as_ref().is_some_and(|rx| rx.is_match(norm_model));
        }
    }
    let compiled = Regex::new(&format!("(?i){pk}")).ok();
    let matched = compiled.as_ref().is_some_and(|rx| rx.is_match(norm_model));
    if let Ok(mut guard) = OVERRIDE_REGEX_CACHE.write() {
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(pk.to_string(), compiled);
    }
    matched
}

fn match_override<'a>(norm_model: &str, overrides: Option<&'a Value>) -> Option<&'a Value> {
    let map = overrides?.as_object()?;
    if map.is_empty() {
        return None;
    }
    if RATE_KEYS.iter().any(|k| map.contains_key(*k)) {
        return overrides;
    }
    for (pat_key, val) in map {
        if !val.is_object() {
            continue;
        }
        let pk = pat_key.trim().to_ascii_lowercase();
        if pk.is_empty() {
            continue;
        }
        if override_pattern_matches(&pk, norm_model) {
            return Some(val);
        }
    }
    None
}

fn rates_from_obj(obj: &serde_json::Map<String, Value>, base: RatesPerMtok) -> RatesPerMtok {
    RatesPerMtok {
        in_rate: obj
            .get("in_rate")
            .and_then(value_as_f64)
            .unwrap_or(base.in_rate),
        out_rate: obj
            .get("out_rate")
            .and_then(value_as_f64)
            .unwrap_or(base.out_rate),
        cache_read_rate: obj
            .get("cache_read_rate")
            .and_then(value_as_f64)
            .unwrap_or(base.cache_read_rate),
        cache_write_5m_rate: obj
            .get("cache_write_5m_rate")
            .and_then(value_as_f64)
            .unwrap_or(base.cache_write_5m_rate),
        cache_write_1h_rate: obj
            .get("cache_write_1h_rate")
            .and_then(value_as_f64)
            .unwrap_or(base.cache_write_1h_rate),
    }
}

fn resolve_rates(
    norm_model: &str,
    overrides: Option<&Value>,
) -> (bool, String, RatesPerMtok, Option<RatesPerMtok>) {
    if let Some(ov_val) = match_override(norm_model, overrides) {
        if let Some(ov) = ov_val.as_object() {
            let tier = ov
                .get("tier")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("override")
                .to_string();
            let base = rates_from_obj(ov, DEFAULT_FRONTIER_RATES);
            let above = ov
                .get("above_200k")
                .and_then(|v| v.as_object())
                .map(|m| rates_from_obj(m, base));
            let is_loc = ov
                .get("is_local")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            return (is_loc, tier, base, above);
        }
    }

    if is_local_model_norm(norm_model) {
        return (
            true,
            "local".to_string(),
            RatesPerMtok {
                in_rate: 0.0,
                out_rate: 0.0,
                cache_read_rate: 0.0,
                cache_write_5m_rate: 0.0,
                cache_write_1h_rate: 0.0,
            },
            None,
        );
    }

    for entry in PRICING_TABLE.iter() {
        if entry.pattern.is_match(norm_model) {
            return (
                false,
                entry.tier.to_string(),
                entry.rates,
                entry.above_200k,
            );
        }
    }

    (
        false,
        "frontier-fallback".to_string(),
        DEFAULT_FRONTIER_RATES,
        None,
    )
}

#[inline]
fn is_local_model_norm(norm: &str) -> bool {
    if norm.is_empty() || norm == "unknown" || norm.starts_with("litellm/") {
        return true;
    }
    LOCAL_MODEL_SUBSTRINGS.iter().any(|tok| norm.contains(tok))
}

fn service_tier_multiplier(usage_breakdown: Option<&Value>) -> (String, f64) {
    let raw_tier = usage_breakdown
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("service_tier"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match raw_tier.as_str() {
        "priority" | "fast" => (raw_tier, 2.0),
        "flex" => ("flex".to_string(), 0.5),
        "" => ("standard".to_string(), 1.0),
        _ => (raw_tier, 1.0),
    }
}

pub fn estimate_session_cost(req: &CostRequest<'_>) -> CostEstimate {
    let norm_model = req.model_name.trim().to_ascii_lowercase();
    let agent_low = req.agent.trim().to_ascii_lowercase();
    let ub = req.usage_breakdown.and_then(|v| v.as_object());

    let inp = req.input_tokens.max(0) as u64;
    let outp = req.output_tokens.max(0) as u64;
    let cr = req.cache_read_tokens.max(0) as u64;
    let cw = req.cache_write_tokens.max(0) as u64;
    let turns = req.assistant_turn_count.max(1) as u64;

    let raw_cw1h = ub
        .and_then(|m| m.get("cache_creation_1h_tokens"))
        .filter(|v| !v.is_null())
        .and_then(value_as_i64);
    let raw_cw5m = ub
        .and_then(|m| m.get("cache_creation_5m_tokens"))
        .filter(|v| !v.is_null())
        .and_then(value_as_i64);

    let (cw1h_tok, cw5m_tok, cw_effective) = if raw_cw1h.is_some() || raw_cw5m.is_some() {
        let mut c1 = raw_cw1h.unwrap_or(0).max(0) as u64;
        let c5 = if cw == 0 {
            raw_cw5m.unwrap_or(0).max(0) as u64
        } else if let Some(v5) = raw_cw5m {
            let mut c5_v = v5.max(0) as u64;
            if cw > c1 + c5_v {
                c5_v += cw - (c1 + c5_v);
            }
            c5_v
        } else {
            c1 = cw.min(c1);
            cw.saturating_sub(c1)
        };
        (c1, c5, c1 + c5)
    } else {
        (0, cw, cw)
    };

    let is_openai_model = OPENAI_MODEL_RE.is_match(&norm_model);
    let input_includes_cache_read = matches!(agent_low.as_str(), "codex" | "copilot-cli")
        || (agent_low.is_empty() && is_openai_model && cw_effective == 0 && inp >= cr);

    let (uncached_in, total_prompt_tokens) = if input_includes_cache_read {
        (inp.saturating_sub(cr), inp.max(cr) + cw_effective)
    } else {
        (inp, inp + cr + cw_effective)
    };

    let cache_hit_ratio = if total_prompt_tokens > 0 {
        round_dec(cr as f64 / total_prompt_tokens as f64, 4)
    } else {
        0.0
    };

    let (service_tier, multiplier) = service_tier_multiplier(req.usage_breakdown);
    let (is_local, tier_name, base_rates, above_rates) = resolve_rates(&norm_model, req.overrides);

    if is_local {
        return CostEstimate {
            model: req.model_name.to_string(),
            is_local: true,
            pricing_tier: "local".to_string(),
            above_200k: false,
            service_tier,
            service_tier_multiplier: multiplier,
            estimated_cost_usd: 0.0,
            uncached_cost_usd: 0.0,
            cache_savings_usd: 0.0,
            cache_hit_ratio,
            total_prompt_tokens,
            uncached_input_tokens: uncached_in,
            output_tokens: outp,
            cache_read_tokens: cr,
            cache_write_tokens: cw_effective,
            cache_write_5m_tokens: cw5m_tok,
            cache_write_1h_tokens: cw1h_tok,
            input_includes_cache_read,
            rates_per_mtok: RatesPerMtok {
                in_rate: 0.0,
                out_rate: 0.0,
                cache_read_rate: 0.0,
                cache_write_5m_rate: 0.0,
                cache_write_1h_rate: 0.0,
            },
        };
    }

    let avg_turn_prompt = total_prompt_tokens as f64 / turns as f64;
    let is_above_200k = above_rates.is_some() && avg_turn_prompt > 200_000.0;
    let active_rates = if is_above_200k {
        above_rates.unwrap()
    } else {
        base_rates
    };
    let pricing_tier = if is_above_200k {
        format!("{tier_name}:above_200k")
    } else {
        tier_name
    };

    let per_million = 1_000_000.0;
    let raw_cost = (uncached_in as f64 * active_rates.in_rate
        + outp as f64 * active_rates.out_rate
        + cr as f64 * active_rates.cache_read_rate
        + cw5m_tok as f64 * active_rates.cache_write_5m_rate
        + cw1h_tok as f64 * active_rates.cache_write_1h_rate)
        / per_million;
    let raw_uncached =
        (total_prompt_tokens as f64 * active_rates.in_rate + outp as f64 * active_rates.out_rate)
            / per_million;

    let estimated_cost = raw_cost * multiplier;
    let uncached_cost = raw_uncached * multiplier;
    let cache_savings = (uncached_cost - estimated_cost).max(0.0);

    CostEstimate {
        model: req.model_name.to_string(),
        is_local: false,
        pricing_tier,
        above_200k: is_above_200k,
        service_tier,
        service_tier_multiplier: multiplier,
        estimated_cost_usd: round_dec(estimated_cost, 6),
        uncached_cost_usd: round_dec(uncached_cost, 6),
        cache_savings_usd: round_dec(cache_savings, 6),
        cache_hit_ratio,
        total_prompt_tokens,
        uncached_input_tokens: uncached_in,
        output_tokens: outp,
        cache_read_tokens: cr,
        cache_write_tokens: cw_effective,
        cache_write_5m_tokens: cw5m_tok,
        cache_write_1h_tokens: cw1h_tok,
        input_includes_cache_read,
        rates_per_mtok: active_rates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_local_vs_frontier_pricing() {
        assert!(is_local_model("GLM-5.3-Flash-EXL3"));
        assert!(is_local_model("unknown"));
        assert!(!is_local_model("claude-opus-4-6"));

        let est = estimate_session_cost(&CostRequest {
            model_name: "claude-opus-4-6",
            agent: "claude-code",
            input_tokens: 10_000,
            output_tokens: 2_000,
            cache_read_tokens: 100_000,
            cache_write_tokens: 20_000,
            assistant_turn_count: 4,
            ..Default::default()
        });
        assert_eq!(est.pricing_tier, "claude-opus-4.5");
        assert!(!est.input_includes_cache_read);
        assert_eq!(est.total_prompt_tokens, 130_000);
        assert!(est.cache_savings_usd > 0.0);
    }

    #[test]
    fn test_codex_openai_and_above_200k() {
        let est = estimate_session_cost(&CostRequest {
            model_name: "gpt-5.4-codex",
            agent: "codex",
            input_tokens: 50_000,
            output_tokens: 1_000,
            cache_read_tokens: 40_000,
            cache_write_tokens: 0,
            assistant_turn_count: 1,
            usage_breakdown: Some(&json!({"service_tier": "priority"})),
            overrides: None,
        });
        assert!(est.input_includes_cache_read);
        assert_eq!(est.uncached_input_tokens, 10_000);
        assert_eq!(est.service_tier_multiplier, 2.0);

        let est2 = estimate_session_cost(&CostRequest {
            model_name: "claude-sonnet-4-6",
            agent: "claude-code",
            input_tokens: 250_000,
            output_tokens: 1_000,
            assistant_turn_count: 1,
            ..Default::default()
        });
        assert!(est2.above_200k);
        assert_eq!(est2.pricing_tier, "claude-sonnet:above_200k");
    }
}
