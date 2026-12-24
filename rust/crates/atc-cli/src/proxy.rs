//! Optional Token-First Local Capture Proxy & ATIF-v1.7 Ingestor (`proxy.rs`).
//!
//! Faithful async Rust port of `src/proxy.py`:
//! - Transparently proxies OpenAI (`/proxy/v1/chat/completions`, `/proxy/v1/responses`),
//!   Anthropic (`/proxy/v1/messages`), and `/proxy/v1/models` to a configured upstream
//!   inference server (vLLM, SGLang, LiteLLM, MLX-LM, Switchyard) via `reqwest`.
//! - Supports BOTH non-streaming JSON and live streaming SSE pass-through while capturing
//!   exact offered `tools[]`, native `system` prompts, `prompt_token_ids`, `completion_token_ids`,
//!   per-token `logprobs`, `nvext.engine_data`, and TTFT / total latency.
//! - Runs Polar `prefix_merging` (`build_polar_traces_from_calls`) with automatic compaction
//!   root splitting (`is_compaction_root = true`).
//! - Scrubs every captured trajectory AND trace message array through `SessionPrivacyFirewall`
//!   BEFORE persisting to PostgreSQL via `store.upsert_proxy_session(...)`.
//! - Converts external `ATIF-v1.0`..`ATIF-v1.8` trajectories (`POST /api/ingest/atif`) into
//!   privacy-scrubbed `NormalizedSession` records via `parse_atif_payload`.
//! - Disabled by default (`CAPTURE_PROXY_ENABLED=false`).

use atc_core::parsers::{finalize_session, FinalizeInput, NormalizedSession, OrderedCounter, ParseConfig};
use atc_core::privacy::SessionPrivacyFirewall;
use atc_db::PostgresTraceStore;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

const MAX_CAPTURED_STREAM_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyConfig {
    pub enabled: bool,
    pub upstream_url: String,
    pub api_key: String,
    pub timeout_sec: u64,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            upstream_url: "http://host.docker.internal:8000/v1".to_string(),
            api_key: String::new(),
            timeout_sec: 300,
        }
    }
}

impl ProxyConfig {
    pub fn from_env() -> Self {
        let raw_en = env::var("CAPTURE_PROXY_ENABLED")
            .unwrap_or_else(|_| "false".to_string())
            .trim()
            .to_ascii_lowercase();
        let enabled = matches!(raw_en.as_str(), "1" | "true" | "yes" | "on");

        let upstream = env::var("CAPTURE_PROXY_UPSTREAM_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                env::var("LLM_BASE_URL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| "http://host.docker.internal:8000/v1".to_string())
            .trim()
            .trim_end_matches('/')
            .to_string();

        let api_key = env::var("CAPTURE_PROXY_API_KEY")
            .unwrap_or_default()
            .trim()
            .to_string();

        let timeout_sec = env::var("CAPTURE_PROXY_TIMEOUT_SEC")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(300)
            .max(10);

        Self {
            enabled,
            upstream_url: upstream,
            api_key,
            timeout_sec,
        }
    }
}

pub fn proxy_status_json(cfg: &ProxyConfig) -> Value {
    json!({
        "enabled": cfg.enabled,
        "upstream_url": cfg.upstream_url,
        "endpoints": {
            "openai_chat": "/proxy/v1/chat/completions",
            "openai_responses": "/proxy/v1/responses",
            "anthropic_messages": "/proxy/v1/messages",
            "models": "/proxy/v1/models",
            "atif_ingest": "/api/ingest/atif",
        }
    })
}

#[derive(Debug, Clone)]
pub struct CapturedModelCall {
    pub call_id: String,
    pub timestamp: String,
    #[allow(dead_code)]
    pub dialect: String,
    pub model: String,
    pub request_messages: Vec<Value>,
    pub response_message: Value,
    pub tools: Vec<Value>,
    pub finish_reason: String,
    pub prompt_token_ids: Vec<i64>,
    pub completion_token_ids: Vec<i64>,
    pub logprobs: Vec<f64>,
    pub engine_data: Map<String, Value>,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub latency_ttft_ms: Option<f64>,
    pub latency_total_ms: Option<f64>,
}

fn parse_config_from_env() -> ParseConfig {
    let media_en = env::var("CAPTURE_MEDIA_ENABLED")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    ParseConfig {
        host_home: env::var("HOST_HOME").ok().filter(|s| !s.is_empty()),
        host_user: env::var("HOST_USER").ok().filter(|s| !s.is_empty()),
        salt: env::var("REDACT_SALT").ok().filter(|s| !s.is_empty()),
        ignore_projects: env::var("TRACE_IGNORE_PROJECTS").ok().filter(|s| !s.is_empty()),
        media_enabled: media_en,
        media_root: None,
    }
}

pub fn normalize_openai_tools(raw_tools: Option<&Value>) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(arr) = raw_tools.and_then(Value::as_array) else {
        return out;
    };
    for t in arr {
        let Some(obj) = t.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) == Some("function")
            && obj.get("function").map(Value::is_object).unwrap_or(false)
        {
            out.push(t.clone());
        } else if let Some(name) = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let params = obj
                .get("parameters")
                .or_else(|| obj.get("input_schema"))
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let desc = obj
                .get("description")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("Invoke {name}."));
            out.push(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                }
            }));
        }
    }
    out
}

fn extract_i64_vec(val: Option<&Value>) -> Vec<i64> {
    val.and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

pub fn extract_token_ids_and_logprobs(
    resp_obj: &Value,
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Map<String, Value>) {
    let p_ids = extract_i64_vec(resp_obj.get("prompt_token_ids"));
    let choice0 = resp_obj
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .filter(|v| v.is_object());

    let c_ids = extract_i64_vec(
        choice0
            .and_then(|c| c.get("token_ids"))
            .or_else(|| resp_obj.get("completion_token_ids"))
            .or_else(|| resp_obj.get("generation_token_ids")),
    );

    let mut lps: Vec<f64> = Vec::new();
    if let Some(lp_obj) = choice0.and_then(|c| c.get("logprobs")).and_then(Value::as_object) {
        if let Some(content_lps) = lp_obj.get("content").and_then(Value::as_array) {
            for entry in content_lps {
                if let Some(v) = entry.get("logprob").and_then(Value::as_f64) {
                    lps.push(v);
                }
            }
        } else if let Some(tok_lps) = lp_obj.get("token_logprobs").and_then(Value::as_array) {
            for v in tok_lps {
                if let Some(f) = v.as_f64() {
                    lps.push(f);
                }
            }
        }
    } else if let Some(top_lps) = resp_obj.get("logprobs").and_then(Value::as_array) {
        for v in top_lps {
            if let Some(f) = v.as_f64() {
                lps.push(f);
            }
        }
    }

    let mut engine_data = Map::new();
    let nvext = resp_obj
        .get("nvext")
        .or_else(|| choice0.and_then(|c| c.get("nvext")));
    if let Some(ed) = nvext
        .and_then(Value::as_object)
        .and_then(|n| n.get("engine_data"))
        .and_then(Value::as_object)
    {
        engine_data = ed.clone();
    }
    if let Some(re_val) = resp_obj.get("routed_experts").filter(|v| v.is_array()) {
        engine_data.insert("routed_experts".to_string(), re_val.clone());
    }

    (p_ids, c_ids, lps, engine_data)
}

fn value_to_string_lossy(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

pub fn extract_openai_chat_call(
    req_body: &Value,
    resp_obj: &Value,
    ttft_ms: Option<f64>,
    total_ms: Option<f64>,
) -> CapturedModelCall {
    let req_msgs: Vec<Value> = req_body
        .get("messages")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|m| m.is_object()).cloned().collect())
        .unwrap_or_default();

    let c0 = resp_obj
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let msg = c0.and_then(|c| c.get("message"));

    let mut asst = Map::new();
    asst.insert("role".to_string(), Value::String("assistant".to_string()));
    asst.insert(
        "content".to_string(),
        Value::String(value_to_string_lossy(msg.and_then(|m| m.get("content")))),
    );
    if let Some(rc) = msg
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        asst.insert("reasoning_content".to_string(), Value::String(rc.to_string()));
    }
    if let Some(tcs) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        asst.insert("tool_calls".to_string(), Value::Array(tcs.clone()));
    }

    let usage = resp_obj.get("usage");
    let p_details = usage.and_then(|u| u.get("prompt_tokens_details"));
    let (p_ids, c_ids, lps, eng) = extract_token_ids_and_logprobs(resp_obj);

    let call_id = resp_obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("call_{}", Utc::now().timestamp_millis()));

    let model = resp_obj
        .get("model")
        .or_else(|| req_body.get("model"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string();

    let finish_reason = c0
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("stop")
        .to_string();

    CapturedModelCall {
        call_id,
        timestamp: Utc::now().to_rfc3339(),
        dialect: "openai_chat".to_string(),
        model,
        request_messages: req_msgs,
        response_message: Value::Object(asst),
        tools: normalize_openai_tools(req_body.get("tools")),
        finish_reason,
        prompt_token_ids: p_ids,
        completion_token_ids: c_ids,
        logprobs: lps,
        engine_data: eng,
        input_tokens: usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        output_tokens: usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        cache_read_tokens: p_details
            .and_then(|p| p.get("cached_tokens"))
            .or_else(|| usage.and_then(|u| u.get("cache_read_tokens")))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        cache_write_tokens: usage
            .and_then(|u| u.get("cache_write_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        latency_ttft_ms: ttft_ms,
        latency_total_ms: total_ms,
    }
}

pub fn extract_anthropic_call(
    req_body: &Value,
    resp_obj: &Value,
    ttft_ms: Option<f64>,
    total_ms: Option<f64>,
) -> CapturedModelCall {
    let mut req_msgs: Vec<Value> = Vec::new();
    match req_body.get("system") {
        Some(Value::String(s)) if !s.trim().is_empty() => {
            req_msgs.push(json!({"role": "system", "content": s.trim()}));
        }
        Some(Value::Array(arr)) => {
            let joined: Vec<&str> = arr
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect();
            let txt = joined.join("\n").trim().to_string();
            if !txt.is_empty() {
                req_msgs.push(json!({"role": "system", "content": txt}));
            }
        }
        _ => {}
    }

    if let Some(raw_msgs) = req_body.get("messages").and_then(Value::as_array) {
        for m in raw_msgs {
            let Some(m_obj) = m.as_object() else {
                continue;
            };
            let role = m_obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            match m_obj.get("content") {
                Some(Value::String(s)) => {
                    req_msgs.push(json!({"role": role, "content": s}));
                }
                Some(Value::Array(blocks)) => {
                    let mut texts: Vec<String> = Vec::new();
                    let mut tcs: Vec<Value> = Vec::new();
                    let mut t_results: Vec<Value> = Vec::new();
                    let mut thinking_parts: Vec<String> = Vec::new();
                    for blk in blocks {
                        let Some(b_obj) = blk.as_object() else {
                            continue;
                        };
                        match b_obj.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = b_obj.get("text").and_then(Value::as_str) {
                                    texts.push(t.to_string());
                                }
                            }
                            Some("thinking") => {
                                if let Some(th) = b_obj.get("thinking").and_then(Value::as_str) {
                                    thinking_parts.push(th.to_string());
                                }
                            }
                            Some("tool_use") => {
                                let args = serde_json::to_string(
                                    b_obj.get("input").unwrap_or(&json!({})),
                                )
                                .unwrap_or_else(|_| "{}".to_string());
                                tcs.push(json!({
                                    "id": b_obj.get("id").and_then(Value::as_str).unwrap_or(""),
                                    "type": "function",
                                    "function": {
                                        "name": b_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                                        "arguments": args,
                                    }
                                }));
                            }
                            Some("tool_result") => {
                                let rc_txt = match b_obj.get("content") {
                                    Some(Value::Array(sub)) => sub
                                        .iter()
                                        .filter_map(|x| x.get("text").and_then(Value::as_str))
                                        .collect::<Vec<_>>()
                                        .join("\n"),
                                    other => value_to_string_lossy(other),
                                };
                                t_results.push(json!({
                                    "role": "tool",
                                    "tool_call_id": b_obj.get("tool_use_id").and_then(Value::as_str).unwrap_or(""),
                                    "is_error": b_obj.get("is_error").and_then(Value::as_bool).unwrap_or(false),
                                    "content": rc_txt,
                                }));
                            }
                            _ => {}
                        }
                    }
                    if !t_results.is_empty() {
                        req_msgs.extend(t_results);
                    }
                    if !texts.is_empty() || !tcs.is_empty() || !thinking_parts.is_empty() {
                        let mut entry = Map::new();
                        entry.insert("role".to_string(), Value::String(role.to_string()));
                        entry.insert("content".to_string(), Value::String(texts.join("\n")));
                        if !thinking_parts.is_empty() {
                            entry.insert(
                                "reasoning_content".to_string(),
                                Value::String(thinking_parts.join("\n\n")),
                            );
                        }
                        if !tcs.is_empty() {
                            entry.insert("tool_calls".to_string(), Value::Array(tcs));
                        }
                        req_msgs.push(Value::Object(entry));
                    }
                }
                _ => {}
            }
        }
    }

    let mut out_texts = Vec::new();
    let mut out_thinking = Vec::new();
    let mut out_tcs = Vec::new();
    if let Some(blocks) = resp_obj.get("content").and_then(Value::as_array) {
        for blk in blocks {
            let Some(b_obj) = blk.as_object() else {
                continue;
            };
            match b_obj.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = b_obj.get("text").and_then(Value::as_str) {
                        out_texts.push(t.to_string());
                    }
                }
                Some("thinking") => {
                    if let Some(th) = b_obj.get("thinking").and_then(Value::as_str) {
                        out_thinking.push(th.to_string());
                    }
                }
                Some("tool_use") => {
                    let args =
                        serde_json::to_string(b_obj.get("input").unwrap_or(&json!({})))
                            .unwrap_or_else(|_| "{}".to_string());
                    out_tcs.push(json!({
                        "id": b_obj.get("id").and_then(Value::as_str).unwrap_or(""),
                        "type": "function",
                        "function": {
                            "name": b_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                            "arguments": args,
                        }
                    }));
                }
                _ => {}
            }
        }
    }

    let mut asst = Map::new();
    asst.insert("role".to_string(), Value::String("assistant".to_string()));
    asst.insert("content".to_string(), Value::String(out_texts.join("\n")));
    if !out_thinking.is_empty() {
        asst.insert(
            "reasoning_content".to_string(),
            Value::String(out_thinking.join("\n\n")),
        );
    }
    if !out_tcs.is_empty() {
        asst.insert("tool_calls".to_string(), Value::Array(out_tcs));
    }

    let usage = resp_obj.get("usage");
    let call_id = resp_obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("msg_{}", Utc::now().timestamp_millis()));
    let model = resp_obj
        .get("model")
        .or_else(|| req_body.get("model"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string();
    let finish_reason = resp_obj
        .get("stop_reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("end_turn")
        .to_string();

    CapturedModelCall {
        call_id,
        timestamp: Utc::now().to_rfc3339(),
        dialect: "anthropic_messages".to_string(),
        model,
        request_messages: req_msgs,
        response_message: Value::Object(asst),
        tools: normalize_openai_tools(req_body.get("tools")),
        finish_reason,
        prompt_token_ids: Vec::new(),
        completion_token_ids: Vec::new(),
        logprobs: Vec::new(),
        engine_data: Map::new(),
        input_tokens: usage
            .and_then(|u| u.get("input_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        output_tokens: usage
            .and_then(|u| u.get("output_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        cache_read_tokens: usage
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        cache_write_tokens: usage
            .and_then(|u| u.get("cache_creation_input_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        latency_ttft_ms: ttft_ms,
        latency_total_ms: total_ms,
    }
}

/// Reassemble an OpenAI streaming SSE response body into a standard Chat Completions JSON
/// object including `content`, `reasoning_content`, `tool_calls`, `usage`, `token_ids`, and `logprobs`.
pub fn assemble_openai_sse_response(raw_sse: &[u8]) -> Value {
    let text = String::from_utf8_lossy(raw_sse);
    let mut resp_id = String::new();
    let mut model = String::new();
    let mut finish_reason = "stop".to_string();
    let mut content_parts: Vec<String> = Vec::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut tc_map: BTreeMap<i64, (String, String, String)> = BTreeMap::new();
    let mut usage = Value::Object(Map::new());
    let mut prompt_token_ids: Vec<i64> = Vec::new();
    let mut completion_token_ids: Vec<i64> = Vec::new();
    let mut logprobs_entries: Vec<Value> = Vec::new();

    for ln in text.lines() {
        let s = ln.trim();
        let Some(rest) = s.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        let Some(c_obj) = chunk.as_object() else {
            continue;
        };
        if resp_id.is_empty() {
            if let Some(id) = c_obj.get("id").and_then(Value::as_str) {
                resp_id = id.to_string();
            }
        }
        if model.is_empty() {
            if let Some(m) = c_obj.get("model").and_then(Value::as_str) {
                model = m.to_string();
            }
        }
        if let Some(u) = c_obj.get("usage").filter(|v| v.is_object()) {
            usage = u.clone();
        }
        if prompt_token_ids.is_empty() {
            if let Some(p_arr) = c_obj.get("prompt_token_ids").and_then(Value::as_array) {
                prompt_token_ids = p_arr.iter().filter_map(Value::as_i64).collect();
            }
        }
        if let Some(choices) = c_obj.get("choices").and_then(Value::as_array) {
            for ch in choices {
                let Some(ch_obj) = ch.as_object() else {
                    continue;
                };
                if let Some(fr) = ch_obj.get("finish_reason").and_then(Value::as_str) {
                    if !fr.is_empty() {
                        finish_reason = fr.to_string();
                    }
                }
                if let Some(tids) = ch_obj.get("token_ids").and_then(Value::as_array) {
                    completion_token_ids.extend(tids.iter().filter_map(Value::as_i64));
                }
                if let Some(lp_arr) = ch_obj
                    .get("logprobs")
                    .and_then(|l| l.get("content"))
                    .and_then(Value::as_array)
                {
                    logprobs_entries.extend(lp_arr.iter().filter(|x| x.is_object()).cloned());
                }
                if let Some(delta) = ch_obj.get("delta").and_then(Value::as_object) {
                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                        content_parts.push(c.to_string());
                    }
                    if let Some(rc) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        reasoning_parts.push(rc.to_string());
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc_delta in tcs {
                            let Some(td_obj) = tc_delta.as_object() else {
                                continue;
                            };
                            let idx = td_obj.get("index").and_then(Value::as_i64).unwrap_or(0);
                            let entry = tc_map.entry(idx).or_insert_with(|| {
                                (String::new(), String::new(), String::new())
                            });
                            if let Some(id) = td_obj.get("id").and_then(Value::as_str) {
                                if !id.is_empty() {
                                    entry.0 = id.to_string();
                                }
                            }
                            if let Some(fn_obj) = td_obj.get("function").and_then(Value::as_object)
                            {
                                if let Some(nm) = fn_obj.get("name").and_then(Value::as_str) {
                                    entry.1.push_str(nm);
                                }
                                if let Some(ar) = fn_obj.get("arguments").and_then(Value::as_str) {
                                    entry.2.push_str(ar);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut msg = Map::new();
    msg.insert("role".to_string(), Value::String("assistant".to_string()));
    msg.insert("content".to_string(), Value::String(content_parts.concat()));
    if !reasoning_parts.is_empty() {
        msg.insert(
            "reasoning_content".to_string(),
            Value::String(reasoning_parts.concat()),
        );
    }
    if !tc_map.is_empty() {
        let tcs: Vec<Value> = tc_map
            .into_values()
            .map(|(id, name, arguments)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                })
            })
            .collect();
        msg.insert("tool_calls".to_string(), Value::Array(tcs));
    }

    let mut choice_out = Map::new();
    choice_out.insert("index".to_string(), json!(0));
    choice_out.insert("message".to_string(), Value::Object(msg));
    choice_out.insert("finish_reason".to_string(), Value::String(finish_reason));
    if !completion_token_ids.is_empty() {
        choice_out.insert("token_ids".to_string(), json!(completion_token_ids));
    }
    if !logprobs_entries.is_empty() {
        choice_out.insert("logprobs".to_string(), json!({"content": logprobs_entries}));
    }

    let mut out = Map::new();
    out.insert("id".to_string(), Value::String(resp_id));
    out.insert("model".to_string(), Value::String(model));
    out.insert(
        "choices".to_string(),
        Value::Array(vec![Value::Object(choice_out)]),
    );
    out.insert("usage".to_string(), usage);
    if !prompt_token_ids.is_empty() {
        out.insert("prompt_token_ids".to_string(), json!(prompt_token_ids));
    }
    Value::Object(out)
}

/// Reassemble an Anthropic Messages SSE response into a standard Anthropic response JSON object.
pub fn assemble_anthropic_sse_response(raw_sse: &[u8]) -> Value {
    let text = String::from_utf8_lossy(raw_sse);
    let mut id = String::new();
    let mut model = String::new();
    let mut stop_reason = "end_turn".to_string();
    let mut input_tokens: i64 = 0;
    let mut output_tokens: i64 = 0;
    let mut cache_read: i64 = 0;
    let mut cache_create: i64 = 0;
    let mut blocks: BTreeMap<i64, (String, String, String, String)> = BTreeMap::new();

    for ln in text.lines() {
        let s = ln.trim();
        let Some(rest) = s.strip_prefix("data:") else {
            continue;
        };
        let Ok(ev) = serde_json::from_str::<Value>(rest.trim()) else {
            continue;
        };
        match ev.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                if let Some(m) = ev.get("message") {
                    if let Some(v) = m.get("id").and_then(Value::as_str) {
                        id = v.to_string();
                    }
                    if let Some(v) = m.get("model").and_then(Value::as_str) {
                        model = v.to_string();
                    }
                    if let Some(u) = m.get("usage") {
                        input_tokens = u.get("input_tokens").and_then(Value::as_i64).unwrap_or(0);
                        cache_read = u
                            .get("cache_read_input_tokens")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        cache_create = u
                            .get("cache_creation_input_tokens")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                    }
                }
            }
            Some("content_block_start") => {
                let idx = ev.get("index").and_then(Value::as_i64).unwrap_or(0);
                if let Some(cb) = ev.get("content_block") {
                    let btype = cb.get("type").and_then(Value::as_str).unwrap_or("text").to_string();
                    let bid = cb.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                    let bname = cb.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    let init_txt = cb
                        .get("text")
                        .or_else(|| cb.get("thinking"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    blocks.insert(idx, (btype, bid, bname, init_txt));
                }
            }
            Some("content_block_delta") => {
                let idx = ev.get("index").and_then(Value::as_i64).unwrap_or(0);
                let entry = blocks.entry(idx).or_insert_with(|| {
                    ("text".to_string(), String::new(), String::new(), String::new())
                });
                if let Some(delta) = ev.get("delta") {
                    if let Some(t) = delta.get("text").and_then(Value::as_str) {
                        entry.3.push_str(t);
                    } else if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                        entry.3.push_str(t);
                    } else if let Some(j) = delta.get("partial_json").and_then(Value::as_str) {
                        entry.3.push_str(j);
                    }
                }
            }
            Some("message_delta") => {
                if let Some(sr) = ev
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    stop_reason = sr.to_string();
                }
                if let Some(u) = ev.get("usage") {
                    if let Some(ot) = u.get("output_tokens").and_then(Value::as_i64) {
                        output_tokens = ot;
                    }
                }
            }
            _ => {}
        }
    }

    let content: Vec<Value> = blocks
        .into_values()
        .map(|(btype, bid, bname, buf)| match btype.as_str() {
            "thinking" => json!({"type": "thinking", "thinking": buf}),
            "tool_use" => {
                let parsed_in = serde_json::from_str::<Value>(&buf).unwrap_or_else(|_| json!({}));
                json!({"type": "tool_use", "id": bid, "name": bname, "input": parsed_in})
            }
            _ => json!({"type": "text", "text": buf}),
        })
        .collect();

    json!({
        "id": id,
        "model": model,
        "stop_reason": stop_reason,
        "content": content,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_create,
        }
    })
}

/// Polar `prefix_merging` trajectory builder modeled on `ProRL-Agent-Server` & `NeMo RL`.
///
/// - Merges consecutive append-only calls whose `prompt_token_ids` start with the previous
///   call's `prompt_ids + response_ids` (or message-count append-only fallback).
/// - Sets `loss_mask = 1` on sampled completion tokens and `0` on interstitial copied tokens,
///   aligning `response_logprobs` with `0.0` placeholders on interstitial positions.
/// - Starts a fresh trace root (`is_compaction_root = true`) whenever prefix continuity breaks.
pub fn build_polar_traces_from_calls(calls: &[CapturedModelCall]) -> Vec<Value> {
    if calls.is_empty() {
        return Vec::new();
    }

    struct TraceAccum {
        prompt_ids: Vec<i64>,
        response_ids: Vec<i64>,
        loss_mask: Vec<i64>,
        response_logprobs: Vec<f64>,
        prompt_messages: Vec<Value>,
        response_messages: Vec<Value>,
        tools: Vec<Value>,
        finish_reason: String,
        is_compaction_root: bool,
        completions_engine: Vec<Value>,
    }

    let mut traces: Vec<TraceAccum> = Vec::new();
    let mut prev_full_ids: Vec<i64> = Vec::new();
    let mut prev_msg_count: usize = 0;

    for call in calls {
        let p_ids = call.prompt_token_ids.clone();
        let c_ids = call.completion_token_ids.clone();
        let mut lps = call.logprobs.clone();
        if !c_ids.is_empty() && lps.len() != c_ids.len() {
            lps.resize(c_ids.len(), 0.0);
        }

        let can_merge = if !traces.is_empty() {
            if !prev_full_ids.is_empty() && !p_ids.is_empty() {
                p_ids.len() >= prev_full_ids.len() && p_ids[..prev_full_ids.len()] == prev_full_ids[..]
            } else if prev_full_ids.is_empty() && p_ids.is_empty() {
                call.request_messages.len() >= prev_msg_count
            } else {
                false
            }
        } else {
            false
        };

        if can_merge {
            if let Some(cur) = traces.last_mut() {
                if !prev_full_ids.is_empty() && !p_ids.is_empty() {
                    let interstitial = &p_ids[prev_full_ids.len()..];
                    cur.response_ids.extend_from_slice(interstitial);
                    cur.loss_mask
                        .extend(std::iter::repeat_n(0i64, interstitial.len()));
                    cur.response_logprobs
                        .extend(std::iter::repeat_n(0.0f64, interstitial.len()));
                    cur.response_ids.extend_from_slice(&c_ids);
                    cur.loss_mask.extend(std::iter::repeat_n(1i64, c_ids.len()));
                    cur.response_logprobs.extend_from_slice(&lps);
                    prev_full_ids = p_ids;
                    prev_full_ids.extend_from_slice(&c_ids);
                }
                if call.request_messages.len() > prev_msg_count {
                    cur.response_messages
                        .extend_from_slice(&call.request_messages[prev_msg_count..]);
                }
                cur.response_messages.push(call.response_message.clone());
                cur.finish_reason = call.finish_reason.clone();
                cur.completions_engine
                    .push(Value::Object(call.engine_data.clone()));
                prev_msg_count = call.request_messages.len() + 1;
            }
        } else {
            let is_compaction = !traces.is_empty();
            let loss_mask = vec![1i64; c_ids.len()];
            let mut next_full = p_ids.clone();
            next_full.extend_from_slice(&c_ids);

            traces.push(TraceAccum {
                prompt_ids: p_ids,
                response_ids: c_ids,
                loss_mask,
                response_logprobs: lps,
                prompt_messages: call.request_messages.clone(),
                response_messages: vec![call.response_message.clone()],
                tools: call.tools.clone(),
                finish_reason: call.finish_reason.clone(),
                is_compaction_root: is_compaction,
                completions_engine: vec![Value::Object(call.engine_data.clone())],
            });
            prev_full_ids = next_full;
            prev_msg_count = call.request_messages.len() + 1;
        }
    }

    traces
        .into_iter()
        .map(|t| {
            json!({
                "prompt_ids": t.prompt_ids,
                "response_ids": t.response_ids,
                "loss_mask": t.loss_mask,
                "response_logprobs": t.response_logprobs,
                "prompt_messages": t.prompt_messages,
                "response_messages": t.response_messages,
                "tools": t.tools,
                "finish_reason": t.finish_reason,
                "is_compaction_root": t.is_compaction_root,
                "engine_data": {"completions": t.completions_engine},
            })
        })
        .collect()
}

/// Thread-safe in-memory call buffer that merges proxy calls into a privacy-scrubbed
/// `NormalizedSession`.
#[derive(Default)]
pub struct CaptureProxyStore {
    sessions: Mutex<HashMap<String, Vec<CapturedModelCall>>>,
}

impl CaptureProxyStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn derive_session_id(&self, headers: &HeaderMap, req_body: &Value) -> String {
        for hk in ["x-trace-session-id", "x-session-id", "x-conversation-id"] {
            if let Some(val) = headers
                .get(hk)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return val.chars().take(80).collect();
            }
        }
        let first_u = req_body
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find(|m| {
                    m.get("role").and_then(Value::as_str) == Some("user")
                })
            })
            .map(|m| {
                value_to_string_lossy(m.get("content"))
                    .chars()
                    .take(200)
                    .collect::<String>()
            })
            .unwrap_or_default();
        let sys_s: String = value_to_string_lossy(req_body.get("system"))
            .chars()
            .take(120)
            .collect();
        let digest = hex::encode(Sha256::digest(format!("{sys_s}|{first_u}").as_bytes()));
        format!("px-{}", &digest[..16])
    }

    pub fn record_call(
        &self,
        session_id: &str,
        call: CapturedModelCall,
        harness: &str,
        cwd: &str,
    ) -> Option<NormalizedSession> {
        let calls_snapshot = {
            let mut guard = self.sessions.lock().ok()?;
            let entry = guard.entry(session_id.to_string()).or_default();
            entry.push(call);
            entry.clone()
        };

        let latest = calls_snapshot.last()?;
        let mut full_msgs = latest.request_messages.clone();
        full_msgs.push(latest.response_message.clone());

        let mut models_counter = OrderedCounter::new();
        let mut in_tok = 0i64;
        let mut out_tok = 0i64;
        let mut cr_tok = 0i64;
        let mut cw_tok = 0i64;
        let mut all_tools: BTreeMap<String, Value> = BTreeMap::new();

        for c in &calls_snapshot {
            if !c.model.is_empty() {
                models_counter.inc(&c.model);
            }
            in_tok += c.input_tokens;
            out_tok += c.output_tokens;
            cr_tok += c.cache_read_tokens;
            cw_tok += c.cache_write_tokens;
            for t in &c.tools {
                if let Some(nm) = t
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    all_tools.insert(nm.to_string(), t.clone());
                }
            }
        }

        let mut traces = build_polar_traces_from_calls(&calls_snapshot);
        let agent_label = if !harness.is_empty() && harness != "proxy" {
            format!("proxy:{harness}")
        } else {
            "proxy".to_string()
        };

        // Pre-storage privacy scrubbing of trace prompt_messages & response_messages!
        let pcfg = parse_config_from_env();
        let fw_sid = format!("{agent_label}:{session_id}");
        let mut tr_fw = SessionPrivacyFirewall::new(
            &fw_sid,
            if cwd.is_empty() { None } else { Some(cwd) },
            &[],
            pcfg.host_home.as_deref(),
            pcfg.host_user.as_deref(),
            pcfg.salt.as_deref(),
        );
        for tr in &mut traces {
            if let Some(obj) = tr.as_object_mut() {
                if let Some(pm) = obj.get("prompt_messages").and_then(Value::as_array) {
                    let scrubbed = tr_fw.scrub_messages(pm);
                    obj.insert("prompt_messages".to_string(), Value::Array(scrubbed));
                }
                if let Some(rm) = obj.get("response_messages").and_then(Value::as_array) {
                    let scrubbed = tr_fw.scrub_messages(rm);
                    obj.insert("response_messages".to_string(), Value::Array(scrubbed));
                }
            }
        }

        let start_slice = calls_snapshot.len().saturating_sub(200);
        let turn_metrics: Vec<Value> = calls_snapshot[start_slice..]
            .iter()
            .map(|c| {
                json!({
                    "timestamp": c.timestamp,
                    "input_tokens": c.input_tokens,
                    "output_tokens": c.output_tokens,
                    "cache_read_tokens": c.cache_read_tokens,
                    "cache_write_tokens": c.cache_write_tokens,
                    "latency_ttft_ms": c.latency_ttft_ms,
                    "latency_total_ms": c.latency_total_ms,
                })
            })
            .collect();

        let token_capture_calls: Vec<Value> = calls_snapshot
            .iter()
            .map(|c| {
                json!({
                    "call_id": c.call_id,
                    "prompt_token_ids": c.prompt_token_ids,
                    "completion_token_ids": c.completion_token_ids,
                    "logprobs": c.logprobs,
                    "finish_reason": c.finish_reason,
                    "engine_data": Value::Object(c.engine_data.clone()),
                })
            })
            .collect();

        let has_token_ids = calls_snapshot
            .iter()
            .any(|c| !c.prompt_token_ids.is_empty() || !c.completion_token_ids.is_empty());
        let compaction_roots = traces
            .iter()
            .filter(|tr| tr.get("is_compaction_root").and_then(Value::as_bool) == Some(true))
            .count();

        let mut extra_metadata = Map::new();
        extra_metadata.insert(
            "capture_source".to_string(),
            Value::String("local_proxy".to_string()),
        );
        extra_metadata.insert("turn_metrics".to_string(), Value::Array(turn_metrics));
        extra_metadata.insert(
            "token_capture".to_string(),
            json!({
                "call_count": calls_snapshot.len(),
                "has_token_ids": has_token_ids,
                "compaction_roots": compaction_roots,
                "calls": token_capture_calls,
                "traces": traces,
            }),
        );

        let src_key = format!("proxy://{agent_label}/{session_id}");
        finalize_session(
            FinalizeInput {
                agent: &agent_label,
                raw_session_id: session_id,
                source_key: &src_key,
                raw_messages: full_msgs,
                parent_session_id: None,
                is_subagent: false,
                raw_cwd: cwd,
                raw_title: "",
                models_counter,
                started_at: Some(Value::String(calls_snapshot[0].timestamp.clone())),
                updated_at: Some(Value::String(latest.timestamp.clone())),
                input_tokens: in_tok,
                output_tokens: out_tok,
                cache_read_tokens: cr_tok,
                cache_write_tokens: cw_tok,
                captured_tools: all_tools.into_values().collect(),
                extra_metadata,
            },
            &pcfg,
        )
    }
}

/// Shared runtime state for the optional capture proxy.
pub struct ProxyState {
    pub config: ProxyConfig,
    pub http_client: reqwest::Client,
    pub capture_store: Arc<CaptureProxyStore>,
    pub db_store: PostgresTraceStore,
}

impl ProxyState {
    pub fn new(config: ProxyConfig, db_store: PostgresTraceStore) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_sec))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config,
            http_client,
            capture_store: Arc::new(CaptureProxyStore::new()),
            db_store,
        }
    }
}

fn build_upstream_headers(headers: &HeaderMap, config: &ProxyConfig) -> reqwest::header::HeaderMap {
    let mut out = reqwest::header::HeaderMap::new();
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    if let Ok(v) = reqwest::header::HeaderValue::from_str(ct) {
        out.insert(reqwest::header::CONTENT_TYPE, v);
    }
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Ok(v) = reqwest::header::HeaderValue::from_str(auth) {
            out.insert(reqwest::header::AUTHORIZATION, v);
        }
    } else if !config.api_key.is_empty() {
        if let Ok(v) =
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", config.api_key))
        {
            out.insert(reqwest::header::AUTHORIZATION, v);
        }
    }
    for name in ["anthropic-version", "anthropic-beta", "x-api-key", "accept"] {
        if let Some(raw) = headers.get(name).and_then(|v| v.to_str().ok()) {
            if let (Ok(hn), Ok(hv)) = (
                reqwest::header::HeaderName::from_bytes(name.as_bytes()),
                reqwest::header::HeaderValue::from_str(raw),
            ) {
                out.insert(hn, hv);
            }
        }
    }
    out
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "transfer-encoding" | "connection" | "keep-alive" | "content-length"
    )
}

fn proxy_disabled_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({
            "error": "capture proxy disabled (set CAPTURE_PROXY_ENABLED=true)"
        })),
    )
        .into_response()
}

pub async fn handle_proxy_models(proxy: &ProxyState, headers: &HeaderMap) -> Response {
    if !proxy.config.enabled {
        return proxy_disabled_response();
    }
    let url = format!("{}/models", proxy.config.upstream_url.trim_end_matches('/'));
    let fwd_headers = build_upstream_headers(headers, &proxy.config);
    let resp = match proxy.http_client.get(&url).headers(fwd_headers).send().await {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": format!("proxy upstream error: {err}")})),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let body = resp.bytes().await.unwrap_or_default();
    let mut out = Response::new(Body::from(body));
    *out.status_mut() = status;
    if let Ok(hv) = HeaderValue::from_str(&ct) {
        out.headers_mut().insert(HeaderName::from_static("content-type"), hv);
    }
    out.headers_mut()
        .insert(HeaderName::from_static("cache-control"), HeaderValue::from_static("no-store"));
    out
}

pub async fn handle_proxy_post(
    proxy: &ProxyState,
    subpath: &str,
    headers: &HeaderMap,
    raw_body: Bytes,
) -> Response {
    if !proxy.config.enabled {
        return proxy_disabled_response();
    }

    let req_json: Value = match serde_json::from_slice::<Value>(&raw_body) {
        Ok(v) if v.is_object() => v,
        Ok(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "JSON body must be an object"})),
            )
                .into_response();
        }
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("invalid JSON body: {err}")})),
            )
                .into_response();
        }
    };

    let is_stream = req_json
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let url = format!(
        "{}/{}",
        proxy.config.upstream_url.trim_end_matches('/'),
        subpath.trim_start_matches('/')
    );
    let fwd_headers = build_upstream_headers(headers, &proxy.config);
    let t0 = Instant::now();

    let upstream_resp = match proxy
        .http_client
        .post(&url)
        .headers(fwd_headers)
        .body(raw_body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": format!("proxy upstream error: {err}")})),
            )
                .into_response();
        }
    };

    let status_u16 = upstream_resp.status().as_u16();
    let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    let resp_headers: Vec<(String, String)> = upstream_resp
        .headers()
        .iter()
        .filter_map(|(k, v)| {
            let ks = k.as_str();
            if is_hop_by_hop(ks) {
                return None;
            }
            v.to_str().ok().map(|vs| (ks.to_string(), vs.to_string()))
        })
        .collect();

    let sid = proxy.capture_store.derive_session_id(headers, &req_json);
    let harness: String = headers
        .get("x-trace-harness")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("proxy")
        .chars()
        .take(40)
        .collect();
    let cwd_hdr = headers
        .get("x-trace-cwd")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let is_anthropic = subpath == "messages";

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let capture_store = Arc::clone(&proxy.capture_store);
        let db_store = proxy.db_store.clone();
        let mut byte_stream = upstream_resp.bytes_stream();

        tokio::spawn(async move {
            let mut captured = Vec::<u8>::new();
            let mut ttft_ms: Option<f64> = None;

            while let Some(item) = byte_stream.next().await {
                match item {
                    Ok(chunk) => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
                        }
                        if captured.len() + chunk.len() <= MAX_CAPTURED_STREAM_BYTES {
                            captured.extend_from_slice(&chunk);
                        }
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx
                            .send(Err(std::io::Error::other(err.to_string())))
                            .await;
                        break;
                    }
                }
            }
            drop(tx);

            let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            if (200..300).contains(&status_u16) && !captured.is_empty() {
                persist_captured_response(
                    &capture_store,
                    &db_store,
                    &sid,
                    &harness,
                    &cwd_hdr,
                    &req_json,
                    &captured,
                    true,
                    is_anthropic,
                    ttft_ms,
                    total_ms,
                )
                .await;
            }
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
        *resp.status_mut() = status;
        for (k, v) in resp_headers {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.as_bytes()),
                HeaderValue::from_str(&v),
            ) {
                resp.headers_mut().insert(hn, hv);
            }
        }
        resp.headers_mut().insert(
            HeaderName::from_static("cache-control"),
            HeaderValue::from_static("no-store"),
        );
        return resp;
    }

    // Non-streaming JSON pass-through
    let full_bytes = match upstream_resp.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": format!("proxy upstream read error: {err}")})),
            )
                .into_response();
        }
    };
    let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    if (200..300).contains(&status_u16) && !full_bytes.is_empty() {
        let capture_store = Arc::clone(&proxy.capture_store);
        let db_store = proxy.db_store.clone();
        let bytes_copy = full_bytes.clone();
        tokio::spawn(async move {
            persist_captured_response(
                &capture_store,
                &db_store,
                &sid,
                &harness,
                &cwd_hdr,
                &req_json,
                &bytes_copy,
                false,
                is_anthropic,
                Some(total_ms),
                total_ms,
            )
            .await;
        });
    }

    let mut resp = Response::new(Body::from(full_bytes));
    *resp.status_mut() = status;
    for (k, v) in resp_headers {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            resp.headers_mut().insert(hn, hv);
        }
    }
    resp.headers_mut().insert(
        HeaderName::from_static("cache-control"),
        HeaderValue::from_static("no-store"),
    );
    resp
}

#[allow(clippy::too_many_arguments)]
async fn persist_captured_response(
    capture_store: &CaptureProxyStore,
    db_store: &PostgresTraceStore,
    sid: &str,
    harness: &str,
    cwd: &str,
    req_json: &Value,
    raw_resp: &[u8],
    is_stream: bool,
    is_anthropic: bool,
    ttft_ms: Option<f64>,
    total_ms: f64,
) {
    let cap_call = if is_anthropic {
        let resp_obj = if is_stream {
            assemble_anthropic_sse_response(raw_resp)
        } else {
            match serde_json::from_slice::<Value>(raw_resp) {
                Ok(v) => v,
                Err(err) => {
                    warn!("Proxy Anthropic response parse error: {err}");
                    return;
                }
            }
        };
        extract_anthropic_call(req_json, &resp_obj, ttft_ms, Some(total_ms))
    } else {
        let resp_obj = if is_stream {
            assemble_openai_sse_response(raw_resp)
        } else {
            match serde_json::from_slice::<Value>(raw_resp) {
                Ok(v) => v,
                Err(err) => {
                    warn!("Proxy OpenAI response parse error: {err}");
                    return;
                }
            }
        };
        extract_openai_chat_call(req_json, &resp_obj, ttft_ms, Some(total_ms))
    };

    if let Some(norm) = capture_store.record_call(sid, cap_call, harness, cwd) {
        if let Err(err) = db_store.upsert_proxy_session(&norm).await {
            warn!("Proxy capture persist error: {err}");
        }
    }
}

// ---------------------------------------------------------------------------
// ATIF-v1.7 External Trajectory Ingestor (`POST /api/ingest/atif`)
// ---------------------------------------------------------------------------

/// Convert an external `ATIF-v1.0`..`ATIF-v1.8` trajectory JSON object (e.g. from NeMo Gym,
/// Harbor, Switchyard, or NeMo-Relay) into a privacy-scrubbed `NormalizedSession`.
pub fn parse_atif_payload(
    atif_obj: &Value,
    source_key: Option<&str>,
) -> Result<NormalizedSession, String> {
    let Some(obj) = atif_obj.as_object() else {
        return Err("ATIF payload must be a JSON object".to_string());
    };
    let Some(steps) = obj.get("steps").and_then(Value::as_array) else {
        return Err("ATIF payload missing non-empty steps array".to_string());
    };
    if steps.is_empty() {
        return Err("ATIF steps array is empty".to_string());
    }

    let agent_obj = obj.get("agent").and_then(Value::as_object);
    let agent_name = agent_obj
        .and_then(|a| a.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("atif");
    let agent_ver = agent_obj
        .and_then(|a| a.get("version"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let default_model = agent_obj
        .and_then(|a| a.get("model_name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let captured_tools =
        normalize_openai_tools(agent_obj.and_then(|a| a.get("tool_definitions")));

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut models = OrderedCounter::new();
    let mut in_tok = 0i64;
    let mut out_tok = 0i64;
    let mut cr_tok = 0i64;
    let mut turn_metrics: Vec<Value> = Vec::new();
    let mut token_capture_calls: Vec<Value> = Vec::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;

    for st in steps {
        let Some(st_obj) = st.as_object() else {
            continue;
        };
        let src = st_obj
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if let Some(ts) = st_obj
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if min_ts.as_deref().map(|m| ts < m).unwrap_or(true) {
                min_ts = Some(ts.to_string());
            }
            if max_ts.as_deref().map(|m| ts > m).unwrap_or(true) {
                max_ts = Some(ts.to_string());
            }
        }

        let msg_text = match st_obj.get("message") {
            Some(Value::Array(parts)) => parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            other => value_to_string_lossy(other),
        };

        match src.as_str() {
            "system" => {
                raw_messages.push(json!({"role": "system", "content": msg_text}));
            }
            "user" => {
                raw_messages.push(json!({"role": "user", "content": msg_text}));
            }
            "agent" => {
                let st_model = st_obj
                    .get("model_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_model);
                if !st_model.is_empty() {
                    models.inc(st_model);
                }
                let mut am = Map::new();
                am.insert("role".to_string(), Value::String("assistant".to_string()));
                am.insert("content".to_string(), Value::String(msg_text));
                if let Some(rc) = st_obj
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    am.insert("reasoning_content".to_string(), Value::String(rc.to_string()));
                }

                if let Some(tcs) = st_obj.get("tool_calls").and_then(Value::as_array) {
                    let step_id = value_to_string_lossy(st_obj.get("step_id"));
                    let converted: Vec<Value> = tcs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, tc)| {
                            let tc_obj = tc.as_object()?;
                            let fn_name = tc_obj
                                .get("function_name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())?;
                            let cid = tc_obj
                                .get("tool_call_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("call_{step_id}_{i}"));
                            let args_str = match tc_obj.get("arguments") {
                                Some(v @ Value::Object(_)) => {
                                    serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
                                }
                                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                                _ => "{}".to_string(),
                            };
                            Some(json!({
                                "id": cid,
                                "type": "function",
                                "function": {"name": fn_name, "arguments": args_str},
                            }))
                        })
                        .collect();
                    if !converted.is_empty() {
                        am.insert("tool_calls".to_string(), Value::Array(converted));
                    }
                }
                raw_messages.push(Value::Object(am));

                if let Some(results) = st_obj
                    .get("observation")
                    .and_then(|o| o.get("results"))
                    .and_then(Value::as_array)
                {
                    for res in results {
                        let Some(r_obj) = res.as_object() else {
                            continue;
                        };
                        let rc_txt = match r_obj.get("content") {
                            Some(Value::Array(parts)) => parts
                                .iter()
                                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n"),
                            other => value_to_string_lossy(other),
                        };
                        let is_err = r_obj
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                            || r_obj
                                .get("extra")
                                .and_then(|e| e.get("is_error"))
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": r_obj.get("source_call_id").and_then(Value::as_str).unwrap_or(""),
                            "is_error": is_err,
                            "content": rc_txt,
                        }));
                    }
                }

                if let Some(met) = st_obj.get("metrics").and_then(Value::as_object) {
                    let pt = met.get("prompt_tokens").and_then(Value::as_i64).unwrap_or(0);
                    let ct = met
                        .get("completion_tokens")
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                    let crt = met.get("cached_tokens").and_then(Value::as_i64).unwrap_or(0);
                    in_tok += pt;
                    out_tok += ct;
                    cr_tok += crt;
                    turn_metrics.push(json!({
                        "timestamp": st_obj.get("timestamp").and_then(Value::as_str),
                        "input_tokens": pt,
                        "output_tokens": ct,
                        "cache_read_tokens": crt,
                    }));
                    if met.get("prompt_token_ids").map(Value::is_array).unwrap_or(false)
                        || met
                            .get("completion_token_ids")
                            .map(Value::is_array)
                            .unwrap_or(false)
                    {
                        let p_ids = extract_i64_vec(met.get("prompt_token_ids"));
                        let c_ids = extract_i64_vec(met.get("completion_token_ids"));
                        let lps: Vec<f64> = met
                            .get("logprobs")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(Value::as_f64).collect())
                            .unwrap_or_default();
                        token_capture_calls.push(json!({
                            "call_id": format!("atif-step-{}", value_to_string_lossy(st_obj.get("step_id"))),
                            "prompt_token_ids": p_ids,
                            "completion_token_ids": c_ids,
                            "logprobs": lps,
                        }));
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(fm) = obj.get("final_metrics").and_then(Value::as_object) {
        in_tok = in_tok.max(
            fm.get("total_prompt_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0),
        );
        out_tok = out_tok.max(
            fm.get("total_completion_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0),
        );
        cr_tok = cr_tok.max(
            fm.get("total_cached_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0),
        );
    }

    let raw_sid = obj
        .get("trajectory_id")
        .or_else(|| obj.get("session_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            let serialized = serde_json::to_string(atif_obj).unwrap_or_default();
            let digest = hex::encode(Sha256::digest(serialized.as_bytes()));
            format!("atif-{}", &digest[..16])
        });

    let eff_source_key = source_key
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("atif://{raw_sid}"));

    if models.is_empty() {
        models.inc(default_model);
    }

    let mut extra_metadata = Map::new();
    extra_metadata.insert(
        "capture_source".to_string(),
        Value::String("atif_ingest".to_string()),
    );
    extra_metadata.insert(
        "atif_schema_version".to_string(),
        Value::String(
            obj.get("schema_version")
                .and_then(Value::as_str)
                .unwrap_or("ATIF-v1.7")
                .to_string(),
        ),
    );
    if !agent_ver.is_empty() {
        extra_metadata.insert(
            "harness_version".to_string(),
            Value::String(agent_ver.to_string()),
        );
    }
    if !turn_metrics.is_empty() {
        extra_metadata.insert("turn_metrics".to_string(), Value::Array(turn_metrics));
    }
    if !token_capture_calls.is_empty() {
        extra_metadata.insert(
            "token_capture".to_string(),
            json!({
                "call_count": token_capture_calls.len(),
                "has_token_ids": true,
                "calls": token_capture_calls,
            }),
        );
    }

    let pcfg = parse_config_from_env();
    finalize_session(
        FinalizeInput {
            agent: agent_name,
            raw_session_id: &raw_sid,
            source_key: &eff_source_key,
            raw_messages,
            parent_session_id: None,
            is_subagent: false,
            raw_cwd: "",
            raw_title: "",
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: 0,
            captured_tools,
            extra_metadata,
        },
        &pcfg,
    )
    .ok_or_else(|| "ATIF trajectory did not produce a valid user+assistant session".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polar_prefix_merging_and_compaction_root_split() {
        let c1 = CapturedModelCall {
            call_id: "c1".into(),
            timestamp: "2026-12-24T00:00:00Z".into(),
            dialect: "openai_chat".into(),
            model: "qwen3-coder".into(),
            request_messages: vec![json!({"role": "user", "content": "Run pytest"})],
            response_message: json!({"role": "assistant", "content": "Running pytest"}),
            tools: vec![],
            finish_reason: "tool_calls".into(),
            prompt_token_ids: vec![1, 2, 3],
            completion_token_ids: vec![4, 5],
            logprobs: vec![-0.1, -0.2],
            engine_data: Map::new(),
            input_tokens: 3,
            output_tokens: 2,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            latency_ttft_ms: Some(12.0),
            latency_total_ms: Some(30.0),
        };
        // Append-only turn 2 (prefix matches [1,2,3,4,5], interstitial [6,7])
        let c2 = CapturedModelCall {
            call_id: "c2".into(),
            prompt_token_ids: vec![1, 2, 3, 4, 5, 6, 7],
            completion_token_ids: vec![8, 9],
            logprobs: vec![-0.3, -0.4],
            request_messages: vec![
                json!({"role": "user", "content": "Run pytest"}),
                json!({"role": "assistant", "content": "Running pytest"}),
                json!({"role": "tool", "tool_call_id": "t1", "content": "1 passed"}),
            ],
            response_message: json!({"role": "assistant", "content": "All tests pass"}),
            finish_reason: "stop".into(),
            ..c1.clone()
        };
        // Compaction break on turn 3 (new prompt root [99, 100])
        let c3 = CapturedModelCall {
            call_id: "c3".into(),
            prompt_token_ids: vec![99, 100],
            completion_token_ids: vec![101],
            logprobs: vec![-0.05],
            request_messages: vec![json!({"role": "user", "content": "Compacted summary"})],
            response_message: json!({"role": "assistant", "content": "Continuing"}),
            finish_reason: "stop".into(),
            ..c1.clone()
        };

        let traces = build_polar_traces_from_calls(&[c1, c2, c3]);
        assert_eq!(traces.len(), 2);
        assert_eq!(traces[0]["is_compaction_root"], false);
        assert_eq!(traces[0]["prompt_ids"], json!([1, 2, 3]));
        assert_eq!(traces[0]["response_ids"], json!([4, 5, 6, 7, 8, 9]));
        assert_eq!(traces[0]["loss_mask"], json!([1, 1, 0, 0, 1, 1]));
        assert_eq!(traces[0]["response_logprobs"], json!([-0.1, -0.2, 0.0, 0.0, -0.3, -0.4]));
        assert_eq!(traces[1]["is_compaction_root"], true);
        assert_eq!(traces[1]["prompt_ids"], json!([99, 100]));
    }

    #[test]
    fn openai_sse_reassembly_captures_tokens_and_tool_calls() {
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"m1\",\"prompt_token_ids\":[10,11],\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\",\"content\":\"hi \",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"ba\",\"arguments\":\"{\\\"cmd\\\"\"}}]}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"token_ids\":[12,13],\"logprobs\":{\"content\":[{\"logprob\":-0.1},{\"logprob\":-0.2}]},\"delta\":{\"content\":\"there\",\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"sh\",\"arguments\":\":\\\"ls\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n"
        );
        let obj = assemble_openai_sse_response(sse.as_bytes());
        assert_eq!(obj["id"], "chatcmpl-1");
        assert_eq!(obj["prompt_token_ids"], json!([10, 11]));
        assert_eq!(obj["choices"][0]["message"]["content"], "hi there");
        assert_eq!(obj["choices"][0]["message"]["reasoning_content"], "think");
        assert_eq!(obj["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(obj["choices"][0]["token_ids"], json!([12, 13]));
    }

    #[test]
    fn atif_v17_payload_parses_and_scrubs() {
        let atif = json!({
            "schema_version": "ATIF-v1.7",
            "trajectory_id": "traj-abc",
            "agent": {"name": "nemo-gym", "version": "0.2.0", "model_name": "qwen3-32b"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Fix the test in math.py"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Running pytest",
                    "tool_calls": [{"tool_call_id": "tc1", "function_name": "bash", "arguments": {"command": "pytest"}}],
                    "observation": {"results": [{"source_call_id": "tc1", "content": "1 passed"}]},
                    "metrics": {"prompt_tokens": 100, "completion_tokens": 40, "prompt_token_ids": [1, 2], "completion_token_ids": [3]}
                },
                {"step_id": 3, "source": "agent", "message": "Fixed and verified."}
            ]
        });
        let norm = parse_atif_payload(&atif, None).expect("parse ATIF");
        assert_eq!(norm.agent, "nemo-gym");
        assert_eq!(norm.raw_session_id, "traj-abc");
        assert_eq!(norm.primary_model, "qwen3-32b");
        assert_eq!(norm.input_tokens, 100);
        assert_eq!(norm.output_tokens, 40);
        assert_eq!(norm.metadata["capture_source"], "atif_ingest");
    }
}
