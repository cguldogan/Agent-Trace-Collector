//! Modern NVIDIA-NeMo ecosystem dataset exporters & trainer config sidecars (`atc_core::exporters::nemo`).
//!
//! Faithful Rust port of `src/nemo_exporters.py` + `build_nemo_energon_record` from `src/media.py`:
//! - `nemo_rl_preference`: Structured multi-turn `NeMo RL` `PreferenceDataset`
//! - `nemo_gym_pivot`: `NeMo Gym` + `NeMo RL` Stage-1 PivotRL (`single_step_tool_use_with_argument_comparison`)
//! - `nemo_gym_turn_sim`: `NeMo Gym` whole-turn simulation (`agentic_turn_simulation`)
//! - `atif`: Strict `ATIF-v1.7` trajectory interchange format (`NeMo Gym`, `NeMo Compass`, Harbor)
//! - `megatron_packed`: Offline greedy first-fit-decreasing `.jsonl.packed` (`NeMo RL` `megatron_sft_packed`)
//! - `tool_eval`: Step-level tool-call accuracy eval (`NeMo Automodel` `make_agent_chat_eval_samples`)
//! - `polar_trace`: Token-first `ProRL-Agent-Server` (Polar) `Trace` records
//! - `nemo_energon`: Multimodal `NeMo RL` Energon manifest (`messages` with `media_index` + `media[]`)
//! - Auto-generated YAML trainer config sidecars (`nemo_rl_sft.yaml`, `nemo_automodel_sft.yaml`,
//!   `nemo_rl_dpo.yaml`, `nemo_rl_grpo_gym.yaml`, `nemo_rl_megatron_packed.yaml`, `compass_config.yaml`).

use crate::curation::{classify_infra_error, detect_user_corrections};
use crate::parsers::{to_py_json_string, to_py_json_string_sorted};
use crate::privacy::verify_zero_leaks;

fn take_chars(s: &str, max_chars: usize) -> String {
    crate::parsers::take_chars(s, max_chars).to_string()
}
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

pub const NEMO_DATASET_FORMATS: &[&str] = &[
    "nemo_rl_preference",
    "nemo_gym_pivot",
    "nemo_gym_turn_sim",
    "atif",
    "megatron_packed",
    "tool_eval",
    "polar_trace",
    "nemo_energon",
];

static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("think block re"));
static THINK_CONTENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>(.*?)</think>").expect("think content re"));
static WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").expect("ws re"));
static MEDIA_REF_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[MEDIA_REF:([a-f0-9]{12,64})\]").expect("media ref re"));

fn agent_to_gym_harness(agent: &str) -> &'static str {
    match agent {
        "claude-code" | "claude_code" => "claude_code",
        "opencode" => "opencode",
        "kilo" | "kilo-code" => "kilo_code",
        "codex" => "codex",
        "omp" => "omp",
        "antigravity" => "antigravity",
        "copilot-cli" => "copilot_cli",
        _ => "generic",
    }
}

fn sha256_hex(input: &str) -> String {
    hex::encode(Sha256::digest(input.as_bytes()))
}

fn inc_stat(stats: &mut Option<&mut BTreeMap<String, usize>>, key: &str, delta: usize) {
    if let Some(map) = stats.as_deref_mut() {
        *map.entry(key.to_string()).or_insert(0) += delta;
    }
}

pub fn parse_args_dict(raw_args: Option<&Value>) -> Map<String, Value> {
    match raw_args {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => m,
            Ok(other) => {
                let mut m = Map::new();
                m.insert("value".to_string(), other);
                m
            }
            Err(_) => {
                let mut m = Map::new();
                m.insert(
                    "__unparseable_arguments__".to_string(),
                    Value::String(s.clone()),
                );
                m
            }
        },
        _ => Map::new(),
    }
}

pub fn parse_args_str(raw_args: Option<&Value>) -> String {
    match raw_args {
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => to_py_json_string(&Value::Object(m)),
            Ok(other) => to_py_json_string(&json!({"value": other})),
            Err(_) => to_py_json_string(&json!({"__unparseable_arguments__": s})),
        },
        Some(Value::Object(m)) => to_py_json_string(&Value::Object(m.clone())),
        _ => "{}".to_string(),
    }
}

pub fn extract_reasoning_and_clean_content(msg: &Value) -> (String, String) {
    let mut rc_parts: Vec<String> = Vec::new();
    let rc_field = msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !rc_field.is_empty() {
        rc_parts.push(rc_field.to_string());
    }
    let raw = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
    let clean = if raw.contains("<think>") {
        for cap in THINK_CONTENT_RE.captures_iter(raw) {
            let part = cap.get(1).map(|m| m.as_str()).unwrap_or("").trim();
            if !part.is_empty() && !rc_parts.iter().any(|p| p == part) {
                rc_parts.push(part.to_string());
            }
        }
        THINK_BLOCK_RE.replace_all(raw, "").trim().to_string()
    } else {
        raw.trim().to_string()
    };
    (rc_parts.join("\n\n").trim().to_string(), clean)
}

pub fn to_flat_responses_tools(openai_tools: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for t in openai_tools {
        let Some(t_obj) = t.as_object() else {
            continue;
        };
        let fn_obj = t_obj
            .get("function")
            .and_then(|v| v.as_object())
            .unwrap_or(t_obj);
        let name = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if name.is_empty() || !seen.insert(name.to_string()) {
            continue;
        }
        let params = match fn_obj.get("parameters") {
            Some(Value::Object(p)) if p.get("type").and_then(|v| v.as_str()) == Some("object") => {
                Value::Object(p.clone())
            }
            _ => json!({"type": "object", "properties": {}}),
        };
        let desc = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Invoke {name}."));
        out.push(json!({
            "type": "function",
            "name": name,
            "description": desc,
            "parameters": params,
            "strict": false,
        }));
    }
    out
}

pub fn messages_to_responses_items(
    messages: &[Value],
    reasoning_prefix: &str,
) -> (Vec<Value>, HashMap<usize, (usize, usize)>) {
    let mut items: Vec<Value> = Vec::new();
    let mut spans: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut rs_counter: usize = 0;

    for (idx, m) in messages.iter().enumerate() {
        let lo = items.len();
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "system" | "user" => {
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                items.push(json!({
                    "type": "message",
                    "role": role,
                    "content": content,
                }));
            }
            "assistant" => {
                let (rc, clean) = extract_reasoning_and_clean_content(m);
                if !rc.is_empty() {
                    rs_counter += 1;
                    items.push(json!({
                        "type": "reasoning",
                        "id": format!("{reasoning_prefix}_{rs_counter}"),
                        "summary": [{"type": "summary_text", "text": rc}],
                    }));
                }
                if !clean.is_empty() {
                    items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": clean,
                    }));
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let fn_obj = tc.get("function");
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        if name.is_empty() {
                            continue;
                        }
                        let call_id = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("call_{idx}"));
                        items.push(json!({
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": parse_args_str(fn_obj.and_then(|f| f.get("arguments"))),
                        }));
                    }
                }
            }
            "tool" => {
                let call_id = m.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
                let output = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }));
            }
            _ => {}
        }
        spans.insert(idx, (lo, items.len()));
    }

    (items, spans)
}

fn normalize_assistant_msg_for_rl_pref(msg: &Value) -> Value {
    let mut out = Map::new();
    out.insert("role".to_string(), Value::String("assistant".to_string()));
    out.insert(
        "content".to_string(),
        Value::String(
            msg.get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        ),
    );
    if let Some(rc) = msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        out.insert(
            "reasoning_content".to_string(),
            Value::String(rc.to_string()),
        );
    }
    if let Some(tcs) = msg
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
    {
        let norm_tcs: Vec<Value> = tcs
            .iter()
            .map(|tc| {
                let fn_obj = tc.get("function");
                json!({
                    "id": tc.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                    "type": "function",
                    "function": {
                        "name": fn_obj.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or(""),
                        "arguments": parse_args_str(fn_obj.and_then(|f| f.get("arguments"))),
                    }
                })
            })
            .collect();
        out.insert("tool_calls".to_string(), Value::Array(norm_tcs));
    }
    Value::Object(out)
}

fn extract_tool_outcomes_map(meta: &Value) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Some(obj) = meta.get("tool_outcomes").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    out
}

fn build_tool_content_by_id(msgs: &[Value]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for m in msgs {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                map.insert(cid.to_string(), content.to_string());
            }
        }
    }
    map
}

// ---------------------------------------------------------------------------
// 1. NeMo RL Native PreferenceDataset (`nemo_rl_preference`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
pub fn extract_nemo_rl_preference_records<FToolFail, FEstMsgs, FPrep>(
    sft_records_with_rows: &[(Value, Value)],
    negative_rows: &[Value],
    is_tool_call_failed_fn: FToolFail,
    estimate_messages_tokens_fn: FEstMsgs,
    prepare_record_fn: Option<FPrep>,
    mut stats: Option<&mut BTreeMap<String, usize>>,
    skip_leak_check: bool,
    host_user: Option<&str>,
    exclude_infra_errors: bool,
) -> (Vec<Value>, Vec<Value>)
where
    FToolFail: Fn(&str, &str, &HashMap<String, String>, &str) -> bool,
    FEstMsgs: Fn(&[Value], &[Value]) -> usize,
    FPrep: Fn(&Value) -> (Option<Value>, Vec<String>),
{
    let mut records: Vec<Value> = Vec::new();
    let mut rejected_log: Vec<Value> = Vec::new();
    let mut seen_sigs: HashSet<String> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    let mut emit_pair = |context_msgs: &[Value],
                         chosen_msg: &Value,
                         rejected_msg: &Value,
                         tools: &[Value],
                         meta_base: &Value,
                         pair_source: &str,
                         row_id: &Value,
                         stats_ref: &mut Option<&mut BTreeMap<String, usize>>| {
        if context_msgs.is_empty()
            || !context_msgs
                .iter()
                .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        {
            return;
        }
        let c_norm = normalize_assistant_msg_for_rl_pref(chosen_msg);
        let r_norm = normalize_assistant_msg_for_rl_pref(rejected_msg);
        let c_ser = to_py_json_string_sorted(&c_norm);
        let r_ser = to_py_json_string_sorted(&r_norm);
        if c_ser == r_ser {
            return;
        }
        let ctx_tail_start = context_msgs.len().saturating_sub(2);
        let ctx_tail = Value::Array(context_msgs[ctx_tail_start..].to_vec());
        let ctx_key = take_chars(&to_py_json_string_sorted(&ctx_tail), 400);
        let sig = sha256_hex(&format!(
            "{ctx_key}|{}|{}",
            take_chars(&c_ser, 300),
            take_chars(&r_ser, 300)
        ));
        if !seen_sigs.insert(sig) {
            return;
        }

        let mut all_for_est = Vec::with_capacity(context_msgs.len() + 2);
        all_for_est.extend_from_slice(context_msgs);
        all_for_est.push(c_norm.clone());
        all_for_est.push(r_norm.clone());
        let ptoks = estimate_messages_tokens_fn(&all_for_est, tools);

        let agent = meta_base
            .get("agent")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        let task_agent = meta_base
            .get("agent")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("agent");

        let rec = json!({
            "context": context_msgs,
            "completions": [
                {"rank": 0, "completion": [c_norm]},
                {"rank": 1, "completion": [r_norm]},
            ],
            "tools": tools,
            "task_name": format!("agent_trace_collector/{task_agent}"),
            "metadata": {
                "conversation_id": meta_base.get("conversation_id").cloned().unwrap_or(Value::Null),
                "dataset_format": "nemo_rl_preference",
                "pair_source": pair_source,
                "agent": agent,
                "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "has_verification": meta_base.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
            }
        });
        if !skip_leak_check {
            let leaks = verify_zero_leaks(&to_py_json_string(&rec), host_user);
            if !leaks.is_empty() {
                let errs: Vec<Value> = leaks
                    .into_iter()
                    .map(|lk| Value::String(format!("privacy_leak:{lk}")))
                    .collect();
                rejected_log.push(json!({"id": row_id, "errors": errs}));
                return;
            }
        }
        inc_stat(stats_ref, &format!("nemo_rl_pref_{pair_source}"), 1);
        records.push(rec);
    };

    // 1 & 2. In-trajectory error_recovery + user_correction pairs
    for (sft_rec, row) in sft_records_with_rows {
        let msgs = sft_rec
            .get("messages")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let tools = sft_rec
            .get("tools")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
        let outcomes = extract_tool_outcomes_map(&meta_base);
        let tool_content_by_id = build_tool_content_by_id(msgs);
        let assistant_indices: Vec<usize> = msgs
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                (m.get("role").and_then(|v| v.as_str()) == Some("assistant")).then_some(i)
            })
            .collect();
        let row_id = row.get("id").cloned().unwrap_or(Value::Null);

        // Source 1: error_recovery
        for (pos, &a_idx) in assistant_indices.iter().enumerate() {
            let bad_msg = &msgs[a_idx];
            let Some(tcs) = bad_msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
            else {
                continue;
            };
            let step_failed = tcs.iter().any(|tc| {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let out_s = tool_content_by_id
                    .get(cid)
                    .map(String::as_str)
                    .unwrap_or("");
                is_tool_call_failed_fn(tname, cid, &outcomes, out_s)
            });
            if !step_failed {
                continue;
            }
            if exclude_infra_errors {
                let row_reason = row.get("rejected_reason").and_then(|v| v.as_str());
                let is_infra = row
                    .get("is_infra_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    || tcs.iter().any(|tc| {
                        let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_s = tool_content_by_id
                            .get(cid)
                            .map(String::as_str)
                            .unwrap_or("");
                        classify_infra_error(out_s, row_reason).is_some()
                    });
                if is_infra {
                    inc_stat(&mut stats, "nemo_rl_pref_infra_errors_skipped", 1);
                    continue;
                }
            }

            let mut good_msg: Option<&Value> = None;
            let search_end = (pos + 5).min(assistant_indices.len());
            for &next_a_idx in &assistant_indices[pos + 1..search_end] {
                if msgs[a_idx + 1..next_a_idx]
                    .iter()
                    .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
                {
                    break;
                }
                let cand = &msgs[next_a_idx];
                let cand_tcs = cand
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty());
                if let Some(ctcs) = cand_tcs {
                    let cand_failed = ctcs.iter().any(|tc| {
                        let tname = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_s = tool_content_by_id
                            .get(cid)
                            .map(String::as_str)
                            .unwrap_or("");
                        is_tool_call_failed_fn(tname, cid, &outcomes, out_s)
                    });
                    if !cand_failed {
                        good_msg = Some(cand);
                        break;
                    }
                } else if cand
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .chars()
                    .count()
                    >= 40
                {
                    good_msg = Some(cand);
                    break;
                }
            }
            if let Some(gm) = good_msg {
                emit_pair(
                    &msgs[..a_idx],
                    gm,
                    bad_msg,
                    tools,
                    &meta_base,
                    "error_recovery",
                    &row_id,
                    &mut stats,
                );
            }
        }

        // Source 2: explicit user_correction (from Phase 3 signals / judge, with fallback detector)
        if exclude_infra_errors
            && (row
                .get("is_infra_error")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || classify_infra_error("", row.get("rejected_reason").and_then(|v| v.as_str()))
                    .is_some())
        {
            inc_stat(&mut stats, "nemo_rl_pref_infra_errors_skipped", 1);
            continue;
        }
        let mut corr_turns: Vec<Value> = row
            .get("judge")
            .and_then(|j| j.get("_signals_detail"))
            .and_then(|sd| sd.get("corrected_turns"))
            .and_then(|v| v.as_array())
            .cloned()
            .or_else(|| {
                row.get("metadata")
                    .and_then(|m| m.get("corrected_turns"))
                    .and_then(|v| v.as_array())
                    .cloned()
            })
            .unwrap_or_default();
        if corr_turns.is_empty() {
            corr_turns = detect_user_corrections(msgs);
        }
        for ct in &corr_turns {
            let Some(rej_i) = ct.get("rejected_assistant_idx").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(rec_i) = ct.get("recovery_assistant_idx").and_then(|v| v.as_u64()) else {
                continue;
            };
            let rej_i = rej_i as usize;
            let rec_i = rec_i as usize;
            if rej_i > 0
                && rej_i < msgs.len()
                && rec_i > 0
                && rec_i < msgs.len()
                && msgs[rej_i].get("role").and_then(|v| v.as_str()) == Some("assistant")
                && msgs[rec_i].get("role").and_then(|v| v.as_str()) == Some("assistant")
            {
                emit_pair(
                    &msgs[..rej_i],
                    &msgs[rec_i],
                    &msgs[rej_i],
                    tools,
                    &meta_base,
                    "user_correction",
                    &row_id,
                    &mut stats,
                );
            }
        }
    }

    // 3. Cross-session retried_prompt_contrast
    if !negative_rows.is_empty() {
        if let Some(prep_fn) = prepare_record_fn {
            // norm_key -> (sft_rec, context_msgs, chosen_a, q_score)
            let mut high_by_prompt: HashMap<String, (&Value, Vec<Value>, Value, i64)> =
                HashMap::new();
            for (sft_rec, _row) in sft_records_with_rows {
                let msgs = sft_rec
                    .get("messages")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let q_score = sft_rec
                    .get("metadata")
                    .and_then(|m| m.get("labels"))
                    .and_then(|l| l.get("quality_score"))
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                if q_score < 4 {
                    continue;
                }
                let Some(first_u_idx) = msgs.iter().position(|m| {
                    m.get("role").and_then(|v| v.as_str()) == Some("user")
                        && m.get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .chars()
                            .count()
                            >= 20
                }) else {
                    continue;
                };
                let Some(first_a) = msgs[first_u_idx + 1..]
                    .iter()
                    .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
                else {
                    continue;
                };
                let u_text = msgs[first_u_idx]
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let norm_key = take_chars(WS_RE.replace_all(&u_text, " ").trim(), 240);
                let replace = high_by_prompt
                    .get(&norm_key)
                    .map(|prev| q_score > prev.3)
                    .unwrap_or(true);
                if replace {
                    high_by_prompt.insert(
                        norm_key,
                        (
                            sft_rec,
                            msgs[..=first_u_idx].to_vec(),
                            first_a.clone(),
                            q_score,
                        ),
                    );
                }
            }

            for neg_row in negative_rows {
                if exclude_infra_errors
                    && (neg_row
                        .get("is_infra_error")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                        || classify_infra_error(
                            "",
                            neg_row.get("rejected_reason").and_then(|v| v.as_str()),
                        )
                        .is_some())
                {
                    inc_stat(&mut stats, "nemo_rl_pref_infra_errors_skipped", 1);
                    continue;
                }
                let neg_score = neg_row
                    .get("effective_score")
                    .and_then(|v| v.as_i64())
                    .or_else(|| neg_row.get("heuristic_score").and_then(|v| v.as_i64()))
                    .unwrap_or(3);
                if neg_score > 2 {
                    continue;
                }
                let (Some(neg_sft), _) = prep_fn(neg_row) else {
                    continue;
                };
                let n_msgs = neg_sft
                    .get("messages")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let Some(first_u_idx) = n_msgs.iter().position(|m| {
                    m.get("role").and_then(|v| v.as_str()) == Some("user")
                        && m.get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .chars()
                            .count()
                            >= 20
                }) else {
                    continue;
                };
                let u_text = n_msgs[first_u_idx]
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let norm_key = take_chars(WS_RE.replace_all(&u_text, " ").trim(), 240);
                let Some((pos_rec, pos_ctx, chosen_a, _pos_score)) = high_by_prompt.get(&norm_key)
                else {
                    continue;
                };
                let Some(rej_a) = n_msgs[first_u_idx + 1..]
                    .iter()
                    .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
                else {
                    continue;
                };
                let pos_tools = pos_rec
                    .get("tools")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let pos_meta = pos_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
                let neg_id = neg_row.get("id").cloned().unwrap_or(Value::Null);
                emit_pair(
                    pos_ctx,
                    chosen_a,
                    rej_a,
                    pos_tools,
                    &pos_meta,
                    "retried_prompt_contrast",
                    &neg_id,
                    &mut stats,
                );
            }
        }
    }

    (records, rejected_log)
}

// ---------------------------------------------------------------------------
// 2. NeMo Gym PivotRL Single-Step Tool-Use (`nemo_gym_pivot`)
// ---------------------------------------------------------------------------
pub fn extract_nemo_gym_pivot_records<FToolFail, FEstText>(
    sft_rec: &Value,
    _session_row: &Value,
    is_tool_call_failed_fn: FToolFail,
    estimate_text_tokens_fn: FEstText,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value>
where
    FToolFail: Fn(&str, &str, &HashMap<String, String>, &str) -> bool,
    FEstText: Fn(&str) -> usize,
{
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let outcomes = extract_tool_outcomes_map(&meta_base);
    let flat_tools = to_flat_responses_tools(
        sft_rec
            .get("tools")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    );
    let tool_content_by_id = build_tool_content_by_id(msgs);
    let conv_id = meta_base
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut out: Vec<Value> = Vec::new();
    let mut step_num: usize = 0;

    for (idx, m) in msgs.iter().enumerate() {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        if !msgs[..idx]
            .iter()
            .any(|pm| pm.get("role").and_then(|v| v.as_str()) == Some("user"))
        {
            continue;
        }
        let tcs = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty());

        let expected_action: Value = if let Some(tcs_arr) = tcs {
            let failed = tcs_arr.iter().any(|tc| {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let out_s = tool_content_by_id
                    .get(cid)
                    .map(String::as_str)
                    .unwrap_or("");
                is_tool_call_failed_fn(tname, cid, &outcomes, out_s)
            });
            if failed {
                inc_stat(&mut stats, "pivot_errored_steps_skipped", 1);
                continue;
            }
            let call_actions: Vec<Value> = tcs_arr
                .iter()
                .filter_map(|tc| {
                    let fn_obj = tc.get("function")?;
                    let name = fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())?;
                    Some(json!({
                        "type": "function_call",
                        "name": name,
                        "arguments": parse_args_str(fn_obj.get("arguments")),
                    }))
                })
                .collect();
            if call_actions.is_empty() {
                continue;
            }
            if call_actions.len() == 1 {
                call_actions.into_iter().next().expect("len == 1")
            } else {
                json!({"type": "function_call_batch", "calls": call_actions})
            }
        } else {
            let (_rc, clean) = extract_reasoning_and_clean_content(m);
            if clean.chars().count() < 12 {
                continue;
            }
            json!({"type": "message", "content": clean})
        };

        let (prefix_items, _) = messages_to_responses_items(&msgs[..idx], "rs");
        if prefix_items.is_empty() {
            continue;
        }
        step_num += 1;
        let rcp = json!({"input": prefix_items, "tools": flat_tools});
        let ptoks = estimate_text_tokens_fn(&to_py_json_string(&rcp))
            + estimate_text_tokens_fn(&to_py_json_string(&expected_action));
        let action_type = expected_action
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("message")
            .to_string();

        out.push(json!({
            "responses_create_params": rcp,
            "expected_action": expected_action,
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": format!("{conv_id}:p{step_num}"),
                "step_index": step_num,
                "dataset_format": "nemo_gym_pivot",
                "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "has_verification": meta_base.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
            }
        }));
        inc_stat(&mut stats, &format!("pivot_{action_type}_emitted"), 1);
    }

    out
}

// ---------------------------------------------------------------------------
// 3. NeMo Gym Whole-Turn Simulation (`nemo_gym_turn_sim`)
// ---------------------------------------------------------------------------
pub fn extract_nemo_gym_turn_sim_records<FEstText>(
    sft_rec: &Value,
    session_row: &Value,
    estimate_text_tokens_fn: FEstText,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value>
where
    FEstText: Fn(&str) -> usize,
{
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let row_meta = session_row
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let flat_tools = to_flat_responses_tools(
        sft_rec
            .get("tools")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    );
    let agent_raw = meta_base
        .get("agent")
        .and_then(|v| v.as_str())
        .or_else(|| session_row.get("agent").and_then(|v| v.as_str()))
        .unwrap_or("generic")
        .to_lowercase();
    let harness = agent_to_gym_harness(&agent_raw);
    let harness_version = row_meta
        .get("harness_version")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let record_kind = if meta_base
        .get("is_subagent")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        "subagent"
    } else {
        "interactive"
    };
    let conv_id = meta_base
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let task_type = session_row
        .get("task_type")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            session_row
                .get("judge")
                .and_then(|j| j.get("task_type"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("");

    let mut corr_map: HashMap<usize, usize> = HashMap::new();
    let corr_source = session_row
        .get("judge")
        .and_then(|j| j.get("_signals_detail"))
        .and_then(|sd| sd.get("corrected_turns"))
        .and_then(|v| v.as_array())
        .or_else(|| row_meta.get("corrected_turns").and_then(|v| v.as_array()));
    if let Some(arr) = corr_source {
        for ct in arr {
            if let (Some(cu), Some(ra)) = (
                ct.get("correction_user_idx").and_then(|v| v.as_u64()),
                ct.get("rejected_assistant_idx").and_then(|v| v.as_u64()),
            ) {
                corr_map.insert(cu as usize, ra as usize);
            }
        }
    }

    let user_indices: Vec<usize> = msgs
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.get("role").and_then(|v| v.as_str()) == Some("user")).then_some(i))
        .collect();

    let mut out: Vec<Value> = Vec::new();
    let mut turn_num: usize = 0;

    for (u_pos, &u_idx) in user_indices.iter().enumerate() {
        let u_text = msgs[u_idx]
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if u_text.chars().count() < 8 {
            continue;
        }
        let next_u_idx = if u_pos + 1 < user_indices.len() {
            user_indices[u_pos + 1]
        } else {
            msgs.len()
        };
        let reply_slice = &msgs[u_idx + 1..next_u_idx];
        let Some(last_reply) = reply_slice.last() else {
            continue;
        };
        if last_reply.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let (_rc, last_clean) = extract_reasoning_and_clean_content(last_reply);
        if last_clean.is_empty() {
            continue;
        }

        let (input_items, msg_spans) = messages_to_responses_items(&msgs[..=u_idx], "rs");
        let (ref_turn_items, _) = messages_to_responses_items(reply_slice, "rs_ref");
        if input_items.is_empty() || ref_turn_items.is_empty() {
            continue;
        }

        turn_num += 1;
        let row_id = format!("{conv_id}:t{turn_num}");
        let mut vmeta = Map::new();
        vmeta.insert("harness".to_string(), Value::String(harness.to_string()));
        vmeta.insert(
            "record_kind".to_string(),
            Value::String(record_kind.to_string()),
        );
        vmeta.insert("session_id".to_string(), Value::String(conv_id.to_string()));
        vmeta.insert("row_id".to_string(), Value::String(row_id.clone()));
        vmeta.insert(
            "reference_turn".to_string(),
            Value::Array(ref_turn_items.clone()),
        );
        if let Some(hv) = harness_version {
            vmeta.insert("harness_version".to_string(), Value::String(hv.to_string()));
        }
        if !task_type.is_empty() {
            vmeta.insert("categories".to_string(), json!([task_type]));
        }
        if let Some(&rej_idx) = corr_map.get(&u_idx) {
            if let Some(&(lo, hi)) = msg_spans.get(&rej_idx) {
                if hi > lo {
                    vmeta.insert(
                        "corrected_turn_item_range".to_string(),
                        json!({"steerability": [lo, hi]}),
                    );
                }
            }
        }

        let rcp = json!({"input": input_items, "tools": flat_tools});
        let ptoks = estimate_text_tokens_fn(&to_py_json_string(&rcp))
            + estimate_text_tokens_fn(&to_py_json_string(&Value::Array(ref_turn_items)));

        out.push(json!({
            "responses_create_params": rcp,
            "verifier_metadata": Value::Object(vmeta),
            "agent_ref": {
                "type": "responses_api_agents",
                "name": "agentic_turn_simulation_agent",
            },
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": row_id,
                "dataset_format": "nemo_gym_turn_sim",
                "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "has_verification": meta_base.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
            }
        }));
        inc_stat(&mut stats, "turn_sim_rows_emitted", 1);
    }

    out
}

// ---------------------------------------------------------------------------
// 4. Strict ATIF-v1.7 Trajectory Export (`atif`)
// ---------------------------------------------------------------------------
pub fn build_atif_v1_7_record<FEstText>(
    sft_rec: &Value,
    session_row: &Value,
    estimate_text_tokens_fn: FEstText,
) -> (Option<Value>, Vec<String>)
where
    FEstText: Fn(&str) -> usize,
{
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let row_meta = session_row
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let outcomes = extract_tool_outcomes_map(&meta_base);
    let conv_id = meta_base
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let agent_name = meta_base
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| session_row.get("agent").and_then(|v| v.as_str()))
        .unwrap_or("unknown");
    let agent_version = row_meta
        .get("harness_version")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let model_name = meta_base
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| session_row.get("primary_model").and_then(|v| v.as_str()))
        .unwrap_or("unknown");

    let turn_metrics_list = row_meta
        .get("turn_metrics")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let token_capture_calls = row_meta
        .get("token_capture")
        .and_then(|tc| tc.get("calls"))
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut tool_msg_by_id: HashMap<String, &Value> = HashMap::new();
    for m in msgs {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                tool_msg_by_id.insert(cid.to_string(), m);
            }
        }
    }

    let mut steps: Vec<Value> = Vec::new();
    let mut asst_turn_counter: usize = 0;

    for m in msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" {
            continue;
        }
        let step_id = steps.len() + 1;
        match role {
            "system" => {
                steps.push(json!({
                    "step_id": step_id,
                    "source": "system",
                    "message": m.get("content").and_then(|v| v.as_str()).unwrap_or(""),
                }));
            }
            "user" => {
                let mut u_step = Map::new();
                u_step.insert("step_id".to_string(), json!(step_id));
                u_step.insert("source".to_string(), Value::String("user".to_string()));
                u_step.insert(
                    "message".to_string(),
                    Value::String(
                        m.get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    ),
                );
                if let Some(ts) = m
                    .get("timestamp")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    u_step.insert("timestamp".to_string(), Value::String(ts.to_string()));
                }
                steps.push(Value::Object(u_step));
            }
            "assistant" => {
                let (rc, clean) = extract_reasoning_and_clean_content(m);
                let mut a_step = Map::new();
                a_step.insert("step_id".to_string(), json!(step_id));
                a_step.insert("source".to_string(), Value::String("agent".to_string()));
                a_step.insert("message".to_string(), Value::String(clean));
                a_step.insert(
                    "model_name".to_string(),
                    Value::String(model_name.to_string()),
                );
                if let Some(ts) = m
                    .get("timestamp")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    a_step.insert("timestamp".to_string(), Value::String(ts.to_string()));
                }
                if !rc.is_empty() {
                    a_step.insert("reasoning_content".to_string(), Value::String(rc));
                }

                if let Some(raw_tcs) = m
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                {
                    let mut atif_tcs: Vec<Value> = Vec::new();
                    let mut obs_results: Vec<Value> = Vec::new();
                    for tc in raw_tcs {
                        let cid = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("call_{step_id}"));
                        let fn_obj = tc.get("function");
                        let fname = fn_obj
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        if fname.is_empty() {
                            continue;
                        }
                        atif_tcs.push(json!({
                            "tool_call_id": cid,
                            "function_name": fname,
                            "arguments": Value::Object(parse_args_dict(fn_obj.and_then(|f| f.get("arguments")))),
                        }));
                        if let Some(tmsg) = tool_msg_by_id.get(&cid) {
                            let is_err = outcomes.get(&cid).map(String::as_str) == Some("error")
                                || tmsg
                                    .get("is_error")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                            let mut obs_item = Map::new();
                            obs_item.insert("source_call_id".to_string(), Value::String(cid));
                            obs_item.insert(
                                "content".to_string(),
                                Value::String(
                                    tmsg.get("content")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                ),
                            );
                            if is_err {
                                obs_item.insert("extra".to_string(), json!({"is_error": true}));
                            }
                            obs_results.push(Value::Object(obs_item));
                        }
                    }
                    if !atif_tcs.is_empty() {
                        a_step.insert("tool_calls".to_string(), Value::Array(atif_tcs));
                    }
                    if !obs_results.is_empty() {
                        a_step.insert("observation".to_string(), json!({"results": obs_results}));
                    }
                }

                let mut step_metrics = Map::new();
                if let Some(tm) = turn_metrics_list
                    .get(asst_turn_counter)
                    .and_then(|v| v.as_object())
                {
                    if let Some(v) = tm
                        .get("input_tokens")
                        .and_then(|v| v.as_i64())
                        .filter(|&x| x >= 0)
                    {
                        step_metrics.insert("prompt_tokens".to_string(), json!(v));
                    }
                    if let Some(v) = tm
                        .get("output_tokens")
                        .and_then(|v| v.as_i64())
                        .filter(|&x| x >= 0)
                    {
                        step_metrics.insert("completion_tokens".to_string(), json!(v));
                    }
                    if let Some(v) = tm
                        .get("cache_read_tokens")
                        .and_then(|v| v.as_i64())
                        .filter(|&x| x >= 0)
                    {
                        step_metrics.insert("cached_tokens".to_string(), json!(v));
                    }
                    if !a_step.contains_key("timestamp") {
                        if let Some(ts) = tm
                            .get("timestamp")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            a_step.insert("timestamp".to_string(), Value::String(ts.to_string()));
                        }
                    }
                }
                if let Some(tc_cap) = token_capture_calls
                    .get(asst_turn_counter)
                    .and_then(|v| v.as_object())
                {
                    if let Some(arr) = tc_cap.get("prompt_token_ids").and_then(|v| v.as_array()) {
                        let ids: Vec<i64> = arr.iter().filter_map(|x| x.as_i64()).collect();
                        step_metrics.insert("prompt_token_ids".to_string(), json!(ids));
                    }
                    if let Some(arr) = tc_cap
                        .get("completion_token_ids")
                        .and_then(|v| v.as_array())
                    {
                        let ids: Vec<i64> = arr.iter().filter_map(|x| x.as_i64()).collect();
                        step_metrics.insert("completion_token_ids".to_string(), json!(ids));
                    }
                    if let Some(arr) = tc_cap.get("logprobs").and_then(|v| v.as_array()) {
                        let lps: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
                        step_metrics.insert("logprobs".to_string(), json!(lps));
                    }
                }
                if !step_metrics.is_empty() {
                    a_step.insert("metrics".to_string(), Value::Object(step_metrics));
                }

                steps.push(Value::Object(a_step));
                asst_turn_counter += 1;
            }
            _ => {}
        }
    }

    if steps.is_empty() {
        return (None, vec!["no_atif_steps".to_string()]);
    }

    let mut final_metrics = Map::new();
    final_metrics.insert("total_steps".to_string(), json!(steps.len()));
    if let Some(v) = session_row
        .get("input_tokens")
        .and_then(|v| v.as_i64())
        .filter(|&x| x >= 0)
    {
        final_metrics.insert("total_prompt_tokens".to_string(), json!(v));
    }
    if let Some(v) = session_row
        .get("output_tokens")
        .and_then(|v| v.as_i64())
        .filter(|&x| x >= 0)
    {
        final_metrics.insert("total_completion_tokens".to_string(), json!(v));
    }
    if let Some(v) = session_row
        .get("cache_read_tokens")
        .and_then(|v| v.as_i64())
        .filter(|&x| x >= 0)
    {
        final_metrics.insert("total_cached_tokens".to_string(), json!(v));
    }
    if let Some(v) = session_row
        .get("estimated_cost_usd")
        .and_then(|v| v.as_f64())
        .filter(|&x| x >= 0.0)
    {
        let rounded = (v * 1_000_000.0).round() / 1_000_000.0;
        final_metrics.insert("total_cost_usd".to_string(), json!(rounded));
    }

    let mut atif_agent = Map::new();
    atif_agent.insert("name".to_string(), Value::String(agent_name.to_string()));
    atif_agent.insert(
        "version".to_string(),
        Value::String(agent_version.to_string()),
    );
    atif_agent.insert(
        "model_name".to_string(),
        Value::String(model_name.to_string()),
    );
    if let Some(tools) = sft_rec
        .get("tools")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
    {
        atif_agent.insert("tool_definitions".to_string(), Value::Array(tools.clone()));
    }

    let payload_tokens = estimate_text_tokens_fn(&to_py_json_string(&Value::Array(steps.clone())));
    let mut extra_meta = meta_base.as_object().cloned().unwrap_or_default();
    extra_meta.insert(
        "dataset_format".to_string(),
        Value::String("atif".to_string()),
    );
    extra_meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}),
    );

    let atif_doc = json!({
        "schema_version": "ATIF-v1.7",
        "session_id": conv_id,
        "trajectory_id": format!("atif-{}", take_chars(conv_id, 16)),
        "agent": Value::Object(atif_agent),
        "steps": steps,
        "final_metrics": Value::Object(final_metrics),
        "extra": Value::Object(extra_meta),
    });
    (Some(atif_doc), Vec::new())
}

// ---------------------------------------------------------------------------
// 5. Megatron-LM Offline-Packed SFT (`megatron_packed`)
// ---------------------------------------------------------------------------
pub fn pack_records_for_megatron_sft<FEstMsgs>(
    sft_records: &[Value],
    max_seq_length: usize,
    estimate_messages_tokens_fn: FEstMsgs,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value>
where
    FEstMsgs: Fn(&[Value], &[Value]) -> usize,
{
    let mut items: Vec<(usize, Vec<Value>, Value)> = Vec::new();
    for rec in sft_records {
        let Some(raw_msgs) = rec.get("messages").and_then(|v| v.as_array()) else {
            continue;
        };
        if raw_msgs.len() < 3
            || raw_msgs[0].get("role").and_then(|v| v.as_str()) != Some("system")
            || raw_msgs
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str())
                != Some("assistant")
        {
            continue;
        }
        let mut text_msgs: Vec<Value> = Vec::with_capacity(raw_msgs.len());
        for m in raw_msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            match role {
                "assistant" => {
                    let mut parts: Vec<String> = Vec::new();
                    let rc = m
                        .get("reasoning_content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if !rc.is_empty() && !content.contains("<think>") {
                        parts.push(format!("<think>\n{rc}\n</think>"));
                    }
                    if !content.trim().is_empty() {
                        parts.push(content.to_string());
                    }
                    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let fn_obj = tc.get("function");
                            let call_obj = json!({
                                "name": fn_obj.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or(""),
                                "arguments": Value::Object(parse_args_dict(fn_obj.and_then(|f| f.get("arguments")))),
                            });
                            parts.push(format!(
                                "<tool_call>\n{}\n</tool_call>",
                                to_py_json_string(&call_obj)
                            ));
                        }
                    }
                    text_msgs.push(json!({
                        "role": "assistant",
                        "content": parts.join("\n").trim(),
                    }));
                }
                "tool" => {
                    text_msgs.push(json!({
                        "role": "user",
                        "content": format!("<tool_response>\n{content}\n</tool_response>"),
                    }));
                }
                "system" | "user" => {
                    text_msgs.push(json!({
                        "role": role,
                        "content": content,
                    }));
                }
                _ => {}
            }
        }
        if text_msgs.len() < 3
            || text_msgs[0].get("role").and_then(|v| v.as_str()) != Some("system")
            || text_msgs
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str())
                != Some("assistant")
        {
            continue;
        }
        let toks = estimate_messages_tokens_fn(&text_msgs, &[]);
        if toks > max_seq_length {
            continue;
        }
        let meta = rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
        items.push((toks, text_msgs, meta));
    }

    // First-fit decreasing bin packing
    items.sort_by_key(|a| std::cmp::Reverse(a.0));
    struct PackBin {
        messages: Vec<Value>,
        tokens: usize,
        source_count: usize,
        source_ids: Vec<String>,
        agent: String,
        project: String,
        model: String,
        labels: Value,
    }
    let mut bins: Vec<PackBin> = Vec::new();
    for (toks, text_msgs, meta) in items {
        let cid = meta
            .get("conversation_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut placed = false;
        for b in &mut bins {
            if b.tokens + toks <= max_seq_length {
                b.messages.extend(text_msgs.clone());
                b.tokens += toks;
                b.source_count += 1;
                b.source_ids.push(cid.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            bins.push(PackBin {
                messages: text_msgs,
                tokens: toks,
                source_count: 1,
                source_ids: vec![cid],
                agent: meta
                    .get("agent")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("mixed")
                    .to_string(),
                project: meta
                    .get("project")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                model: meta
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("unknown")
                    .to_string(),
                labels: meta.get("labels").cloned().unwrap_or_else(|| json!({})),
            });
        }
    }

    let total_convs: usize = bins.iter().map(|b| b.source_count).sum();
    let packed_out: Vec<Value> = bins
        .into_iter()
        .enumerate()
        .map(|(idx, b)| {
            let id_prefix: Vec<&str> = b.source_ids.iter().take(8).map(String::as_str).collect();
            let pack_id = take_chars(&sha256_hex(&format!("pack:{idx}:{}", id_prefix.join(","))), 24);
            json!({
                "messages": b.messages,
                "metadata": {
                    "conversation_id": pack_id,
                    "dataset_format": "megatron_packed",
                    "packed_conversations": b.source_count,
                    "source_conversation_ids": b.source_ids,
                    "agent": b.agent,
                    "project": b.project,
                    "model": b.model,
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": b.tokens, "tool_tokens": 0},
                    "labels": b.labels,
                }
            })
        })
        .collect();

    inc_stat(&mut stats, "megatron_packed_bins", packed_out.len());
    inc_stat(&mut stats, "megatron_packed_conversations", total_convs);
    packed_out
}

// ---------------------------------------------------------------------------
// 6. NeMo Automodel Step-Level Tool-Call Eval (`tool_eval`)
// ---------------------------------------------------------------------------
pub fn extract_tool_eval_samples<FToolFail, FEstMsgs>(
    sft_rec: &Value,
    is_tool_call_failed_fn: FToolFail,
    estimate_messages_tokens_fn: FEstMsgs,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value>
where
    FToolFail: Fn(&str, &str, &HashMap<String, String>, &str) -> bool,
    FEstMsgs: Fn(&[Value], &[Value]) -> usize,
{
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let tools = sft_rec
        .get("tools")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let outcomes = extract_tool_outcomes_map(&meta_base);
    let conv_id = meta_base
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let tool_content_by_id = build_tool_content_by_id(msgs);

    let mut samples: Vec<Value> = Vec::new();
    let mut turn_idx: usize = 0;

    for (idx, m) in msgs.iter().enumerate() {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
        else {
            continue;
        };
        let failed = tcs.iter().any(|tc| {
            let tname = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let out_s = tool_content_by_id
                .get(cid)
                .map(String::as_str)
                .unwrap_or("");
            is_tool_call_failed_fn(tname, cid, &outcomes, out_s)
        });
        if failed {
            continue;
        }
        let gt_calls: Vec<Value> = tcs
            .iter()
            .filter_map(|tc| {
                let fn_obj = tc.get("function")?;
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())?;
                Some(json!({
                    "name": name,
                    "arguments": Value::Object(parse_args_dict(fn_obj.get("arguments"))),
                }))
            })
            .collect();
        if gt_calls.is_empty() {
            continue;
        }
        let prompt_msgs = &msgs[..idx];
        let ptoks = estimate_messages_tokens_fn(prompt_msgs, tools);
        samples.push(json!({
            "prompt_messages": prompt_msgs,
            "tools": tools,
            "gt_tool_calls": gt_calls,
            "example_id": conv_id,
            "turn_index": turn_idx,
            "metadata": {
                "parent_conversation_id": conv_id,
                "conversation_id": format!("{conv_id}:eval{turn_idx}"),
                "dataset_format": "tool_eval",
                "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "has_verification": meta_base.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
            }
        }));
        turn_idx += 1;
        inc_stat(&mut stats, "tool_eval_samples_emitted", 1);
    }

    samples
}

// ---------------------------------------------------------------------------
// 7. ProRL-Agent-Server (Polar) Token-First Trace (`polar_trace`)
// ---------------------------------------------------------------------------
pub fn build_polar_trace_records(sft_rec: &Value, session_row: &Value) -> Vec<Value> {
    let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let row_meta = session_row
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let q_score = meta_base
        .get("labels")
        .and_then(|l| l.get("quality_score"))
        .and_then(|v| v.as_i64())
        .unwrap_or(3);
    let has_verif = meta_base
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let reward = if has_verif && q_score >= 4 {
        1.0
    } else {
        (((q_score - 1) as f64 / 4.0) * 100.0).round() / 100.0
    };
    let conv_id = meta_base
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let sft_tools = sft_rec.get("tools").cloned().unwrap_or_else(|| json!([]));

    let captured_traces = row_meta
        .get("token_capture")
        .and_then(|tc| tc.get("traces"))
        .and_then(|v| v.as_array());

    if let Some(traces) = captured_traces {
        let mut out: Vec<Value> = Vec::new();
        for (idx, tr) in traces.iter().enumerate() {
            let Some(tr_obj) = tr.as_object() else {
                continue;
            };
            let prompt_ids = tr_obj
                .get("prompt_ids")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let resp_ids = tr_obj
                .get("response_ids")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let loss_mask = tr_obj
                .get("loss_mask")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_else(|| vec![json!(1); resp_ids.len()]);
            let resp_lps = tr_obj
                .get("response_logprobs")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_else(|| vec![json!(0.0); resp_ids.len()]);
            let has_token_ids = !prompt_ids.is_empty() || !resp_ids.is_empty();
            let payload_tokens = if prompt_ids.len() + resp_ids.len() > 0 {
                prompt_ids.len() + resp_ids.len()
            } else {
                meta_base
                    .get("token_estimate")
                    .and_then(|t| t.get("payload_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize
            };
            let method = if !resp_ids.is_empty() {
                "exact_token_ids"
            } else {
                "bpe_calibrated_v2"
            };
            out.push(json!({
                "prompt_ids": prompt_ids,
                "response_ids": resp_ids,
                "loss_mask": loss_mask,
                "response_logprobs": resp_lps,
                "prompt_messages": tr_obj.get("prompt_messages").cloned().unwrap_or_else(|| json!([])),
                "response_messages": tr_obj.get("response_messages").cloned().unwrap_or_else(|| json!([])),
                "tools": tr_obj.get("tools").cloned().unwrap_or_else(|| sft_tools.clone()),
                "finish_reason": tr_obj.get("finish_reason").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("stop"),
                "engine_data": tr_obj.get("engine_data").cloned().unwrap_or_else(|| json!({})),
                "reward": reward,
                "metadata": {
                    "parent_conversation_id": conv_id,
                    "conversation_id": format!("{conv_id}:tr{idx}"),
                    "dataset_format": "polar_trace",
                    "has_token_ids": has_token_ids,
                    "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                    "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                    "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                    "token_estimate": {
                        "method": method,
                        "payload_tokens": payload_tokens,
                        "tool_tokens": 0,
                    },
                    "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
                }
            }));
        }
        if !out.is_empty() {
            return out;
        }
    }

    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let first_asst = msgs
        .iter()
        .position(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        .unwrap_or(msgs.len());
    let token_est = meta_base.get("token_estimate").cloned().unwrap_or_else(
        || json!({"method": "bpe_calibrated_v2", "payload_tokens": 0, "tool_tokens": 0}),
    );

    vec![json!({
        "prompt_ids": [],
        "response_ids": [],
        "loss_mask": [],
        "response_logprobs": [],
        "prompt_messages": &msgs[..first_asst],
        "response_messages": &msgs[first_asst..],
        "tools": sft_tools,
        "finish_reason": "stop",
        "engine_data": {},
        "reward": reward,
        "metadata": {
            "parent_conversation_id": conv_id,
            "conversation_id": conv_id,
            "dataset_format": "polar_trace",
            "has_token_ids": false,
            "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
            "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
            "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
            "token_estimate": token_est,
            "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
        }
    })]
}

// ---------------------------------------------------------------------------
// 8. NeMo RL Energon Multimodal Record (`nemo_energon`)
// ---------------------------------------------------------------------------
fn default_media_root() -> PathBuf {
    let exports_dir =
        std::env::var("EXPORTS_DIR").unwrap_or_else(|_| "/app/exports".to_string());
    PathBuf::from(exports_dir).join("_media")
}

pub fn build_nemo_energon_record(
    sft_rec: &Value,
    session_row: &Value,
    output_dir: Option<&Path>,
    media_root: Option<&Path>,
    include_media: bool,
) -> Value {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let row_meta = session_row
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let manifest = row_meta
        .get("media_manifest")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut by_prefix: HashMap<String, &Map<String, Value>> = HashMap::new();
    for entry in manifest {
        if let Some(obj) = entry.as_object() {
            if let Some(sha) = obj.get("sha256").and_then(|v| v.as_str()) {
                by_prefix.insert(take_chars(sha, 16), obj);
                by_prefix.insert(sha.to_string(), obj);
            }
        }
    }

    let mut media_list: Vec<Value> = Vec::new();
    let mut out_msgs: Vec<Value> = Vec::with_capacity(msgs.len());
    let src_root = media_root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_media_root);

    for m in msgs {
        let mut mc = m.clone();
        if include_media && !by_prefix.is_empty() {
            if let Some(content) = mc
                .get("content")
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
            {
                if content.contains("[MEDIA_REF:") {
                    let mut parts: Vec<Value> = Vec::new();
                    let mut last_end = 0usize;
                    for cap in MEDIA_REF_TOKEN_RE.captures_iter(&content) {
                        let Some(full_m) = cap.get(0) else {
                            continue;
                        };
                        let prefix = &content[last_end..full_m.start()];
                        if !prefix.trim().is_empty() {
                            parts.push(json!({"type": "text", "text": prefix}));
                        }
                        let ref_key = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                        if let Some(entry) = by_prefix.get(ref_key) {
                            if let Some(media_ref) = entry
                                .get("media_ref")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                            {
                                let m_idx = media_list.len();
                                let fname = Path::new(media_ref)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(media_ref);
                                let member_rel = format!("media/{fname}");
                                if let Some(out_d) = output_dir {
                                    let src_file = src_root.join(media_ref);
                                    if src_file.is_file() {
                                        let dst_file = out_d.join(&member_rel);
                                        if let Some(parent) = dst_file.parent() {
                                            let _ = fs::create_dir_all(parent);
                                        }
                                        if !dst_file.is_file() {
                                            let _ = fs::copy(&src_file, &dst_file);
                                        }
                                    }
                                }
                                let media_type = entry
                                    .get("media_type")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or("image/png");
                                media_list.push(json!({
                                    "type": "image",
                                    "member": member_rel,
                                    "media_type": media_type,
                                }));
                                parts.push(json!({"type": "image", "media_index": m_idx}));
                            }
                        }
                        last_end = full_m.end();
                    }
                    let tail = &content[last_end..];
                    if !tail.trim().is_empty() {
                        parts.push(json!({"type": "text", "text": tail}));
                    }
                    if !parts.is_empty() {
                        if let Some(obj) = mc.as_object_mut() {
                            obj.insert("content".to_string(), Value::Array(parts));
                        }
                    }
                }
            }
        }
        out_msgs.push(mc);
    }

    let tools_val = match sft_rec.get("tools") {
        Some(Value::Array(a)) if !a.is_empty() => Value::Array(a.clone()),
        _ => Value::Null,
    };
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    meta.insert(
        "dataset_format".to_string(),
        Value::String("nemo_energon".to_string()),
    );
    meta.insert("media_count".to_string(), json!(media_list.len()));

    json!({
        "messages": out_msgs,
        "media": media_list,
        "tools": tools_val,
        "metadata": Value::Object(meta),
    })
}

// ---------------------------------------------------------------------------
// 9. Auto-Generated NVIDIA-NeMo Trainer Config Sidecars
// ---------------------------------------------------------------------------
pub fn write_nemo_config_sidecars(
    dataset_format: &str,
    output_dir: &Path,
    student_context: usize,
    has_valid: bool,
    reasoning_mode: &str,
) -> io::Result<BTreeMap<String, String>> {
    let mut emitted: BTreeMap<String, String> = BTreeMap::new();
    let ds_name = output_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset");
    let train_ref = format!("./data/{ds_name}/train.jsonl");
    let valid_ref = if has_valid {
        format!("./data/{ds_name}/valid.jsonl")
    } else {
        "null".to_string()
    };

    match dataset_format {
        "sft" => {
            let valid_block = if has_valid {
                format!(
                    "    dataset_name: openai_format\n    data_path: {valid_ref}\n    chat_key: messages\n    tool_key: tools\n    use_preserving_dataset: true\n"
                )
            } else {
                "    null\n".to_string()
            };
            let rl_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL SFT\n\
# Launch: uv run examples/run_sft.py --config nemo_rl_sft.yaml\n\
data:\n\
  max_input_seq_length: {student_context}\n\
  train:\n\
    dataset_name: openai_format\n\
    data_path: {train_ref}\n\
    chat_key: messages\n\
    tool_key: tools\n\
    use_preserving_dataset: true\n\
  validation:\n\
{valid_block}"
            );
            let p_rl = output_dir.join("nemo_rl_sft.yaml");
            fs::write(&p_rl, rl_yaml)?;
            emitted.insert(
                "nemo_rl_config".to_string(),
                p_rl.to_string_lossy().into_owned(),
            );

            let drop_hist = if matches!(reasoning_mode, "inline" | "field") {
                "false"
            } else {
                "true"
            };
            let am_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/Automodel Agent SFT\n\
# Uses make_agent_chat_dataset (answer_only_loss_mask=True, mask_generation_prompt=True)\n\
dataset:\n\
  _target_: nemo_automodel.components.datasets.llm.agent_chat.make_agent_chat_dataset\n\
  path: {train_ref}\n\
  seq_length: {student_context}\n\
  truncation: true\n\
  truncate_history: true\n\
  mask_generation_prompt: true\n\
  drop_history_reasoning_content: {drop_hist}\n"
            );
            let p_am = output_dir.join("nemo_automodel_sft.yaml");
            fs::write(&p_am, am_yaml)?;
            emitted.insert(
                "nemo_automodel_config".to_string(),
                p_am.to_string_lossy().into_owned(),
            );
        }
        "nemo_rl_preference" => {
            let valid_block = if has_valid {
                format!("  validation:\n    data_path: {valid_ref}\n")
            } else {
                String::new()
            };
            let dpo_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL DPO\n\
# Launch: uv run examples/run_dpo.py --config nemo_rl_dpo.yaml\n\
data:\n\
  max_input_seq_length: {student_context}\n\
  default:\n\
    dataset_name: PreferenceDataset\n\
  train:\n\
    data_path: {train_ref}\n\
{valid_block}"
            );
            let p_dpo = output_dir.join("nemo_rl_dpo.yaml");
            fs::write(&p_dpo, dpo_yaml)?;
            emitted.insert(
                "nemo_rl_config".to_string(),
                p_dpo.to_string_lossy().into_owned(),
            );
        }
        "nemo_gym_pivot" | "nemo_gym_turn_sim" => {
            let env_cfg = if dataset_format == "nemo_gym_pivot" {
                "resources_servers/single_step_tool_use_with_argument_comparison/configs/swe_pivot_single_step_tool_use_with_argument_comparison.yaml"
            } else {
                "resources_servers/agentic_turn_simulation/configs/agentic_turn_simulation.yaml"
            };
            let valid_block = if has_valid {
                format!("  validation:\n    dataset_name: NemoGymDataset\n    data_path: {valid_ref}\n")
            } else {
                String::new()
            };
            let gym_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL + NeMo Gym GRPO\n\
# Launch: uv run --frozen ./examples/nemo_gym/run_grpo_nemo_gym.py --config nemo_rl_grpo_gym.yaml\n\
env:\n\
  should_use_nemo_gym: true\n\
  nemo_gym:\n\
    config_paths:\n\
      - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml\n\
      - {env_cfg}\n\
data:\n\
  train:\n\
    dataset_name: NemoGymDataset\n\
    data_path: {train_ref}\n\
{valid_block}"
            );
            let p_gym = output_dir.join("nemo_rl_grpo_gym.yaml");
            fs::write(&p_gym, gym_yaml)?;
            emitted.insert(
                "nemo_rl_config".to_string(),
                p_gym.to_string_lossy().into_owned(),
            );
        }
        "megatron_packed" => {
            let valid_block = if has_valid {
                format!(
                    "  validation:\n\
    dataset_name: megatron_sft_packed\n\
    data_path: ./data/{ds_name}/valid.jsonl.packed\n\
    megatron_sft:\n\
      prompt_format: identity\n"
                )
            } else {
                String::new()
            };
            let mp_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/RL Megatron Offline-Packed SFT\n\
data:\n\
  max_input_seq_length: {student_context}\n\
  train:\n\
    dataset_name: megatron_sft_packed\n\
    data_path: ./data/{ds_name}/train.jsonl.packed\n\
    megatron_sft:\n\
      prompt_format: identity\n\
{valid_block}"
            );
            let p_mp = output_dir.join("nemo_rl_megatron_packed.yaml");
            fs::write(&p_mp, mp_yaml)?;
            emitted.insert(
                "nemo_rl_config".to_string(),
                p_mp.to_string_lossy().into_owned(),
            );
        }
        "atif" => {
            let compass_yaml = format!(
                "# Auto-generated by Agent Trace Collector for NVIDIA-NeMo/nemo-compass\n\
# Run: compass --config compass_config.yaml --max-tokens {student_context}\n\
trace:\n\
  atif:\n\
    path: {train_ref}\n"
            );
            let p_c = output_dir.join("compass_config.yaml");
            fs::write(&p_c, compass_yaml)?;
            emitted.insert(
                "compass_config".to_string(),
                p_c.to_string_lossy().into_owned(),
            );
        }
        _ => {}
    }

    Ok(emitted)
}
