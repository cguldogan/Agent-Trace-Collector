//! Antigravity / Gemini CLI (`~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl`) parser.
//!
//! Faithful Rust port of `src/parsers/antigravity.py`.

use crate::parsers::{
    finalize_session, take_chars, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::LazyLock;

static USER_REQ_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>").expect("user req re"));
static SYS_MSG_ENV_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:^|\n)\[Message\]\s+timestamp=\S+\s+sender=([^\s]+)\s+priority=\S+\s+content=(.*)$")
        .expect("sys msg env re")
});
static NONZERO_EXIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Command exited with code [1-9]\d*").expect("nonzero exit re"));

fn extract_system_message(raw_c: &str) -> (Option<String>, String) {
    let mut txt = raw_c;
    if let Some(end_idx) = txt.rfind("</SYSTEM_MESSAGE>") {
        if let Some(start_idx) = txt[..end_idx].rfind("<SYSTEM_MESSAGE>") {
            txt = &txt[start_idx + "<SYSTEM_MESSAGE>".len()..end_idx];
        }
    }
    let inner = txt.trim();
    if inner.is_empty() {
        return (None, String::new());
    }
    if let Some(caps) = SYS_MSG_ENV_RE.captures(inner) {
        let sender = caps
            .get(1)
            .map(|m| m.as_str().trim().to_string())
            .filter(|s| !s.is_empty());
        let body = caps
            .get(2)
            .map(|m| m.as_str().trim().to_string())
            .unwrap_or_default();
        return (sender, body);
    }
    (None, inner.to_string())
}

fn append_user_turn(raw_messages: &mut Vec<Value>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = raw_messages.last_mut() {
        if last.get("role").and_then(|v| v.as_str()) == Some("user") {
            let prev = last.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let merged = format!("{prev}\n\n{text}").trim().to_string();
            if let Some(m) = last.as_object_mut() {
                m.insert("content".to_string(), Value::String(merged));
            }
            return;
        }
    }
    raw_messages.push(json!({"role": "user", "content": text}));
}

fn clean_agy_arg_value(val: &Value) -> Value {
    if let Value::String(s) = val {
        let bytes = s.as_bytes();
        if bytes.len() >= 2 {
            let first = bytes[0];
            let last = bytes[bytes.len() - 1];
            let maybe_json = (first == b'"' && last == b'"')
                || ((first == b'{' || first == b'[') && (last == b'}' || last == b']'));
            if maybe_json {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    return parsed;
                }
            }
        }
    }
    val.clone()
}

fn val_to_i64(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(0),
        Some(Value::String(s)) => s.parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

fn val_to_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(other) => to_py_json_string(other),
    }
}

pub fn parse_antigravity_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let norm = path.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').collect();
    let conv_id = if parts.len() >= 4 {
        parts[parts.len() - 4].to_string()
    } else {
        Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    };

    let mut models = OrderedCounter::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut pending_calls: Vec<(String, String, String)> = Vec::new();
    let mut saw_user_input = false;
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;

    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut raw_buf: Vec<u8> = Vec::with_capacity(4096);

    loop {
        raw_buf.clear();
        let n = match reader.read_until(b'\n', &mut raw_buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return Vec::new(),
        };
        if n == 0 {
            break;
        }
        let line_cow = String::from_utf8_lossy(&raw_buf);
        let line = line_cow.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(obj_map) = obj.as_object() else {
            continue;
        };

        if let Some(ts) = obj_map
            .get("created_at")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            if min_ts.as_deref().is_none_or(|m| ts < m) {
                min_ts = Some(ts.to_string());
            }
            if max_ts.as_deref().is_none_or(|m| ts > m) {
                max_ts = Some(ts.to_string());
            }
        }

        let etype = obj_map.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let step_idx_str = match obj_map.get("step_index") {
            Some(v) if !v.is_null() => val_to_str(Some(v)),
            _ => raw_messages.len().to_string(),
        };

        match etype {
            "USER_INPUT" => {
                saw_user_input = true;
                is_subagent = false;
                parent_session_id = None;
                pending_calls.clear();
                let raw_c = val_to_str(obj_map.get("content"));
                let user_text = USER_REQ_RE
                    .captures(&raw_c)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str())
                    .unwrap_or(&raw_c)
                    .trim()
                    .to_string();
                append_user_turn(&mut raw_messages, &user_text);
            }
            "SYSTEM_MESSAGE" => {
                pending_calls.clear();
                let raw_c = val_to_str(obj_map.get("content"));
                let (sender_raw, msg_body) = extract_system_message(&raw_c);
                if !saw_user_input && raw_messages.is_empty() {
                    is_subagent = true;
                    if let Some(sr) = sender_raw {
                        let base_sender = sr.split('/').next().unwrap_or("").trim();
                        if !base_sender.is_empty()
                            && base_sender != conv_id
                            && base_sender.chars().count() >= 8
                        {
                            parent_session_id = Some(format!("antigravity:{base_sender}"));
                        }
                    }
                }
                append_user_turn(&mut raw_messages, &msg_body);
            }
            "PLANNER_RESPONSE" => {
                pending_calls.clear();
                if let Some(m) = obj_map
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    models.inc(m);
                }
                in_tok += val_to_i64(obj_map.get("input_tokens"));
                out_tok += val_to_i64(obj_map.get("output_tokens"));
                cr_tok += val_to_i64(obj_map.get("cache_read_tokens"));

                let thinking = val_to_str(obj_map.get("thinking")).trim().to_string();
                let content_val = obj_map
                    .get("content")
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .or_else(|| obj_map.get("response"));
                let content = val_to_str(content_val).trim().to_string();

                let mut tcalls: Vec<Value> = Vec::new();
                if let Some(tcalls_raw) = obj_map.get("tool_calls").and_then(|v| v.as_array()) {
                    for (idx, tc) in tcalls_raw.iter().enumerate() {
                        let Some(tc_obj) = tc.as_object() else {
                            continue;
                        };
                        let tname = val_to_str(tc_obj.get("name"));
                        if tname.is_empty() {
                            continue;
                        }
                        let cid = format!("call_{step_idx_str}_{idx}");
                        let native_id = val_to_str(
                            tc_obj
                                .get("id")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                .or_else(|| {
                                    tc_obj
                                        .get("call_id")
                                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                })
                                .or_else(|| tc_obj.get("tool_call_id")),
                        )
                        .trim()
                        .to_string();
                        let mut clean_args = Map::new();
                        if let Some(raw_args) = tc_obj.get("args").and_then(|v| v.as_object()) {
                            for (k, v) in raw_args {
                                clean_args.insert(k.clone(), clean_agy_arg_value(v));
                            }
                        }
                        tcalls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": to_py_json_string(&Value::Object(clean_args)),
                            },
                        }));
                        pending_calls.push((cid, tname.to_ascii_lowercase(), native_id));
                    }
                }

                if !content.is_empty() || !thinking.is_empty() || !tcalls.is_empty() {
                    let mut am = Map::new();
                    am.insert("role".to_string(), Value::String("assistant".to_string()));
                    am.insert("content".to_string(), Value::String(content));
                    if !thinking.is_empty() {
                        am.insert("reasoning_content".to_string(), Value::String(thinking));
                    }
                    if !tcalls.is_empty() {
                        am.insert("tool_calls".to_string(), Value::Array(tcalls));
                    }
                    raw_messages.push(Value::Object(am));
                }
            }
            "GENERIC" | "TOOL_RESULT" | "TOOL_RESPONSE" if !pending_calls.is_empty() => {
                let ev_cid = val_to_str(
                    obj_map
                        .get("tool_call_id")
                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        .or_else(|| {
                            obj_map
                                .get("call_id")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        })
                        .or_else(|| obj_map.get("id")),
                )
                .trim()
                .to_string();
                let ev_tname = val_to_str(
                    obj_map
                        .get("tool_name")
                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        .or_else(|| {
                            obj_map
                                .get("tool")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        })
                        .or_else(|| obj_map.get("name")),
                )
                .trim()
                .to_ascii_lowercase();

                let mut match_idx: Option<usize> = None;
                if !ev_cid.is_empty() {
                    for (i, (syn_cid, _tn, nat_id)) in pending_calls.iter().enumerate() {
                        if (!nat_id.is_empty() && nat_id == &ev_cid) || syn_cid == &ev_cid {
                            match_idx = Some(i);
                            break;
                        }
                    }
                }
                if match_idx.is_none() && !ev_tname.is_empty() {
                    for (i, (_syn_cid, tn, _nat_id)) in pending_calls.iter().enumerate() {
                        if tn == &ev_tname {
                            match_idx = Some(i);
                            break;
                        }
                    }
                }
                let chosen = match_idx.unwrap_or(0);
                let (cid, _, _) = pending_calls.remove(chosen);
                let out_str = val_to_str(obj_map.get("content"));
                let is_err = NONZERO_EXIT_RE.is_match(take_chars(&out_str, 400))
                    || take_chars(&out_str, 200).contains("Error:");
                raw_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": out_str,
                    "is_error": is_err,
                }));
            }
            _ => {}
        }
    }

    finalize_session(
        FinalizeInput {
            agent: "antigravity",
            raw_session_id: &conv_id,
            source_key: path,
            raw_messages,
            parent_session_id,
            is_subagent,
            raw_cwd: "",
            raw_title: "",
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: 0,
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
    .into_iter()
    .collect()
}
