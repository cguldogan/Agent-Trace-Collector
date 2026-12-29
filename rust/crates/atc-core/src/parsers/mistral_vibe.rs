//! Mistral Vibe (`~/.vibe/logs/session/session_*/messages.jsonl` and nested `agents/*/messages.jsonl`) parser.
//!
//! Reads OpenAI-format JSONL turns alongside sibling `meta.json` (`session_id`, `start_time`,
//! `end_time`, `environment.working_directory`, `config.active_model`, `stats.*`, `title`)
//! and links subagent sessions under `.../agents/<agent_id>/messages.jsonl` back to their parent.

use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const AGENT: &str = "mistral-vibe";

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

fn extract_content_text(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                } else if let Some(obj) = item.as_object() {
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if t == "text" {
                        if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(txt.to_string());
                        }
                    } else if t == "image" || t == "image_url" {
                        parts.push("[IMAGE]".to_string());
                    }
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn normalize_tool_calls(raw: Option<&Value>) -> Vec<Value> {
    let Some(Value::Array(arr)) = raw else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let fn_obj = obj.get("function").and_then(|v| v.as_object());
        let name = fn_obj
            .and_then(|f| f.get("name"))
            .or_else(|| obj.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            continue;
        }
        let cid = obj
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("vibe_call_{idx}"));
        let raw_args = fn_obj
            .and_then(|f| f.get("arguments"))
            .or_else(|| obj.get("arguments"));
        let args_str = match raw_args {
            Some(Value::String(s)) => s.clone(),
            Some(v @ Value::Object(_)) => to_py_json_string(v),
            Some(v) if !v.is_null() => to_py_json_string(v),
            _ => "{}".to_string(),
        };
        out.push(json!({
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }));
    }
    out
}

fn read_meta_session_id(dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(dir.join("meta.json")).ok()?;
    let Value::Object(obj) = serde_json::from_str::<Value>(&raw).ok()? else {
        return None;
    };
    obj.get("session_id")
        .or_else(|| obj.get("id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// Parse a Mistral Vibe `messages.jsonl` file (top-level or nested `agents/*/messages.jsonl`).
pub fn parse_vibe_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let session_dir = p.parent().unwrap_or_else(|| Path::new("."));

    let mut session_id = session_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("vibe_session")
        })
        .to_string();

    // Detect nested subagent layout: `.../session_<parent>/agents/<agent_id>/messages.jsonl`
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;
    if let Some(grandparent) = session_dir.parent() {
        if grandparent.file_name().and_then(|s| s.to_str()) == Some("agents") {
            is_subagent = true;
            if let Some(parent_session_dir) = grandparent.parent() {
                let psid = read_meta_session_id(parent_session_dir).unwrap_or_else(|| {
                    parent_session_dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("parent")
                        .to_string()
                });
                parent_session_id = Some(format!("{AGENT}:{psid}"));
                // Ensure unique raw_session_id for nested agent dir
                session_id = format!("{psid}__{session_id}");
            }
        }
    }

    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut started_at: Option<Value> = None;
    let mut updated_at: Option<Value> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut extra_metadata = Map::new();

    // Read sibling meta.json (and fallback to parent session's meta.json for cwd/model if subagent)
    let meta_path = session_dir.join("meta.json");
    if let Ok(meta_raw) = fs::read_to_string(&meta_path) {
        if let Ok(Value::Object(meta)) = serde_json::from_str::<Value>(&meta_raw) {
            if let Some(sid) = meta
                .get("session_id")
                .or_else(|| meta.get("id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                session_id = sid.to_string();
            }
            if let Some(t) = meta
                .get("title")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                title = t.trim().to_string();
            }
            if let Some(st) = meta.get("start_time").filter(|v| !v.is_null()) {
                started_at = Some(st.clone());
            }
            if let Some(et) = meta.get("end_time").filter(|v| !v.is_null()) {
                updated_at = Some(et.clone());
            }
            if let Some(wd) = meta
                .get("environment")
                .and_then(|e| e.get("working_directory"))
                .or_else(|| meta.get("working_directory"))
                .or_else(|| meta.get("cwd"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                cwd = wd.to_string();
            }
            if let Some(m) = meta
                .get("config")
                .and_then(|c| c.get("active_model"))
                .or_else(|| meta.get("active_model"))
                .or_else(|| meta.get("model"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                models.inc(m);
            }
            if let Some(stats) = meta.get("stats").and_then(|v| v.as_object()) {
                in_tok = val_to_i64(
                    stats
                        .get("session_prompt_tokens")
                        .or_else(|| stats.get("prompt_tokens"))
                        .or_else(|| stats.get("input_tokens")),
                );
                out_tok = val_to_i64(
                    stats
                        .get("session_completion_tokens")
                        .or_else(|| stats.get("completion_tokens"))
                        .or_else(|| stats.get("output_tokens")),
                );
            }
            if let Some(aname) = meta
                .get("agent_name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                extra_metadata.insert("subagent_name".to_string(), Value::String(aname.to_string()));
            }
        }
    }

    let Ok(file) = File::open(p) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::new();
    let mut raw_messages: Vec<Value> = Vec::new();
    let mut min_msg_ts: Option<String> = None;
    let mut max_msg_ts: Option<String> = None;

    loop {
        line_buf.clear();
        match reader.read_line(&mut line_buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => return Vec::new(),
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(iso) = parse_iso_ts(obj.get("timestamp")) {
            if min_msg_ts.as_deref().is_none_or(|m| iso.as_str() < m) {
                min_msg_ts = Some(iso.clone());
            }
            if max_msg_ts.as_deref().is_none_or(|m| iso.as_str() > m) {
                max_msg_ts = Some(iso);
            }
        }
        if let Some(m) = obj
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            models.inc(m);
        }

        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "system" => {
                let c = extract_content_text(obj.get("content")).trim().to_string();
                if !c.is_empty() {
                    raw_messages.push(json!({"role": "system", "content": c}));
                }
            }
            "user" => {
                let c = extract_content_text(obj.get("content")).trim().to_string();
                if !c.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": c}));
                }
            }
            "assistant" => {
                let c = extract_content_text(obj.get("content")).trim().to_string();
                let rc = val_to_str(
                    obj.get("reasoning_content")
                        .or_else(|| obj.get("thinking")),
                )
                .trim()
                .to_string();
                let tcs = normalize_tool_calls(obj.get("tool_calls"));
                if !c.is_empty() || !rc.is_empty() || !tcs.is_empty() {
                    let mut am = Map::new();
                    am.insert("role".to_string(), Value::String("assistant".to_string()));
                    am.insert("content".to_string(), Value::String(c));
                    if !rc.is_empty() {
                        am.insert("reasoning_content".to_string(), Value::String(rc));
                    }
                    if !tcs.is_empty() {
                        am.insert("tool_calls".to_string(), Value::Array(tcs));
                    }
                    raw_messages.push(Value::Object(am));
                }
            }
            "tool" => {
                let cid = val_to_str(obj.get("tool_call_id"));
                let c = extract_content_text(obj.get("content"));
                let is_err = obj
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !cid.is_empty() {
                    raw_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": c,
                        "is_error": is_err,
                    }));
                }
            }
            _ => {}
        }
    }

    let final_start = started_at.or_else(|| min_msg_ts.map(Value::String));
    let final_end = updated_at
        .or_else(|| max_msg_ts.map(Value::String))
        .or_else(|| final_start.clone());

    finalize_session(
        FinalizeInput {
            agent: AGENT,
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id,
            is_subagent,
            raw_cwd: &cwd,
            raw_title: &title,
            models_counter: models,
            started_at: final_start,
            updated_at: final_end,
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            captured_tools: Vec::new(),
            extra_metadata,
        },
        config,
    )
    .into_iter()
    .collect()
}
