//! Kimi Code CLI (`~/.kimi/sessions/<work_hash>/<session_id>/context.jsonl` & `wire.jsonl`) parser.
//!
//! Reads OpenAI-style chat messages plus `_usage` / `_checkpoint` metadata lines from
//! `context.jsonl` (and wire protocol event streams from `wire.jsonl`), enriching with
//! optional sibling `state.json`.

use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const AGENT: &str = "kimi-code";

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

fn update_ts(ts: Option<&Value>, min_ts: &mut Option<String>, max_ts: &mut Option<String>) {
    let Some(iso) = parse_iso_ts(ts) else {
        return;
    };
    if min_ts.as_deref().is_none_or(|m| iso.as_str() < m) {
        *min_ts = Some(iso.clone());
    }
    if max_ts.as_deref().is_none_or(|m| iso.as_str() > m) {
        *max_ts = Some(iso);
    }
}

fn extract_kimi_content(val: Option<&Value>) -> (String, String) {
    match val {
        None | Some(Value::Null) => (String::new(), String::new()),
        Some(Value::String(s)) => (s.clone(), String::new()),
        Some(Value::Array(arr)) => {
            let mut texts = Vec::new();
            let mut thinks = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_string());
                    }
                } else if let Some(obj) = item.as_object() {
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match t {
                        "text" => {
                            if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                                if !txt.is_empty() {
                                    texts.push(txt.to_string());
                                }
                            }
                        }
                        "think" | "thinking" | "reasoning" => {
                            if let Some(th) = obj
                                .get("think")
                                .or_else(|| obj.get("thinking"))
                                .or_else(|| obj.get("text"))
                                .and_then(|v| v.as_str())
                            {
                                let tt = th.trim();
                                if !tt.is_empty() {
                                    thinks.push(tt.to_string());
                                }
                            }
                        }
                        "image" | "image_url" => {
                            texts.push("[IMAGE]".to_string());
                        }
                        _ => {}
                    }
                }
            }
            (texts.join("\n"), thinks.join("\n\n"))
        }
        Some(other) => (to_py_json_string(other), String::new()),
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
            .unwrap_or_else(|| format!("kimi_call_{idx}"));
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

/// Parse a Kimi Code session file (`context.jsonl` or `wire.jsonl`) with optional sibling `state.json`.
pub fn parse_kimi_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let parent_dir = p.parent().unwrap_or_else(|| Path::new("."));

    let mut session_id = if matches!(fname, "context.jsonl" | "wire.jsonl") {
        parent_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("kimi_session")
            .to_string()
    } else {
        p.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kimi_session")
            .to_string()
    };

    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;

    // Optional sibling state.json
    let state_path = parent_dir.join("state.json");
    if let Ok(state_raw) = fs::read_to_string(&state_path) {
        if let Ok(Value::Object(st)) = serde_json::from_str::<Value>(&state_raw) {
            if let Some(sid) = st
                .get("session_id")
                .or_else(|| st.get("id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                session_id = sid.to_string();
            }
            if let Some(t) = st
                .get("title")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                title = t.trim().to_string();
            }
            if let Some(c) = st
                .get("working_dir")
                .or_else(|| st.get("work_dir"))
                .or_else(|| st.get("cwd"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                cwd = c.to_string();
            }
            if let Some(m) = st
                .get("model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                models.inc(m);
            }
            update_ts(st.get("created_at"), &mut min_ts, &mut max_ts);
            update_ts(st.get("updated_at"), &mut min_ts, &mut max_ts);
        }
    }

    let Ok(file) = File::open(p) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::new();
    let mut raw_messages: Vec<Value> = Vec::new();

    // Wire-stream buffers
    let mut wire_text_buf: Vec<String> = Vec::new();
    let mut wire_think_buf: Vec<String> = Vec::new();
    let mut wire_tcalls: Vec<Value> = Vec::new();

    let flush_wire_assistant = |text_buf: &mut Vec<String>,
                                think_buf: &mut Vec<String>,
                                tcalls: &mut Vec<Value>,
                                out: &mut Vec<Value>| {
        let content = text_buf.join("").trim().to_string();
        let think = think_buf.join("").trim().to_string();
        if !content.is_empty() || !think.is_empty() || !tcalls.is_empty() {
            let mut am = Map::new();
            am.insert("role".to_string(), Value::String("assistant".to_string()));
            am.insert("content".to_string(), Value::String(content));
            if !think.is_empty() {
                am.insert("reasoning_content".to_string(), Value::String(think));
            }
            if !tcalls.is_empty() {
                am.insert("tool_calls".to_string(), Value::Array(std::mem::take(tcalls)));
            }
            out.push(Value::Object(am));
        }
        text_buf.clear();
        think_buf.clear();
        tcalls.clear();
    };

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

        update_ts(obj.get("timestamp"), &mut min_ts, &mut max_ts);
        if let Some(m) = obj
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            models.inc(m);
        }

        // Case 1: context.jsonl OpenAI-style lines (including _usage / _checkpoint)
        if let Some(role) = obj.get("role").and_then(|v| v.as_str()) {
            match role {
                "_usage" => {
                    let u = obj.get("usage").and_then(|v| v.as_object()).unwrap_or(&obj);
                    let u_in = val_to_i64(
                        u.get("input_tokens")
                            .or_else(|| u.get("prompt_tokens"))
                            .or_else(|| u.get("token_count")),
                    );
                    let u_out = val_to_i64(
                        u.get("output_tokens").or_else(|| u.get("completion_tokens")),
                    );
                    let u_cr = val_to_i64(
                        u.get("cache_read_input_tokens")
                            .or_else(|| u.get("cached_tokens"))
                            .or_else(|| u.get("input_cache_read")),
                    );
                    let u_cw = val_to_i64(
                        u.get("cache_creation_input_tokens")
                            .or_else(|| u.get("input_cache_creation")),
                    );
                    in_tok += u_in;
                    out_tok += u_out;
                    cr_tok += u_cr;
                    cw_tok += u_cw;
                }
                "_checkpoint" | "_system_prompt" => {}
                "system" => {
                    let (content, _) = extract_kimi_content(obj.get("content"));
                    let ct = content.trim();
                    if !ct.is_empty() {
                        raw_messages.push(json!({"role": "system", "content": ct}));
                    }
                }
                "user" => {
                    let (content, _) = extract_kimi_content(obj.get("content"));
                    let ct = content.trim();
                    if !ct.is_empty() {
                        raw_messages.push(json!({"role": "user", "content": ct}));
                    }
                }
                "assistant" => {
                    if let Some(u) = obj.get("usage").and_then(|v| v.as_object()) {
                        in_tok +=
                            val_to_i64(u.get("input_tokens").or_else(|| u.get("prompt_tokens")));
                        out_tok += val_to_i64(
                            u.get("output_tokens").or_else(|| u.get("completion_tokens")),
                        );
                        cr_tok += val_to_i64(
                            u.get("cache_read_input_tokens")
                                .or_else(|| u.get("cached_tokens")),
                        );
                        cw_tok += val_to_i64(u.get("cache_creation_input_tokens"));
                    }
                    let (content, embedded_think) = extract_kimi_content(obj.get("content"));
                    let rc = val_to_str(
                        obj.get("reasoning_content")
                            .or_else(|| obj.get("thinking")),
                    );
                    let think = if !rc.trim().is_empty() {
                        rc.trim().to_string()
                    } else {
                        embedded_think
                    };
                    let tcs = normalize_tool_calls(obj.get("tool_calls"));
                    let content_t = content.trim().to_string();
                    if !content_t.is_empty() || !think.is_empty() || !tcs.is_empty() {
                        let mut am = Map::new();
                        am.insert("role".to_string(), Value::String("assistant".to_string()));
                        am.insert("content".to_string(), Value::String(content_t));
                        if !think.is_empty() {
                            am.insert("reasoning_content".to_string(), Value::String(think));
                        }
                        if !tcs.is_empty() {
                            am.insert("tool_calls".to_string(), Value::Array(tcs));
                        }
                        raw_messages.push(Value::Object(am));
                    }
                }
                "tool" => {
                    let cid = val_to_str(obj.get("tool_call_id"));
                    let (content, _) = extract_kimi_content(obj.get("content"));
                    let is_err = obj
                        .get("is_error")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if !cid.is_empty() {
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": content,
                            "is_error": is_err,
                        }));
                    }
                }
                _ => {}
            }
            continue;
        }

        // Case 2: wire.jsonl event envelopes (`{timestamp, message: {type, payload}}` or flat `{type, payload}`)
        let ev = obj
            .get("message")
            .and_then(|v| v.as_object())
            .unwrap_or(&obj);
        let ev_type = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let empty_payload = Map::new();
        let payload = ev
            .get("payload")
            .and_then(|v| v.as_object())
            .unwrap_or(&empty_payload);

        match ev_type {
            "TurnBegin" => {
                flush_wire_assistant(
                    &mut wire_text_buf,
                    &mut wire_think_buf,
                    &mut wire_tcalls,
                    &mut raw_messages,
                );
                let (u_text, _) = extract_kimi_content(payload.get("user_input"));
                let ut = u_text.trim();
                if !ut.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": ut}));
                }
            }
            "StepBegin" | "TurnEnd" => {
                flush_wire_assistant(
                    &mut wire_text_buf,
                    &mut wire_think_buf,
                    &mut wire_tcalls,
                    &mut raw_messages,
                );
            }
            "ContentPart" => {
                let pt = payload.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if pt == "think" || pt == "thinking" {
                    if let Some(t) = payload
                        .get("think")
                        .or_else(|| payload.get("text"))
                        .and_then(|v| v.as_str())
                    {
                        wire_think_buf.push(t.to_string());
                    }
                } else if let Some(t) = payload.get("text").and_then(|v| v.as_str()) {
                    wire_text_buf.push(t.to_string());
                }
            }
            "ToolCall" => {
                let tc_val = Value::Array(vec![Value::Object(payload.clone())]);
                wire_tcalls.extend(normalize_tool_calls(Some(&tc_val)));
            }
            "ToolResult" => {
                flush_wire_assistant(
                    &mut wire_text_buf,
                    &mut wire_think_buf,
                    &mut wire_tcalls,
                    &mut raw_messages,
                );
                let cid = val_to_str(payload.get("tool_call_id"));
                let rv = payload.get("return_value").and_then(|v| v.as_object());
                let (out_txt, _) = extract_kimi_content(
                    rv.and_then(|r| r.get("output").or_else(|| r.get("message")))
                        .or_else(|| payload.get("output")),
                );
                let is_err = rv
                    .and_then(|r| r.get("is_error"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !cid.is_empty() {
                    raw_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": out_txt,
                        "is_error": is_err,
                    }));
                }
            }
            "StatusUpdate" => {
                if let Some(tu) = payload.get("token_usage").and_then(|v| v.as_object()) {
                    in_tok += val_to_i64(tu.get("input_other"))
                        + val_to_i64(tu.get("input_tokens"));
                    cr_tok += val_to_i64(tu.get("input_cache_read"));
                    cw_tok += val_to_i64(tu.get("input_cache_creation"));
                    out_tok += val_to_i64(tu.get("output")) + val_to_i64(tu.get("output_tokens"));
                }
            }
            _ => {}
        }
    }

    flush_wire_assistant(
        &mut wire_text_buf,
        &mut wire_think_buf,
        &mut wire_tcalls,
        &mut raw_messages,
    );

    finalize_session(
        FinalizeInput {
            agent: AGENT,
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id: None,
            is_subagent: false,
            raw_cwd: &cwd,
            raw_title: &title,
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: cw_tok,
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
    .into_iter()
    .collect()
}
