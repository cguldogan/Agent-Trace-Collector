//! GitHub Copilot CLI (`~/.copilot/session-state/**/events.jsonl` & `*.jsonl`) trace parser.
//!
//! Faithful Rust port of `src/parsers/copilot.py`.

use crate::parsers::{
    finalize_session, to_py_json_string, FinalizeInput, NormalizedSession, OrderedCounter,
    ParseConfig,
};
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const FAST_SKIP_MARKERS: &[&str] = &[
    r#""type":"model.messages_snapshot""#,
    r#""type":"model.model_call_success""#,
    r#""type":"model.captured_assignment_context""#,
    r#""type":"session.usage_checkpoint""#,
];

fn extract_result_text(result_obj: Option<&Value>) -> String {
    match result_obj {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(obj)) => {
            match obj.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(arr)) => {
                    let mut parts: Vec<String> = Vec::with_capacity(arr.len());
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            parts.push(s.to_string());
                        } else if let Some(t) = item
                            .as_object()
                            .and_then(|m| m.get("text"))
                            .and_then(|v| v.as_str())
                        {
                            parts.push(t.to_string());
                        } else {
                            parts.push(to_py_json_string(item));
                        }
                    }
                    parts.join("\n")
                }
                _ => to_py_json_string(&Value::Object(obj.clone())),
            }
        }
        Some(other) => to_py_json_string(other),
    }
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

pub fn parse_copilot_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let base = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let mut session_id = if base == "events.jsonl" {
        p.parent()
            .and_then(|par| par.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    } else {
        p.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    };

    let mut cwd = String::new();
    let mut models = OrderedCounter::new();
    let mut current_model = String::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut raw_messages: Vec<Value> = Vec::new();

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
        let line_full: &str = &line_cow;
        if FAST_SKIP_MARKERS.iter().any(|m| line_full.contains(m)) {
            continue;
        }
        let line = line_full.trim();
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
            .get("timestamp")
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
        let Some(data) = obj_map.get("data").and_then(|v| v.as_object()) else {
            continue;
        };

        match etype {
            "session.start" => {
                if let Some(sid) = data
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    session_id = sid.to_string();
                }
                if let Some(sel_m) = data
                    .get("selectedModel")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    current_model = sel_m.to_string();
                    models.inc(sel_m);
                }
                if cwd.is_empty() {
                    if let Some(ctx) = data.get("context").and_then(|v| v.as_object()) {
                        let raw_cwd = ctx
                            .get("cwd")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                ctx.get("gitRoot")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            });
                        if let Some(c) = raw_cwd {
                            cwd = c.to_string();
                        }
                    }
                }
            }
            "session.model_change" => {
                if let Some(nm) = data
                    .get("newModel")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    current_model = nm.to_string();
                    models.inc(nm);
                }
            }
            "session.shutdown" => {
                if let Some(cm) = data
                    .get("currentModel")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    models.inc(cm);
                }
                if let Some(td) = data.get("tokenDetails").and_then(|v| v.as_object()) {
                    let i_val = val_to_i64(
                        td.get("inputTokens")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| td.get("promptTokens")),
                    );
                    let o_val = val_to_i64(
                        td.get("outputTokens")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| td.get("completionTokens")),
                    );
                    in_tok = in_tok.max(i_val);
                    out_tok = out_tok.max(o_val);
                }
            }
            "user.message" => {
                let txt = val_to_str(data.get("content")).trim().to_string();
                if !txt.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": txt}));
                }
            }
            "assistant.message" => {
                let m_name = data
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&current_model);
                if !m_name.is_empty() {
                    models.inc(m_name);
                }
                let content = val_to_str(data.get("content")).trim().to_string();
                let reasoning = val_to_str(data.get("reasoningText")).trim().to_string();
                let mut tcalls: Vec<Value> = Vec::new();
                if let Some(treqs) = data.get("toolRequests").and_then(|v| v.as_array()) {
                    for (idx, tr) in treqs.iter().enumerate() {
                        let Some(tro) = tr.as_object() else {
                            continue;
                        };
                        let tname = val_to_str(
                            tro.get("name")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                .or_else(|| tro.get("toolName")),
                        )
                        .trim()
                        .to_string();
                        if tname.is_empty() {
                            continue;
                        }
                        let cid = val_to_str(
                            tro.get("toolCallId")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                .or_else(|| tro.get("id")),
                        );
                        let cid = if cid.is_empty() {
                            format!("cp_call_{}_{idx}", raw_messages.len())
                        } else {
                            cid
                        };
                        let args_str = match tro.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v @ Value::Object(_)) => to_py_json_string(v),
                            _ => "{}".to_string(),
                        };
                        tcalls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        }));
                    }
                }

                if !content.is_empty() || !reasoning.is_empty() || !tcalls.is_empty() {
                    let mut am = Map::new();
                    am.insert("role".to_string(), Value::String("assistant".to_string()));
                    am.insert("content".to_string(), Value::String(content));
                    if !reasoning.is_empty() {
                        am.insert("reasoning_content".to_string(), Value::String(reasoning));
                    }
                    if !tcalls.is_empty() {
                        am.insert("tool_calls".to_string(), Value::Array(tcalls));
                    }
                    raw_messages.push(Value::Object(am));
                }
            }
            "tool.execution_complete" => {
                let cid = val_to_str(data.get("toolCallId")).trim().to_string();
                if cid.is_empty() {
                    continue;
                }
                let is_err = data.get("success").and_then(|v| v.as_bool()) == Some(false);
                let out_str = extract_result_text(data.get("result"));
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
            agent: "copilot-cli",
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id: None,
            is_subagent: false,
            raw_cwd: &cwd,
            raw_title: "",
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
    .into_iter()
    .collect()
}
