//! Gemini CLI (`~/.gemini/tmp/<project_hash>/chats/session-*.json` and `*.jsonl`) parser.
//!
//! Supports both single-JSON session objects (`sessionId`, `projectHash`, `startTime`,
//! `lastUpdated`, `messages: [...]`) and line-delimited JSONL chat logs.

use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::Path;

pub const AGENT: &str = "gemini-cli";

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

fn extract_gemini_content(val: Option<&Value>) -> String {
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
                    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                        if !t.is_empty() {
                            parts.push(t.to_string());
                        }
                    } else if obj.contains_key("inlineData") || obj.get("type").and_then(|v| v.as_str()) == Some("image") {
                        parts.push("[IMAGE]".to_string());
                    }
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn extract_gemini_thoughts(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    let st = s.trim();
                    if !st.is_empty() {
                        parts.push(st.to_string());
                    }
                } else if let Some(obj) = item.as_object() {
                    let subj = obj.get("subject").and_then(|v| v.as_str()).unwrap_or("").trim();
                    let desc = obj
                        .get("description")
                        .or_else(|| obj.get("text"))
                        .or_else(|| obj.get("thought"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    match (subj.is_empty(), desc.is_empty()) {
                        (false, false) => parts.push(format!("{subj}: {desc}")),
                        (false, true) => parts.push(subj.to_string()),
                        (true, false) => parts.push(desc.to_string()),
                        (true, true) => {}
                    }
                }
            }
            parts.join("\n\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn unwrap_gemini_tool_result(res: Option<&Value>) -> (String, bool) {
    let Some(val) = res else {
        return (String::new(), false);
    };
    if val.is_null() {
        return (String::new(), false);
    }
    if let Value::String(s) = val {
        return (s.clone(), false);
    }
    if let Value::Array(arr) = val {
        let mut parts = Vec::new();
        let mut is_err = false;
        for item in arr {
            if let Some(fr) = item.get("functionResponse").and_then(|v| v.as_object()) {
                if let Some(resp) = fr.get("response").and_then(|v| v.as_object()) {
                    if let Some(err) = resp.get("error").filter(|v| !v.is_null()) {
                        is_err = true;
                        parts.push(val_to_str(Some(err)));
                        continue;
                    }
                    if let Some(out) = resp.get("output").filter(|v| !v.is_null()) {
                        parts.push(val_to_str(Some(out)));
                        continue;
                    }
                    parts.push(to_py_json_string(&Value::Object(resp.clone())));
                    continue;
                }
            }
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                parts.push(t.to_string());
            } else {
                parts.push(to_py_json_string(item));
            }
        }
        return (parts.join("\n"), is_err);
    }
    if let Value::Object(obj) = val {
        if let Some(err) = obj.get("error").filter(|v| !v.is_null()) {
            return (val_to_str(Some(err)), true);
        }
        if let Some(out) = obj.get("output").filter(|v| !v.is_null()) {
            return (val_to_str(Some(out)), false);
        }
    }
    (to_py_json_string(val), false)
}

#[allow(clippy::too_many_arguments)]
fn ingest_gemini_message(
    msg: &Map<String, Value>,
    raw_messages: &mut Vec<Value>,
    models: &mut OrderedCounter,
    in_tok: &mut i64,
    out_tok: &mut i64,
    cr_tok: &mut i64,
    min_ts: &mut Option<String>,
    max_ts: &mut Option<String>,
) {
    update_ts(msg.get("timestamp"), min_ts, max_ts);

    let mtype = msg
        .get("type")
        .or_else(|| msg.get("role"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match mtype.as_str() {
        "user" => {
            let txt = extract_gemini_content(msg.get("content")).trim().to_string();
            if !txt.is_empty() {
                raw_messages.push(json!({"role": "user", "content": txt}));
            }
        }
        "gemini" | "model" | "assistant" => {
            if let Some(m) = msg
                .get("model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                models.inc(m);
            }
            if let Some(toks) = msg.get("tokens").and_then(|v| v.as_object()) {
                *in_tok += val_to_i64(toks.get("input"));
                *out_tok += val_to_i64(toks.get("output")) + val_to_i64(toks.get("thoughts"));
                *cr_tok += val_to_i64(toks.get("cached"));
            }

            let content = extract_gemini_content(msg.get("content")).trim().to_string();
            let thoughts = extract_gemini_thoughts(msg.get("thoughts"));
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut tool_results: Vec<Value> = Vec::new();

            if let Some(tcs) = msg
                .get("toolCalls")
                .or_else(|| msg.get("tool_calls"))
                .and_then(|v| v.as_array())
            {
                for (idx, tc) in tcs.iter().enumerate() {
                    let Some(tco) = tc.as_object() else {
                        continue;
                    };
                    let tname = val_to_str(tco.get("name"));
                    if tname.is_empty() {
                        continue;
                    }
                    let cid = tco
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("gemini_call_{idx}"));
                    let args_val = tco
                        .get("args")
                        .or_else(|| tco.get("arguments"))
                        .cloned()
                        .unwrap_or_else(|| Value::Object(Map::new()));
                    let args_str = match args_val {
                        Value::String(s) => s,
                        other => to_py_json_string(&other),
                    };
                    let status = tco
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let (res_text, res_err) = unwrap_gemini_tool_result(
                        tco.get("result").or_else(|| tco.get("resultDisplay")),
                    );
                    let is_err = res_err
                        || matches!(status.as_str(), "error" | "failed" | "cancelled" | "canceled");

                    tool_calls.push(json!({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": args_str,
                        }
                    }));
                    tool_results.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": res_text,
                        "is_error": is_err,
                    }));
                }
            }

            if !content.is_empty() || !thoughts.is_empty() || !tool_calls.is_empty() {
                let mut am = Map::new();
                am.insert("role".to_string(), Value::String("assistant".to_string()));
                am.insert("content".to_string(), Value::String(content));
                if !thoughts.is_empty() {
                    am.insert("reasoning_content".to_string(), Value::String(thoughts));
                }
                if !tool_calls.is_empty() {
                    am.insert("tool_calls".to_string(), Value::Array(tool_calls));
                }
                raw_messages.push(Value::Object(am));
                raw_messages.extend(tool_results);
            }
        }
        _ => {}
    }
}

/// Parse a Gemini CLI chat session file (`session-*.json` or `*.jsonl`).
pub fn parse_gemini_cli_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let Ok(raw_text) = fs::read_to_string(p) else {
        return Vec::new();
    };
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut session_id = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gemini_session")
        .to_string();
    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut raw_messages: Vec<Value> = Vec::new();
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut extra_metadata = Map::new();

    if let Ok(Value::Object(root)) = serde_json::from_str::<Value>(trimmed) {
        if let Some(sid) = root
            .get("sessionId")
            .or_else(|| root.get("session_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            session_id = sid.to_string();
        }
        if let Some(ph) = root
            .get("projectHash")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            extra_metadata.insert("project_hash".to_string(), Value::String(ph.to_string()));
        }
        if let Some(c) = root
            .get("cwd")
            .or_else(|| root.get("workingDir"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            cwd = c.to_string();
        }
        if let Some(t) = root
            .get("title")
            .or_else(|| root.get("summary"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            title = t.trim().to_string();
        }
        update_ts(root.get("startTime"), &mut min_ts, &mut max_ts);
        update_ts(root.get("lastUpdated"), &mut min_ts, &mut max_ts);

        if let Some(msgs) = root.get("messages").and_then(|v| v.as_array()) {
            for m in msgs {
                if let Some(mobj) = m.as_object() {
                    ingest_gemini_message(
                        mobj,
                        &mut raw_messages,
                        &mut models,
                        &mut in_tok,
                        &mut out_tok,
                        &mut cr_tok,
                        &mut min_ts,
                        &mut max_ts,
                    );
                }
            }
        }
    } else {
        // JSONL chat log: optional line 1 metadata + subsequent message lines
        for line in trimmed.lines() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(l) else {
                continue;
            };
            if !obj.contains_key("type") && !obj.contains_key("role") {
                if let Some(sid) = obj
                    .get("sessionId")
                    .or_else(|| obj.get("session_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    session_id = sid.to_string();
                }
                if let Some(ph) = obj
                    .get("projectHash")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    extra_metadata
                        .insert("project_hash".to_string(), Value::String(ph.to_string()));
                }
                if cwd.is_empty() {
                    if let Some(c) = obj
                        .get("cwd")
                        .or_else(|| obj.get("workingDir"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        cwd = c.to_string();
                    }
                }
                if title.is_empty() {
                    if let Some(t) = obj
                        .get("title")
                        .or_else(|| obj.get("summary"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                    {
                        title = t.trim().to_string();
                    }
                }
                update_ts(obj.get("startTime"), &mut min_ts, &mut max_ts);
                update_ts(obj.get("lastUpdated"), &mut min_ts, &mut max_ts);
                continue;
            }
            ingest_gemini_message(
                &obj,
                &mut raw_messages,
                &mut models,
                &mut in_tok,
                &mut out_tok,
                &mut cr_tok,
                &mut min_ts,
                &mut max_ts,
            );
        }
    }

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
            cache_write_tokens: 0,
            captured_tools: Vec::new(),
            extra_metadata,
        },
        config,
    )
    .into_iter()
    .collect()
}
