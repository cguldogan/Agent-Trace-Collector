//! Cline (`saoudrizwan.claude-dev/tasks/<task_id>/api_conversation_history.json`) parser.
//!
//! Supports:
//! - Both native Anthropic content blocks (`text`, `thinking`, `tool_use`, `tool_result`, `image`)
//!   AND classic Cline XML tool-calling transcripts (`<read_file>`, `<write_to_file>`,
//!   `<replace_in_file>`, `<execute_command>`, `<list_files>`, `<search_files>`,
//!   `<attempt_completion>`, etc.) paired with `[<tool>...] Result:` user turns.
//! - Sibling `task_metadata.json` (`model_usage`, `environment_history`, `files_in_context`).
//! - Sibling `ui_messages.json` (`api_req_started` token & cost accounting, timestamps).

use crate::parsers::{
    finalize_session, parse_iso_ts, take_chars, to_py_json_string, FinalizeInput,
    NormalizedSession, OrderedCounter, ParseConfig,
};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

pub const AGENT: &str = "cline";

const CLINE_XML_TOOLS: &[&str] = &[
    "execute_command",
    "read_file",
    "write_to_file",
    "replace_in_file",
    "search_files",
    "list_files",
    "list_code_definition_names",
    "browser_action",
    "use_mcp_tool",
    "access_mcp_resource",
    "ask_followup_question",
    "attempt_completion",
];

static CWD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"Current Working Directory \(([^)\r\n]+)\)").expect("cline cwd regex")
});

static TASK_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<task>\s*(.*?)\s*</task>").expect("cline task regex"));

static THINKING_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<thinking>\s*(.*?)\s*</thinking>").expect("cline thinking regex")
});

static XML_RESULT_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)^\[([a-z_]+)(?:\s+for\s+'[^']*')?(?:\s+[^\]]*)?\]\s*Result:\s*(.*)$")
        .expect("cline result prefix regex")
});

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

fn extract_tool_result_text(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if let Some(obj) = item.as_object() {
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if t == "text" {
                        if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(txt.to_string());
                        }
                    } else if t == "image" {
                        parts.push("[IMAGE]".to_string());
                    }
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn extract_xml_child_params(inner: &str) -> Map<String, Value> {
    let mut params = Map::new();
    let known_params = [
        "path",
        "content",
        "diff",
        "command",
        "requires_approval",
        "regex",
        "file_pattern",
        "recursive",
        "action",
        "url",
        "coordinate",
        "text",
        "server_name",
        "tool_name",
        "arguments",
        "uri",
        "question",
        "options",
        "result",
        "task_progress",
    ];
    for tag in known_params {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        if let Some(s_idx) = inner.find(&open) {
            let after_open = s_idx + open.len();
            if let Some(e_rel) = inner[after_open..].rfind(&close) {
                let raw_val = inner[after_open..after_open + e_rel].trim();
                if tag == "requires_approval" || tag == "recursive" {
                    if let Ok(b) = raw_val.parse::<bool>() {
                        params.insert(tag.to_string(), Value::Bool(b));
                        continue;
                    }
                }
                if tag == "arguments" || tag == "options" {
                    if let Ok(parsed) = serde_json::from_str::<Value>(raw_val) {
                        params.insert(tag.to_string(), parsed);
                        continue;
                    }
                }
                params.insert(tag.to_string(), Value::String(raw_val.to_string()));
            }
        }
    }
    params
}

/// Extract the first Cline XML tool invocation from assistant text, if present.
/// Returns `(tool_name, args_map, remaining_non_tool_text)`.
fn extract_cline_xml_tool(text: &str) -> Option<(String, Map<String, Value>, String)> {
    let mut best: Option<(usize, usize, &str, usize, usize)> = None;
    for &tool in CLINE_XML_TOOLS {
        let open = format!("<{tool}>");
        let close = format!("</{tool}>");
        if let Some(start) = text.find(&open) {
            let inner_start = start + open.len();
            if let Some(end_rel) = text[inner_start..].rfind(&close) {
                let inner_end = inner_start + end_rel;
                let end = inner_end + close.len();
                if best.is_none_or(|(b_start, ..)| start < b_start) {
                    best = Some((start, end, tool, inner_start, inner_end));
                }
            }
        }
    }
    let (start, end, tool, inner_start, inner_end) = best?;
    let inner = &text[inner_start..inner_end];
    let params = extract_xml_child_params(inner);
    let mut remaining = String::with_capacity(text.len().saturating_sub(end - start));
    remaining.push_str(text[..start].trim_end());
    let tail = text[end..].trim_start();
    if !remaining.is_empty() && !tail.is_empty() {
        remaining.push('\n');
    }
    remaining.push_str(tail);
    Some((tool.to_string(), params, remaining.trim().to_string()))
}

fn strip_thinking_tags(text: &str) -> (String, Vec<String>) {
    let mut thoughts = Vec::new();
    for cap in THINKING_TAG_RE.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            let t = m.as_str().trim();
            if !t.is_empty() {
                thoughts.push(t.to_string());
            }
        }
    }
    if thoughts.is_empty() {
        return (text.to_string(), thoughts);
    }
    let stripped = THINKING_TAG_RE.replace_all(text, "").trim().to_string();
    (stripped, thoughts)
}

fn extract_user_text_blocks(content: Option<&Value>) -> (Vec<String>, Vec<Value>) {
    let mut texts = Vec::new();
    let mut tool_results = Vec::new();
    match content {
        Some(Value::String(s)) => {
            if !s.trim().is_empty() {
                texts.push(s.clone());
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        texts.push(s.to_string());
                    }
                    continue;
                }
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let btype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match btype {
                    "text" => {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            if !t.trim().is_empty() {
                                texts.push(t.to_string());
                            }
                        }
                    }
                    "image" => {
                        texts.push("[IMAGE]".to_string());
                    }
                    "tool_result" => {
                        let cid = val_to_str(obj.get("tool_use_id").or_else(|| obj.get("id")));
                        if !cid.is_empty() {
                            let res = extract_tool_result_text(obj.get("content"));
                            let is_err = obj
                                .get("is_error")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": res,
                                "is_error": is_err,
                            }));
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    (texts, tool_results)
}

/// Parse a Cline task (`.../tasks/<task_id>/api_conversation_history.json` or its task dir).
pub fn parse_cline_task_file(api_history_path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let input_path = Path::new(api_history_path);
    let history_path = if input_path.is_dir() {
        input_path.join("api_conversation_history.json")
    } else {
        input_path.to_path_buf()
    };
    if !history_path.is_file() {
        return Vec::new();
    }
    let task_dir = history_path.parent().unwrap_or_else(|| Path::new("."));
    let raw_session_id = task_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            history_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("cline_task")
        })
        .to_string();

    let Ok(raw_hist_str) = fs::read_to_string(&history_path) else {
        return Vec::new();
    };
    let Ok(Value::Array(history)) = serde_json::from_str::<Value>(&raw_hist_str) else {
        return Vec::new();
    };
    if history.is_empty() {
        return Vec::new();
    }

    let mut models = OrderedCounter::new();
    let mut cwd = String::new();
    let mut title = String::new();
    let mut min_ts: Option<Value> = None;
    let mut max_ts: Option<Value> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;
    let mut extra_metadata = Map::new();

    // 1. Sibling task_metadata.json
    let meta_path = task_dir.join("task_metadata.json");
    if let Ok(meta_raw) = fs::read_to_string(&meta_path) {
        if let Ok(Value::Object(tm)) = serde_json::from_str::<Value>(&meta_raw) {
            if let Some(mu_arr) = tm.get("model_usage").and_then(|v| v.as_array()) {
                for entry in mu_arr {
                    if let Some(mid) = entry
                        .get("model_id")
                        .or_else(|| entry.get("model"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        models.inc(mid);
                    }
                    if let Some(ts) = entry.get("ts") {
                        let ts_i = val_to_i64(Some(ts));
                        if ts_i > 0 {
                            if min_ts.as_ref().is_none_or(|m| ts_i < val_to_i64(Some(m))) {
                                min_ts = Some(ts.clone());
                            }
                            if max_ts.as_ref().is_none_or(|m| ts_i > val_to_i64(Some(m))) {
                                max_ts = Some(ts.clone());
                            }
                        }
                    }
                }
            }
            if let Some(env_arr) = tm.get("environment_history").and_then(|v| v.as_array()) {
                for env in env_arr {
                    if cwd.is_empty() {
                        if let Some(c) = env
                            .get("cwd")
                            .or_else(|| env.get("workspace"))
                            .or_else(|| env.get("workspace_path"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            cwd = c.to_string();
                        }
                    }
                    if !extra_metadata.contains_key("agent_version") {
                        if let Some(cv) = env
                            .get("cline_version")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            extra_metadata.insert(
                                "agent_version".to_string(),
                                Value::String(cv.to_string()),
                            );
                        }
                    }
                }
            }
            if let Some(files_arr) = tm.get("files_in_context").and_then(|v| v.as_array()) {
                extra_metadata.insert(
                    "files_in_context_count".to_string(),
                    json!(files_arr.len()),
                );
            }
        }
    }

    // 2. Sibling ui_messages.json
    let ui_path = task_dir.join("ui_messages.json");
    if let Ok(ui_raw) = fs::read_to_string(&ui_path) {
        if let Ok(Value::Array(ui_msgs)) = serde_json::from_str::<Value>(&ui_raw) {
            let mut total_cost = 0.0_f64;
            for item in &ui_msgs {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                if let Some(ts) = obj.get("ts") {
                    let ts_i = val_to_i64(Some(ts));
                    if ts_i > 0 {
                        if min_ts.as_ref().is_none_or(|m| ts_i < val_to_i64(Some(m))) {
                            min_ts = Some(ts.clone());
                        }
                        if max_ts.as_ref().is_none_or(|m| ts_i > val_to_i64(Some(m))) {
                            max_ts = Some(ts.clone());
                        }
                    }
                }
                if obj.get("say").and_then(|v| v.as_str()) == Some("api_req_started") {
                    if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                        if let Ok(Value::Object(req)) = serde_json::from_str::<Value>(txt) {
                            in_tok += val_to_i64(req.get("tokensIn"));
                            out_tok += val_to_i64(req.get("tokensOut"));
                            cr_tok += val_to_i64(req.get("cacheReads"));
                            cw_tok += val_to_i64(req.get("cacheWrites"));
                            if let Some(c) = req.get("cost").and_then(|v| v.as_f64()) {
                                if c.is_finite() && c > 0.0 {
                                    total_cost += c;
                                }
                            }
                        }
                    }
                }
            }
            if total_cost > 0.0 {
                extra_metadata.insert("reported_cost_usd".to_string(), json!(total_cost));
            }
        }
    }

    // Fallback timestamp from numeric task_id (epoch ms)
    if min_ts.is_none() {
        if let Ok(ts_ms) = raw_session_id.parse::<i64>() {
            if ts_ms > 1_500_000_000_000 {
                min_ts = Some(json!(ts_ms));
            }
        }
    }

    // 3. Parse api_conversation_history.json
    let mut raw_messages: Vec<Value> = Vec::new();
    let mut xml_call_seq: usize = 0;
    let mut idx = 0usize;

    while idx < history.len() {
        let Some(msg) = history[idx].as_object() else {
            idx += 1;
            continue;
        };
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");

        if role == "user" {
            let (texts, tool_results) = extract_user_text_blocks(msg.get("content"));
            for t in &texts {
                if cwd.is_empty() {
                    if let Some(cap) = CWD_RE.captures(t) {
                        if let Some(m) = cap.get(1) {
                            cwd = m.as_str().trim().to_string();
                        }
                    }
                }
                if title.is_empty() {
                    if let Some(cap) = TASK_TAG_RE.captures(t) {
                        if let Some(m) = cap.get(1) {
                            if let Some(fl) =
                                m.as_str().lines().map(|l| l.trim()).find(|l| !l.is_empty())
                            {
                                title = take_chars(fl, 140).to_string();
                            }
                        }
                    }
                }
            }
            raw_messages.extend(tool_results);
            let joined = texts.join("\n\n").trim().to_string();
            if !joined.is_empty() {
                raw_messages.push(json!({"role": "user", "content": joined}));
            }
            idx += 1;
            continue;
        }

        if role != "assistant" {
            idx += 1;
            continue;
        }

        let mut text_parts: Vec<String> = Vec::new();
        let mut think_parts: Vec<String> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();

        match msg.get("content") {
            Some(Value::String(s)) => {
                let (clean, th) = strip_thinking_tags(s);
                think_parts.extend(th);
                if !clean.is_empty() {
                    text_parts.push(clean);
                }
            }
            Some(Value::Array(arr)) => {
                for b in arr {
                    let Some(bo) = b.as_object() else {
                        continue;
                    };
                    let bt = bo.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match bt {
                        "thinking" => {
                            if let Some(t) = bo
                                .get("thinking")
                                .or_else(|| bo.get("text"))
                                .and_then(|v| v.as_str())
                            {
                                let tt = t.trim();
                                if !tt.is_empty() {
                                    think_parts.push(tt.to_string());
                                }
                            }
                        }
                        "text" => {
                            if let Some(t) = bo.get("text").and_then(|v| v.as_str()) {
                                let (clean, th) = strip_thinking_tags(t);
                                think_parts.extend(th);
                                if !clean.is_empty() {
                                    text_parts.push(clean);
                                }
                            }
                        }
                        "tool_use" => {
                            let cid = bo
                                .get("id")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| format!("cline_tu_{}", tool_calls.len()));
                            let tname = val_to_str(bo.get("name"));
                            let args_val = bo
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| Value::Object(Map::new()));
                            if !tname.is_empty() {
                                tool_calls.push(json!({
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": tname,
                                        "arguments": to_py_json_string(&args_val),
                                    }
                                }));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        let mut content = text_parts.join("\n\n").trim().to_string();
        let mut paired_xml_tool_msg: Option<Value> = None;
        let mut consumed_next_user = false;
        let mut extra_user_texts_from_next: Vec<String> = Vec::new();

        // If no native tool_use blocks were emitted, inspect for classic Cline XML tool calls
        // paired with a `[<tool>...] Result:` block in the immediately following user message.
        if tool_calls.is_empty() && !content.is_empty() {
            if let Some((xtool, xargs, remainder)) = extract_cline_xml_tool(&content) {
                if let Some(next_obj) = history.get(idx + 1).and_then(|v| v.as_object()) {
                    if next_obj.get("role").and_then(|v| v.as_str()) == Some("user") {
                        let (next_texts, next_trs) =
                            extract_user_text_blocks(next_obj.get("content"));
                        if next_trs.is_empty() {
                            // Capture CWD from environment_details even when consuming the tool result turn
                            for t in &next_texts {
                                if cwd.is_empty() {
                                    if let Some(cap) = CWD_RE.captures(t) {
                                        if let Some(m) = cap.get(1) {
                                            cwd = m.as_str().trim().to_string();
                                        }
                                    }
                                }
                            }
                            if let Some(first_txt) = next_texts.first() {
                                if let Some(cap) = XML_RESULT_PREFIX_RE.captures(first_txt.trim()) {
                                    let res_tool =
                                        cap.get(1).map(|m| m.as_str()).unwrap_or("");
                                    if res_tool == xtool {
                                        let res_body = cap
                                            .get(2)
                                            .map(|m| m.as_str().trim())
                                            .unwrap_or("")
                                            .to_string();
                                        let cid = format!("cline_xml_{xml_call_seq}");
                                        xml_call_seq += 1;
                                        tool_calls.push(json!({
                                            "id": cid,
                                            "type": "function",
                                            "function": {
                                                "name": xtool,
                                                "arguments": to_py_json_string(&Value::Object(xargs)),
                                            }
                                        }));
                                        let is_err = res_body
                                            .to_ascii_lowercase()
                                            .starts_with("error:")
                                            || res_body.contains("The tool failed");
                                        paired_xml_tool_msg = Some(json!({
                                            "role": "tool",
                                            "tool_call_id": cid,
                                            "content": res_body,
                                            "is_error": is_err,
                                        }));
                                        content = remainder;
                                        consumed_next_user = true;
                                        for extra_t in next_texts.iter().skip(1) {
                                            let trimmed = extra_t.trim();
                                            if !trimmed.is_empty()
                                                && !trimmed.starts_with("<environment_details>")
                                            {
                                                extra_user_texts_from_next
                                                    .push(trimmed.to_string());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let has_think = !think_parts.is_empty();
        let has_calls = !tool_calls.is_empty();
        if !content.is_empty() || has_think || has_calls {
            let mut am = Map::new();
            am.insert("role".to_string(), Value::String("assistant".to_string()));
            am.insert("content".to_string(), Value::String(content));
            if has_think {
                am.insert(
                    "reasoning_content".to_string(),
                    Value::String(think_parts.join("\n\n")),
                );
            }
            if has_calls {
                am.insert("tool_calls".to_string(), Value::Array(tool_calls));
            }
            raw_messages.push(Value::Object(am));
        }

        if let Some(tmsg) = paired_xml_tool_msg {
            raw_messages.push(tmsg);
        }
        if !extra_user_texts_from_next.is_empty() {
            raw_messages.push(json!({
                "role": "user",
                "content": extra_user_texts_from_next.join("\n\n"),
            }));
        }

        idx += if consumed_next_user { 2 } else { 1 };
    }

    let started_iso = parse_iso_ts(min_ts.as_ref()).map(Value::String);
    let updated_iso = parse_iso_ts(max_ts.as_ref())
        .map(Value::String)
        .or_else(|| started_iso.clone());

    finalize_session(
        FinalizeInput {
            agent: AGENT,
            raw_session_id: &raw_session_id,
            source_key: &history_path.to_string_lossy(),
            raw_messages,
            parent_session_id: None,
            is_subagent: false,
            raw_cwd: &cwd,
            raw_title: &title,
            models_counter: models,
            started_at: started_iso,
            updated_at: updated_iso,
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: cw_tok,
            captured_tools: Vec::new(),
            extra_metadata,
        },
        config,
    )
    .into_iter()
    .collect()
}
