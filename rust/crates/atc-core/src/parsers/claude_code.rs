//! Claude Code CLI (`~/.claude/projects/**/*.jsonl`) trace parser.
//!
//! Faithful Rust port of `src/parsers/claude_code.py`.

use crate::parsers::{
    finalize_session, take_chars, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::LazyLock;

const FAST_SKIP_MARKERS: &[&str] = &[
    r#""type":"api-request-blob""#,
    r#""type": "api-request-blob""#,
    r#""type":"api-request""#,
    r#""type": "api-request""#,
    r#""type":"data-flow-records""#,
    r#""type":"file-history-snapshot""#,
    r#""type":"queue-operation""#,
    r#""type":"atis-latch""#,
    r#""type":"bridge-session""#,
];

static FAST_UUID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""uuid"\s*:\s*"([^"]+)""#).expect("uuid re"));
static FAST_PARENT_UUID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""parentUuid"\s*:\s*"([^"]+)""#).expect("parent uuid re"));
static FAST_LOGICAL_PARENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""logicalParentUuid"\s*:\s*"([^"]+)""#).expect("logical parent re")
});

fn flatten_tool_result_content(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts: Vec<String> = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if let Some(obj) = item.as_object() {
                    let btype = obj.get("type").and_then(|v| v.as_str());
                    if btype == Some("text") {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                            continue;
                        }
                    } else if btype == Some("image") {
                        parts.push("[IMAGE_CONTENT]".to_string());
                        continue;
                    }
                    parts.push(to_py_json_string(item));
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn format_web_search_tool_result(content: Option<&Value>) -> (String, bool) {
    match content {
        Some(Value::Object(obj)) => {
            if obj.get("type").and_then(|v| v.as_str()) == Some("web_search_tool_result_error") {
                let err_code = obj
                    .get("error_code")
                    .or_else(|| obj.get("message"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("unknown_error");
                return (format!("Web search error: {err_code}"), true);
            }
            (flatten_tool_result_content(content), false)
        }
        Some(Value::Array(arr)) => {
            let mut lines: Vec<String> = Vec::new();
            let mut is_err = false;
            for item in arr.iter().take(15) {
                if let Some(obj) = item.as_object() {
                    let itype = obj.get("type").and_then(|v| v.as_str());
                    if itype == Some("web_search_result") {
                        let title = obj
                            .get("title")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        let url = obj
                            .get("url")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        if !title.is_empty() && !url.is_empty() {
                            lines.push(format!("- {title} ({url})"));
                        } else if !url.is_empty() {
                            lines.push(format!("- {url}"));
                        } else if !title.is_empty() {
                            lines.push(format!("- {title}"));
                        }
                    } else if itype == Some("web_search_tool_result_error") {
                        is_err = true;
                        let err_code = obj
                            .get("error_code")
                            .or_else(|| obj.get("message"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("unknown_error");
                        lines.push(format!("Web search error: {err_code}"));
                    } else {
                        let flat = flatten_tool_result_content(Some(item));
                        if !flat.is_empty() {
                            lines.push(flat);
                        }
                    }
                } else if let Some(s) = item.as_str() {
                    let st = s.trim();
                    if !st.is_empty() {
                        lines.push(st.to_string());
                    }
                }
            }
            (lines.join("\n"), is_err)
        }
        _ => (flatten_tool_result_content(content), false),
    }
}

fn detect_subagent_lineage(path: &str) -> (bool, Option<String>) {
    let norm = path.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').collect();
    if let Some(idx) = parts.iter().position(|&p| p == "subagents") {
        if idx >= 1 {
            let parent_uuid = parts[idx - 1];
            return (true, Some(format!("claude-code:{parent_uuid}")));
        }
        return (true, None);
    }
    (false, None)
}

fn is_skipped_user_prefix(s: &str) -> bool {
    s.starts_with("<local-command-")
        || s.starts_with("<command-name>")
        || s.starts_with("<system-reminder>")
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

pub fn parse_claude_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let (is_subagent, parent_id) = detect_subagent_lineage(path);
    let base_id = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let mut nodes: HashMap<String, Value> = HashMap::new();
    let mut parent_map: HashMap<String, Option<String>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut seen_usage_ids: HashSet<String> = HashSet::new();
    let mut models = OrderedCounter::new();
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;
    let mut cache_5m_tok: i64 = 0;
    let mut cache_1h_tok: i64 = 0;
    let mut redacted_thinking_count: usize = 0;
    let mut harness_version = String::new();
    let mut turn_metrics: Vec<Value> = Vec::new();
    let mut cwd = String::new();
    let mut ai_title = String::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut session_id = base_id.clone();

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
        if (line_full.contains(r#""type":"attachment""#)
            || line_full.contains(r#""type": "attachment""#))
            && line_full.len() > 32768
        {
            if let Some(mu) = FAST_UUID_RE.captures(line_full).and_then(|c| c.get(1)) {
                let p = FAST_PARENT_UUID_RE
                    .captures(line_full)
                    .or_else(|| FAST_LOGICAL_PARENT_RE.captures(line_full))
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str().to_string());
                parent_map.insert(mu.as_str().to_string(), p);
            }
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

        let etype = obj_map.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let ts_opt = obj_map
            .get("timestamp")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        if let Some(ts) = ts_opt {
            if min_ts.as_deref().is_none_or(|m| ts < m) {
                min_ts = Some(ts.to_string());
            }
            if max_ts.as_deref().is_none_or(|m| ts > m) {
                max_ts = Some(ts.to_string());
            }
        }

        if !is_subagent && session_id == base_id {
            if let Some(sid) = obj_map.get("sessionId").and_then(|v| v.as_str()) {
                if !sid.is_empty() {
                    session_id = sid.to_string();
                }
            }
        }
        if cwd.is_empty() {
            if let Some(c) = obj_map.get("cwd").and_then(|v| v.as_str()) {
                if !c.is_empty() {
                    cwd = c.to_string();
                }
            }
        }
        if harness_version.is_empty() {
            if let Some(v) = obj_map.get("version").and_then(|v| v.as_str()) {
                let vt = v.trim();
                if !vt.is_empty() {
                    harness_version = take_chars(vt, 40).to_string();
                }
            }
        }

        let raw_uid = obj_map
            .get("uuid")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        if let Some(ref uid_s) = raw_uid {
            let puid = obj_map
                .get("parentUuid")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    obj_map
                        .get("logicalParentUuid")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
                .map(|s| s.to_string());
            parent_map.insert(uid_s.clone(), puid);
        }

        if etype == "ai-title" {
            if let Some(t) = obj_map.get("aiTitle").and_then(|v| v.as_str()) {
                ai_title = t.trim().to_string();
            }
            continue;
        }

        if etype != "user" && etype != "assistant" {
            continue;
        }

        if etype == "assistant" {
            if let Some(msg) = obj_map.get("message").and_then(|v| v.as_object()) {
                let mid = msg
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty());
                let model = msg
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty());
                let usage = msg.get("usage").and_then(|v| v.as_object());
                if let Some(m) = model {
                    if m != "<synthetic>" {
                        models.inc(m);
                    }
                }
                if let (Some(mid_s), Some(u)) = (mid, usage) {
                    if model != Some("<synthetic>") && seen_usage_ids.insert(mid_s.to_string()) {
                        let u_in = val_to_i64(u.get("input_tokens"));
                        let u_out = val_to_i64(u.get("output_tokens"));
                        let u_cr = val_to_i64(u.get("cache_read_input_tokens"));
                        let u_cw = val_to_i64(u.get("cache_creation_input_tokens"));
                        in_tok += u_in;
                        out_tok += u_out;
                        cr_tok += u_cr;
                        cw_tok += u_cw;
                        if turn_metrics.len() < 200 {
                            turn_metrics.push(json!({
                                "timestamp": ts_opt.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
                                "input_tokens": u_in,
                                "output_tokens": u_out,
                                "cache_read_tokens": u_cr,
                                "cache_write_tokens": u_cw,
                            }));
                        }
                        if let Some(cc) = u.get("cache_creation").and_then(|v| v.as_object()) {
                            cache_5m_tok += val_to_i64(cc.get("ephemeral_5m_input_tokens"));
                            cache_1h_tok += val_to_i64(cc.get("ephemeral_1h_input_tokens"));
                        }
                    }
                }
            }
        }

        let uid = raw_uid.unwrap_or_else(|| format!("_anon_{}", order.len()));
        nodes.insert(uid.clone(), obj);
        order.push(uid);
    }

    if nodes.is_empty() {
        return Vec::new();
    }

    // Reconstruct active branch via uuid -> parentUuid / logicalParentUuid
    let mut leaf_uid: Option<String> = None;
    for uid in order.iter().rev() {
        if let Some(node) = nodes.get(uid) {
            if !is_subagent && node.get("isSidechain").and_then(|v| v.as_bool()) == Some(true) {
                continue;
            }
            leaf_uid = Some(uid.clone());
            break;
        }
    }
    if leaf_uid.is_none() {
        leaf_uid = order.last().cloned();
    }

    let mut chain_uids: Vec<String> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut cur = leaf_uid;
    while let Some(c) = cur {
        if !visited.insert(c.clone()) {
            break;
        }
        if nodes.contains_key(&c) {
            chain_uids.push(c.clone());
        }
        cur = parent_map.get(&c).and_then(|p| p.clone());
    }
    chain_uids.reverse();

    let has_chain_user = chain_uids.iter().any(|u| {
        nodes.get(u).is_some_and(|n| {
            n.get("type").and_then(|v| v.as_str()) == Some("user")
                && !n
                    .get("isCompactSummary")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
        })
    });
    let has_chain_asst = chain_uids.iter().any(|u| {
        nodes
            .get(u)
            .is_some_and(|n| n.get("type").and_then(|v| v.as_str()) == Some("assistant"))
    });
    if (chain_uids.len() < 2 || !(has_chain_user && has_chain_asst)) && order.len() >= 2 {
        chain_uids = order
            .iter()
            .filter(|u| {
                is_subagent
                    || !nodes
                        .get(*u)
                        .and_then(|n| n.get("isSidechain"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
            })
            .cloned()
            .collect();
    }

    let has_real_user_turn = chain_uids.iter().any(|u| {
        nodes.get(u).is_some_and(|n| {
            n.get("type").and_then(|v| v.as_str()) == Some("user")
                && !n
                    .get("isCompactSummary")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                && !n.get("isMeta").and_then(|v| v.as_bool()).unwrap_or(false)
        })
    });

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut pending_blocks: Option<Vec<(i64, Value)>> = None;
    let mut pending_mid: Option<String> = None;

    let flush_assistant = |pending_blocks: &mut Option<Vec<(i64, Value)>>,
                           pending_mid: &mut Option<String>,
                           raw_messages: &mut Vec<Value>,
                           redacted_thinking_count: &mut usize| {
        let Some(mut blocks) = pending_blocks.take() else {
            return;
        };
        *pending_mid = None;
        blocks.sort_by_key(|(idx, _)| *idx);

        let mut think_parts: Vec<String> = Vec::new();
        let mut text_parts: Vec<String> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();

        let emit_segment = |think_parts: &mut Vec<String>,
                            text_parts: &mut Vec<String>,
                            tool_calls: &mut Vec<Value>,
                            raw_messages: &mut Vec<Value>| {
            let content = text_parts.join("\n\n").trim().to_string();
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
                    am.insert(
                        "tool_calls".to_string(),
                        Value::Array(std::mem::take(tool_calls)),
                    );
                }
                raw_messages.push(Value::Object(am));
            }
            think_parts.clear();
            text_parts.clear();
            tool_calls.clear();
        };

        for (_idx, b) in blocks {
            let Some(b_obj) = b.as_object() else {
                continue;
            };
            let bt = b_obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match bt {
                "thinking" => {
                    let t = b_obj
                        .get("thinking")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .or_else(|| b_obj.get("text").and_then(|v| v.as_str()));
                    if let Some(ts) = t {
                        let trimmed = ts.trim();
                        if !trimmed.is_empty() {
                            think_parts.push(trimmed.to_string());
                        }
                    }
                }
                "redacted_thinking" => {
                    *redacted_thinking_count += 1;
                }
                "text" => {
                    if let Some(ts) = b_obj.get("text").and_then(|v| v.as_str()) {
                        if !ts.trim().is_empty() {
                            text_parts.push(ts.to_string());
                        }
                    }
                }
                "tool_use" | "server_tool_use" => {
                    let cid = b_obj
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("call_{}", tool_calls.len()));
                    let name = b_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let empty_obj = Value::Object(Map::new());
                    let inp = match b_obj.get("input") {
                        Some(v @ Value::Object(_)) => v,
                        _ => &empty_obj,
                    };
                    if !name.is_empty() {
                        tool_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": to_py_json_string(inp),
                            },
                        }));
                    }
                }
                "web_search_tool_result" => {
                    emit_segment(&mut think_parts, &mut text_parts, &mut tool_calls, raw_messages);
                    let cid = b_obj
                        .get("tool_use_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !cid.is_empty() {
                        let (formatted_res, is_err) =
                            format_web_search_tool_result(b_obj.get("content"));
                        let flag_err = b_obj
                            .get("is_error")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": formatted_res,
                            "is_error": is_err || flag_err,
                        }));
                    }
                }
                _ => {}
            }
        }
        emit_segment(&mut think_parts, &mut text_parts, &mut tool_calls, raw_messages);
    };

    for uid in &chain_uids {
        let Some(node) = nodes.get(uid) else {
            continue;
        };
        let etype = node.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(msg) = node.get("message").and_then(|v| v.as_object()) else {
            continue;
        };

        if etype == "assistant" {
            if msg.get("model").and_then(|v| v.as_str()) == Some("<synthetic>") {
                continue;
            }
            let mid = msg
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(uid)
                .to_string();
            let b_idx = val_to_i64(node.get("apiBlockIndex"));
            let content_list = msg
                .get("content")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();

            if pending_mid.as_deref() == Some(&mid) && pending_blocks.is_some() {
                if let Some(ref mut pb) = pending_blocks {
                    for (offset, b) in content_list.into_iter().enumerate() {
                        if b.is_object() {
                            pb.push((b_idx * 100 + offset as i64, b));
                        }
                    }
                }
            } else {
                flush_assistant(
                    &mut pending_blocks,
                    &mut pending_mid,
                    &mut raw_messages,
                    &mut redacted_thinking_count,
                );
                pending_mid = Some(mid);
                let mut pb = Vec::new();
                for (offset, b) in content_list.into_iter().enumerate() {
                    if b.is_object() {
                        pb.push((b_idx * 100 + offset as i64, b));
                    }
                }
                pending_blocks = Some(pb);
            }
        } else if etype == "user" {
            flush_assistant(
                &mut pending_blocks,
                &mut pending_mid,
                &mut raw_messages,
                &mut redacted_thinking_count,
            );
            let is_compact = node
                .get("isCompactSummary")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_compact && has_real_user_turn {
                continue;
            }
            let is_meta = node.get("isMeta").and_then(|v| v.as_bool()).unwrap_or(false);
            match msg.get("content") {
                Some(Value::String(s)) => {
                    let stripped = s.trim();
                    if is_meta || is_skipped_user_prefix(stripped) {
                        continue;
                    }
                    if !stripped.is_empty() {
                        raw_messages.push(json!({"role": "user", "content": stripped}));
                    }
                }
                Some(Value::Array(arr)) => {
                    let mut user_texts: Vec<String> = Vec::new();
                    for b in arr {
                        let Some(b_obj) = b.as_object() else {
                            continue;
                        };
                        let bt = b_obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match bt {
                            "tool_result" => {
                                let cid = b_obj
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                if !cid.is_empty() {
                                    raw_messages.push(json!({
                                        "role": "tool",
                                        "tool_call_id": cid,
                                        "content": flatten_tool_result_content(b_obj.get("content")),
                                        "is_error": b_obj.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false),
                                    }));
                                }
                            }
                            "web_search_tool_result" => {
                                let cid = b_obj
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                if !cid.is_empty() {
                                    let (formatted_res, is_err) =
                                        format_web_search_tool_result(b_obj.get("content"));
                                    let flag_err = b_obj
                                        .get("is_error")
                                        .and_then(|v| v.as_bool())
                                        .unwrap_or(false);
                                    raw_messages.push(json!({
                                        "role": "tool",
                                        "tool_call_id": cid,
                                        "content": formatted_res,
                                        "is_error": is_err || flag_err,
                                    }));
                                }
                            }
                            "text" if !is_meta => {
                                let t = b_obj
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .trim();
                                if !t.is_empty() && !is_skipped_user_prefix(t) {
                                    user_texts.push(t.to_string());
                                }
                            }
                            _ => {}
                        }
                    }
                    if !user_texts.is_empty() {
                        raw_messages.push(json!({
                            "role": "user",
                            "content": user_texts.join("\n\n"),
                        }));
                    }
                }
                _ => {}
            }
        }
    }

    flush_assistant(
        &mut pending_blocks,
        &mut pending_mid,
        &mut raw_messages,
        &mut redacted_thinking_count,
    );

    let mut extra_meta = Map::new();
    if cache_5m_tok > 0 || cache_1h_tok > 0 {
        extra_meta.insert(
            "usage_breakdown".to_string(),
            json!({
                "cache_creation_5m_tokens": cache_5m_tok,
                "cache_creation_1h_tokens": cache_1h_tok,
            }),
        );
    }
    if redacted_thinking_count > 0 {
        extra_meta.insert("has_redacted_thinking".to_string(), Value::Bool(true));
        extra_meta.insert(
            "redacted_thinking_blocks".to_string(),
            json!(redacted_thinking_count),
        );
    }
    if !harness_version.is_empty() {
        extra_meta.insert(
            "harness_version".to_string(),
            Value::String(harness_version),
        );
    }
    if !turn_metrics.is_empty() {
        extra_meta.insert("turn_metrics".to_string(), Value::Array(turn_metrics));
    }

    let raw_sid = if is_subagent && session_id != base_id {
        format!("{session_id}:{base_id}")
    } else {
        session_id
    };

    finalize_session(
        FinalizeInput {
            agent: "claude-code",
            raw_session_id: &raw_sid,
            source_key: path,
            raw_messages,
            parent_session_id: parent_id,
            is_subagent,
            raw_cwd: &cwd,
            raw_title: &ai_title,
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: cw_tok,
            captured_tools: Vec::new(),
            extra_metadata: extra_meta,
        },
        config,
    )
    .into_iter()
    .collect()
}
