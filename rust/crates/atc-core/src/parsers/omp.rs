//! Oh-My-Pi / Pi (`~/.omp/agent/sessions/**/*.jsonl`) session parser.
//!
//! Faithful Rust port of `src/parsers/omp.py`.

use crate::parsers::{
    finalize_session, to_py_json_string, FinalizeInput, NormalizedSession, OrderedCounter,
    ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

fn extract_omp_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts: Vec<String> = Vec::new();
            for b in arr {
                if let Some(bo) = b.as_object() {
                    if bo.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(t) = bo.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                        }
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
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

pub fn parse_omp_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let mut session_id = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut parent_session_id: Option<String> = None;
    let mut is_subagent = false;
    let mut cwd = String::new();
    let mut title = String::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut models = OrderedCounter::new();
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;

    let mut nodes: HashMap<String, Value> = HashMap::new();
    let mut parent_map: HashMap<String, Option<String>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut active_leaf_id: Option<String> = None;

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
        let nid = obj_map
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());

        if let Some(ref nid_s) = nid {
            if etype != "session" {
                let pid = obj_map
                    .get("parentId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());
                parent_map.insert(nid_s.clone(), pid);
            }
        }

        match etype {
            "session" => {
                if let Some(sid) = nid {
                    session_id = sid;
                }
                if let Some(c) = obj_map
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    cwd = c.to_string();
                }
                if title.is_empty() {
                    if let Some(t) = obj_map.get("title").and_then(|v| v.as_str()) {
                        let tt = t.trim();
                        if !tt.is_empty() {
                            title = tt.to_string();
                        }
                    }
                }
                if let Some(psess) = obj_map.get("parentSession").and_then(|v| v.as_str()) {
                    let pt = psess.trim();
                    if !pt.is_empty() {
                        is_subagent = true;
                        let stem = Path::new(pt)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("");
                        parent_session_id = Some(format!("omp:{stem}"));
                    }
                }
                continue;
            }
            "title" | "title_change" => {
                if let Some(t) = obj_map.get("title").and_then(|v| v.as_str()) {
                    title = t.trim().to_string();
                }
                continue;
            }
            "model_change" => {
                if let Some(m) = obj_map
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    models.inc(m);
                }
                continue;
            }
            "model_usage" => {
                if let Some(al) = obj_map
                    .get("activeLeafId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    active_leaf_id = Some(al.to_string());
                }
                continue;
            }
            _ => {}
        }

        if let Some(nid_s) = nid {
            nodes.insert(nid_s.clone(), obj);
            order.push(nid_s);
        }
    }

    if order.is_empty() {
        return Vec::new();
    }

    let leaf = match active_leaf_id {
        Some(ref al) if nodes.contains_key(al) || parent_map.contains_key(al) => Some(al.clone()),
        _ => order.last().cloned(),
    };

    let mut chain_ids: Vec<String> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut cur = leaf;
    while let Some(c) = cur {
        if !visited.insert(c.clone()) {
            break;
        }
        if nodes.contains_key(&c) {
            chain_ids.push(c.clone());
        }
        cur = parent_map.get(&c).and_then(|p| p.clone());
    }
    chain_ids.reverse();

    let has_u = chain_ids.iter().any(|i| {
        nodes.get(i).is_some_and(|n| {
            n.get("type").and_then(|v| v.as_str()) == Some("message")
                && n.get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str())
                    == Some("user")
        })
    });
    let has_a = chain_ids.iter().any(|i| {
        nodes.get(i).is_some_and(|n| {
            n.get("type").and_then(|v| v.as_str()) == Some("message")
                && n.get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str())
                    == Some("assistant")
        })
    });
    if (chain_ids.len() < 2 || !(has_u && has_a)) && order.len() >= 2 {
        chain_ids = order;
    }

    let mut raw_messages: Vec<Value> = Vec::new();
    for nid in &chain_ids {
        let Some(node) = nodes.get(nid) else {
            continue;
        };
        if node.get("type").and_then(|v| v.as_str()) != Some("message") {
            continue;
        }
        let Some(msg) = node.get("message").and_then(|v| v.as_object()) else {
            continue;
        };
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");

        match role {
            "user" => {
                let txt = extract_omp_text(msg.get("content")).trim().to_string();
                if !txt.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": txt}));
                }
            }
            "assistant" => {
                if let Some(m) = msg
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    models.inc(m);
                }
                if let Some(usage) = msg.get("usage").and_then(|v| v.as_object()) {
                    let u_in = val_to_i64(
                        usage
                            .get("input")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| {
                                usage
                                    .get("input_tokens")
                                    .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            })
                            .or_else(|| usage.get("prompt_tokens")),
                    );
                    let u_out = val_to_i64(
                        usage
                            .get("output")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| {
                                usage
                                    .get("output_tokens")
                                    .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            })
                            .or_else(|| usage.get("completion_tokens")),
                    );
                    let u_cr = val_to_i64(
                        usage
                            .get("cacheRead")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| usage.get("cache_read_input_tokens")),
                    );
                    let u_cw = val_to_i64(
                        usage
                            .get("cacheWrite")
                            .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                            .or_else(|| usage.get("cache_creation_input_tokens")),
                    );
                    in_tok += u_in;
                    out_tok += u_out;
                    cr_tok += u_cr;
                    cw_tok += u_cw;
                }

                let mut think_parts: Vec<String> = Vec::new();
                let mut text_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();

                match msg.get("content") {
                    Some(Value::String(s)) => text_parts.push(s.clone()),
                    Some(Value::Array(arr)) => {
                        for b in arr {
                            let Some(bo) = b.as_object() else {
                                continue;
                            };
                            let bt = bo.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            if bt == "thinking" {
                                if let Some(t) = bo.get("thinking").and_then(|v| v.as_str()) {
                                    let tt = t.trim();
                                    if !tt.is_empty() {
                                        think_parts.push(tt.to_string());
                                    }
                                }
                            } else if bt == "text" {
                                if let Some(t) = bo.get("text").and_then(|v| v.as_str()) {
                                    if !t.trim().is_empty() {
                                        text_parts.push(t.to_string());
                                    }
                                }
                            } else if matches!(bt, "toolCall" | "tool_use" | "function")
                                || (bo.contains_key("name") && bo.contains_key("arguments"))
                            {
                                let cid = bo
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| format!("call_{}", tool_calls.len()));
                                let tname = val_to_str(bo.get("name"));
                                let args = match bo.get("arguments") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(v @ Value::Object(_)) => to_py_json_string(v),
                                    _ => "{}".to_string(),
                                };
                                if !tname.is_empty() {
                                    tool_calls.push(json!({
                                        "id": cid,
                                        "type": "function",
                                        "function": {"name": tname, "arguments": args},
                                    }));
                                }
                            }
                        }
                    }
                    _ => {}
                }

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
                        am.insert("tool_calls".to_string(), Value::Array(tool_calls));
                    }
                    raw_messages.push(Value::Object(am));
                }
            }
            "toolResult" => {
                let cid = val_to_str(msg.get("toolCallId"));
                let txt = extract_omp_text(msg.get("content"));
                if !cid.is_empty() {
                    raw_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": txt,
                        "is_error": msg.get("isError").and_then(|v| v.as_bool()).unwrap_or(false),
                    }));
                }
            }
            _ => {}
        }
    }

    finalize_session(
        FinalizeInput {
            agent: "omp",
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id,
            is_subagent,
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
