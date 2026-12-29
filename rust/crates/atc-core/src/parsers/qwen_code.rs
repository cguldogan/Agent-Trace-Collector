//! Qwen Code (`~/.qwen/projects/<slug>/chats/*.jsonl`) trajectory parser.
//!
//! Handles line-delimited JSON with `uuid`/`parentUuid` DAG chains, Gemini-style
//! `message.parts` (`text`, `thought`, `functionCall`, `functionResponse`) AND
//! OpenAI/Anthropic-style `message.content` + `toolCalls`/`tool_calls`, plus
//! `usageMetadata` and `usage` token accounting.

use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const AGENT: &str = "qwen-code";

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

fn unwrap_function_response(resp: Option<&Value>) -> (String, bool) {
    let Some(val) = resp else {
        return (String::new(), false);
    };
    if let Value::Object(obj) = val {
        if let Some(err) = obj.get("error").filter(|v| !v.is_null()) {
            return (val_to_str(Some(err)), true);
        }
        if let Some(out) = obj
            .get("output")
            .or_else(|| obj.get("result"))
            .or_else(|| obj.get("content"))
            .filter(|v| !v.is_null())
        {
            return (val_to_str(Some(out)), false);
        }
    }
    (val_to_str(Some(val)), false)
}

/// Parse a Qwen Code JSONL chat transcript (`~/.qwen/projects/<slug>/chats/*.jsonl`).
pub fn parse_qwen_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let Ok(file) = File::open(p) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::new();

    let mut session_id = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen_session")
        .to_string();
    let mut cwd = String::new();
    let mut title = String::new();
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;
    let mut models = OrderedCounter::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;

    let mut records: Vec<Value> = Vec::new();
    let mut by_uuid: HashMap<String, usize> = HashMap::new();
    let mut parent_of: HashMap<String, Option<String>> = HashMap::new();
    let mut last_uuid: Option<String> = None;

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
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };

        update_ts(obj.get("timestamp"), &mut min_ts, &mut max_ts);
        if let Some(sid) = obj
            .get("sessionId")
            .or_else(|| obj.get("session_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            session_id = sid.to_string();
        }
        if cwd.is_empty() {
            if let Some(c) = obj
                .get("cwd")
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
        if obj
            .get("isSidechain")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            is_subagent = true;
            if parent_session_id.is_none() {
                if let Some(ps) = obj
                    .get("parentSessionId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    parent_session_id = Some(format!("{AGENT}:{ps}"));
                }
            }
        }

        let idx = records.len();
        if let Some(uid) = obj
            .get("uuid")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            let pid = obj
                .get("parentUuid")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            by_uuid.insert(uid.to_string(), idx);
            parent_of.insert(uid.to_string(), pid);
            last_uuid = Some(uid.to_string());
        }
        records.push(val);
    }

    if records.is_empty() {
        return Vec::new();
    }

    // Walk active DAG chain from last_uuid if available, falling back to linear order if incomplete.
    let ordered_indices: Vec<usize> = if let Some(leaf) = last_uuid {
        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        let mut cur = Some(leaf);
        while let Some(u) = cur {
            if !visited.insert(u.clone()) {
                break;
            }
            if let Some(&idx) = by_uuid.get(&u) {
                chain.push(idx);
            }
            cur = parent_of.get(&u).and_then(|p| p.clone());
        }
        chain.reverse();
        let has_u = chain.iter().any(|&i| {
            records[i].get("type").and_then(|v| v.as_str()) == Some("user")
                || records[i]
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str())
                    == Some("user")
        });
        let has_a = chain.iter().any(|&i| {
            matches!(
                records[i].get("type").and_then(|v| v.as_str()),
                Some("assistant" | "model")
            ) || matches!(
                records[i]
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str()),
                Some("assistant" | "model")
            )
        });
        if chain.len() >= 2 && has_u && has_a {
            chain
        } else {
            (0..records.len()).collect()
        }
    } else {
        (0..records.len()).collect()
    };

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut pending_calls_by_name: HashMap<String, VecDeque<String>> = HashMap::new();
    let mut synth_call_seq: usize = 0;

    for idx in ordered_indices {
        let Some(rec) = records[idx].as_object() else {
            continue;
        };

        if let Some(m) = rec
            .get("model")
            .or_else(|| rec.get("message").and_then(|m| m.get("model")))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            models.inc(m);
        }

        // Token accounting from usageMetadata or usage
        if let Some(um) = rec
            .get("usageMetadata")
            .or_else(|| rec.get("message").and_then(|m| m.get("usageMetadata")))
            .and_then(|v| v.as_object())
        {
            in_tok += val_to_i64(um.get("promptTokenCount"));
            out_tok += val_to_i64(um.get("candidatesTokenCount"))
                + val_to_i64(um.get("thoughtsTokenCount"));
            cr_tok += val_to_i64(um.get("cachedContentTokenCount"));
        } else if let Some(u) = rec
            .get("usage")
            .or_else(|| rec.get("message").and_then(|m| m.get("usage")))
            .and_then(|v| v.as_object())
        {
            in_tok += val_to_i64(u.get("input_tokens").or_else(|| u.get("prompt_tokens")));
            out_tok += val_to_i64(
                u.get("output_tokens").or_else(|| u.get("completion_tokens")),
            );
            cr_tok += val_to_i64(
                u.get("cache_read_input_tokens")
                    .or_else(|| u.get("cached_tokens")),
            );
            cw_tok += val_to_i64(u.get("cache_creation_input_tokens"));
        }

        let msg_obj = rec
            .get("message")
            .and_then(|v| v.as_object())
            .unwrap_or(rec);
        let rtype = rec
            .get("type")
            .or_else(|| msg_obj.get("role"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let mut text_parts: Vec<String> = Vec::new();
        let mut think_parts: Vec<String> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut tool_results: Vec<Value> = Vec::new();

        // Parse Gemini-style `parts` OR OpenAI/Anthropic `content`
        let container = msg_obj
            .get("parts")
            .or_else(|| msg_obj.get("content"))
            .or_else(|| rec.get("content"));

        match container {
            Some(Value::String(s)) => {
                if !s.trim().is_empty() {
                    text_parts.push(s.clone());
                }
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.trim().is_empty() {
                            text_parts.push(s.to_string());
                        }
                        continue;
                    }
                    let Some(po) = item.as_object() else {
                        continue;
                    };
                    let ptype = po.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    let is_thought = po
                        .get("thought")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                        || matches!(ptype, "thinking" | "reasoning" | "thought");

                    if is_thought {
                        if let Some(t) = po
                            .get("text")
                            .or_else(|| po.get("thinking"))
                            .and_then(|v| v.as_str())
                        {
                            let tt = t.trim();
                            if !tt.is_empty() {
                                think_parts.push(tt.to_string());
                            }
                        }
                    } else if let Some(fc) = po.get("functionCall").and_then(|v| v.as_object()) {
                        let tname = val_to_str(fc.get("name"));
                        if !tname.is_empty() {
                            let cid = fc
                                .get("id")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| {
                                    let id = format!("qwen_fn_{synth_call_seq}");
                                    synth_call_seq += 1;
                                    id
                                });
                            pending_calls_by_name
                                .entry(tname.clone())
                                .or_default()
                                .push_back(cid.clone());
                            let args_val = fc
                                .get("args")
                                .or_else(|| fc.get("arguments"))
                                .cloned()
                                .unwrap_or_else(|| Value::Object(Map::new()));
                            tool_calls.push(json!({
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": tname,
                                    "arguments": to_py_json_string(&args_val),
                                }
                            }));
                        }
                    } else if let Some(fr) =
                        po.get("functionResponse").and_then(|v| v.as_object())
                    {
                        let fname = val_to_str(fr.get("name"));
                        let cid = fr
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .or_else(|| {
                                pending_calls_by_name
                                    .get_mut(&fname)
                                    .and_then(|q| q.pop_front())
                            })
                            .unwrap_or_default();
                        if !cid.is_empty() {
                            let (out, is_err) = unwrap_function_response(fr.get("response"));
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out,
                                "is_error": is_err,
                            }));
                        }
                    } else if ptype == "tool_use" {
                        let tname = val_to_str(po.get("name"));
                        let cid = po
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                let id = format!("qwen_tu_{synth_call_seq}");
                                synth_call_seq += 1;
                                id
                            });
                        let args_val = po
                            .get("input")
                            .or_else(|| po.get("arguments"))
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
                    } else if ptype == "tool_result" {
                        let cid =
                            val_to_str(po.get("tool_use_id").or_else(|| po.get("tool_call_id")));
                        if !cid.is_empty() {
                            let out = val_to_str(po.get("content"));
                            let is_err = po
                                .get("is_error")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out,
                                "is_error": is_err,
                            }));
                        }
                    } else if let Some(t) = po.get("text").and_then(|v| v.as_str()) {
                        if !t.trim().is_empty() {
                            text_parts.push(t.to_string());
                        }
                    }
                }
            }
            _ => {}
        }

        // Also handle top-level / message-level `toolCalls` or `tool_calls`
        if let Some(tcs) = rec
            .get("toolCalls")
            .or_else(|| msg_obj.get("toolCalls"))
            .or_else(|| msg_obj.get("tool_calls"))
            .and_then(|v| v.as_array())
        {
            for tc in tcs {
                let Some(tco) = tc.as_object() else {
                    continue;
                };
                let fn_obj = tco.get("function").and_then(|v| v.as_object());
                let tname = val_to_str(
                    fn_obj
                        .and_then(|f| f.get("name"))
                        .or_else(|| tco.get("name")),
                );
                if tname.is_empty() {
                    continue;
                }
                let cid = tco
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        let id = format!("qwen_tc_{synth_call_seq}");
                        synth_call_seq += 1;
                        id
                    });
                let raw_args = fn_obj
                    .and_then(|f| f.get("arguments"))
                    .or_else(|| tco.get("args"))
                    .or_else(|| tco.get("arguments"));
                let args_str = match raw_args {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) if !v.is_null() => to_py_json_string(v),
                    _ => "{}".to_string(),
                };
                tool_calls.push(json!({
                    "id": cid,
                    "type": "function",
                    "function": {"name": tname, "arguments": args_str},
                }));
                if tco.contains_key("result") {
                    let (out, res_err) = unwrap_function_response(tco.get("result"));
                    let status_err = tco
                        .get("status")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("error") || s.eq_ignore_ascii_case("failed"));
                    tool_results.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": out,
                        "is_error": res_err || status_err,
                    }));
                }
            }
        }

        match rtype.as_str() {
            "system" => {
                let txt = text_parts.join("\n\n").trim().to_string();
                if !txt.is_empty() {
                    raw_messages.push(json!({"role": "system", "content": txt}));
                }
            }
            "user" => {
                raw_messages.extend(tool_results);
                let txt = text_parts.join("\n\n").trim().to_string();
                if !txt.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": txt}));
                }
            }
            "assistant" | "model" => {
                if let Some(rc) = msg_obj
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    think_parts.push(rc.trim().to_string());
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
                raw_messages.extend(tool_results);
            }
            "tool" => {
                if !tool_results.is_empty() {
                    raw_messages.extend(tool_results);
                } else {
                    let cid = val_to_str(
                        msg_obj
                            .get("tool_call_id")
                            .or_else(|| rec.get("tool_call_id")),
                    );
                    if !cid.is_empty() {
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": text_parts.join("\n"),
                            "is_error": msg_obj.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false),
                        }));
                    }
                }
            }
            _ => {}
        }
    }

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
