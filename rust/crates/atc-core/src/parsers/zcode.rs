//! ZCode (`~/.zcode/cli/db/db.sqlite`) SQLite trajectory parser.
//!
//! Shares OpenCode's `session` / `message` / `part` relational layout while adding
//! ZCode-specific `modelId` camelCase fields, `sequence` ordering, `version` metadata,
//! and `model_usage` token/model aggregation.

use crate::parsers::opencode::SqliteIncrementalFilter;
use crate::parsers::{
    finalize_session, open_sqlite_readonly_safe, parse_iso_ts, sqlite_list_tables,
    sqlite_table_columns, sqlite_val_to_json, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

pub const AGENT: &str = "zcode";
pub const ZCODE_DB: &str = "db.sqlite";

const READABLE_TABLES: &[&str] = &[
    "session",
    "message",
    "part",
    "model_usage",
    "tool_usage",
    "sqlite_master",
    "sqlite_schema",
];

const SESSION_COLUMNS: &[&str] = &[
    "id",
    "parent_id",
    "directory",
    "title",
    "version",
    "time_created",
    "time_updated",
    "task_type",
];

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

fn extract_model_name(raw: Option<&Value>) -> Option<String> {
    let raw = raw?;
    match raw {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Object(obj) => obj
            .get("modelId")
            .or_else(|| obj.get("modelID"))
            .or_else(|| obj.get("id"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn serialize_tool_output(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                            continue;
                        }
                    }
                }
                parts.push(to_py_json_string(item));
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn session_needs_ingest(
    full_id: &str,
    raw_sid: &str,
    srow: &Map<String, Value>,
    filter: &SqliteIncrementalFilter,
) -> bool {
    if let Some(ref allow) = filter.changed_session_ids {
        if !allow.contains(raw_sid) && !allow.contains(full_id) {
            return false;
        }
    }
    if let Some(since_ms) = filter.since_ms {
        let upd_raw = val_to_i64(srow.get("time_updated"));
        let upd_ms = if upd_raw > 0 && upd_raw < 100_000_000_000 {
            upd_raw * 1000
        } else {
            upd_raw
        };
        if upd_ms > 0 && upd_ms < since_ms {
            return false;
        }
    }
    let Some(ref known) = filter.known_sessions else {
        return true;
    };
    if known.is_empty() {
        return true;
    }
    let Some((prev_upd_iso, prev_msg_cnt)) = known.get(full_id) else {
        return true;
    };
    if *prev_msg_cnt <= 0 {
        return true;
    }
    let cur_upd_iso = parse_iso_ts(srow.get("time_updated"));
    match (cur_upd_iso, prev_upd_iso) {
        (Some(cur), Some(prev)) => cur != *prev,
        _ => true,
    }
}

#[derive(Default)]
struct ZCodeModelUsageAgg {
    models: Vec<String>,
    input_tokens: i64,
    output_tokens: i64,
    reasoning_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
}

/// Parse ZCode's `db.sqlite` strictly read-only with WAL snapshot support.
pub fn parse_zcode_db(
    db_path: &str,
    config: &ParseConfig,
    incremental: Option<&SqliteIncrementalFilter>,
) -> Vec<NormalizedSession> {
    let p = Path::new(db_path);
    let resolved = if p.is_file() {
        p.to_path_buf()
    } else {
        p.join(ZCODE_DB)
    };
    if !resolved.is_file() {
        return Vec::new();
    }
    let resolved_str = resolved.to_string_lossy().into_owned();

    let Ok((con, _guard)) = open_sqlite_readonly_safe(&resolved, "zcode_ro_", READABLE_TABLES)
    else {
        return Vec::new();
    };

    let tables = sqlite_list_tables(&con);
    if !tables.contains("session") || !tables.contains("message") || !tables.contains("part") {
        return Vec::new();
    }

    let s_present = sqlite_table_columns(&con, "session");
    let s_cols: Vec<&str> = SESSION_COLUMNS
        .iter()
        .copied()
        .filter(|c| s_present.contains(*c))
        .collect();
    if !s_cols.contains(&"id") {
        return Vec::new();
    }

    let filter_default = SqliteIncrementalFilter::default();
    let filter = incremental.unwrap_or(&filter_default);
    let use_filtered_query = filter.known_sessions.as_ref().is_some_and(|m| !m.is_empty())
        || filter.changed_session_ids.is_some()
        || filter.since_ms.is_some();

    let mut selected_sessions: Vec<Map<String, Value>> = Vec::new();
    let s_sql = format!("SELECT {} FROM session", s_cols.join(", "));
    if let Ok(mut stmt) = con.prepare(&s_sql) {
        if let Ok(mut rows) = stmt.query([]) {
            while let Ok(Some(r)) = rows.next() {
                let mut m = Map::new();
                for (i, &c) in s_cols.iter().enumerate() {
                    let v = r
                        .get::<_, rusqlite::types::Value>(i)
                        .map(sqlite_val_to_json)
                        .unwrap_or(Value::Null);
                    m.insert(c.to_string(), v);
                }
                let sid = val_to_str(m.get("id"));
                if sid.is_empty() {
                    continue;
                }
                let full_id = format!("{AGENT}:{sid}");
                if session_needs_ingest(&full_id, &sid, &m, filter) {
                    selected_sessions.push(m);
                }
            }
        }
    }
    if selected_sessions.is_empty() {
        return Vec::new();
    }

    // Load model_usage aggregates if table exists
    let mut usage_by_ses: HashMap<String, ZCodeModelUsageAgg> = HashMap::new();
    if tables.contains("model_usage") {
        let u_cols = sqlite_table_columns(&con, "model_usage");
        if u_cols.contains("session_id") && u_cols.contains("model_id") {
            let in_c = if u_cols.contains("input_tokens") {
                "input_tokens"
            } else {
                "0"
            };
            let out_c = if u_cols.contains("output_tokens") {
                "output_tokens"
            } else {
                "0"
            };
            let rt_c = if u_cols.contains("reasoning_tokens") {
                "reasoning_tokens"
            } else {
                "0"
            };
            let cr_c = if u_cols.contains("cache_read_input_tokens") {
                "cache_read_input_tokens"
            } else {
                "0"
            };
            let cw_c = if u_cols.contains("cache_creation_input_tokens") {
                "cache_creation_input_tokens"
            } else {
                "0"
            };
            let u_sql = format!(
                "SELECT session_id, model_id, {in_c}, {out_c}, {rt_c}, {cr_c}, {cw_c} FROM model_usage"
            );
            if let Ok(mut stmt) = con.prepare(&u_sql) {
                if let Ok(mut rows) = stmt.query([]) {
                    while let Ok(Some(r)) = rows.next() {
                        let sid = r
                            .get::<_, rusqlite::types::Value>(0)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let mid = r
                            .get::<_, rusqlite::types::Value>(1)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        if sid.is_empty() {
                            continue;
                        }
                        let agg = usage_by_ses.entry(sid).or_default();
                        if !mid.is_empty() {
                            agg.models.push(mid);
                        }
                        agg.input_tokens += r
                            .get::<_, rusqlite::types::Value>(2)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        agg.output_tokens += r
                            .get::<_, rusqlite::types::Value>(3)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        agg.reasoning_tokens += r
                            .get::<_, rusqlite::types::Value>(4)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        agg.cache_read_tokens += r
                            .get::<_, rusqlite::types::Value>(5)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        agg.cache_write_tokens += r
                            .get::<_, rusqlite::types::Value>(6)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                    }
                }
            }
        }
    }

    let msg_cols = sqlite_table_columns(&con, "message");
    let part_cols = sqlite_table_columns(&con, "part");
    let msg_order = if msg_cols.contains("sequence") {
        "ORDER BY COALESCE(sequence, 0) ASC, time_created ASC, id ASC"
    } else {
        "ORDER BY time_created ASC, id ASC"
    };
    let part_order = if part_cols.contains("sequence") {
        "ORDER BY COALESCE(sequence, 0) ASC, time_created ASC, id ASC"
    } else {
        "ORDER BY time_created ASC, id ASC"
    };

    let mut msgs_by_ses: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut parts_by_msg: HashMap<String, Vec<Value>> = HashMap::new();

    if use_filtered_query {
        let ids: Vec<String> = selected_sessions
            .iter()
            .map(|s| val_to_str(s.get("id")))
            .collect();
        for batch in ids.chunks(400) {
            let ph = vec!["?"; batch.len()].join(",");
            let params: Vec<&dyn rusqlite::ToSql> =
                batch.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let m_sql = format!(
                "SELECT id, session_id, data FROM message WHERE session_id IN ({ph}) {msg_order}"
            );
            if let Ok(mut stmt) = con.prepare(&m_sql) {
                if let Ok(mut rows) = stmt.query(params.as_slice()) {
                    while let Ok(Some(r)) = rows.next() {
                        let mid = r
                            .get::<_, rusqlite::types::Value>(0)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let sid = r
                            .get::<_, rusqlite::types::Value>(1)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let data = r
                            .get::<_, rusqlite::types::Value>(2)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        msgs_by_ses.entry(sid).or_default().push((mid, data));
                    }
                }
            }

            let p_sql = if part_cols.contains("session_id") {
                format!("SELECT message_id, data FROM part WHERE session_id IN ({ph}) {part_order}")
            } else {
                format!(
                    "SELECT message_id, data FROM part WHERE message_id IN (SELECT id FROM message WHERE session_id IN ({ph})) {part_order}"
                )
            };
            if let Ok(mut stmt) = con.prepare(&p_sql) {
                if let Ok(mut rows) = stmt.query(params.as_slice()) {
                    while let Ok(Some(r)) = rows.next() {
                        let mid = r
                            .get::<_, rusqlite::types::Value>(0)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let data = r
                            .get::<_, rusqlite::types::Value>(1)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        if let Ok(parsed) = serde_json::from_str::<Value>(&data) {
                            parts_by_msg.entry(mid).or_default().push(parsed);
                        }
                    }
                }
            }
        }
    } else {
        if let Ok(mut stmt) = con.prepare(&format!("SELECT message_id, data FROM part {part_order}"))
        {
            if let Ok(mut rows) = stmt.query([]) {
                while let Ok(Some(r)) = rows.next() {
                    let mid = r
                        .get::<_, rusqlite::types::Value>(0)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    let data = r
                        .get::<_, rusqlite::types::Value>(1)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    if let Ok(parsed) = serde_json::from_str::<Value>(&data) {
                        parts_by_msg.entry(mid).or_default().push(parsed);
                    }
                }
            }
        }
        if let Ok(mut stmt) =
            con.prepare(&format!("SELECT id, session_id, data FROM message {msg_order}"))
        {
            if let Ok(mut rows) = stmt.query([]) {
                while let Ok(Some(r)) = rows.next() {
                    let mid = r
                        .get::<_, rusqlite::types::Value>(0)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    let sid = r
                        .get::<_, rusqlite::types::Value>(1)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    let data = r
                        .get::<_, rusqlite::types::Value>(2)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    msgs_by_ses.entry(sid).or_default().push((mid, data));
                }
            }
        }
    }

    let mut out_sessions: Vec<NormalizedSession> = Vec::new();
    for srow in &selected_sessions {
        let sid = val_to_str(srow.get("id"));
        let mrows = msgs_by_ses.get(&sid).map(|v| v.as_slice()).unwrap_or(&[]);

        let parent_raw = val_to_str(srow.get("parent_id"));
        let is_subagent = !parent_raw.is_empty();
        let parent_session_id = if is_subagent {
            Some(format!("{AGENT}:{parent_raw}"))
        } else {
            None
        };

        let mut models = OrderedCounter::new();
        let mut msg_tok_in: i64 = 0;
        let mut msg_tok_out: i64 = 0;
        let mut msg_tok_cr: i64 = 0;
        let mut msg_tok_cw: i64 = 0;
        let mut raw_messages: Vec<Value> = Vec::new();

        for (mid, mdata_raw) in mrows {
            let Ok(Value::Object(minfo)) = serde_json::from_str::<Value>(mdata_raw) else {
                continue;
            };
            let role = minfo.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(mname) = extract_model_name(minfo.get("modelId"))
                .or_else(|| extract_model_name(minfo.get("modelID")))
                .or_else(|| extract_model_name(minfo.get("model")))
            {
                if role == "assistant" {
                    models.inc(&mname);
                }
            }

            let parts = parts_by_msg.get(mid).map(|v| v.as_slice()).unwrap_or(&[]);
            if role == "user" {
                let mut texts: Vec<String> = Vec::new();
                for p in parts {
                    let Some(po) = p.as_object() else {
                        continue;
                    };
                    let pt = po.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if pt == "text" {
                        let t = val_to_str(po.get("text"));
                        if !t.is_empty() {
                            texts.push(t);
                        }
                    } else if matches!(pt, "image" | "file" | "media") {
                        texts.push(format!("[{}]", pt.to_ascii_uppercase()));
                    }
                }
                let joined = texts.join("\n\n").trim().to_string();
                if !joined.is_empty() {
                    raw_messages.push(json!({"role": "user", "content": joined}));
                }
                continue;
            }

            if role != "assistant" {
                continue;
            }

            if let Some(mtoks) = minfo.get("tokens").and_then(|v| v.as_object()) {
                msg_tok_in += val_to_i64(mtoks.get("input"));
                msg_tok_out +=
                    val_to_i64(mtoks.get("output")) + val_to_i64(mtoks.get("reasoning"));
                if let Some(mcache) = mtoks.get("cache").and_then(|v| v.as_object()) {
                    msg_tok_cr += val_to_i64(mcache.get("read"));
                    msg_tok_cw += val_to_i64(mcache.get("write"));
                }
            }

            let mut text_buf: Vec<String> = Vec::new();
            let mut think_buf: Vec<String> = Vec::new();
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut tool_results: Vec<Value> = Vec::new();

            let flush_step = |text_buf: &mut Vec<String>,
                              think_buf: &mut Vec<String>,
                              tool_calls: &mut Vec<Value>,
                              tool_results: &mut Vec<Value>,
                              raw_messages: &mut Vec<Value>| {
                let content = text_buf.join("\n\n").trim().to_string();
                let think = think_buf.join("\n\n").trim().to_string();
                if !content.is_empty() || !think.is_empty() || !tool_calls.is_empty() {
                    let mut am = Map::new();
                    am.insert("role".to_string(), Value::String("assistant".to_string()));
                    am.insert("content".to_string(), Value::String(content));
                    if !think.is_empty() {
                        am.insert("reasoning_content".to_string(), Value::String(think));
                    }
                    if !tool_calls.is_empty() {
                        am.insert(
                            "tool_calls".to_string(),
                            Value::Array(std::mem::take(tool_calls)),
                        );
                    }
                    raw_messages.push(Value::Object(am));
                    raw_messages.append(tool_results);
                }
                text_buf.clear();
                think_buf.clear();
                tool_calls.clear();
                tool_results.clear();
            };

            for part in parts {
                let Some(po) = part.as_object() else {
                    continue;
                };
                let ptype = po.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ptype {
                    "step-start" | "step-finish" => {
                        flush_step(
                            &mut text_buf,
                            &mut think_buf,
                            &mut tool_calls,
                            &mut tool_results,
                            &mut raw_messages,
                        );
                    }
                    "text" => {
                        let t = val_to_str(po.get("text"));
                        if !t.is_empty() {
                            text_buf.push(t);
                        }
                    }
                    "reasoning" | "thinking" => {
                        let t = val_to_str(po.get("text").or_else(|| po.get("thinking")));
                        if !t.is_empty() {
                            think_buf.push(t);
                        }
                    }
                    "tool" => {
                        let empty_state = Map::new();
                        let state = po
                            .get("state")
                            .and_then(|v| v.as_object())
                            .unwrap_or(&empty_state);
                        let status = state.get("status").and_then(|v| v.as_str()).unwrap_or("");
                        if status != "completed" && status != "error" {
                            continue;
                        }
                        let cid = po
                            .get("callID")
                            .or_else(|| po.get("callId"))
                            .or_else(|| po.get("id"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("zcode_call_{}", tool_calls.len()));
                        let tname = val_to_str(po.get("tool").or_else(|| po.get("name")));
                        let empty_inp = Value::Object(Map::new());
                        let inp = match state.get("input") {
                            Some(v @ Value::Object(_)) => v,
                            _ => &empty_inp,
                        };
                        let is_err = status == "error";
                        let out = if is_err {
                            serialize_tool_output(
                                state.get("error").or_else(|| state.get("output")),
                            )
                        } else {
                            serialize_tool_output(
                                state.get("output").or_else(|| state.get("result")),
                            )
                        };
                        if !tname.is_empty() {
                            tool_calls.push(json!({
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": tname,
                                    "arguments": to_py_json_string(inp),
                                }
                            }));
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out,
                                "is_error": is_err,
                            }));
                        }
                    }
                    _ => {}
                }
            }
            flush_step(
                &mut text_buf,
                &mut think_buf,
                &mut tool_calls,
                &mut tool_results,
                &mut raw_messages,
            );
        }

        // Enrich from model_usage table if message.data lacked models or tokens
        let (in_tok, out_tok, cr_tok, cw_tok) = if let Some(u) = usage_by_ses.get(&sid) {
            if models.is_empty() {
                for m in &u.models {
                    models.inc(m);
                }
            }
            (
                if msg_tok_in != 0 {
                    msg_tok_in
                } else {
                    u.input_tokens
                },
                if msg_tok_out != 0 {
                    msg_tok_out
                } else {
                    u.output_tokens + u.reasoning_tokens
                },
                if msg_tok_cr != 0 {
                    msg_tok_cr
                } else {
                    u.cache_read_tokens
                },
                if msg_tok_cw != 0 {
                    msg_tok_cw
                } else {
                    u.cache_write_tokens
                },
            )
        } else {
            (msg_tok_in, msg_tok_out, msg_tok_cr, msg_tok_cw)
        };

        let mut extra_metadata = Map::new();
        let ver = val_to_str(srow.get("version"));
        if !ver.is_empty() {
            extra_metadata.insert("agent_version".to_string(), Value::String(ver));
        }

        if let Some(norm) = finalize_session(
            FinalizeInput {
                agent: AGENT,
                raw_session_id: &sid,
                source_key: &resolved_str,
                raw_messages,
                parent_session_id,
                is_subagent,
                raw_cwd: &val_to_str(srow.get("directory")),
                raw_title: &val_to_str(srow.get("title")),
                models_counter: models,
                started_at: srow.get("time_created").cloned(),
                updated_at: srow.get("time_updated").cloned(),
                input_tokens: in_tok,
                output_tokens: out_tok,
                cache_read_tokens: cr_tok,
                cache_write_tokens: cw_tok,
                captured_tools: Vec::new(),
                extra_metadata,
            },
            config,
        ) {
            out_sessions.push(norm);
        }
    }

    out_sessions
}
