//! Charmbracelet Crush (`crush.db`) WAL-safe read-only SQLite trajectory parser.
//!
//! Introspects `sessions` and `messages` columns via `PRAGMA table_info` and handles
//! both nested (`{"type": "text", "data": {"text": "..."}}`) and flat part objects.

use crate::parsers::opencode::SqliteIncrementalFilter;
use crate::parsers::{
    finalize_session, open_sqlite_readonly_safe, parse_iso_ts, sqlite_list_tables,
    sqlite_table_columns, sqlite_val_to_json, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

pub const AGENT: &str = "crush";
pub const CRUSH_DB: &str = "crush.db";

const READABLE_TABLES: &[&str] = &["sessions", "messages", "sqlite_master", "sqlite_schema"];

const SESSION_COLUMNS: &[&str] = &[
    "id",
    "parent_session_id",
    "title",
    "message_count",
    "prompt_tokens",
    "completion_tokens",
    "cost",
    "created_at",
    "updated_at",
    "working_dir",
    "cwd",
    "directory",
];

const MESSAGE_COLUMNS: &[&str] = &[
    "id",
    "session_id",
    "role",
    "parts",
    "model",
    "provider",
    "created_at",
    "updated_at",
    "finished_at",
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
    let upd_val = srow
        .get("updated_at")
        .filter(|v| !v.is_null())
        .or_else(|| srow.get("created_at"));
    if let Some(since_ms) = filter.since_ms {
        let upd_raw = val_to_i64(upd_val);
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
    let cur_upd_iso = parse_iso_ts(upd_val);
    match (cur_upd_iso, prev_upd_iso) {
        (Some(cur), Some(prev)) => cur != *prev,
        _ => true,
    }
}

/// Parse Charmbracelet Crush's `crush.db` strictly read-only with WAL snapshot support.
pub fn parse_crush_db(
    db_path: &str,
    config: &ParseConfig,
    incremental: Option<&SqliteIncrementalFilter>,
) -> Vec<NormalizedSession> {
    let p = Path::new(db_path);
    let resolved = if p.is_file() {
        p.to_path_buf()
    } else {
        p.join(CRUSH_DB)
    };
    if !resolved.is_file() {
        return Vec::new();
    }
    let resolved_str = resolved.to_string_lossy().into_owned();

    let Ok((con, _guard)) = open_sqlite_readonly_safe(&resolved, "crush_ro_", READABLE_TABLES)
    else {
        return Vec::new();
    };

    let tables = sqlite_list_tables(&con);
    if !tables.contains("sessions") || !tables.contains("messages") {
        return Vec::new();
    }

    let s_present = sqlite_table_columns(&con, "sessions");
    let s_cols: Vec<&str> = SESSION_COLUMNS
        .iter()
        .copied()
        .filter(|c| s_present.contains(*c))
        .collect();
    if !s_cols.contains(&"id") {
        return Vec::new();
    }

    let m_present = sqlite_table_columns(&con, "messages");
    let m_cols: Vec<&str> = MESSAGE_COLUMNS
        .iter()
        .copied()
        .filter(|c| m_present.contains(*c))
        .collect();
    if !m_cols.contains(&"session_id") || !m_cols.contains(&"role") || !m_cols.contains(&"parts") {
        return Vec::new();
    }

    let filter_default = SqliteIncrementalFilter::default();
    let filter = incremental.unwrap_or(&filter_default);
    let use_filtered_query = filter.known_sessions.as_ref().is_some_and(|m| !m.is_empty())
        || filter.changed_session_ids.is_some()
        || filter.since_ms.is_some();

    let mut selected_sessions: Vec<Map<String, Value>> = Vec::new();
    let s_sql = format!("SELECT {} FROM sessions", s_cols.join(", "));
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

    let order_clause = if m_present.contains("created_at") && m_present.contains("id") {
        "ORDER BY created_at ASC, id ASC"
    } else if m_present.contains("created_at") {
        "ORDER BY created_at ASC"
    } else {
        ""
    };

    let mut msgs_by_ses: HashMap<String, Vec<Map<String, Value>>> = HashMap::new();
    let read_rows = |rows: &mut rusqlite::Rows<'_>,
                     cols: &[&str],
                     out: &mut HashMap<String, Vec<Map<String, Value>>>| {
        while let Ok(Some(r)) = rows.next() {
            let mut m = Map::new();
            for (i, &c) in cols.iter().enumerate() {
                let v = r
                    .get::<_, rusqlite::types::Value>(i)
                    .map(sqlite_val_to_json)
                    .unwrap_or(Value::Null);
                m.insert(c.to_string(), v);
            }
            let sid = val_to_str(m.get("session_id"));
            if !sid.is_empty() {
                out.entry(sid).or_default().push(m);
            }
        }
    };

    if use_filtered_query {
        let ids: Vec<String> = selected_sessions
            .iter()
            .map(|s| val_to_str(s.get("id")))
            .collect();
        for batch in ids.chunks(400) {
            let ph = vec!["?"; batch.len()].join(",");
            let params: Vec<&dyn rusqlite::ToSql> =
                batch.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let sql = format!(
                "SELECT {} FROM messages WHERE session_id IN ({ph}) {order_clause}",
                m_cols.join(", ")
            );
            if let Ok(mut stmt) = con.prepare(&sql) {
                if let Ok(mut rows) = stmt.query(params.as_slice()) {
                    read_rows(&mut rows, &m_cols, &mut msgs_by_ses);
                }
            }
        }
    } else {
        let sql = format!("SELECT {} FROM messages {order_clause}", m_cols.join(", "));
        if let Ok(mut stmt) = con.prepare(&sql) {
            if let Ok(mut rows) = stmt.query([]) {
                read_rows(&mut rows, &m_cols, &mut msgs_by_ses);
            }
        }
    }

    let mut out_sessions = Vec::new();
    for srow in &selected_sessions {
        let sid = val_to_str(srow.get("id"));
        let Some(mrows) = msgs_by_ses.get(&sid) else {
            continue;
        };

        let parent_raw = val_to_str(srow.get("parent_session_id"));
        let is_subagent = !parent_raw.is_empty();
        let parent_session_id = if is_subagent {
            Some(format!("{AGENT}:{parent_raw}"))
        } else {
            None
        };

        let mut models = OrderedCounter::new();
        let mut raw_messages: Vec<Value> = Vec::new();

        for m in mrows {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "assistant" {
                let mname = val_to_str(m.get("model"));
                if !mname.is_empty() {
                    models.inc(&mname);
                }
            }

            let parts_val: Value = match m.get("parts") {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
                Some(v @ Value::Array(_)) => v.clone(),
                _ => Value::Null,
            };
            let Some(parts_arr) = parts_val.as_array() else {
                continue;
            };

            let mut text_parts: Vec<String> = Vec::new();
            let mut think_parts: Vec<String> = Vec::new();
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut tool_results: Vec<Value> = Vec::new();

            for part in parts_arr {
                let Some(po) = part.as_object() else {
                    continue;
                };
                let ptype = po.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let data = po.get("data").and_then(|v| v.as_object()).unwrap_or(po);

                match ptype {
                    "text" => {
                        let t = val_to_str(data.get("text").or_else(|| po.get("text")));
                        if !t.trim().is_empty() {
                            text_parts.push(t);
                        }
                    }
                    "reasoning" | "thinking" => {
                        let t = val_to_str(
                            data.get("thinking")
                                .or_else(|| data.get("text"))
                                .or_else(|| po.get("thinking"))
                                .or_else(|| po.get("text")),
                        );
                        if !t.trim().is_empty() {
                            think_parts.push(t);
                        }
                    }
                    "tool_call" => {
                        let tname = val_to_str(data.get("name").or_else(|| po.get("name")));
                        if tname.is_empty() {
                            continue;
                        }
                        let cid = data
                            .get("id")
                            .or_else(|| po.get("id"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("crush_call_{}", tool_calls.len()));
                        let raw_inp = data
                            .get("input")
                            .or_else(|| data.get("arguments"))
                            .or_else(|| po.get("input"))
                            .or_else(|| po.get("arguments"));
                        let args_str = match raw_inp {
                            Some(Value::String(s)) => s.clone(),
                            Some(v @ Value::Object(_)) => to_py_json_string(v),
                            Some(v) if !v.is_null() => to_py_json_string(v),
                            _ => "{}".to_string(),
                        };
                        tool_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": args_str,
                            }
                        }));
                    }
                    "tool_result" => {
                        let cid = val_to_str(
                            data.get("tool_call_id")
                                .or_else(|| po.get("tool_call_id"))
                                .or_else(|| data.get("id"))
                                .or_else(|| po.get("id")),
                        );
                        if !cid.is_empty() {
                            let content =
                                val_to_str(data.get("content").or_else(|| po.get("content")));
                            let is_err = data
                                .get("is_error")
                                .or_else(|| po.get("is_error"))
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": content,
                                "is_error": is_err,
                            }));
                        }
                    }
                    "binary" | "image" => {
                        text_parts.push("[MEDIA]".to_string());
                    }
                    _ => {}
                }
            }

            match role {
                "user" => {
                    raw_messages.extend(tool_results);
                    let joined = text_parts.join("\n\n").trim().to_string();
                    if !joined.is_empty() {
                        raw_messages.push(json!({"role": "user", "content": joined}));
                    }
                }
                "assistant" => {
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
                    raw_messages.extend(tool_results);
                }
                _ => {}
            }
        }

        let mut extra_metadata = Map::new();
        if let Some(cost) = srow.get("cost").and_then(|v| v.as_f64()) {
            if cost.is_finite() && cost > 0.0 {
                extra_metadata.insert("reported_cost_usd".to_string(), json!(cost));
            }
        }

        let cwd = val_to_str(
            srow.get("working_dir")
                .or_else(|| srow.get("cwd"))
                .or_else(|| srow.get("directory")),
        );

        if let Some(norm) = finalize_session(
            FinalizeInput {
                agent: AGENT,
                raw_session_id: &sid,
                source_key: &resolved_str,
                raw_messages,
                parent_session_id,
                is_subagent,
                raw_cwd: &cwd,
                raw_title: &val_to_str(srow.get("title")),
                models_counter: models,
                started_at: srow.get("created_at").cloned(),
                updated_at: srow
                    .get("updated_at")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| srow.get("created_at").cloned()),
                input_tokens: val_to_i64(srow.get("prompt_tokens")),
                output_tokens: val_to_i64(srow.get("completion_tokens")),
                cache_read_tokens: 0,
                cache_write_tokens: 0,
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
