//! Goose (`sessions.db` SQLite and legacy `<session>.jsonl`) trajectory parser.
//!
//! Introspects SQLite columns via `PRAGMA table_info` to gracefully support Goose v1.10+
//! schema variations while handling `text`, `thinking`, `redactedThinking`, `toolRequest`,
//! and `toolResponse` content items.

use crate::parsers::opencode::SqliteIncrementalFilter;
use crate::parsers::{
    finalize_session, open_sqlite_readonly_safe, parse_iso_ts, sqlite_list_tables,
    sqlite_table_columns, sqlite_val_to_json, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const AGENT: &str = "goose";
pub const GOOSE_DB: &str = "sessions.db";

const READABLE_TABLES: &[&str] = &["sessions", "messages", "sqlite_master", "sqlite_schema"];

const SESSION_COLUMNS: &[&str] = &[
    "id",
    "name",
    "description",
    "working_dir",
    "created_at",
    "updated_at",
    "accumulated_input_tokens",
    "input_tokens",
    "accumulated_output_tokens",
    "output_tokens",
    "model_config_json",
    "model_name",
    "provider_name",
];

const MESSAGE_COLUMNS: &[&str] = &[
    "id",
    "session_id",
    "role",
    "content_json",
    "content",
    "created_timestamp",
    "created_at",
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

fn extract_goose_model(raw: Option<&Value>) -> Option<String> {
    let raw = raw?;
    match raw {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            if trimmed.starts_with('{') {
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
                    return obj
                        .get("model_name")
                        .or_else(|| obj.get("model"))
                        .or_else(|| obj.get("id"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                }
            }
            Some(trimmed.to_string())
        }
        Value::Object(obj) => obj
            .get("model_name")
            .or_else(|| obj.get("model"))
            .or_else(|| obj.get("id"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn extract_tool_response_text(tool_result: Option<&Value>) -> (String, bool) {
    let Some(val) = tool_result else {
        return (String::new(), false);
    };
    let mut is_err = false;
    let payload: &Value = if let Some(obj) = val.as_object() {
        let status = obj
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if status == "error"
            || obj.get("isError").and_then(|v| v.as_bool()).unwrap_or(false)
            || obj.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false)
        {
            is_err = true;
        }
        if let Some(err_v) = obj.get("Err").or_else(|| obj.get("error")).filter(|v| !v.is_null()) {
            is_err = true;
            err_v
        } else if let Some(ok_v) = obj.get("Ok") {
            ok_v
        } else if let Some(inner_v) = obj.get("value") {
            inner_v
        } else {
            val
        }
    } else {
        val
    };

    if let Some(po) = payload.as_object() {
        if po.get("isError").and_then(|v| v.as_bool()).unwrap_or(false)
            || po.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false)
        {
            is_err = true;
        }
        if let Some(content) = po.get("content") {
            return (flatten_goose_result_value(content), is_err);
        }
    }
    (flatten_goose_result_value(payload), is_err)
}

fn flatten_goose_result_value(val: &Value) -> String {
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if let Some(obj) = item.as_object() {
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if t == "text" {
                        if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(txt.to_string());
                            continue;
                        }
                    } else if t == "image" {
                        parts.push("[IMAGE]".to_string());
                        continue;
                    }
                    parts.push(to_py_json_string(item));
                } else {
                    parts.push(to_py_json_string(item));
                }
            }
            parts.join("\n")
        }
        other => to_py_json_string(other),
    }
}

fn ingest_goose_message(
    role: &str,
    content_val: &Value,
    raw_messages: &mut Vec<Value>,
    has_redacted_thinking: &mut bool,
) {
    let items: Vec<Value> = match content_val {
        Value::Array(arr) => arr.clone(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[') {
                serde_json::from_str::<Vec<Value>>(trimmed)
                    .unwrap_or_else(|_| vec![json!({"type": "text", "text": s})])
            } else {
                vec![json!({"type": "text", "text": s})]
            }
        }
        _ => Vec::new(),
    };

    let mut text_parts: Vec<String> = Vec::new();
    let mut think_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tool_results: Vec<Value> = Vec::new();

    for item in &items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let itype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match itype {
            "text" => {
                if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                    if !t.trim().is_empty() {
                        text_parts.push(t.to_string());
                    }
                }
            }
            "thinking" => {
                if let Some(t) = obj
                    .get("thinking")
                    .or_else(|| obj.get("text"))
                    .and_then(|v| v.as_str())
                {
                    let tt = t.trim();
                    if !tt.is_empty() {
                        think_parts.push(tt.to_string());
                    }
                }
            }
            "redactedThinking" | "redacted_thinking" => {
                *has_redacted_thinking = true;
            }
            "toolRequest" | "tool_request" => {
                let cid = obj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("goose_call_{}", tool_calls.len()));
                let tc_wrap = obj.get("toolCall").or_else(|| obj.get("tool_call"));
                let call_obj = tc_wrap
                    .and_then(|w| w.as_object())
                    .and_then(|wo| {
                        wo.get("value")
                            .or_else(|| wo.get("Ok"))
                            .and_then(|v| v.as_object())
                            .or(Some(wo))
                    })
                    .unwrap_or(obj);
                let tname = val_to_str(call_obj.get("name"));
                let args_val = call_obj
                    .get("arguments")
                    .or_else(|| call_obj.get("input"))
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new()));
                let args_str = match args_val {
                    Value::String(s) => s,
                    other => to_py_json_string(&other),
                };
                if !tname.is_empty() {
                    tool_calls.push(json!({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": args_str,
                        }
                    }));
                }
            }
            "toolResponse" | "tool_response" => {
                let cid = val_to_str(obj.get("id").or_else(|| obj.get("tool_call_id")));
                if !cid.is_empty() {
                    let (out, is_err) = extract_tool_response_text(
                        obj.get("toolResult").or_else(|| obj.get("tool_result")),
                    );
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

/// Parse Goose's `sessions.db` SQLite database strictly read-only.
pub fn parse_goose_db(
    db_path: &str,
    config: &ParseConfig,
    incremental: Option<&SqliteIncrementalFilter>,
) -> Vec<NormalizedSession> {
    let p = Path::new(db_path);
    let resolved = if p.is_file() {
        p.to_path_buf()
    } else {
        p.join(GOOSE_DB)
    };
    if !resolved.is_file() {
        return Vec::new();
    }
    let resolved_str = resolved.to_string_lossy().into_owned();

    let Ok((con, _guard)) = open_sqlite_readonly_safe(&resolved, "goose_ro_", READABLE_TABLES)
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
    if !m_cols.contains(&"session_id") || !m_cols.contains(&"role") {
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

    let order_clause = if m_present.contains("created_timestamp") && m_present.contains("id") {
        "ORDER BY created_timestamp ASC, id ASC"
    } else if m_present.contains("id") {
        "ORDER BY id ASC"
    } else if m_present.contains("created_timestamp") {
        "ORDER BY created_timestamp ASC"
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
        let mut raw_messages = Vec::new();
        let mut has_redacted_thinking = false;

        for m in mrows {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content_v = m
                .get("content_json")
                .filter(|v| !v.is_null())
                .or_else(|| m.get("content"))
                .cloned()
                .unwrap_or(Value::Null);
            ingest_goose_message(role, &content_v, &mut raw_messages, &mut has_redacted_thinking);
        }

        let mut models = OrderedCounter::new();
        if let Some(m) = extract_goose_model(srow.get("model_config_json"))
            .or_else(|| extract_goose_model(srow.get("model_name")))
        {
            models.inc(&m);
        }

        let in_tok = val_to_i64(
            srow.get("accumulated_input_tokens")
                .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                .or_else(|| srow.get("input_tokens")),
        );
        let out_tok = val_to_i64(
            srow.get("accumulated_output_tokens")
                .filter(|v| !v.is_null() && val_to_i64(Some(v)) != 0)
                .or_else(|| srow.get("output_tokens")),
        );
        let title = val_to_str(
            srow.get("name")
                .filter(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
                .or_else(|| srow.get("description")),
        );

        let mut extra_metadata = Map::new();
        if has_redacted_thinking {
            extra_metadata.insert("has_redacted_thinking".to_string(), Value::Bool(true));
        }

        if let Some(norm) = finalize_session(
            FinalizeInput {
                agent: AGENT,
                raw_session_id: &sid,
                source_key: &resolved_str,
                raw_messages,
                parent_session_id: None,
                is_subagent: false,
                raw_cwd: &val_to_str(srow.get("working_dir")),
                raw_title: &title,
                models_counter: models,
                started_at: srow.get("created_at").cloned(),
                updated_at: srow
                    .get("updated_at")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| srow.get("created_at").cloned()),
                input_tokens: in_tok,
                output_tokens: out_tok,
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

/// Parse a legacy Goose `<session>.jsonl` file (line 1 metadata + subsequent message lines).
pub fn parse_goose_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let Ok(file) = File::open(p) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::new();

    let mut session_id = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("goose_session")
        .to_string();
    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut raw_messages: Vec<Value> = Vec::new();
    let mut has_redacted_thinking = false;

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

        for ts_key in ["created_at", "updated_at", "created", "timestamp"] {
            if let Some(iso) = parse_iso_ts(obj.get(ts_key)) {
                if min_ts.as_deref().is_none_or(|m| iso.as_str() < m) {
                    min_ts = Some(iso.clone());
                }
                if max_ts.as_deref().is_none_or(|m| iso.as_str() > m) {
                    max_ts = Some(iso);
                }
            }
        }

        if !obj.contains_key("role") {
            if let Some(sid) = obj
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                session_id = sid.to_string();
            }
            if let Some(w) = obj
                .get("working_dir")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                cwd = w.to_string();
            }
            if title.is_empty() {
                if let Some(t) = obj
                    .get("description")
                    .or_else(|| obj.get("name"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    title = t.trim().to_string();
                }
            }
            if let Some(m) = extract_goose_model(obj.get("model_config"))
                .or_else(|| extract_goose_model(obj.get("model_config_json")))
                .or_else(|| extract_goose_model(obj.get("model_name")))
            {
                models.inc(&m);
            }
            let i_t = val_to_i64(
                obj.get("accumulated_input_tokens")
                    .or_else(|| obj.get("input_tokens")),
            );
            let o_t = val_to_i64(
                obj.get("accumulated_output_tokens")
                    .or_else(|| obj.get("output_tokens")),
            );
            if i_t > in_tok {
                in_tok = i_t;
            }
            if o_t > out_tok {
                out_tok = o_t;
            }
            continue;
        }

        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let content_v = obj.get("content").cloned().unwrap_or(Value::Null);
        ingest_goose_message(
            role,
            &content_v,
            &mut raw_messages,
            &mut has_redacted_thinking,
        );
    }

    let mut extra_metadata = Map::new();
    if has_redacted_thinking {
        extra_metadata.insert("has_redacted_thinking".to_string(), Value::Bool(true));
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
