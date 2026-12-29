//! Hermes Agent (`~/.hermes/state.db` and `~/.hermes/sessions/*.json|*.jsonl`) parser.
//!
//! Supports WAL-safe read-only SQLite ingestion with incremental filtering as well as
//! standalone JSON and JSONL session exports.

use crate::parsers::opencode::SqliteIncrementalFilter;
use crate::parsers::{
    finalize_session, open_sqlite_readonly_safe, parse_iso_ts, sqlite_list_tables,
    sqlite_table_columns, sqlite_val_to_json, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const AGENT: &str = "hermes";
pub const HERMES_DB: &str = "state.db";

const READABLE_TABLES: &[&str] = &[
    "sessions",
    "messages",
    "session_model_usage",
    "sqlite_master",
    "sqlite_schema",
];

const SESSION_COLUMNS: &[&str] = &[
    "id",
    "source",
    "model",
    "system_prompt",
    "parent_session_id",
    "started_at",
    "ended_at",
    "message_count",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "title",
    "cwd",
    "git_branch",
    "profile_name",
];

const MESSAGE_COLUMNS: &[&str] = &[
    "id",
    "session_id",
    "role",
    "content",
    "tool_call_id",
    "tool_calls",
    "tool_name",
    "timestamp",
    "reasoning",
    "reasoning_content",
    "active",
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

fn val_to_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|f| f.is_finite() && *f > 0.0),
        Some(Value::String(s)) => s.parse::<f64>().ok().filter(|f| f.is_finite() && *f > 0.0),
        _ => None,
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

fn extract_content_text(val: Option<&Value>) -> String {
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
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if t == "text" {
                        if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(txt.to_string());
                        }
                    } else if t == "image_url" || t == "image" {
                        parts.push("[IMAGE]".to_string());
                    }
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn normalize_tool_calls_array(raw: Option<&Value>) -> Vec<Value> {
    let parsed_storage: Option<Value> = match raw {
        Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str::<Value>(s).ok(),
        Some(v @ Value::Array(_)) => Some(v.clone()),
        _ => None,
    };
    let Some(Value::Array(arr)) = parsed_storage else {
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
            .or_else(|| obj.get("call_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("hermes_call_{idx}"));
        let raw_args = fn_obj
            .and_then(|f| f.get("arguments"))
            .or_else(|| obj.get("arguments"))
            .or_else(|| obj.get("input"));
        let args_str = match raw_args {
            Some(Value::String(s)) => s.clone(),
            Some(v @ Value::Object(_)) => to_py_json_string(v),
            Some(v) if !v.is_null() => to_py_json_string(v),
            _ => "{}".to_string(),
        };
        out.push(json!({
            "id": cid,
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_str,
            }
        }));
    }
    out
}

fn epoch_to_ms(v: Option<&Value>) -> i64 {
    let Some(f) = val_to_f64(v) else {
        return 0;
    };
    if f > 1e11 {
        f as i64
    } else {
        (f * 1000.0) as i64
    }
}

#[derive(Default)]
struct ModelUsageAgg {
    models: Vec<(String, i64)>,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    reasoning_tokens: i64,
}

fn session_needs_ingest(
    full_id: &str,
    raw_sid: &str,
    eff_updated: Option<&Value>,
    db_msg_count: i64,
    filter: &SqliteIncrementalFilter,
) -> bool {
    if let Some(ref allow) = filter.changed_session_ids {
        if !allow.contains(raw_sid) && !allow.contains(full_id) {
            return false;
        }
    }
    if let Some(since_ms) = filter.since_ms {
        let upd_ms = epoch_to_ms(eff_updated);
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
    let cur_upd_iso = parse_iso_ts(eff_updated);
    match (cur_upd_iso, prev_upd_iso) {
        (Some(cur), Some(prev)) => {
            if cur != *prev {
                return true;
            }
            // If timestamps match and DB reports 0 messages while known had messages, skip;
            // if DB message_count is strictly greater than prev_msg_cnt, re-ingest to catch updates.
            db_msg_count > *prev_msg_cnt
        }
        _ => true,
    }
}

/// Parse Hermes Agent's `~/.hermes/state.db` SQLite database strictly read-only.
pub fn parse_hermes_db(
    db_path: &str,
    config: &ParseConfig,
    incremental: Option<&SqliteIncrementalFilter>,
) -> Vec<NormalizedSession> {
    let p = Path::new(db_path);
    let resolved = if p.is_file() {
        p.to_path_buf()
    } else {
        p.join(HERMES_DB)
    };
    if !resolved.is_file() {
        return Vec::new();
    }
    let resolved_str = resolved.to_string_lossy().into_owned();

    let Ok((con, _guard)) = open_sqlite_readonly_safe(&resolved, "hermes_ro_", READABLE_TABLES)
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
    let has_active_col = m_present.contains("active");

    // Pre-fetch latest message timestamp per session so in-progress sessions with ended_at=NULL
    // still have an accurate updated_at for incremental checks.
    let mut max_msg_ts_by_ses: HashMap<String, Value> = HashMap::new();
    if m_present.contains("timestamp") {
        let ts_sql = if has_active_col {
            "SELECT session_id, MAX(timestamp) FROM messages WHERE active != 0 GROUP BY session_id"
        } else {
            "SELECT session_id, MAX(timestamp) FROM messages GROUP BY session_id"
        };
        if let Ok(mut stmt) = con.prepare(ts_sql) {
            if let Ok(mut rows) = stmt.query([]) {
                while let Ok(Some(r)) = rows.next() {
                    let sid = r
                        .get::<_, rusqlite::types::Value>(0)
                        .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                        .unwrap_or_default();
                    let ts = r
                        .get::<_, rusqlite::types::Value>(1)
                        .map(sqlite_val_to_json)
                        .unwrap_or(Value::Null);
                    if !sid.is_empty() && !ts.is_null() {
                        max_msg_ts_by_ses.insert(sid, ts);
                    }
                }
            }
        }
    }

    // Query sessions
    let s_sql = format!("SELECT {} FROM sessions", s_cols.join(", "));
    let mut all_sessions: Vec<Map<String, Value>> = Vec::new();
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
                all_sessions.push(m);
            }
        }
    }

    let filter_default = SqliteIncrementalFilter::default();
    let filter = incremental.unwrap_or(&filter_default);
    let use_filtered_query = filter.known_sessions.as_ref().is_some_and(|m| !m.is_empty())
        || filter.changed_session_ids.is_some()
        || filter.since_ms.is_some();

    let mut selected_sessions: Vec<Map<String, Value>> = Vec::new();
    for srow in all_sessions {
        let sid = val_to_str(srow.get("id"));
        if sid.is_empty() {
            continue;
        }
        let full_id = format!("{AGENT}:{sid}");
        let eff_upd = srow
            .get("ended_at")
            .filter(|v| val_to_f64(Some(v)).is_some())
            .or_else(|| max_msg_ts_by_ses.get(&sid))
            .or_else(|| srow.get("started_at"));
        let db_mc = val_to_i64(srow.get("message_count"));
        if session_needs_ingest(&full_id, &sid, eff_upd, db_mc, filter) {
            selected_sessions.push(srow);
        }
    }
    if selected_sessions.is_empty() {
        return Vec::new();
    }

    // Load optional session_model_usage table
    let mut usage_by_ses: HashMap<String, ModelUsageAgg> = HashMap::new();
    if tables.contains("session_model_usage") {
        let u_cols = sqlite_table_columns(&con, "session_model_usage");
        if u_cols.contains("session_id") && u_cols.contains("model") {
            let api_calls_expr = if u_cols.contains("api_call_count") {
                "api_call_count"
            } else {
                "1"
            };
            let in_expr = if u_cols.contains("input_tokens") {
                "input_tokens"
            } else {
                "0"
            };
            let out_expr = if u_cols.contains("output_tokens") {
                "output_tokens"
            } else {
                "0"
            };
            let cr_expr = if u_cols.contains("cache_read_tokens") {
                "cache_read_tokens"
            } else {
                "0"
            };
            let cw_expr = if u_cols.contains("cache_write_tokens") {
                "cache_write_tokens"
            } else {
                "0"
            };
            let rt_expr = if u_cols.contains("reasoning_tokens") {
                "reasoning_tokens"
            } else {
                "0"
            };
            let u_sql = format!(
                "SELECT session_id, model, {api_calls_expr}, {in_expr}, {out_expr}, {cr_expr}, {cw_expr}, {rt_expr} FROM session_model_usage"
            );
            if let Ok(mut stmt) = con.prepare(&u_sql) {
                if let Ok(mut rows) = stmt.query([]) {
                    while let Ok(Some(r)) = rows.next() {
                        let sid = r
                            .get::<_, rusqlite::types::Value>(0)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let model = r
                            .get::<_, rusqlite::types::Value>(1)
                            .map(|v| val_to_str(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let calls = r
                            .get::<_, rusqlite::types::Value>(2)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(1)
                            .max(1);
                        let i_t = r
                            .get::<_, rusqlite::types::Value>(3)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        let o_t = r
                            .get::<_, rusqlite::types::Value>(4)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        let cr_t = r
                            .get::<_, rusqlite::types::Value>(5)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        let cw_t = r
                            .get::<_, rusqlite::types::Value>(6)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        let rt_t = r
                            .get::<_, rusqlite::types::Value>(7)
                            .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                            .unwrap_or(0);
                        if sid.is_empty() {
                            continue;
                        }
                        let entry = usage_by_ses.entry(sid).or_default();
                        if !model.is_empty() {
                            entry.models.push((model, calls));
                        }
                        entry.input_tokens += i_t;
                        entry.output_tokens += o_t;
                        entry.cache_read_tokens += cr_t;
                        entry.cache_write_tokens += cw_t;
                        entry.reasoning_tokens += rt_t;
                    }
                }
            }
        }
    }

    // Load messages ordered by id ASC
    let mut msgs_by_ses: HashMap<String, Vec<Map<String, Value>>> = HashMap::new();
    let order_clause = if m_present.contains("id") {
        "ORDER BY id ASC"
    } else if m_present.contains("timestamp") {
        "ORDER BY timestamp ASC"
    } else {
        ""
    };

    let read_msg_rows = |rows: &mut rusqlite::Rows<'_>,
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
                    read_msg_rows(&mut rows, &m_cols, &mut msgs_by_ses);
                }
            }
        }
    } else {
        let sql = format!(
            "SELECT {} FROM messages {order_clause}",
            m_cols.join(", ")
        );
        if let Ok(mut stmt) = con.prepare(&sql) {
            if let Ok(mut rows) = stmt.query([]) {
                read_msg_rows(&mut rows, &m_cols, &mut msgs_by_ses);
            }
        }
    }

    let mut out_sessions: Vec<NormalizedSession> = Vec::new();
    for srow in &selected_sessions {
        let sid = val_to_str(srow.get("id"));
        let Some(mrows) = msgs_by_ses.get(&sid) else {
            continue;
        };

        // Prefer active != 0 rows when any active rows exist (avoids duplicating compacted history).
        let has_any_active = !has_active_col
            || mrows
                .iter()
                .any(|m| m.get("active").and_then(|v| v.as_i64()).unwrap_or(1) != 0);

        let mut raw_messages: Vec<Value> = Vec::new();
        let mut captured_tools: Vec<Value> = Vec::new();
        let mut seen_tool_names: HashSet<String> = HashSet::new();

        for m in mrows {
            if has_active_col && has_any_active && m.get("active").and_then(|v| v.as_i64()) == Some(0)
            {
                continue;
            }
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            match role {
                "session_meta" => {
                    if let Some(Value::String(cs)) = m.get("content") {
                        if let Ok(meta_json) = serde_json::from_str::<Value>(cs) {
                            if let Some(tools_arr) =
                                meta_json.get("tools").and_then(|v| v.as_array())
                            {
                                for t in tools_arr {
                                    let tname = t
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("");
                                    if !tname.is_empty() && seen_tool_names.insert(tname.to_string())
                                    {
                                        captured_tools.push(t.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                "user" => {
                    let content = extract_content_text(m.get("content")).trim().to_string();
                    if !content.is_empty() {
                        raw_messages.push(json!({"role": "user", "content": content}));
                    }
                }
                "assistant" => {
                    let content = extract_content_text(m.get("content")).trim().to_string();
                    let reasoning = val_to_str(m.get("reasoning_content"))
                        .trim()
                        .to_string();
                    let reasoning = if !reasoning.is_empty() {
                        reasoning
                    } else {
                        val_to_str(m.get("reasoning")).trim().to_string()
                    };
                    let tool_calls = normalize_tool_calls_array(m.get("tool_calls"));
                    if !content.is_empty() || !reasoning.is_empty() || !tool_calls.is_empty() {
                        let mut am = Map::new();
                        am.insert("role".to_string(), Value::String("assistant".to_string()));
                        am.insert("content".to_string(), Value::String(content));
                        if !reasoning.is_empty() {
                            am.insert(
                                "reasoning_content".to_string(),
                                Value::String(reasoning),
                            );
                        }
                        if !tool_calls.is_empty() {
                            am.insert("tool_calls".to_string(), Value::Array(tool_calls));
                        }
                        raw_messages.push(Value::Object(am));
                    }
                }
                "tool" => {
                    let cid = val_to_str(m.get("tool_call_id"));
                    let content = extract_content_text(m.get("content"));
                    if !cid.is_empty() {
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": content,
                            "is_error": false,
                        }));
                    }
                }
                _ => {}
            }
        }

        let parent_raw = val_to_str(srow.get("parent_session_id"));
        let is_subagent = !parent_raw.is_empty();
        let parent_session_id = if is_subagent {
            Some(format!("{AGENT}:{parent_raw}"))
        } else {
            None
        };

        let mut models = OrderedCounter::new();
        if let Some(usage) = usage_by_ses.get(&sid) {
            for (mname, calls) in &usage.models {
                for _ in 0..(*calls).min(50) {
                    models.inc(mname);
                }
            }
        }
        let s_model = val_to_str(srow.get("model"));
        if !s_model.is_empty() {
            models.inc(&s_model);
        }

        let s_in = val_to_i64(srow.get("input_tokens"));
        let s_out = val_to_i64(srow.get("output_tokens")) + val_to_i64(srow.get("reasoning_tokens"));
        let s_cr = val_to_i64(srow.get("cache_read_tokens"));
        let s_cw = val_to_i64(srow.get("cache_write_tokens"));
        let (in_tok, out_tok, cr_tok, cw_tok) = if let Some(u) = usage_by_ses.get(&sid) {
            (
                if s_in != 0 { s_in } else { u.input_tokens },
                if s_out != 0 {
                    s_out
                } else {
                    u.output_tokens + u.reasoning_tokens
                },
                if s_cr != 0 { s_cr } else { u.cache_read_tokens },
                if s_cw != 0 { s_cw } else { u.cache_write_tokens },
            )
        } else {
            (s_in, s_out, s_cr, s_cw)
        };

        let mut extra_metadata = Map::new();
        let sys_prompt = val_to_str(srow.get("system_prompt"));
        if !sys_prompt.trim().is_empty() {
            extra_metadata.insert(
                "native_system_prompt".to_string(),
                Value::String(sys_prompt),
            );
        }
        let src = val_to_str(srow.get("source"));
        if !src.is_empty() {
            extra_metadata.insert("hermes_source".to_string(), Value::String(src));
        }

        let started_at = srow.get("started_at").cloned();
        let updated_at = srow
            .get("ended_at")
            .filter(|v| val_to_f64(Some(v)).is_some())
            .cloned()
            .or_else(|| max_msg_ts_by_ses.get(&sid).cloned())
            .or_else(|| started_at.clone());

        if let Some(norm) = finalize_session(
            FinalizeInput {
                agent: AGENT,
                raw_session_id: &sid,
                source_key: &resolved_str,
                raw_messages,
                parent_session_id,
                is_subagent,
                raw_cwd: &val_to_str(srow.get("cwd")),
                raw_title: &val_to_str(srow.get("title")),
                models_counter: models,
                started_at,
                updated_at,
                input_tokens: in_tok,
                output_tokens: out_tok,
                cache_read_tokens: cr_tok,
                cache_write_tokens: cw_tok,
                captured_tools,
                extra_metadata,
            },
            config,
        ) {
            out_sessions.push(norm);
        }
    }

    out_sessions
}

fn push_hermes_json_message(
    msg: &Map<String, Value>,
    raw_messages: &mut Vec<Value>,
    models: &mut OrderedCounter,
    captured_tools: &mut Vec<Value>,
    seen_tools: &mut HashSet<String>,
    min_ts: &mut Option<String>,
    max_ts: &mut Option<String>,
) {
    if let Some(iso) = parse_iso_ts(msg.get("timestamp")) {
        if min_ts.as_deref().is_none_or(|m| iso.as_str() < m) {
            *min_ts = Some(iso.clone());
        }
        if max_ts.as_deref().is_none_or(|m| iso.as_str() > m) {
            *max_ts = Some(iso);
        }
    }
    if let Some(m) = msg
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        models.inc(m);
    }

    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
    match role {
        "session_meta" => {
            if let Some(tools) = msg.get("tools").and_then(|v| v.as_array()) {
                for t in tools {
                    let tname = t
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !tname.is_empty() && seen_tools.insert(tname.to_string()) {
                        captured_tools.push(t.clone());
                    }
                }
            }
        }
        "system" => {
            let content = extract_content_text(msg.get("content")).trim().to_string();
            if !content.is_empty() {
                raw_messages.push(json!({"role": "system", "content": content}));
            }
        }
        "user" => {
            let content = extract_content_text(msg.get("content")).trim().to_string();
            if !content.is_empty() {
                raw_messages.push(json!({"role": "user", "content": content}));
            }
        }
        "assistant" => {
            let content = extract_content_text(msg.get("content")).trim().to_string();
            let rc = val_to_str(msg.get("reasoning_content")).trim().to_string();
            let rc = if !rc.is_empty() {
                rc
            } else {
                val_to_str(msg.get("reasoning")).trim().to_string()
            };
            let tcs = normalize_tool_calls_array(msg.get("tool_calls"));
            if !content.is_empty() || !rc.is_empty() || !tcs.is_empty() {
                let mut am = Map::new();
                am.insert("role".to_string(), Value::String("assistant".to_string()));
                am.insert("content".to_string(), Value::String(content));
                if !rc.is_empty() {
                    am.insert("reasoning_content".to_string(), Value::String(rc));
                }
                if !tcs.is_empty() {
                    am.insert("tool_calls".to_string(), Value::Array(tcs));
                }
                raw_messages.push(Value::Object(am));
            }
        }
        "tool" => {
            let cid = val_to_str(msg.get("tool_call_id"));
            let content = extract_content_text(msg.get("content"));
            let is_err = msg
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
}

/// Parse a standalone Hermes session file (`~/.hermes/sessions/session_*.json` or `*.jsonl`).
pub fn parse_hermes_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname.starts_with("request_dump_") {
        return Vec::new();
    }

    let default_sid = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .strip_prefix("session_")
        .unwrap_or_else(|| p.file_stem().and_then(|s| s.to_str()).unwrap_or(""))
        .to_string();

    let mut session_id = default_sid;
    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut raw_messages: Vec<Value> = Vec::new();
    let mut captured_tools: Vec<Value> = Vec::new();
    let mut seen_tools: HashSet<String> = HashSet::new();
    let mut extra_metadata = Map::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut cw_tok: i64 = 0;

    if fname.ends_with(".jsonl") {
        let Ok(file) = File::open(p) else {
            return Vec::new();
        };
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut line_buf = String::new();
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
            if let Some(sid) = obj
                .get("session_id")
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
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    title = t.to_string();
                }
            }
            if let Some(sp) = obj
                .get("system_prompt")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                extra_metadata.insert(
                    "native_system_prompt".to_string(),
                    Value::String(sp.to_string()),
                );
            }
            if let Some(usage) = obj.get("usage").and_then(|v| v.as_object()) {
                in_tok += val_to_i64(
                    usage
                        .get("prompt_tokens")
                        .or_else(|| usage.get("input_tokens")),
                );
                out_tok += val_to_i64(
                    usage
                        .get("completion_tokens")
                        .or_else(|| usage.get("output_tokens")),
                );
                cr_tok += val_to_i64(usage.get("cache_read_tokens"));
                cw_tok += val_to_i64(usage.get("cache_write_tokens"));
            }
            push_hermes_json_message(
                &obj,
                &mut raw_messages,
                &mut models,
                &mut captured_tools,
                &mut seen_tools,
                &mut min_ts,
                &mut max_ts,
            );
        }
    } else {
        let Ok(raw_text) = fs::read_to_string(p) else {
            return Vec::new();
        };
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&raw_text) else {
            return Vec::new();
        };
        if let Some(sid) = obj
            .get("session_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            session_id = sid.to_string();
        }
        if let Some(m) = obj
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            models.inc(m);
        }
        if let Some(c) = obj
            .get("cwd")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            cwd = c.to_string();
        }
        if let Some(t) = obj
            .get("title")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            title = t.to_string();
        }
        if let Some(sp) = obj
            .get("system_prompt")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            extra_metadata.insert(
                "native_system_prompt".to_string(),
                Value::String(sp.to_string()),
            );
        }
        if let Some(tools) = obj.get("tools").and_then(|v| v.as_array()) {
            for t in tools {
                let tname = t
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !tname.is_empty() && seen_tools.insert(tname.to_string()) {
                    captured_tools.push(t.clone());
                }
            }
        }
        if let Some(iso) = parse_iso_ts(obj.get("session_start").or_else(|| obj.get("started_at")))
        {
            min_ts = Some(iso);
        }
        if let Some(iso) = parse_iso_ts(obj.get("last_updated").or_else(|| obj.get("ended_at"))) {
            max_ts = Some(iso);
        }
        in_tok = val_to_i64(obj.get("input_tokens"));
        out_tok = val_to_i64(obj.get("output_tokens"));
        cr_tok = val_to_i64(obj.get("cache_read_tokens"));
        cw_tok = val_to_i64(obj.get("cache_write_tokens"));

        if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
            for item in msgs {
                if let Some(mobj) = item.as_object() {
                    push_hermes_json_message(
                        mobj,
                        &mut raw_messages,
                        &mut models,
                        &mut captured_tools,
                        &mut seen_tools,
                        &mut min_ts,
                        &mut max_ts,
                    );
                }
            }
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
            cache_write_tokens: cw_tok,
            captured_tools,
            extra_metadata,
        },
        config,
    )
    .into_iter()
    .collect()
}
