//! OpenCode (`~/.local/share/opencode/opencode.db`) & Kilo Code (`kilo.db`) SQLite parser.
//!
//! Faithful Rust port of `src/parsers/opencode.py` with:
//! - Strictly read-only WAL-safe snapshot opening (never writes to source dir)
//! - SQLite authorizer restricting reads exclusively to conversation tables
//!   (denying `credential` and all other non-conversation tables)
//! - Full support for both v1 (`session` + `message` + `part`) and v2 (`session_v2` + `session_message`)
//! - Incremental filtering via `known_sessions`, `changed_session_ids`, and `since_ms`

use crate::parsers::codex::{make_unique_temp_dir, sqlite_uri_encode_path};
use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const READABLE_TABLES: &[&str] = &[
    "session",
    "message",
    "part",
    "session_v2",
    "session_message",
    "sqlite_master",
    "sqlite_schema",
];

const SESSION_COLUMNS: &[&str] = &[
    "id",
    "parent_id",
    "directory",
    "title",
    "model",
    "time_created",
    "time_updated",
    "tokens_input",
    "tokens_output",
    "tokens_reasoning",
    "tokens_cache_read",
    "tokens_cache_write",
];

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Optional incremental filter for OpenCode / Kilo SQLite ingestion.
#[derive(Debug, Clone, Default)]
pub struct SqliteIncrementalFilter {
    /// Map of `full_id -> (updated_at_iso, message_count)` matching Python `known_sessions`.
    pub known_sessions: Option<HashMap<String, (Option<String>, i64)>>,
    /// Optional explicit allowlist of raw session IDs to parse.
    pub changed_session_ids: Option<HashSet<String>>,
    /// Optional minimum `time_updated` epoch milliseconds threshold.
    pub since_ms: Option<i64>,
}

fn install_authorizer(con: &Connection) {
    con.authorizer(Some(|ctx: AuthContext<'_>| match ctx.action {
        AuthAction::Select | AuthAction::Function { .. } => Authorization::Allow,
        AuthAction::Read { table_name, .. } => {
            if READABLE_TABLES.contains(&table_name) {
                Authorization::Allow
            } else {
                Authorization::Deny
            }
        }
        AuthAction::Pragma { pragma_name, .. } => {
            if pragma_name.eq_ignore_ascii_case("table_info") {
                Authorization::Allow
            } else {
                Authorization::Deny
            }
        }
        _ => Authorization::Deny,
    }));
}

fn open_readonly_sqlite(db_path: &Path) -> Result<(Connection, Option<TempDirGuard>), rusqlite::Error> {
    let db_str = db_path.to_string_lossy().into_owned();
    let wal_path = PathBuf::from(format!("{db_str}-wal"));
    let has_wal = wal_path.is_file() && fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0) > 0;
    if has_wal {
        let tmpdir = make_unique_temp_dir("opencode_ro_")
            .map_err(|_| rusqlite::Error::InvalidPath(db_path.to_path_buf()))?;
        let guard = TempDirGuard(tmpdir.clone());
        let fname = db_path
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("opencode.db"));
        let dst = tmpdir.join(fname);
        let dst_str = dst.to_string_lossy().into_owned();
        fs::copy(db_path, &dst).map_err(|_| rusqlite::Error::InvalidPath(dst.clone()))?;
        fs::copy(&wal_path, format!("{dst_str}-wal"))
            .map_err(|_| rusqlite::Error::InvalidPath(dst.clone()))?;
        let shm_path = PathBuf::from(format!("{db_str}-shm"));
        if shm_path.is_file() {
            let _ = fs::copy(&shm_path, format!("{dst_str}-shm"));
        }
        let con = Connection::open(&dst)?;
        install_authorizer(&con);
        return Ok((con, Some(guard)));
    }
    let uri = format!(
        "file:{}?mode=ro&immutable=1",
        sqlite_uri_encode_path(&db_str)
    );
    let con = Connection::open_with_flags(
        uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )?;
    install_authorizer(&con);
    Ok((con, None))
}

fn sqlite_val_to_json(v: rusqlite::types::Value) -> Value {
    match v {
        rusqlite::types::Value::Null => Value::Null,
        rusqlite::types::Value::Integer(i) => json!(i),
        rusqlite::types::Value::Real(f) => json!(f),
        rusqlite::types::Value::Text(s) => Value::String(s),
        rusqlite::types::Value::Blob(b) => Value::String(String::from_utf8_lossy(&b).into_owned()),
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

fn val_to_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(other) => to_py_json_string(other),
    }
}

fn model_name(raw: Option<&Value>) -> Option<String> {
    let raw = raw?;
    if raw.is_null() {
        return None;
    }
    if let Value::String(s) = raw {
        if s.is_empty() {
            return None;
        }
        if s.trim_start().starts_with('{') {
            if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                if let Some(obj) = parsed.as_object() {
                    let name = obj
                        .get("id")
                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        .or_else(|| {
                            obj.get("modelID")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        });
                    return name.map(|v| val_to_string(Some(v))).filter(|s| !s.is_empty());
                }
            }
        }
        return Some(s.clone());
    }
    if let Value::Object(obj) = raw {
        let name = obj
            .get("id")
            .filter(|v| !v.is_null() && v.as_str() != Some(""))
            .or_else(|| {
                obj.get("modelID")
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
            });
        return name.map(|v| val_to_string(Some(v))).filter(|s| !s.is_empty());
    }
    let s = val_to_string(Some(raw));
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn is_router_alias(model_id: Option<&str>) -> bool {
    let Some(m) = model_id else {
        return true;
    };
    let low = m.trim().to_ascii_lowercase();
    low.is_empty() || low == "auto" || low.ends_with("/auto")
}

fn format_media_placeholder(part: &Map<String, Value>) -> String {
    let ptype = part
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mime = part
        .get("mime")
        .or_else(|| part.get("mimeType"))
        .or_else(|| part.get("mediaType"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let mut filename = part
        .get("filename")
        .or_else(|| part.get("name"))
        .or_else(|| part.get("fileName"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if filename.is_empty() {
        if let Some(url) = part.get("url").and_then(|v| v.as_str()) {
            if !url.is_empty() && !url.starts_with("data:") {
                let no_q = url.split('?').next().unwrap_or(url);
                filename = no_q.rsplit('/').next().unwrap_or("").to_string();
            }
        }
    }
    if ptype == "image" || mime.starts_with("image/") {
        return if !mime.is_empty() {
            format!("[IMAGE: {mime}]")
        } else {
            "[IMAGE]".to_string()
        };
    }
    if ptype == "file" {
        let label = if !filename.is_empty() {
            filename.as_str()
        } else if !mime.is_empty() {
            mime
        } else {
            "attachment"
        };
        return format!("[FILE: {label}]");
    }
    if !filename.is_empty() {
        return format!("[FILE: {filename}]");
    }
    if !mime.is_empty() {
        return format!("[MEDIA: {mime}]");
    }
    "[MEDIA]".to_string()
}

fn serialize_opencode_value(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            if !arr.is_empty()
                && arr
                    .iter()
                    .all(|it| it.as_object().is_some_and(|m| m.contains_key("type")))
            {
                let mut parts: Vec<String> = Vec::with_capacity(arr.len());
                for item in arr {
                    let obj = item.as_object().unwrap();
                    let it = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if it == "text" {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                            continue;
                        }
                    } else if matches!(it, "media" | "image" | "file") {
                        parts.push(format_media_placeholder(obj));
                        continue;
                    }
                    parts.push(to_py_json_string(item));
                }
                return parts.join("\n");
            }
            to_py_json_string(&Value::Array(arr.clone()))
        }
        Some(other) => to_py_json_string(other),
    }
}

fn unwrap_opencode_tool_output(state_or_block: &Map<String, Value>) -> (String, bool) {
    let state = state_or_block
        .get("state")
        .and_then(|v| v.as_object())
        .unwrap_or(state_or_block);

    let mut is_err = state.get("status").and_then(|v| v.as_str()) == Some("error")
        || state_or_block.get("status").and_then(|v| v.as_str()) == Some("error")
        || state_or_block
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || state_or_block
            .get("is_error")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || state
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    let result = if state_or_block.contains_key("result") {
        state_or_block.get("result")
    } else {
        state.get("result")
    };

    if let Some(Value::Object(res_obj)) = result {
        if res_obj.contains_key("type") || res_obj.contains_key("value") {
            let rtype = res_obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(rtype.as_str(), "error" | "error-text" | "error-json") {
                is_err = true;
            }
            if res_obj.contains_key("value") {
                return (serialize_opencode_value(res_obj.get("value")), is_err);
            }
            if matches!(
                rtype.as_str(),
                "json" | "text" | "content" | "error" | "error-text" | "error-json"
            ) {
                return (serialize_opencode_value(result), is_err);
            }
        }
    }

    if is_err {
        let err_val = state
            .get("error")
            .filter(|v| !v.is_null())
            .or_else(|| state_or_block.get("error").filter(|v| !v.is_null()));
        if err_val.is_some() {
            return (serialize_opencode_value(err_val), true);
        }
    }

    for container in [state, state_or_block] {
        if let Some(out_val) = container.get("output").filter(|v| !v.is_null()) {
            if let Some(ov_obj) = out_val.as_object() {
                let ov_type = ov_obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(
                    ov_type.as_str(),
                    "json" | "text" | "error" | "content" | "error-text" | "error-json"
                ) && ov_obj.contains_key("value")
                {
                    if ov_type.starts_with("error") {
                        is_err = true;
                    }
                    return (serialize_opencode_value(ov_obj.get("value")), is_err);
                }
            }
            return (serialize_opencode_value(Some(out_val)), is_err);
        }
    }

    if let Some(r) = result.filter(|v| !v.is_null()) {
        return (serialize_opencode_value(Some(r)), is_err);
    }

    if let Some(c) = state_or_block.get("content").filter(|v| !v.is_null()) {
        return (serialize_opencode_value(Some(c)), is_err);
    }

    (String::new(), is_err)
}

fn convert_v1_session(
    srow: &Map<String, Value>,
    messages_rows: &[(String, i64, String)],
    parts_by_msg: &HashMap<String, Vec<Value>>,
    source_key: &str,
    agent: &str,
    config: &ParseConfig,
) -> Option<NormalizedSession> {
    let sid = val_to_string(srow.get("id"));
    let parent_raw = val_to_string(srow.get("parent_id"));
    let is_sub = !parent_raw.is_empty();
    let parent_id = if is_sub {
        Some(format!("{agent}:{parent_raw}"))
    } else {
        None
    };

    let mut assistant_models = OrderedCounter::new();
    let mut fallback_models = OrderedCounter::new();
    if let Some(sm) = model_name(srow.get("model")) {
        fallback_models.inc(&sm);
    }

    let mut msg_tok_in: i64 = 0;
    let mut msg_tok_out: i64 = 0;
    let mut msg_tok_cr: i64 = 0;
    let mut msg_tok_cw: i64 = 0;
    let mut raw_messages: Vec<Value> = Vec::new();

    for (mid, _tcreated, mdata_raw) in messages_rows {
        let Ok(Value::Object(minfo)) = serde_json::from_str::<Value>(mdata_raw) else {
            continue;
        };
        let role = minfo.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let m_model = model_name(minfo.get("modelID")).or_else(|| model_name(minfo.get("model")));
        if let Some(ref mm) = m_model {
            if role == "assistant" && !is_router_alias(Some(mm)) {
                assistant_models.inc(mm);
            } else {
                fallback_models.inc(mm);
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
                    let t = val_to_string(po.get("text"));
                    if !t.is_empty() {
                        texts.push(t);
                    }
                } else if matches!(pt, "media" | "image" | "file") {
                    texts.push(format_media_placeholder(po));
                }
            }
            if texts.is_empty() {
                for p in parts {
                    let Some(po) = p.as_object() else {
                        continue;
                    };
                    if po.get("type").and_then(|v| v.as_str()) == Some("subtask") {
                        let t = val_to_string(
                            po.get("prompt")
                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                .or_else(|| po.get("description")),
                        );
                        if !t.is_empty() {
                            texts.push(t);
                        }
                    }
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
            msg_tok_out += val_to_i64(mtoks.get("output")) + val_to_i64(mtoks.get("reasoning"));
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
                    let t = val_to_string(po.get("text"));
                    if !t.is_empty() {
                        text_buf.push(t);
                    }
                }
                "media" | "image" | "file" => {
                    text_buf.push(format_media_placeholder(po));
                }
                "reasoning" => {
                    let t = val_to_string(po.get("text"));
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
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            po.get("id")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                        })
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("call_{}", tool_calls.len()));
                    let tname = val_to_string(po.get("tool"));
                    let empty_inp = Value::Object(Map::new());
                    let inp = match state.get("input") {
                        Some(v @ Value::Object(_)) => v,
                        _ => &empty_inp,
                    };
                    let (out, is_err) = unwrap_opencode_tool_output(state);
                    if !tname.is_empty() {
                        tool_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": to_py_json_string(inp),
                            },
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

    let chosen_models = if !assistant_models.is_empty() {
        assistant_models
    } else {
        fallback_models
    };
    let s_in = val_to_i64(srow.get("tokens_input"));
    let s_out = val_to_i64(srow.get("tokens_output")) + val_to_i64(srow.get("tokens_reasoning"));
    let s_cr = val_to_i64(srow.get("tokens_cache_read"));
    let s_cw = val_to_i64(srow.get("tokens_cache_write"));

    finalize_session(
        FinalizeInput {
            agent,
            raw_session_id: &sid,
            source_key,
            raw_messages,
            parent_session_id: parent_id,
            is_subagent: is_sub,
            raw_cwd: &val_to_string(srow.get("directory")),
            raw_title: &val_to_string(srow.get("title")),
            models_counter: chosen_models,
            started_at: srow.get("time_created").cloned(),
            updated_at: srow.get("time_updated").cloned(),
            input_tokens: if s_in != 0 { s_in } else { msg_tok_in },
            output_tokens: if s_out != 0 { s_out } else { msg_tok_out },
            cache_read_tokens: if s_cr != 0 { s_cr } else { msg_tok_cr },
            cache_write_tokens: if s_cw != 0 { s_cw } else { msg_tok_cw },
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
}

fn convert_v2_session(
    srow: &Map<String, Value>,
    msg_rows: &[(String, String, String)],
    source_key: &str,
    agent: &str,
    config: &ParseConfig,
) -> Option<NormalizedSession> {
    let sid = val_to_string(srow.get("id"));
    let parent_raw = val_to_string(srow.get("parent_id"));
    let is_sub = !parent_raw.is_empty();
    let parent_id = if is_sub {
        Some(format!("{agent}:{parent_raw}"))
    } else {
        None
    };

    let mut assistant_models = OrderedCounter::new();
    let mut fallback_models = OrderedCounter::new();
    if let Some(sm) = model_name(srow.get("model")) {
        fallback_models.inc(&sm);
    }

    let mut msg_tok_in: i64 = 0;
    let mut msg_tok_out: i64 = 0;
    let mut raw_messages: Vec<Value> = Vec::new();

    for (_mid, mtype, data_raw) in msg_rows {
        let Ok(Value::Object(d)) = serde_json::from_str::<Value>(data_raw) else {
            continue;
        };
        if mtype == "user" {
            let txt = match d.get("content") {
                Some(Value::Array(arr)) => {
                    let mut u_parts: Vec<String> = Vec::new();
                    for b in arr {
                        if let Some(s) = b.as_str() {
                            let st = s.trim();
                            if !st.is_empty() {
                                u_parts.push(st.to_string());
                            }
                        } else if let Some(bo) = b.as_object() {
                            let bt = bo.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            if bt == "text" {
                                let t = val_to_string(bo.get("text"));
                                if !t.is_empty() {
                                    u_parts.push(t);
                                }
                            } else if matches!(bt, "media" | "image" | "file") {
                                u_parts.push(format_media_placeholder(bo));
                            }
                        }
                    }
                    u_parts.join("\n\n").trim().to_string()
                }
                raw_content => {
                    let chosen = d
                        .get("text")
                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                        .or_else(|| raw_content.filter(|v| !v.is_null() && v.as_str() != Some("")))
                        .or_else(|| d.get("prompt"));
                    val_to_string(chosen).trim().to_string()
                }
            };
            if !txt.is_empty() {
                raw_messages.push(json!({"role": "user", "content": txt}));
            }
        } else if mtype == "assistant" {
            let m_model = model_name(d.get("modelID")).or_else(|| model_name(d.get("model")));
            if let Some(ref mm) = m_model {
                if !is_router_alias(Some(mm)) {
                    assistant_models.inc(mm);
                } else {
                    fallback_models.inc(mm);
                }
            }
            if let Some(mtoks) = d.get("tokens").and_then(|v| v.as_object()) {
                msg_tok_in += val_to_i64(mtoks.get("input"));
                msg_tok_out +=
                    val_to_i64(mtoks.get("output")) + val_to_i64(mtoks.get("reasoning"));
            }
            match d.get("content") {
                Some(Value::String(s)) => {
                    let st = s.trim();
                    if !st.is_empty() {
                        raw_messages.push(json!({"role": "assistant", "content": st}));
                    }
                }
                Some(Value::Array(arr)) => {
                    let mut text_buf: Vec<String> = Vec::new();
                    let mut think_buf: Vec<String> = Vec::new();
                    let mut tcalls: Vec<Value> = Vec::new();
                    let mut tresults: Vec<Value> = Vec::new();

                    for b in arr {
                        let Some(bo) = b.as_object() else {
                            continue;
                        };
                        let bt = bo.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match bt {
                            "text" => {
                                let t = val_to_string(bo.get("text"));
                                if !t.is_empty() {
                                    text_buf.push(t);
                                }
                            }
                            "media" | "image" | "file" => {
                                text_buf.push(format_media_placeholder(bo));
                            }
                            "reasoning" | "thinking" => {
                                let t = val_to_string(
                                    bo.get("text")
                                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                        .or_else(|| bo.get("thinking")),
                                );
                                if !t.is_empty() {
                                    think_buf.push(t);
                                }
                            }
                            "tool" | "tool-call" | "tool_use" => {
                                let cid = bo
                                    .get("callID")
                                    .or_else(|| bo.get("toolCallId"))
                                    .or_else(|| bo.get("id"))
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| format!("call_{}", tcalls.len()));
                                let tname = val_to_string(
                                    bo.get("tool")
                                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                        .or_else(|| {
                                            bo.get("toolName")
                                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                        })
                                        .or_else(|| bo.get("name")),
                                );
                                let empty_state = Map::new();
                                let state = bo
                                    .get("state")
                                    .and_then(|v| v.as_object())
                                    .unwrap_or(&empty_state);
                                let raw_inp = state
                                    .get("input")
                                    .filter(|v| !v.is_null())
                                    .or_else(|| bo.get("input").filter(|v| !v.is_null()))
                                    .or_else(|| bo.get("args").filter(|v| !v.is_null()));
                                let inp_val = match raw_inp {
                                    Some(v @ Value::Object(_)) => v.clone(),
                                    Some(other) => json!({"value": other}),
                                    None => Value::Object(Map::new()),
                                };
                                if !tname.is_empty() {
                                    tcalls.push(json!({
                                        "id": cid,
                                        "type": "function",
                                        "function": {
                                            "name": tname,
                                            "arguments": to_py_json_string(&inp_val),
                                        },
                                    }));
                                    if state.contains_key("output")
                                        || state.contains_key("error")
                                        || state.contains_key("result")
                                        || bo.contains_key("result")
                                    {
                                        let (out, is_err) = unwrap_opencode_tool_output(bo);
                                        tresults.push(json!({
                                            "role": "tool",
                                            "tool_call_id": cid,
                                            "content": out,
                                            "is_error": is_err,
                                        }));
                                    }
                                }
                            }
                            "tool-result" | "tool_result" => {
                                let cid = val_to_string(
                                    bo.get("callID")
                                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                        .or_else(|| {
                                            bo.get("toolCallId")
                                                .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                        })
                                        .or_else(|| bo.get("tool_call_id")),
                                );
                                if !cid.is_empty() {
                                    let (out, is_err) = unwrap_opencode_tool_output(bo);
                                    tresults.push(json!({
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

                    let content = text_buf.join("\n\n").trim().to_string();
                    let has_think = !think_buf.is_empty();
                    let has_calls = !tcalls.is_empty();
                    if !content.is_empty() || has_think || has_calls {
                        let mut am = Map::new();
                        am.insert("role".to_string(), Value::String("assistant".to_string()));
                        am.insert("content".to_string(), Value::String(content));
                        if has_think {
                            am.insert(
                                "reasoning_content".to_string(),
                                Value::String(think_buf.join("\n\n")),
                            );
                        }
                        if has_calls {
                            am.insert("tool_calls".to_string(), Value::Array(tcalls));
                        }
                        raw_messages.push(Value::Object(am));
                        raw_messages.extend(tresults);
                    }
                }
                _ => {}
            }
        } else if matches!(mtype.as_str(), "tool" | "tool_result" | "tool-result") {
            let cid = val_to_string(
                d.get("callID")
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .or_else(|| {
                        d.get("toolCallId")
                            .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    })
                    .or_else(|| d.get("tool_call_id")),
            );
            if !cid.is_empty() {
                let (out, is_err) = unwrap_opencode_tool_output(&d);
                raw_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": out,
                    "is_error": is_err,
                }));
            } else if let Some(arr) = d.get("content").and_then(|v| v.as_array()) {
                for b in arr {
                    if let Some(bo) = b.as_object() {
                        if matches!(
                            bo.get("type").and_then(|v| v.as_str()),
                            Some("tool-result" | "tool_result")
                        ) {
                            let bcid = val_to_string(
                                bo.get("callID")
                                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                    .or_else(|| {
                                        bo.get("toolCallId")
                                            .filter(|v| !v.is_null() && v.as_str() != Some(""))
                                    })
                                    .or_else(|| bo.get("tool_call_id")),
                            );
                            if !bcid.is_empty() {
                                let (out, is_err) = unwrap_opencode_tool_output(bo);
                                raw_messages.push(json!({
                                    "role": "tool",
                                    "tool_call_id": bcid,
                                    "content": out,
                                    "is_error": is_err,
                                }));
                            }
                        }
                    }
                }
            }
        }
    }

    let chosen_models = if !assistant_models.is_empty() {
        assistant_models
    } else {
        fallback_models
    };
    let s_in = val_to_i64(srow.get("tokens_input"));
    let s_out = val_to_i64(srow.get("tokens_output")) + val_to_i64(srow.get("tokens_reasoning"));
    let s_cr = val_to_i64(srow.get("tokens_cache_read"));
    let s_cw = val_to_i64(srow.get("tokens_cache_write"));

    finalize_session(
        FinalizeInput {
            agent,
            raw_session_id: &sid,
            source_key,
            raw_messages,
            parent_session_id: parent_id,
            is_subagent: is_sub,
            raw_cwd: &val_to_string(srow.get("directory")),
            raw_title: &val_to_string(srow.get("title")),
            models_counter: chosen_models,
            started_at: srow.get("time_created").cloned(),
            updated_at: srow.get("time_updated").cloned(),
            input_tokens: if s_in != 0 { s_in } else { msg_tok_in },
            output_tokens: if s_out != 0 { s_out } else { msg_tok_out },
            cache_read_tokens: s_cr,
            cache_write_tokens: s_cw,
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
}

fn session_needs_ingest(
    full_id: &str,
    raw_sid: &str,
    sdict: &Map<String, Value>,
    filter: &SqliteIncrementalFilter,
) -> bool {
    if let Some(ref allow) = filter.changed_session_ids {
        if !allow.contains(raw_sid) && !allow.contains(full_id) {
            return false;
        }
    }
    if let Some(since_ms) = filter.since_ms {
        let upd_raw = val_to_i64(sdict.get("time_updated"));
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
    let cur_upd_iso = parse_iso_ts(sdict.get("time_updated"));
    match (cur_upd_iso, prev_upd_iso) {
        (Some(cur), Some(prev)) => cur != *prev,
        _ => true,
    }
}

fn query_session_rows(con: &Connection, table: &str) -> Vec<Map<String, Value>> {
    let mut present: HashSet<String> = HashSet::new();
    if let Ok(mut stmt) = con.prepare(&format!("PRAGMA table_info({table})")) {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
            for r in rows.flatten() {
                present.insert(r);
            }
        }
    }
    let mut cols: Vec<&str> = SESSION_COLUMNS
        .iter()
        .copied()
        .filter(|c| present.contains(*c))
        .collect();
    if cols.is_empty() {
        cols.push("id");
    }
    let sql = format!("SELECT {} FROM {table}", cols.join(", "));
    let mut out = Vec::new();
    if let Ok(mut stmt) = con.prepare(&sql) {
        if let Ok(mut rows) = stmt.query([]) {
            while let Ok(Some(row)) = rows.next() {
                let mut m = Map::new();
                for (i, &c) in cols.iter().enumerate() {
                    let v = row
                        .get::<_, rusqlite::types::Value>(i)
                        .map(sqlite_val_to_json)
                        .unwrap_or(Value::Null);
                    m.insert(c.to_string(), v);
                }
                out.push(m);
            }
        }
    }
    out
}

pub fn parse_opencode_db(
    root_or_db_path: &str,
    db_filename: &str,
    agent: &str,
    filter: &SqliteIncrementalFilter,
    config: &ParseConfig,
) -> Vec<NormalizedSession> {
    let p = Path::new(root_or_db_path);
    let db_path = if p.is_file() {
        p.to_path_buf()
    } else {
        p.join(db_filename)
    };
    if !db_path.is_file() {
        return Vec::new();
    }
    let db_path_str = db_path.to_string_lossy().into_owned();

    let Ok((con, _guard)) = open_readonly_sqlite(&db_path) else {
        return Vec::new();
    };

    let mut tables: HashSet<String> = HashSet::new();
    if let Ok(mut stmt) = con.prepare("SELECT name FROM sqlite_master WHERE type='table'") {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
            for r in rows.flatten() {
                tables.insert(r);
            }
        }
    }

    let use_filtered_query = filter.known_sessions.as_ref().is_some_and(|m| !m.is_empty())
        || filter.changed_session_ids.is_some()
        || filter.since_ms.is_some();

    let mut emitted_order: Vec<String> = Vec::new();
    let mut emitted: HashMap<String, NormalizedSession> = HashMap::new();

    if tables.contains("session") && tables.contains("message") && tables.contains("part") {
        let mut v1_sessions: Vec<Map<String, Value>> = Vec::new();
        for sdict in query_session_rows(&con, "session") {
            let sid = val_to_string(sdict.get("id"));
            let full_id = format!("{agent}:{sid}");
            if session_needs_ingest(&full_id, &sid, &sdict, filter) {
                v1_sessions.push(sdict);
            }
        }

        if !v1_sessions.is_empty() {
            let changed_ids: Vec<String> = v1_sessions
                .iter()
                .map(|s| val_to_string(s.get("id")))
                .collect();
            let mut part_cols: HashSet<String> = HashSet::new();
            if let Ok(mut stmt) = con.prepare("PRAGMA table_info(part)") {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
                    for r in rows.flatten() {
                        part_cols.insert(r);
                    }
                }
            }

            let mut msgs_by_ses: HashMap<String, Vec<(String, i64, String)>> = HashMap::new();
            let mut parts_by_msg: HashMap<String, Vec<Value>> = HashMap::new();

            if use_filtered_query {
                for batch in changed_ids.chunks(400) {
                    let ph = vec!["?"; batch.len()].join(",");
                    let params: Vec<&dyn rusqlite::ToSql> =
                        batch.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                    let m_sql = format!(
                        "SELECT id, session_id, time_created, data FROM message WHERE session_id IN ({ph}) ORDER BY time_created ASC, id ASC"
                    );
                    if let Ok(mut stmt) = con.prepare(&m_sql) {
                        if let Ok(mut rows) = stmt.query(params.as_slice()) {
                            while let Ok(Some(r)) = rows.next() {
                                let mid = r
                                    .get::<_, rusqlite::types::Value>(0)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let ses_id = r
                                    .get::<_, rusqlite::types::Value>(1)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let tc = r
                                    .get::<_, rusqlite::types::Value>(2)
                                    .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or(0);
                                let data = r
                                    .get::<_, rusqlite::types::Value>(3)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                msgs_by_ses.entry(ses_id).or_default().push((mid, tc, data));
                            }
                        }
                    }

                    let p_sql = if part_cols.contains("session_id") {
                        format!(
                            "SELECT message_id, data FROM part WHERE session_id IN ({ph}) ORDER BY time_created ASC, id ASC"
                        )
                    } else {
                        format!(
                            "SELECT message_id, data FROM part WHERE message_id IN (SELECT id FROM message WHERE session_id IN ({ph})) ORDER BY time_created ASC, id ASC"
                        )
                    };
                    if let Ok(mut stmt) = con.prepare(&p_sql) {
                        if let Ok(mut rows) = stmt.query(params.as_slice()) {
                            while let Ok(Some(r)) = rows.next() {
                                let mid = r
                                    .get::<_, rusqlite::types::Value>(0)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let data = r
                                    .get::<_, rusqlite::types::Value>(1)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                if let Ok(parsed) = serde_json::from_str::<Value>(&data) {
                                    parts_by_msg.entry(mid).or_default().push(parsed);
                                }
                            }
                        }
                    }
                }
            } else {
                if let Ok(mut stmt) =
                    con.prepare("SELECT message_id, data FROM part ORDER BY time_created ASC, id ASC")
                {
                    if let Ok(mut rows) = stmt.query([]) {
                        while let Ok(Some(r)) = rows.next() {
                            let mid = r
                                .get::<_, rusqlite::types::Value>(0)
                                .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                .unwrap_or_default();
                            let data = r
                                .get::<_, rusqlite::types::Value>(1)
                                .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                .unwrap_or_default();
                            if let Ok(parsed) = serde_json::from_str::<Value>(&data) {
                                parts_by_msg.entry(mid).or_default().push(parsed);
                            }
                        }
                    }
                }
                if let Ok(mut stmt) = con.prepare(
                    "SELECT id, session_id, time_created, data FROM message ORDER BY time_created ASC, id ASC",
                ) {
                    if let Ok(mut rows) = stmt.query([]) {
                        while let Ok(Some(r)) = rows.next() {
                            let mid = r
                                .get::<_, rusqlite::types::Value>(0)
                                .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                .unwrap_or_default();
                            let ses_id = r
                                .get::<_, rusqlite::types::Value>(1)
                                .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                .unwrap_or_default();
                            let tc = r
                                .get::<_, rusqlite::types::Value>(2)
                                .map(|v| val_to_i64(Some(&sqlite_val_to_json(v))))
                                .unwrap_or(0);
                            let data = r
                                .get::<_, rusqlite::types::Value>(3)
                                .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                .unwrap_or_default();
                            msgs_by_ses.entry(ses_id).or_default().push((mid, tc, data));
                        }
                    }
                }
            }

            for sdict in &v1_sessions {
                let sid = val_to_string(sdict.get("id"));
                let mrows = msgs_by_ses.get(&sid).map(|v| v.as_slice()).unwrap_or(&[]);
                if let Some(norm) =
                    convert_v1_session(sdict, mrows, &parts_by_msg, &db_path_str, agent, config)
                {
                    if !emitted.contains_key(&norm.id) {
                        emitted_order.push(norm.id.clone());
                    }
                    emitted.insert(norm.id.clone(), norm);
                }
            }
        }
    }

    if tables.contains("session_v2") && tables.contains("session_message") {
        let mut v2_sessions: Vec<Map<String, Value>> = Vec::new();
        for sdict in query_session_rows(&con, "session_v2") {
            let sid = val_to_string(sdict.get("id"));
            let full_id = format!("{agent}:{sid}");
            if session_needs_ingest(&full_id, &sid, &sdict, filter) {
                v2_sessions.push(sdict);
            }
        }

        if !v2_sessions.is_empty() {
            let mut v2_msgs: HashMap<String, Vec<(String, String, String)>> = HashMap::new();
            if use_filtered_query {
                let changed_v2_ids: Vec<String> = v2_sessions
                    .iter()
                    .map(|s| val_to_string(s.get("id")))
                    .collect();
                for batch in changed_v2_ids.chunks(400) {
                    let ph = vec!["?"; batch.len()].join(",");
                    let params: Vec<&dyn rusqlite::ToSql> =
                        batch.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                    let sql = format!(
                        "SELECT id, session_id, type, data FROM session_message WHERE session_id IN ({ph}) ORDER BY seq ASC, time_created ASC"
                    );
                    if let Ok(mut stmt) = con.prepare(&sql) {
                        if let Ok(mut rows) = stmt.query(params.as_slice()) {
                            while let Ok(Some(r)) = rows.next() {
                                let mid = r
                                    .get::<_, rusqlite::types::Value>(0)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let ses_id = r
                                    .get::<_, rusqlite::types::Value>(1)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let mtype = r
                                    .get::<_, rusqlite::types::Value>(2)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                let data = r
                                    .get::<_, rusqlite::types::Value>(3)
                                    .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                                    .unwrap_or_default();
                                v2_msgs.entry(ses_id).or_default().push((mid, mtype, data));
                            }
                        }
                    }
                }
            } else if let Ok(mut stmt) = con.prepare(
                "SELECT id, session_id, type, data FROM session_message ORDER BY seq ASC, time_created ASC",
            ) {
                if let Ok(mut rows) = stmt.query([]) {
                    while let Ok(Some(r)) = rows.next() {
                        let mid = r
                            .get::<_, rusqlite::types::Value>(0)
                            .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let ses_id = r
                            .get::<_, rusqlite::types::Value>(1)
                            .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let mtype = r
                            .get::<_, rusqlite::types::Value>(2)
                            .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        let data = r
                            .get::<_, rusqlite::types::Value>(3)
                            .map(|v| val_to_string(Some(&sqlite_val_to_json(v))))
                            .unwrap_or_default();
                        v2_msgs.entry(ses_id).or_default().push((mid, mtype, data));
                    }
                }
            }

            for sdict in &v2_sessions {
                let sid = val_to_string(sdict.get("id"));
                let full_id = format!("{agent}:{sid}");
                let mrows = v2_msgs.get(&sid).map(|v| v.as_slice()).unwrap_or(&[]);
                if let Some(norm) =
                    convert_v2_session(sdict, mrows, &db_path_str, agent, config)
                {
                    let should_replace = match emitted.get(&full_id) {
                        None => true,
                        Some(existing) => norm.message_count > existing.message_count,
                    };
                    if should_replace {
                        if !emitted.contains_key(&full_id) {
                            emitted_order.push(full_id.clone());
                        }
                        emitted.insert(full_id, norm);
                    }
                }
            }
        }
    }

    emitted_order
        .into_iter()
        .filter_map(|id| emitted.remove(&id))
        .collect()
}
