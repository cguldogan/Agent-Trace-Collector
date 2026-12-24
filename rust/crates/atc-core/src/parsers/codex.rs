//! Codex CLI (`~/.codex/sessions/**/*.jsonl` & `~/.codex/archived_sessions/**/*.jsonl`) rollout parser.
//!
//! Faithful Rust port of `src/parsers/codex.py` including read-only WAL-safe `state_*.sqlite`
//! thread metadata backfill.

use crate::parsers::{
    finalize_session, take_chars, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static ROLLOUT_UUID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")
        .expect("rollout uuid re")
});

const FAST_SKIP_MARKERS: &[&str] = &[
    r#""type":"world_state""#,
    r#""type": "world_state""#,
];

static CODEX_JSON_EXIT_ERR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""exit_code"\s*:\s*-?[1-9]\d*"#).expect("json exit err re"));
static CODEX_TEXT_EXIT_ERR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)^(?:process\s+exited\s+with\s+code|exit\s+code)\s*[:=]?\s*-?[1-9]\d*\b")
        .expect("text exit err re")
});
static CODEX_DATA_IMAGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"data:image/[^;\s"']+;base64,[A-Za-z0-9+/=\s]+"#).expect("data image re")
});

#[derive(Debug, Clone, Default)]
struct CodexStateThread {
    model: Option<String>,
    model_provider: Option<String>,
    cwd: Option<String>,
    title: Option<String>,
    attached_thread_parent_id: Option<String>,
    source: Option<String>,
    thread_source: Option<String>,
    agent_nickname: Option<String>,
    agent_path: Option<String>,
}

type StateCacheMap = HashMap<String, (u128, HashMap<String, CodexStateThread>)>;

static STATE_CACHE: LazyLock<Mutex<StateCacheMap>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn make_unique_temp_dir(prefix: &str) -> std::io::Result<PathBuf> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("{prefix}{pid}_{ts}_{seq}"));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(crate) fn sqlite_uri_encode_path(path: &str) -> String {
    path.replace('%', "%25")
        .replace('?', "%3F")
        .replace('#', "%23")
}

fn find_codex_root(rollout_path: &str) -> Option<String> {
    let norm = rollout_path.replace('\\', "/");
    for marker in &["/sessions/", "/archived_sessions/"] {
        if let Some(idx) = norm.find(marker) {
            if idx > 0 {
                return Some(norm[..idx].to_string());
            }
        }
    }
    None
}

fn file_mtime_ns(p: &Path) -> u128 {
    fs::metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn sqlite_val_to_opt_string(v: rusqlite::types::Value) -> Option<String> {
    match v {
        rusqlite::types::Value::Text(s) => Some(s),
        rusqlite::types::Value::Integer(i) => Some(i.to_string()),
        rusqlite::types::Value::Real(f) => Some(f.to_string()),
        _ => None,
    }
}

fn load_codex_state_threads(codex_root: Option<&str>) -> HashMap<String, CodexStateThread> {
    let Some(root) = codex_root else {
        return HashMap::new();
    };
    let root_path = Path::new(root);
    if !root_path.is_dir() {
        return HashMap::new();
    }

    let mut candidates: Vec<PathBuf> = fs::read_dir(root_path)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("state_") && n.ends_with(".sqlite"))
        })
        .collect();
    candidates.sort();
    let Some(db_path) = candidates.pop() else {
        return HashMap::new();
    };

    let db_path_str = db_path.to_string_lossy().into_owned();
    let wal_path = PathBuf::from(format!("{db_path_str}-wal"));
    let mtime_ns = file_mtime_ns(&db_path).max(file_mtime_ns(&wal_path));

    if let Ok(guard) = STATE_CACHE.lock() {
        if let Some((cached_mtime, cached_map)) = guard.get(&db_path_str) {
            if *cached_mtime == mtime_ns {
                return cached_map.clone();
            }
        }
    }

    let mut threads: HashMap<String, CodexStateThread> = HashMap::new();
    let _temp_guard: Option<TempDirGuard>;
    let con_res = if wal_path.is_file() && fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0) > 0
    {
        match make_unique_temp_dir("codex_state_ro_") {
            Ok(tmpdir) => {
                let guard = TempDirGuard(tmpdir.clone());
                let fname = db_path
                    .file_name()
                    .unwrap_or_else(|| std::ffi::OsStr::new("state.sqlite"));
                let dst = tmpdir.join(fname);
                let dst_str = dst.to_string_lossy().into_owned();
                let copy_ok = fs::copy(&db_path, &dst).is_ok()
                    && fs::copy(&wal_path, format!("{dst_str}-wal")).is_ok();
                let shm_path = PathBuf::from(format!("{db_path_str}-shm"));
                if shm_path.is_file() {
                    let _ = fs::copy(&shm_path, format!("{dst_str}-shm"));
                }
                _temp_guard = Some(guard);
                if copy_ok {
                    Connection::open(&dst)
                } else {
                    Err(rusqlite::Error::InvalidPath(dst))
                }
            }
            Err(_) => {
                _temp_guard = None;
                Err(rusqlite::Error::InvalidPath(db_path.clone()))
            }
        }
    } else {
        _temp_guard = None;
        let uri = format!(
            "file:{}?mode=ro&immutable=1",
            sqlite_uri_encode_path(&db_path_str)
        );
        Connection::open_with_flags(
            uri,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
        )
    };

    if let Ok(con) = con_res {
        let mut cols: HashSet<String> = HashSet::new();
        if let Ok(mut stmt) = con.prepare("PRAGMA table_info(threads)") {
            if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
                for r in rows.flatten() {
                    cols.insert(r);
                }
            }
        }
        if cols.contains("id") {
            let wanted = [
                "id",
                "model",
                "model_provider",
                "cwd",
                "title",
                "attached_thread_parent_id",
                "source",
                "thread_source",
                "agent_nickname",
                "agent_path",
            ];
            let sel_cols: Vec<&str> = wanted
                .iter()
                .copied()
                .filter(|c| cols.contains(*c))
                .collect();
            let sql = format!("SELECT {} FROM threads", sel_cols.join(", "));
            if let Ok(mut stmt) = con.prepare(&sql) {
                if let Ok(mut rows) = stmt.query([]) {
                    while let Ok(Some(row)) = rows.next() {
                        let mut th = CodexStateThread::default();
                        let mut tid = String::new();
                        for (idx, &cname) in sel_cols.iter().enumerate() {
                            let val = row
                                .get::<_, rusqlite::types::Value>(idx)
                                .ok()
                                .and_then(sqlite_val_to_opt_string);
                            match cname {
                                "id" => {
                                    if let Some(s) = val {
                                        tid = s;
                                    }
                                }
                                "model" => th.model = val,
                                "model_provider" => th.model_provider = val,
                                "cwd" => th.cwd = val,
                                "title" => th.title = val,
                                "attached_thread_parent_id" => th.attached_thread_parent_id = val,
                                "source" => th.source = val,
                                "thread_source" => th.thread_source = val,
                                "agent_nickname" => th.agent_nickname = val,
                                "agent_path" => th.agent_path = val,
                                _ => {}
                            }
                        }
                        if !tid.is_empty() {
                            threads.insert(tid, th);
                        }
                    }
                }
            }
        }
    }

    if let Ok(mut guard) = STATE_CACHE.lock() {
        guard.insert(db_path_str, (mtime_ns, threads.clone()));
    }
    threads
}

fn extract_codex_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(obj)) => obj
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        Some(Value::Array(arr)) => {
            let mut parts: Vec<String> = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let bt = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if matches!(
                        bt,
                        "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text"
                    ) {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                        }
                    }
                } else if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn ensure_json_obj_str(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => "{}".to_string(),
        Some(v @ Value::Object(_)) => to_py_json_string(v),
        Some(Value::String(s)) => {
            let stripped = s.trim();
            if stripped.is_empty() {
                return "{}".to_string();
            }
            match serde_json::from_str::<Value>(stripped) {
                Ok(parsed @ Value::Object(_)) => to_py_json_string(&parsed),
                Ok(parsed) => to_py_json_string(&json!({"input": parsed})),
                Err(_) => to_py_json_string(&json!({"raw": stripped})),
            }
        }
        Some(other) => to_py_json_string(&json!({"input": other})),
    }
}

fn is_codex_tool_output_error(
    payload: &Map<String, Value>,
    raw_out: Option<&Value>,
    out_str: &str,
) -> bool {
    if payload.get("status").and_then(|v| v.as_str()) == Some("failed")
        || payload
            .get("is_error")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    {
        return true;
    }
    if let Some(Value::Object(ro)) = raw_out {
        let ec = ro.get("exit_code").or_else(|| {
            ro.get("metadata")
                .and_then(|m| m.as_object())
                .and_then(|m| m.get("exit_code"))
        });
        if let Some(Value::Number(n)) = ec {
            if let Some(i) = n.as_i64() {
                if i != 0 {
                    return true;
                }
            }
        }
    }
    if out_str.is_empty() {
        return false;
    }
    let char_len = out_str.chars().count();
    let head = take_chars(out_str, 500);
    if CODEX_JSON_EXIT_ERR_RE.is_match(head) {
        return true;
    }
    if char_len > 500 {
        let tail_start = out_str
            .char_indices()
            .nth(char_len.saturating_sub(300))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if CODEX_JSON_EXIT_ERR_RE.is_match(&out_str[tail_start..]) {
            return true;
        }
    }
    CODEX_TEXT_EXIT_ERR_RE.is_match(take_chars(head, 300))
}

fn format_computer_call_output(raw_out: Option<&Value>) -> String {
    match raw_out {
        None | Some(Value::Null) => "[SCREENSHOT]".to_string(),
        Some(Value::String(s)) => {
            let cleaned = CODEX_DATA_IMAGE_RE.replace_all(s, "[SCREENSHOT]");
            if cleaned.is_empty() {
                "[SCREENSHOT]".to_string()
            } else {
                cleaned.into_owned()
            }
        }
        Some(Value::Object(obj)) => {
            let otype = obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(
                otype.as_str(),
                "computer_screenshot" | "screenshot" | "image" | "input_image"
            ) || obj.contains_key("image_url")
                || obj.contains_key("screenshot")
            {
                if let Some(url) = obj.get("current_url").and_then(|v| v.as_str()) {
                    if !url.trim().is_empty() {
                        return format!("[SCREENSHOT] ({url})");
                    }
                }
                return "[SCREENSHOT]".to_string();
            }
            let s = to_py_json_string(&Value::Object(obj.clone()));
            CODEX_DATA_IMAGE_RE
                .replace_all(&s, "[SCREENSHOT]")
                .into_owned()
        }
        Some(Value::Array(arr)) => {
            let parts: Vec<String> = arr
                .iter()
                .map(|item| format_computer_call_output(Some(item)))
                .filter(|p| !p.is_empty())
                .collect();
            if parts.is_empty() {
                "[SCREENSHOT]".to_string()
            } else {
                parts.join("\n")
            }
        }
        Some(other) => other.to_string(),
    }
}

fn normalize_codex_tool_def(tool_obj: &Value) -> Option<Value> {
    let obj = tool_obj.as_object()?;
    let fn_obj = obj
        .get("function")
        .and_then(|v| v.as_object())
        .unwrap_or(obj);
    let name = fn_obj.get("name").and_then(|v| v.as_str())?;
    if name.is_empty() {
        return None;
    }
    let params = match fn_obj.get("parameters") {
        Some(p)
            if p.as_object()
                .and_then(|m| m.get("type"))
                .and_then(|v| v.as_str())
                == Some("object") =>
        {
            p.clone()
        }
        _ => json!({"type": "object", "properties": {}}),
    };
    let desc = fn_obj
        .get("description")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("Execute {name}."));
    Some(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": params,
        }
    }))
}

fn extract_subagent_lineage(
    session_id: &str,
    parent_thread_id: Option<&str>,
    thread_source: Option<&str>,
    source_val: Option<&Value>,
    attached_parent_id: Option<&str>,
) -> (bool, Option<String>, String) {
    let mut is_sub = false;
    let mut parent_raw: Option<String> = None;
    let mut sub_kind = String::new();

    if let Some(tsrc) = thread_source.map(|s| s.trim()) {
        if tsrc == "subagent" || tsrc == "guardian_review" {
            is_sub = true;
            sub_kind = tsrc.to_string();
        }
    }

    let parsed_src_owned: Value;
    let src_obj = match source_val {
        Some(Value::String(s)) if s.trim_start().starts_with('{') => {
            match serde_json::from_str::<Value>(s) {
                Ok(v) => {
                    parsed_src_owned = v;
                    Some(&parsed_src_owned)
                }
                Err(_) => None,
            }
        }
        other => other,
    };

    if let Some(sub_d) = src_obj
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("subagent"))
        .and_then(|v| v.as_object())
    {
        is_sub = true;
        if let Some(ts) = sub_d.get("thread_spawn").and_then(|v| v.as_object()) {
            if sub_kind.is_empty() {
                sub_kind = "thread_spawn".to_string();
            }
            if let Some(pt) = ts.get("parent_thread_id").and_then(|v| v.as_str()) {
                if !pt.is_empty() && pt != session_id {
                    parent_raw = Some(pt.to_string());
                }
            }
        } else if let Some(other) = sub_d.get("other") {
            let other_s = match other {
                Value::String(s) => s.clone(),
                Value::Null | Value::Bool(false) => String::new(),
                v => v.to_string(),
            };
            if sub_kind.is_empty() && !other_s.is_empty() {
                sub_kind = other_s;
            }
        }
    }

    for cand in [parent_thread_id, attached_parent_id].into_iter().flatten() {
        let ct = cand.trim();
        if !ct.is_empty() && ct != session_id {
            is_sub = true;
            if parent_raw.is_none() {
                parent_raw = Some(ct.to_string());
            }
        }
    }

    (is_sub, parent_raw, sub_kind)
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

fn is_injected_codex_user_text(text: &str) -> bool {
    text.starts_with("<environment_context>")
        || text.starts_with("<permissions instructions>")
        || text.starts_with("# AGENTS.md instructions")
        || text.starts_with("<recommended_plugins>")
}

pub fn parse_codex_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let base_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut session_id = ROLLOUT_UUID_RE
        .captures(&base_name)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or(base_name);

    let mut cwd = String::new();
    let mut raw_title = String::new();
    let mut parent_session_id: Option<String> = None;
    let mut is_subagent = false;
    let mut subagent_kind = String::new();
    let mut agent_nickname = String::new();
    let mut agent_path = String::new();
    let mut root_cli_session_id = String::new();
    let mut model_provider = String::new();
    let mut models = OrderedCounter::new();
    let mut current_model = String::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut in_tok: i64 = 0;
    let mut out_tok: i64 = 0;
    let mut cr_tok: i64 = 0;
    let mut reasoning_tok: i64 = 0;
    let mut service_tier = String::new();
    let mut harness_version = String::new();
    let mut native_system_prompt = String::new();
    let mut turn_metrics: Vec<Value> = Vec::new();
    let mut fallback_total_usage: Option<Map<String, Value>> = None;
    let mut seen_resp_ids: HashSet<String> = HashSet::new();
    let mut captured_tools_order: Vec<String> = Vec::new();
    let mut captured_tools: HashMap<String, Value> = HashMap::new();

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut pending_reasoning: Vec<String> = Vec::new();
    let mut pending_calls: Vec<Value> = Vec::new();
    let mut pending_text: Vec<String> = Vec::new();

    let flush_assistant_step = |pending_reasoning: &mut Vec<String>,
                                pending_calls: &mut Vec<Value>,
                                pending_text: &mut Vec<String>,
                                raw_messages: &mut Vec<Value>| {
        if pending_calls.is_empty() && pending_text.is_empty() && pending_reasoning.is_empty() {
            return;
        }
        let content = pending_text.join("\n\n").trim().to_string();
        let has_r = !pending_reasoning.is_empty();
        let has_c = !pending_calls.is_empty();
        if !content.is_empty() || has_r || has_c {
            let mut am = Map::new();
            am.insert("role".to_string(), Value::String("assistant".to_string()));
            am.insert("content".to_string(), Value::String(content));
            if has_r {
                am.insert(
                    "reasoning_content".to_string(),
                    Value::String(pending_reasoning.join("\n\n")),
                );
            }
            if has_c {
                am.insert(
                    "tool_calls".to_string(),
                    Value::Array(std::mem::take(pending_calls)),
                );
            }
            raw_messages.push(Value::Object(am));
        }
        pending_reasoning.clear();
        pending_calls.clear();
        pending_text.clear();
    };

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
        if (line_full.contains(r#""type":"event_msg""#)
            || line_full.contains(r#""type": "event_msg""#))
            && !line_full.contains(r#""token_count""#)
        {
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

        let rtype = obj_map.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(payload) = obj_map.get("payload").and_then(|v| v.as_object()) else {
            continue;
        };

        match rtype {
            "session_meta" => {
                if let Some(sid) = payload
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        payload
                            .get("session_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                    })
                {
                    session_id = sid.to_string();
                }
                if let Some(rsid) = payload
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    root_cli_session_id = rsid.to_string();
                }
                if let Some(an) = payload
                    .get("agent_nickname")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    agent_nickname = an.to_string();
                }
                if let Some(ap) = payload
                    .get("agent_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    agent_path = ap.to_string();
                }
                let pt_cand = payload
                    .get("parent_thread_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        if !root_cli_session_id.is_empty() && root_cli_session_id != session_id {
                            Some(root_cli_session_id.as_str())
                        } else {
                            None
                        }
                    });
                let (sub_flag, p_raw, s_kind) = extract_subagent_lineage(
                    &session_id,
                    pt_cand,
                    payload.get("thread_source").and_then(|v| v.as_str()),
                    payload.get("source"),
                    None,
                );
                if sub_flag {
                    is_subagent = true;
                    if !s_kind.is_empty() {
                        subagent_kind = s_kind;
                    }
                    if let Some(pr) = p_raw {
                        parent_session_id = Some(format!("codex:{pr}"));
                    }
                }
                if cwd.is_empty() {
                    if let Some(c) = payload.get("cwd").and_then(|v| v.as_str()) {
                        if !c.is_empty() {
                            cwd = c.to_string();
                        }
                    }
                }
                if let Some(m) = payload
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    current_model = m.to_string();
                    models.inc(m);
                }
                if let Some(mp) = payload
                    .get("model_provider")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    model_provider = mp.to_string();
                }
                if harness_version.is_empty() {
                    if let Some(cv) = payload.get("cli_version").and_then(|v| v.as_str()) {
                        let cvt = cv.trim();
                        if !cvt.is_empty() {
                            harness_version = take_chars(cvt, 40).to_string();
                        }
                    }
                }
                if native_system_prompt.is_empty() {
                    match payload.get("base_instructions") {
                        Some(Value::Object(bi)) => {
                            if let Some(t) = bi.get("text").and_then(|v| v.as_str()) {
                                let tt = t.trim();
                                if !tt.is_empty() {
                                    native_system_prompt = take_chars(tt, 24000).to_string();
                                }
                            }
                        }
                        Some(Value::String(bi)) => {
                            let tt = bi.trim();
                            if !tt.is_empty() {
                                native_system_prompt = take_chars(tt, 24000).to_string();
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(dts) = payload.get("dynamic_tools").and_then(|v| v.as_array()) {
                    for dt in dts {
                        if let Some(td) = normalize_codex_tool_def(dt) {
                            let nm = td["function"]["name"].as_str().unwrap_or("").to_string();
                            if !captured_tools.contains_key(&nm) {
                                captured_tools_order.push(nm.clone());
                            }
                            captured_tools.insert(nm, td);
                        }
                    }
                }
            }
            "turn_context" => {
                if let Some(m) = payload
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    current_model = m.to_string();
                    models.inc(m);
                }
                if cwd.is_empty() {
                    if let Some(c) = payload.get("cwd").and_then(|v| v.as_str()) {
                        if !c.is_empty() {
                            cwd = c.to_string();
                        }
                    }
                }
            }
            "token_usage_record" => {
                let rid = payload
                    .get("response_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if let Some(usage) = payload.get("usage").and_then(|v| v.as_object()) {
                    if rid.is_empty() || seen_resp_ids.insert(rid.to_string()) {
                        let u_in = val_to_i64(usage.get("input_tokens"));
                        let u_out = val_to_i64(usage.get("output_tokens"));
                        let details = usage
                            .get("input_tokens_details")
                            .and_then(|v| v.as_object());
                        let u_cr = details
                            .map(|d| val_to_i64(d.get("cached_tokens")))
                            .unwrap_or(0);
                        in_tok += u_in;
                        out_tok += u_out;
                        cr_tok += u_cr;
                        if turn_metrics.len() < 200 {
                            turn_metrics.push(json!({
                                "timestamp": ts_opt.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
                                "input_tokens": u_in,
                                "output_tokens": u_out,
                                "cache_read_tokens": u_cr,
                            }));
                        }
                        if let Some(od) = usage
                            .get("output_tokens_details")
                            .and_then(|v| v.as_object())
                        {
                            reasoning_tok += val_to_i64(od.get("reasoning_tokens"));
                        }
                        let st = obj_map
                            .get("service_tier")
                            .or_else(|| payload.get("service_tier"))
                            .or_else(|| usage.get("service_tier"))
                            .and_then(|v| v.as_str());
                        if let Some(s) = st {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                service_tier = trimmed.to_string();
                            }
                        }
                    }
                }
            }
            "event_msg" => {
                if payload.get("type").and_then(|v| v.as_str()) == Some("token_count") {
                    if let Some(tot_u) = payload
                        .get("info")
                        .and_then(|v| v.as_object())
                        .and_then(|info| info.get("total_token_usage"))
                        .and_then(|v| v.as_object())
                    {
                        let cur_sum = val_to_i64(tot_u.get("input_tokens"))
                            + val_to_i64(tot_u.get("output_tokens"));
                        let prev_sum = fallback_total_usage
                            .as_ref()
                            .map(|f| {
                                val_to_i64(f.get("input_tokens"))
                                    + val_to_i64(f.get("output_tokens"))
                            })
                            .unwrap_or(0);
                        if cur_sum > 0 && cur_sum >= prev_sum {
                            fallback_total_usage = Some(tot_u.clone());
                        }
                    }
                }
            }
            "response_item" => {
                let ptype = payload.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ptype {
                    "additional_tools" => {
                        if let Some(tools) = payload.get("tools").and_then(|v| v.as_array()) {
                            for t in tools {
                                if let Some(td) = normalize_codex_tool_def(t) {
                                    let nm =
                                        td["function"]["name"].as_str().unwrap_or("").to_string();
                                    if !captured_tools.contains_key(&nm) {
                                        captured_tools_order.push(nm.clone());
                                    }
                                    captured_tools.insert(nm, td);
                                }
                            }
                        }
                    }
                    "reasoning" => {
                        let summary = extract_codex_content_text(payload.get("summary"))
                            .trim()
                            .to_string();
                        let content_r = extract_codex_content_text(payload.get("content"))
                            .trim()
                            .to_string();
                        if !summary.is_empty() && !content_r.is_empty() {
                            if summary == content_r {
                                pending_reasoning.push(summary);
                            } else {
                                pending_reasoning.push(format!("{summary}\n\n{content_r}"));
                            }
                        } else if !summary.is_empty() {
                            pending_reasoning.push(summary);
                        } else if !content_r.is_empty() {
                            pending_reasoning.push(content_r);
                        }
                    }
                    "message" => {
                        let role = payload.get("role").and_then(|v| v.as_str()).unwrap_or("");
                        let text = extract_codex_content_text(payload.get("content"))
                            .trim()
                            .to_string();
                        if text.is_empty() {
                            continue;
                        }
                        if role == "user" {
                            if is_injected_codex_user_text(&text) {
                                continue;
                            }
                            flush_assistant_step(
                                &mut pending_reasoning,
                                &mut pending_calls,
                                &mut pending_text,
                                &mut raw_messages,
                            );
                            raw_messages.push(json!({"role": "user", "content": text}));
                        } else if role == "assistant" {
                            if !current_model.is_empty() {
                                models.inc(&current_model);
                            }
                            if !pending_calls.is_empty() {
                                flush_assistant_step(
                                    &mut pending_reasoning,
                                    &mut pending_calls,
                                    &mut pending_text,
                                    &mut raw_messages,
                                );
                            }
                            pending_text.push(text);
                            flush_assistant_step(
                                &mut pending_reasoning,
                                &mut pending_calls,
                                &mut pending_text,
                                &mut raw_messages,
                            );
                        }
                    }
                    "agent_message" => {
                        let text = extract_codex_content_text(payload.get("content"))
                            .trim()
                            .to_string();
                        let author = payload.get("author").and_then(|v| v.as_str()).unwrap_or("");
                        let recipient = payload
                            .get("recipient")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let has_user_msg = raw_messages
                            .iter()
                            .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
                        let is_incoming = (agent_path.is_empty() && author == "/root")
                            || (!agent_path.is_empty() && recipient == agent_path)
                            || !has_user_msg;
                        if !text.is_empty() && is_incoming {
                            flush_assistant_step(
                                &mut pending_reasoning,
                                &mut pending_calls,
                                &mut pending_text,
                                &mut raw_messages,
                            );
                            if let Some(last) = raw_messages.last_mut() {
                                if last.get("role").and_then(|v| v.as_str()) == Some("user") {
                                    let prev =
                                        last.get("content").and_then(|v| v.as_str()).unwrap_or("");
                                    let merged = format!("{prev}\n\n{text}").trim().to_string();
                                    if let Some(m) = last.as_object_mut() {
                                        m.insert("content".to_string(), Value::String(merged));
                                    }
                                    continue;
                                }
                            }
                            raw_messages.push(json!({"role": "user", "content": text}));
                        }
                    }
                    "function_call" | "custom_tool_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("call_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let name = payload.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args = if ptype == "function_call" {
                            match payload.get("arguments") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Null) | None => "{}".to_string(),
                                Some(other) => to_py_json_string(other),
                            }
                        } else {
                            let inp_val = payload
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| Value::String(String::new()));
                            to_py_json_string(&json!({"input": inp_val}))
                        };
                        if !name.is_empty() {
                            pending_calls.push(json!({
                                "id": cid,
                                "type": "function",
                                "function": {"name": name, "arguments": args},
                            }));
                        }
                    }
                    "local_shell_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("call_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let action = payload.get("action").and_then(|v| v.as_object());
                        let cmd = match action.and_then(|a| a.get("command")) {
                            Some(Value::Array(arr)) => arr
                                .iter()
                                .map(|x| match x {
                                    Value::String(s) => s.clone(),
                                    other => other.to_string(),
                                })
                                .collect::<Vec<_>>()
                                .join(" "),
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Null) | None => String::new(),
                            Some(other) => other.to_string(),
                        };
                        let wd = action.and_then(|a| {
                            a.get("working_directory")
                                .or_else(|| a.get("workdir"))
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                        });
                        let mut args_dict = Map::new();
                        args_dict.insert("command".to_string(), Value::String(cmd));
                        if let Some(w) = wd {
                            args_dict.insert("workdir".to_string(), Value::String(w.to_string()));
                        }
                        pending_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "local_shell",
                                "arguments": to_py_json_string(&Value::Object(args_dict)),
                            },
                        }));
                    }
                    "mcp_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("mcp_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let srv = payload
                            .get("server_label")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        let nm = payload
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("mcp_tool")
                            .trim();
                        let tname = if !srv.is_empty() {
                            format!("mcp__{srv}__{nm}")
                        } else {
                            nm.to_string()
                        };
                        let args_str = ensure_json_obj_str(payload.get("arguments"));
                        pending_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        }));
                        let err_val = payload.get("error").filter(|v| !v.is_null());
                        if payload.contains_key("output") || err_val.is_some() {
                            flush_assistant_step(
                                &mut pending_reasoning,
                                &mut pending_calls,
                                &mut pending_text,
                                &mut raw_messages,
                            );
                            let has_err = err_val.is_some_and(|v| match v {
                                Value::Bool(b) => *b,
                                Value::String(s) => !s.is_empty(),
                                Value::Array(a) => !a.is_empty(),
                                Value::Object(m) => !m.is_empty(),
                                Value::Number(n) => n.as_f64() != Some(0.0),
                                Value::Null => false,
                            });
                            let raw_res = if has_err {
                                err_val
                            } else {
                                payload.get("output")
                            };
                            let res_str = match raw_res {
                                Some(Value::String(s)) => s.clone(),
                                None | Some(Value::Null) => String::new(),
                                Some(other) => to_py_json_string(other),
                            };
                            raw_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": res_str,
                                "is_error": has_err,
                            }));
                        }
                    }
                    "web_search_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("call_id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("ws_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let action_obj = payload.get("action").and_then(|v| v.as_object());
                        let q = action_obj
                            .and_then(|a| a.get("query"))
                            .or_else(|| payload.get("query"))
                            .or_else(|| action_obj.and_then(|a| a.get("url")))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let args_val = match action_obj {
                            Some(a) if !a.is_empty() => Value::Object(a.clone()),
                            _ => json!({"query": q}),
                        };
                        pending_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": to_py_json_string(&args_val),
                            },
                        }));
                        flush_assistant_step(
                            &mut pending_reasoning,
                            &mut pending_calls,
                            &mut pending_text,
                            &mut raw_messages,
                        );
                        let status = payload
                            .get("status")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("completed");
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": format!("Web search ({status}): {q}").trim(),
                            "is_error": status == "failed",
                        }));
                    }
                    "code_interpreter_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("call_id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("ci_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let code = payload.get("code").and_then(|v| v.as_str()).unwrap_or("");
                        pending_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "code_interpreter",
                                "arguments": to_py_json_string(&json!({"code": code})),
                            },
                        }));
                        flush_assistant_step(
                            &mut pending_reasoning,
                            &mut pending_calls,
                            &mut pending_text,
                            &mut raw_messages,
                        );
                        let mut ci_parts: Vec<String> = Vec::new();
                        if let Some(raw_outputs) = payload.get("outputs").and_then(|v| v.as_array())
                        {
                            for out_item in raw_outputs {
                                if let Some(s) = out_item.as_str() {
                                    if !s.trim().is_empty() {
                                        ci_parts.push(s.to_string());
                                    }
                                } else if let Some(om) = out_item.as_object() {
                                    let otype = om
                                        .get("type")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_ascii_lowercase();
                                    let has_img_url = om.get("image_url").is_some_and(|v| {
                                        !v.is_null() && v.as_str() != Some("")
                                    });
                                    let has_data_url = om
                                        .get("url")
                                        .and_then(|v| v.as_str())
                                        .is_some_and(|u| u.starts_with("data:image"));
                                    if otype == "image"
                                        || otype.contains("image")
                                        || has_img_url
                                        || has_data_url
                                    {
                                        ci_parts.push("[IMAGE]".to_string());
                                    } else if let Some(logs) =
                                        om.get("logs").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
                                    {
                                        ci_parts.push(logs.to_string());
                                    } else if let Some(txt) =
                                        om.get("text").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
                                    {
                                        ci_parts.push(txt.to_string());
                                    } else {
                                        let ser = to_py_json_string(out_item);
                                        ci_parts.push(
                                            CODEX_DATA_IMAGE_RE
                                                .replace_all(&ser, "[IMAGE]")
                                                .into_owned(),
                                        );
                                    }
                                }
                            }
                        }
                        if ci_parts.is_empty() {
                            if let Some(logs) = payload.get("logs").and_then(|v| v.as_str()) {
                                if !logs.is_empty() {
                                    ci_parts.push(logs.to_string());
                                }
                            }
                        }
                        let status = payload
                            .get("status")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("completed");
                        let joined = ci_parts.join("\n").trim().to_string();
                        let ci_content = if joined.is_empty() {
                            format!("Code interpreter ({status})")
                        } else {
                            joined
                        };
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": ci_content,
                            "is_error": status == "failed",
                        }));
                    }
                    "computer_call" => {
                        if !current_model.is_empty() {
                            models.inc(&current_model);
                        }
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("cu_{}_{}", raw_messages.len(), pending_calls.len())
                            });
                        let empty_obj = Value::Object(Map::new());
                        let action = match payload.get("action") {
                            Some(v @ Value::Object(_)) => v,
                            _ => &empty_obj,
                        };
                        pending_calls.push(json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "computer_use",
                                "arguments": to_py_json_string(action),
                            },
                        }));
                    }
                    "computer_call_output" => {
                        flush_assistant_step(
                            &mut pending_reasoning,
                            &mut pending_calls,
                            &mut pending_text,
                            &mut raw_messages,
                        );
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                payload
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                            })
                            .unwrap_or("");
                        if !cid.is_empty() {
                            let is_err = payload.get("status").and_then(|v| v.as_str())
                                == Some("failed")
                                || payload
                                    .get("is_error")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                            raw_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": format_computer_call_output(payload.get("output")),
                                "is_error": is_err,
                            }));
                        }
                    }
                    "function_call_output"
                    | "custom_tool_call_output"
                    | "local_shell_call_output" => {
                        flush_assistant_step(
                            &mut pending_reasoning,
                            &mut pending_calls,
                            &mut pending_text,
                            &mut raw_messages,
                        );
                        let cid = payload
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                if ptype == "local_shell_call_output" {
                                    payload
                                        .get("id")
                                        .and_then(|v| v.as_str())
                                        .filter(|s| !s.is_empty())
                                } else {
                                    None
                                }
                            })
                            .unwrap_or("");
                        let raw_out = payload.get("output");
                        let out_str = match raw_out {
                            Some(Value::String(s)) => s.clone(),
                            None | Some(Value::Null) => to_py_json_string(&Value::String(String::new())),
                            Some(other) => to_py_json_string(other),
                        };
                        let is_err = is_codex_tool_output_error(payload, raw_out, &out_str);
                        if !cid.is_empty() {
                            raw_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": cid,
                                "content": out_str,
                                "is_error": is_err,
                            }));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    flush_assistant_step(
        &mut pending_reasoning,
        &mut pending_calls,
        &mut pending_text,
        &mut raw_messages,
    );

    if in_tok == 0 && out_tok == 0 {
        if let Some(ref f) = fallback_total_usage {
            in_tok = val_to_i64(f.get("input_tokens"));
            out_tok = val_to_i64(f.get("output_tokens"));
            cr_tok = val_to_i64(f.get("cached_input_tokens"));
            reasoning_tok = val_to_i64(f.get("reasoning_output_tokens"));
        }
    }

    // Enrich from state_*.sqlite when available
    let codex_root = find_codex_root(path);
    let state_threads = load_codex_state_threads(codex_root.as_deref());
    if let Some(tmeta) = state_threads.get(&session_id) {
        if models.is_empty() {
            if let Some(ref m) = tmeta.model {
                if !m.is_empty() {
                    models.inc(m);
                }
            }
        }
        if model_provider.is_empty() {
            if let Some(ref mp) = tmeta.model_provider {
                if !mp.is_empty() {
                    model_provider = mp.clone();
                }
            }
        }
        if cwd.is_empty() {
            if let Some(ref c) = tmeta.cwd {
                if !c.is_empty() {
                    cwd = c.clone();
                }
            }
        }
        if let Some(ref t) = tmeta.title {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                let first_line = trimmed.lines().next().unwrap_or("");
                raw_title = take_chars(first_line, 140).to_string();
            }
        }
        if agent_nickname.is_empty() {
            if let Some(ref an) = tmeta.agent_nickname {
                if !an.is_empty() {
                    agent_nickname = an.clone();
                }
            }
        }
        if agent_path.is_empty() {
            if let Some(ref ap) = tmeta.agent_path {
                if !ap.is_empty() {
                    agent_path = ap.clone();
                }
            }
        }
        let src_val = tmeta.source.as_ref().map(|s| Value::String(s.clone()));
        let (db_sub, db_parent, db_kind) = extract_subagent_lineage(
            &session_id,
            None,
            tmeta.thread_source.as_deref(),
            src_val.as_ref(),
            tmeta.attached_thread_parent_id.as_deref(),
        );
        if db_sub {
            is_subagent = true;
            if subagent_kind.is_empty() {
                subagent_kind = db_kind;
            }
            if let Some(p) = db_parent {
                if parent_session_id.is_none() {
                    parent_session_id = Some(format!("codex:{p}"));
                }
            }
        }
    }
    if models.is_empty() && !model_provider.is_empty() {
        models.inc(&format!("{model_provider}-codex"));
    }
    if is_subagent && raw_title.is_empty() && (!agent_nickname.is_empty() || !agent_path.is_empty())
    {
        let mut parts = Vec::new();
        if !agent_nickname.is_empty() {
            parts.push(format!("[{agent_nickname}]"));
        }
        if !agent_path.is_empty() {
            parts.push(agent_path.clone());
        }
        let joined = parts.join(" ");
        raw_title = take_chars(joined.trim(), 140).to_string();
    }

    let mut extra_meta = Map::new();
    if !subagent_kind.is_empty() {
        extra_meta.insert("subagent_kind".to_string(), Value::String(subagent_kind));
    }
    if !agent_nickname.is_empty() {
        extra_meta.insert("agent_nickname".to_string(), Value::String(agent_nickname));
    }
    if !agent_path.is_empty() {
        extra_meta.insert("agent_path".to_string(), Value::String(agent_path));
    }
    if reasoning_tok > 0 || !service_tier.is_empty() {
        let mut ub = Map::new();
        ub.insert("reasoning_tokens".to_string(), json!(reasoning_tok));
        if !service_tier.is_empty() {
            ub.insert("service_tier".to_string(), Value::String(service_tier));
        }
        extra_meta.insert("usage_breakdown".to_string(), Value::Object(ub));
    }
    if !harness_version.is_empty() {
        extra_meta.insert(
            "harness_version".to_string(),
            Value::String(harness_version),
        );
    }
    if !native_system_prompt.is_empty() {
        extra_meta.insert(
            "native_system_prompt".to_string(),
            Value::String(native_system_prompt),
        );
    }
    if !turn_metrics.is_empty() {
        extra_meta.insert("turn_metrics".to_string(), Value::Array(turn_metrics));
    }

    let captured_list: Vec<Value> = captured_tools_order
        .into_iter()
        .filter_map(|k| captured_tools.remove(&k))
        .collect();

    finalize_session(
        FinalizeInput {
            agent: "codex",
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id,
            is_subagent,
            raw_cwd: &cwd,
            raw_title: &raw_title,
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: in_tok,
            output_tokens: out_tok,
            cache_read_tokens: cr_tok,
            cache_write_tokens: 0,
            captured_tools: captured_list,
            extra_metadata: extra_meta,
        },
        config,
    )
    .into_iter()
    .collect()
}
