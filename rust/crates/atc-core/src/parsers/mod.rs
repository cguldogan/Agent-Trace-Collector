//! Common session model, post-parse normalization, tool pairing, schema synthesis,
//! and SFT-safe privacy firewall integration for all 19 coding-agent parsers.

pub mod antigravity;
pub mod claude_code;
pub mod cline;
pub mod codex;
pub mod copilot;
pub mod crush;
pub mod gemini_cli;
pub mod goose;
pub mod hermes;
pub mod kilo;
pub mod kimi_code;
pub mod mistral_vibe;
pub mod omp;
pub mod openclaw;
pub mod opencode;
pub mod openhands;
pub mod pi;
pub mod qwen_code;
pub mod tool_catalog;
pub mod zcode;

pub use opencode::SqliteIncrementalFilter;

use crate::curation::derive_outcome_and_verdict;
use crate::media::{extract_media_from_messages, MAX_MEDIA_BYTES_DEFAULT};
use crate::privacy::{SessionPrivacyFirewall, WORKSPACE};
use crate::tech_tags::detect_tech_tags;
use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, TimeZone, Timelike, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::ser::{Formatter, Serializer};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::UNIX_EPOCH;
use tool_catalog::get_known_harness_tools;

pub const ARCHIVE_TOOL_OUTPUT_MAX_CHARS: usize = 65536;

static IMPORTANT_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(?:\berror\b|\bfail(?:ed|ure)?\b|\bexception\b|\btraceback\b|\bwarning\b|\bFile "|exit code)"#,
    )
    .expect("important line re")
});

/// Runtime configuration passed from Python/CLI into Rust parsers.
#[derive(Debug, Clone, Default)]
pub struct ParseConfig {
    pub host_home: Option<String>,
    pub host_user: Option<String>,
    pub salt: Option<String>,
    pub ignore_projects: Option<String>,
    pub media_enabled: bool,
    pub media_root: Option<PathBuf>,
}

/// Insertion-order-preserving frequency counter (mirrors Python `collections.Counter`).
#[derive(Debug, Clone, Default)]
pub struct OrderedCounter {
    order: Vec<String>,
    counts: HashMap<String, usize>,
}

impl OrderedCounter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn inc(&mut self, key: &str) {
        if key.is_empty() {
            return;
        }
        if let Some(c) = self.counts.get_mut(key) {
            *c += 1;
        } else {
            self.order.push(key.to_string());
            self.counts.insert(key.to_string(), 1);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    pub fn sorted_filtered(&self) -> Vec<String> {
        let mut items: Vec<(String, usize)> = self
            .order
            .iter()
            .filter_map(|k| {
                if k.is_empty() || k == "<synthetic>" {
                    None
                } else {
                    Some((k.clone(), self.counts[k]))
                }
            })
            .collect();
        // Rust's slice::sort_by_key is stable, matching Python's Timsort on ties.
        items.sort_by_key(|a| std::cmp::Reverse(a.1));
        items.into_iter().map(|(k, _)| k).collect()
    }
}

/// Normalized trajectory session matching Python `src.parsers.NormalizedSession`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizedSession {
    pub id: String,
    pub agent: String,
    pub raw_session_id: String,
    pub source_key: String,
    pub parent_session_id: Option<String>,
    pub is_subagent: bool,
    pub project: String,
    pub cwd: String,
    pub title: String,
    pub primary_model: String,
    pub models_used: Vec<String>,
    pub started_at: Option<String>,
    pub updated_at: Option<String>,
    pub message_count: usize,
    pub user_turn_count: usize,
    pub assistant_turn_count: usize,
    pub tool_call_count: usize,
    pub tool_success_count: usize,
    pub tool_error_count: usize,
    pub has_thinking: bool,
    pub has_verification: bool,
    pub outcome: String,
    pub heuristic_score: i32,
    pub signals: Vec<String>,
    pub privacy_quarantine: bool,
    pub privacy_risk: String,
    pub judge: Value,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub estimated_sft_tokens: usize,
    pub tools_used: Vec<String>,
    pub tool_definitions: Vec<Value>,
    pub tech_tags: Option<Vec<String>>,
    pub messages: Vec<Value>,
    pub metadata: Map<String, Value>,
}

/// Guard that cleans up a temporary WAL snapshot directory when dropped.
pub(crate) struct SqliteTempGuard(PathBuf);

impl Drop for SqliteTempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Open a SQLite database strictly read-only and WAL-safe (works on `:ro` Docker bind mounts).
///
/// If a non-empty `-wal` sidecar exists alongside `db_path`, snapshots the DB + `-wal` + optional
/// `-shm` into an isolated temp directory so SQLite can replay WAL frames without writing to the
/// source directory. Otherwise opens directly with `file:...?mode=ro&immutable=1`.
/// Installs a SQLite authorizer restricting reads strictly to `readable_tables` and `PRAGMA table_info`.
pub(crate) fn open_sqlite_readonly_safe(
    db_path: &Path,
    temp_prefix: &str,
    readable_tables: &'static [&'static str],
) -> Result<(rusqlite::Connection, Option<SqliteTempGuard>), rusqlite::Error> {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
    use rusqlite::{Connection, OpenFlags};

    let install_auth = |con: &Connection| {
        con.authorizer(Some(move |ctx: AuthContext<'_>| match ctx.action {
            AuthAction::Select | AuthAction::Function { .. } => Authorization::Allow,
            AuthAction::Read { table_name, .. } => {
                if readable_tables.contains(&table_name) {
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
    };

    let db_str = db_path.to_string_lossy().into_owned();
    let wal_path = PathBuf::from(format!("{db_str}-wal"));
    let has_wal = wal_path.is_file() && fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0) > 0;
    if has_wal {
        let tmpdir = codex::make_unique_temp_dir(temp_prefix)
            .map_err(|_| rusqlite::Error::InvalidPath(db_path.to_path_buf()))?;
        let guard = SqliteTempGuard(tmpdir.clone());
        let fname = db_path
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("db.sqlite"));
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
        install_auth(&con);
        return Ok((con, Some(guard)));
    }
    let uri = format!(
        "file:{}?mode=ro&immutable=1",
        codex::sqlite_uri_encode_path(&db_str)
    );
    let con = Connection::open_with_flags(
        uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )?;
    install_auth(&con);
    Ok((con, None))
}

pub(crate) fn sqlite_val_to_json(v: rusqlite::types::Value) -> Value {
    match v {
        rusqlite::types::Value::Null => Value::Null,
        rusqlite::types::Value::Integer(i) => json!(i),
        rusqlite::types::Value::Real(f) => json!(f),
        rusqlite::types::Value::Text(s) => Value::String(s),
        rusqlite::types::Value::Blob(b) => Value::String(String::from_utf8_lossy(&b).into_owned()),
    }
}

pub(crate) fn sqlite_list_tables(con: &rusqlite::Connection) -> HashSet<String> {
    let mut tables = HashSet::new();
    if let Ok(mut stmt) = con.prepare("SELECT name FROM sqlite_master WHERE type='table'") {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
            for r in rows.flatten() {
                tables.insert(r);
            }
        }
    }
    tables
}

pub(crate) fn sqlite_table_columns(con: &rusqlite::Connection, table: &str) -> HashSet<String> {
    let mut cols = HashSet::new();
    if let Ok(mut stmt) = con.prepare(&format!("PRAGMA table_info({table})")) {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
            for r in rows.flatten() {
                cols.insert(r);
            }
        }
    }
    cols
}

/// Python-compatible `json.dumps(..., ensure_ascii=False)` formatter (`", "` and `": "`).
struct PyJsonFormatter;

impl Formatter for PyJsonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

pub(crate) fn to_py_json_string(value: &Value) -> String {
    let mut buf = Vec::new();
    let mut ser = Serializer::with_formatter(&mut buf, PyJsonFormatter);
    if value.serialize(&mut ser).is_ok() {
        String::from_utf8(buf).unwrap_or_else(|_| "{}".to_string())
    } else {
        "{}".to_string()
    }
}

fn sort_value_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), sort_value_keys(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_value_keys).collect()),
        other => other.clone(),
    }
}

pub(crate) fn to_py_json_string_sorted(value: &Value) -> String {
    to_py_json_string(&sort_value_keys(value))
}

pub(crate) fn take_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn format_py_isoformat<Tz: TimeZone>(dt: &DateTime<Tz>, offset_secs: i32) -> String {
    let naive = dt.naive_local();
    let base = naive.format("%Y-%m-%dT%H:%M:%S").to_string();
    let micros = naive.nanosecond() / 1_000;
    let frac = if micros > 0 {
        format!(".{micros:06}")
    } else {
        String::new()
    };
    let sign = if offset_secs < 0 { '-' } else { '+' };
    let abs_secs = offset_secs.abs();
    let hours = abs_secs / 3600;
    let mins = (abs_secs % 3600) / 60;
    let rem_secs = abs_secs % 60;
    if rem_secs != 0 {
        format!("{base}{frac}{sign}{hours:02}:{mins:02}:{rem_secs:02}")
    } else {
        format!("{base}{frac}{sign}{hours:02}:{mins:02}")
    }
}

/// Faithful port of Python `parse_iso_ts`.
pub fn parse_iso_ts(val: Option<&Value>) -> Option<String> {
    let val = val?;
    match val {
        Value::Null => None,
        Value::Bool(false) => None,
        Value::Bool(true) => {
            // Python `isinstance(True, int)` is True -> 1.0 -> 1970-01-01T00:00:01+00:00
            let dt = Utc.timestamp_opt(1, 0).single()?;
            Some(format_py_isoformat(&dt, 0))
        }
        Value::Number(n) => {
            let mut v = n.as_f64()?;
            if v == 0.0 || !v.is_finite() {
                return None;
            }
            if v > 1e11 {
                v /= 1000.0;
            }
            let total_micros = (v * 1_000_000.0).round() as i64;
            let secs = total_micros.div_euclid(1_000_000);
            let micros = total_micros.rem_euclid(1_000_000) as u32;
            let dt = Utc.timestamp_opt(secs, micros * 1_000).single()?;
            Some(format_py_isoformat(&dt, 0))
        }
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let normalized = if let Some(prefix) = trimmed.strip_suffix('Z') {
                format!("{prefix}+00:00")
            } else {
                trimmed.to_string()
            };
            if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized) {
                return Some(format_py_isoformat(&dt, dt.offset().local_minus_utc()));
            }
            // Handle space separator or offset without colon (`+0000`)
            let normalized_t = normalized.replacen(' ', "T", 1);
            if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized_t) {
                return Some(format_py_isoformat(&dt, dt.offset().local_minus_utc()));
            }
            if let Ok(dt) = DateTime::parse_from_str(&normalized_t, "%Y-%m-%dT%H:%M:%S%.f%z") {
                return Some(format_py_isoformat(&dt, dt.offset().local_minus_utc()));
            }
            if let Ok(dt) = DateTime::parse_from_str(&normalized_t, "%Y-%m-%dT%H:%M:%S%z") {
                return Some(format_py_isoformat(&dt, dt.offset().local_minus_utc()));
            }
            // Naive ISO datetime -> attach UTC
            if let Ok(ndt) = NaiveDateTime::parse_from_str(&normalized_t, "%Y-%m-%dT%H:%M:%S%.f") {
                let dt: DateTime<FixedOffset> =
                    FixedOffset::east_opt(0)?.from_utc_datetime(&ndt);
                return Some(format_py_isoformat(&dt, 0));
            }
            if let Ok(ndt) = NaiveDateTime::parse_from_str(&normalized_t, "%Y-%m-%dT%H:%M:%S") {
                let dt: DateTime<FixedOffset> =
                    FixedOffset::east_opt(0)?.from_utc_datetime(&ndt);
                return Some(format_py_isoformat(&dt, 0));
            }
            if let Ok(nd) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
                let ndt = nd.and_hms_opt(0, 0, 0)?;
                let dt: DateTime<FixedOffset> =
                    FixedOffset::east_opt(0)?.from_utc_datetime(&ndt);
                return Some(format_py_isoformat(&dt, 0));
            }
            None
        }
        _ => None,
    }
}

pub fn parse_iso_ts_str(s: Option<&str>) -> Option<String> {
    s.and_then(|v| parse_iso_ts(Some(&Value::String(v.to_string()))))
}

/// Single-pass recursive directory scan returning sorted `(path, mtime_ns, size_bytes)` tuples.
pub fn scandir_files_with_stat(
    root_dir: &Path,
    suffix: &str,
    exclude_basenames: &[&str],
) -> Vec<(String, u128, u64)> {
    if !root_dir.is_dir() {
        return Vec::new();
    }
    let excl: HashSet<&str> = exclude_basenames.iter().copied().collect();
    let mut out: Vec<(String, u128, u64)> = Vec::new();
    let mut stack: Vec<PathBuf> = vec![root_dir.to_path_buf()];

    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry_res in rd {
            let Ok(entry) = entry_res else {
                continue;
            };
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !suffix.is_empty() && !name_str.ends_with(suffix) {
                continue;
            }
            if !excl.is_empty() && excl.contains(name_str) {
                continue;
            }
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            out.push((path.to_string_lossy().into_owned(), mtime_ns, meta.len()));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

pub fn project_label_from_cwd(cwd: &str, host_home: Option<&str>) -> String {
    if cwd.is_empty() {
        return String::new();
    }
    let clean = cwd.trim_end_matches('/');
    let env_home = std::env::var("HOST_HOME").ok();
    let home = host_home
        .or(env_home.as_deref())
        .unwrap_or("")
        .trim_end_matches('/');
    if !home.is_empty() {
        if let Some(rel) = clean
            .strip_prefix(home)
            .and_then(|r| r.strip_prefix('/'))
        {
            let parts: Vec<&str> = rel.split('/').filter(|p| !p.is_empty()).collect();
            if parts.len() >= 2
                && matches!(
                    parts[0],
                    "src" | "projects" | "repos" | "work" | "code" | "dev"
                )
            {
                let end = parts.len().min(3);
                return parts[1..end].join("/");
            }
            return parts.last().copied().unwrap_or("home").to_string();
        }
    }
    let base = clean.rsplit('/').next().unwrap_or("");
    if base.is_empty() {
        "workspace".to_string()
    } else {
        base.to_string()
    }
}

pub fn should_ignore_project(cwd: &str, project: &str, ignore_projects: Option<&str>) -> bool {
    let env_val = std::env::var("TRACE_IGNORE_PROJECTS").ok();
    let raw = ignore_projects
        .or(env_val.as_deref())
        .unwrap_or("")
        .trim();
    if raw.is_empty() {
        return false;
    }
    let hay = format!("{cwd} {project}").to_ascii_lowercase();
    raw.split(',')
        .map(|p| p.trim().to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .any(|pat| hay.contains(&pat))
}

/// Faithful port of `smart_truncate` from `src/sft_pipeline.py`.
pub fn smart_truncate(text: &str, budget: usize) -> String {
    let orig_len = text.chars().count();
    if orig_len <= budget {
        return text.to_string();
    }
    let head_len = (budget as f64 * 0.35) as usize;
    let tail_len = (budget as f64 * 0.25) as usize;
    let mid_budget = budget.saturating_sub(head_len + tail_len + 120);

    let head_byte = text
        .char_indices()
        .nth(head_len)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let tail_start_char = orig_len.saturating_sub(tail_len);
    let tail_byte = if tail_len > 0 {
        text.char_indices()
            .nth(tail_start_char)
            .map(|(i, _)| i)
            .unwrap_or(text.len())
    } else {
        text.len()
    };

    let head = &text[..head_byte];
    let tail = if tail_len > 0 {
        &text[tail_byte..]
    } else {
        ""
    };
    let middle = if head_byte <= tail_byte {
        &text[head_byte..tail_byte]
    } else {
        ""
    };

    let mut picked: Vec<String> = Vec::new();
    let mut used: usize = 0;
    if mid_budget > 0 && !middle.is_empty() {
        let mut seen_line_starts: HashSet<usize> = HashSet::new();
        for m in IMPORTANT_LINE_RE.find_iter(middle) {
            let ls = match middle[..m.start()].rfind('\n') {
                Some(pos) => pos + 1,
                None => 0,
            };
            if !seen_line_starts.insert(ls) {
                continue;
            }
            let le = match middle[m.end()..].find('\n') {
                Some(rel) => m.end() + rel,
                None => middle.len(),
            };
            let mut line = &middle[ls..le];
            if let Some(stripped) = line.strip_suffix('\r') {
                line = stripped;
            }
            let s = take_chars(line, 240);
            let s_len = s.chars().count();
            if used + s_len + 1 > mid_budget {
                break;
            }
            picked.push(s.to_string());
            used += s_len + 1;
        }
    }

    let mid_section = if picked.is_empty() {
        "\n".to_string()
    } else {
        format!("\n{}\n", picked.join("\n"))
    };
    let marker = format!("\n[Truncated from {orig_len} to ~{budget} chars]\n");
    let mut result = String::with_capacity(head.len() + marker.len() + mid_section.len() + tail.len());
    result.push_str(head);
    result.push_str(&marker);
    result.push_str(&mid_section);
    result.push_str(tail);
    take_chars(&result, budget + 80).to_string()
}

fn value_as_py_str_or_empty(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => to_py_json_string(other),
    }
}

fn value_as_py_truthy_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Number(n)) => {
            if n.as_i64() == Some(0) || n.as_f64() == Some(0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(m)) if m.is_empty() => String::new(),
        Some(other) => to_py_json_string(other),
    }
}

/// Faithful port of `normalize_call_result_pairing` from `src/sft_pipeline.py`.
pub fn normalize_call_result_pairing(messages: &[Value]) -> (Vec<Value>, HashMap<String, String>) {
    let mut cleaned: Vec<Value> = Vec::with_capacity(messages.len());
    let mut outcomes: HashMap<String, String> = HashMap::new();

    let mut tool_by_id: HashMap<String, &Value> = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let cid = value_as_py_truthy_str(m.get("tool_call_id"));
            if !cid.is_empty() {
                tool_by_id.entry(cid).or_insert(m);
            }
        }
    }

    let mut emitted_results: HashSet<String> = HashSet::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" {
            continue;
        }
        let tcs_opt = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty());

        if let (true, Some(tcs)) = (role == "assistant", tcs_opt) {
            let mut valid_calls: Vec<Value> = Vec::new();
            let mut paired_tools: Vec<Value> = Vec::new();

            for (idx, tc) in tcs.iter().enumerate() {
                let fn_obj = tc.get("function").and_then(|v| v.as_object());
                let name = fn_obj
                    .and_then(|f| f.get("name"))
                    .map(|v| value_as_py_truthy_str(Some(v)))
                    .unwrap_or_default();
                let name_trimmed = name.trim();
                if name_trimmed.is_empty() {
                    continue;
                }
                let orig_cid = value_as_py_truthy_str(tc.get("id"));
                let mut cid = if orig_cid.is_empty() {
                    format!("call_{}_{idx}", outcomes.len())
                } else {
                    orig_cid.clone()
                };
                if emitted_results.contains(&cid) {
                    cid = format!("{cid}_{idx}");
                }

                let default_args = Value::String("{}".to_string());
                let raw_args = fn_obj
                    .and_then(|f| f.get("arguments"))
                    .unwrap_or(&default_args);
                let args_str = match raw_args {
                    Value::Object(_) => to_py_json_string(raw_args),
                    Value::String(s) => match serde_json::from_str::<Value>(s) {
                        Ok(parsed @ Value::Object(_)) => to_py_json_string(&parsed),
                        Ok(parsed) => to_py_json_string(&json!({"value": parsed})),
                        Err(_) => to_py_json_string(&json!({"__unparseable_arguments__": s})),
                    },
                    _ => "{}".to_string(),
                };

                let Some(tmsg) = tool_by_id.get(&orig_cid) else {
                    continue;
                };

                valid_calls.push(json!({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name_trimmed, "arguments": args_str},
                }));
                let is_err = tmsg
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                outcomes.insert(
                    cid.clone(),
                    if is_err {
                        "error".to_string()
                    } else {
                        "completed".to_string()
                    },
                );
                let tool_content = value_as_py_str_or_empty(tmsg.get("content"));
                paired_tools.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": tool_content,
                }));
                emitted_results.insert(cid);
            }

            let mut am = m.clone();
            if !valid_calls.is_empty() {
                if let Some(obj) = am.as_object_mut() {
                    obj.insert("tool_calls".to_string(), Value::Array(valid_calls));
                }
                cleaned.push(am);
                cleaned.extend(paired_tools);
            } else {
                if let Some(obj) = am.as_object_mut() {
                    obj.remove("tool_calls");
                }
                let content_ok = !value_as_py_truthy_str(am.get("content")).trim().is_empty();
                let rc_ok = !value_as_py_truthy_str(am.get("reasoning_content"))
                    .trim()
                    .is_empty();
                if content_ok || rc_ok {
                    cleaned.push(am);
                }
            }
        } else if matches!(role, "system" | "user" | "assistant") {
            let content = value_as_py_truthy_str(m.get("content"));
            let rc_ok = role == "assistant"
                && !value_as_py_truthy_str(m.get("reasoning_content"))
                    .trim()
                    .is_empty();
            if !content.trim().is_empty() || rc_ok {
                let mut mc = m.clone();
                if let Some(obj) = mc.as_object_mut() {
                    obj.insert("content".to_string(), Value::String(content));
                }
                cleaned.push(mc);
            }
        }
    }

    (cleaned, outcomes)
}

fn infer_json_type(val: &Value) -> Value {
    match val {
        Value::Bool(_) => json!({"type": "boolean"}),
        Value::Number(n) => {
            if n.as_i64().is_some() || n.as_u64().is_some() {
                json!({"type": "integer"})
            } else {
                json!({"type": "number"})
            }
        }
        Value::Array(_) => json!({"type": "array"}),
        Value::Object(_) => json!({"type": "object"}),
        _ => json!({"type": "string"}),
    }
}

/// Faithful port of `synthesize_tool_schemas` (native mode) from `src/sft_pipeline.py`.
pub fn synthesize_tool_schemas(
    messages: &[Value],
    existing_definitions: &[Value],
) -> Vec<Value> {
    let mut catalog: HashMap<String, Value> = HashMap::new();
    for item in existing_definitions {
        let Some(item_obj) = item.as_object() else {
            continue;
        };
        let fn_obj = if item_obj.get("type").and_then(|v| v.as_str()) == Some("function") {
            item_obj.get("function").and_then(|v| v.as_object())
        } else {
            Some(item_obj)
        };
        let Some(fn_map) = fn_obj else {
            continue;
        };
        let Some(name) = fn_map.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        if name.is_empty() || catalog.contains_key(name) {
            continue;
        }
        let params = match fn_map.get("parameters") {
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
        let desc = fn_map
            .get("description")
            .map(|v| value_as_py_truthy_str(Some(v)))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Execute {name} tool."));
        catalog.insert(
            name.to_string(),
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                }
            }),
        );
    }

    let mut used_order: Vec<String> = Vec::new();
    let mut used_set: HashSet<String> = HashSet::new();
    let mut observed_props: HashMap<String, Map<String, Value>> = HashMap::new();

    for msg in messages {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) else {
                continue;
            };
            let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            if used_set.insert(name.to_string()) {
                used_order.push(name.to_string());
            }
            let raw_args = fn_obj
                .get("arguments")
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            if let Ok(Value::Object(args_map)) = serde_json::from_str::<Value>(raw_args) {
                let props = observed_props.entry(name.to_string()).or_default();
                for (k, v) in &args_map {
                    if !props.contains_key(k) {
                        props.insert(k.clone(), infer_json_type(v));
                    }
                }
            }
        }
    }

    let mut emitted: Vec<Value> = Vec::with_capacity(used_order.len());
    for name in used_order {
        if let Some(def) = catalog.get(&name) {
            emitted.push(def.clone());
        } else {
            let props = observed_props.remove(&name).unwrap_or_default();
            emitted.push(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": format!("Invoke {name}."),
                    "parameters": {
                        "type": "object",
                        "properties": Value::Object(props),
                    }
                }
            }));
        }
    }
    emitted
}

pub fn fast_msgs_chars(messages: &[Value]) -> usize {
    let mut total = 0usize;
    for m in messages {
        let role = value_as_py_truthy_str(m.get("role"));
        total += 36 + role.chars().count();
        if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
            total += c.chars().count();
        }
        if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
            total += rc.chars().count();
        }
        if let Some(tcid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
            total += tcid.chars().count() + 18;
        }
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            if !tcs.is_empty() {
                total += 20;
                for tc in tcs {
                    let id_len = value_as_py_truthy_str(tc.get("id")).chars().count();
                    let fn_obj = tc.get("function").and_then(|v| v.as_object());
                    let name_len = fn_obj
                        .and_then(|f| f.get("name"))
                        .map(|v| value_as_py_truthy_str(Some(v)).chars().count())
                        .unwrap_or(0);
                    total += 48 + id_len + name_len;
                    if let Some(args) = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .and_then(|v| v.as_str())
                    {
                        total += args.chars().count();
                    }
                }
            }
        }
    }
    total
}

/// Input bundle passed from each parser to `finalize_session`.
pub struct FinalizeInput<'a> {
    pub agent: &'a str,
    pub raw_session_id: &'a str,
    pub source_key: &'a str,
    pub raw_messages: Vec<Value>,
    pub parent_session_id: Option<String>,
    pub is_subagent: bool,
    pub raw_cwd: &'a str,
    pub raw_title: &'a str,
    pub models_counter: OrderedCounter,
    pub started_at: Option<Value>,
    pub updated_at: Option<Value>,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub captured_tools: Vec<Value>,
    pub extra_metadata: Map<String, Value>,
}

/// Faithful Rust port of `finalize_session` in `src/parsers/__init__.py`.
pub fn finalize_session(
    mut input: FinalizeInput<'_>,
    config: &ParseConfig,
) -> Option<NormalizedSession> {
    let project = project_label_from_cwd(input.raw_cwd, config.host_home.as_deref());
    if should_ignore_project(input.raw_cwd, &project, config.ignore_projects.as_deref()) {
        return None;
    }

    // 0. Optional multimodal media sidecar extraction
    let mut media_manifest_vals: Vec<Value> = Vec::new();
    if config.media_enabled {
        let default_root = std::env::var("EXPORTS_DIR")
            .map(|d| PathBuf::from(d).join("_media"))
            .unwrap_or_else(|_| PathBuf::from("/app/exports/_media"));
        let root = config.media_root.as_deref().unwrap_or(&default_root);
        let (updated, manifest) =
            extract_media_from_messages(&input.raw_messages, root, MAX_MEDIA_BYTES_DEFAULT);
        input.raw_messages = updated;
        for entry in manifest {
            if let Ok(v) = serde_json::to_value(entry) {
                media_manifest_vals.push(v);
            }
        }
    }

    // 1. Cap extreme multi-MB individual tool outputs before pairing/redaction
    for m in &mut input.raw_messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let truncated = m
                .get("content")
                .and_then(|v| v.as_str())
                .filter(|s| s.chars().count() > ARCHIVE_TOOL_OUTPUT_MAX_CHARS)
                .map(|s| smart_truncate(s, ARCHIVE_TOOL_OUTPUT_MAX_CHARS));
            if let Some(new_c) = truncated {
                if let Some(obj) = m.as_object_mut() {
                    obj.insert("content".to_string(), Value::String(new_c));
                }
            }
        }
    }

    // 2. Pair assistant tool_calls <-> tool results cleanly
    let (paired_messages, tool_outcomes) = normalize_call_result_pairing(&input.raw_messages);
    let user_turns = paired_messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .count();
    let assistant_turns = paired_messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        .count();
    if user_turns == 0 || assistant_turns == 0 {
        return None;
    }

    let full_id = format!("{}:{}", input.agent, input.raw_session_id);

    // 3. SFT-Safe Privacy Firewall
    let mut fw = SessionPrivacyFirewall::new(
        &full_id,
        if input.raw_cwd.is_empty() {
            None
        } else {
            Some(input.raw_cwd)
        },
        &[],
        config.host_home.as_deref(),
        config.host_user.as_deref(),
        config.salt.as_deref(),
    );
    let scrubbed_messages = fw.scrub_messages(&paired_messages);

    // Derive title from first user message if missing, then scrub title & project
    let mut title = input.raw_title.trim().to_string();
    if title.is_empty() {
        let first_user = scrubbed_messages
            .iter()
            .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
            .map(|m| value_as_py_truthy_str(m.get("content")))
            .unwrap_or_default();
        let first_line = first_user
            .lines()
            .map(|ln| ln.trim())
            .find(|ln| !ln.is_empty() && !ln.starts_with('<'))
            .unwrap_or("");
        title = take_chars(first_line, 140).to_string();
    }
    let scrubbed_title = fw.scrub_text(&title, false);
    let title_final = take_chars(&scrubbed_title, 160).to_string();
    let scrubbed_project = fw.scrub_text(&project, false);
    let safe_project = take_chars(&scrubbed_project, 120).to_string();

    // 4. Tool schemas
    let mut merged_tool_catalog = input.captured_tools;
    merged_tool_catalog.extend(get_known_harness_tools(input.agent));
    let tool_defs = synthesize_tool_schemas(&scrubbed_messages, &merged_tool_catalog);
    let tools_used: Vec<String> = tool_defs
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .collect();

    // Preserve scrubbed native system prompt
    let mut extra_meta = input.extra_metadata;
    if !media_manifest_vals.is_empty() {
        extra_meta.insert(
            "media_manifest".to_string(),
            Value::Array(media_manifest_vals),
        );
    }
    let raw_sys_parts: Vec<String> = scrubbed_messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"))
        .map(|m| value_as_py_truthy_str(m.get("content")).trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let existing_nsp = extra_meta
        .get("native_system_prompt")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if !raw_sys_parts.is_empty() && existing_nsp.is_none() {
        let joined = raw_sys_parts.join("\n\n");
        extra_meta.insert(
            "native_system_prompt".to_string(),
            Value::String(take_chars(&joined, 24000).to_string()),
        );
    } else if let Some(nsp) = existing_nsp {
        let scrubbed_nsp = fw.scrub_text(&nsp, false);
        extra_meta.insert(
            "native_system_prompt".to_string(),
            Value::String(take_chars(&scrubbed_nsp, 24000).to_string()),
        );
    }

    // 5. Quality scoring, verification detection & trajectory signals
    let turn_metrics_vec: Option<Vec<Value>> = extra_meta
        .get("turn_metrics")
        .and_then(|v| v.as_array())
        .cloned();
    let (outcome, verif_info, mut verdict) = derive_outcome_and_verdict(
        &scrubbed_messages,
        &tool_outcomes,
        Some(&tool_defs),
        turn_metrics_vec.as_deref(),
    );
    let sig_info = verdict
        .as_object_mut()
        .and_then(|m| m.remove("_signals_detail"));

    let signals_list: Vec<String> = sig_info
        .as_ref()
        .and_then(|s| s.get("flags"))
        .or_else(|| verdict.get("signals"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    if let Some(corr) = sig_info
        .as_ref()
        .and_then(|s| s.get("corrected_turns"))
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
    {
        extra_meta.insert("corrected_turns".to_string(), Value::Array(corr.clone()));
    }

    let has_redacted = extra_meta
        .get("has_redacted_thinking")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_thinking = has_redacted
        || scrubbed_messages.iter().any(|m| {
            m.get("role").and_then(|v| v.as_str()) == Some("assistant")
                && !value_as_py_truthy_str(m.get("reasoning_content"))
                    .trim()
                    .is_empty()
        });

    let ordered_models = input.models_counter.sorted_filtered();
    let primary_model = ordered_models
        .first()
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());

    let est_tokens = fast_msgs_chars(&scrubbed_messages) / 4;
    let audit_val = fw.audit.to_json();
    let privacy_quarantine = audit_val
        .get("privacy_quarantine")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let privacy_risk = audit_val
        .get("privacy_risk")
        .and_then(|v| v.as_str())
        .unwrap_or("clean")
        .to_string();

    let effective_title = if title_final.is_empty() {
        format!(
            "{} session {}",
            input.agent,
            take_chars(input.raw_session_id, 8)
        )
    } else {
        title_final
    };
    let safe_cwd = if input.raw_cwd.is_empty() {
        ""
    } else {
        WORKSPACE
    };

    let computed_tech_tags = Some(detect_tech_tags(
        &scrubbed_messages,
        &safe_project,
        &effective_title,
        safe_cwd,
        "",
    ));

    let mut meta = extra_meta;
    meta.insert("verification".to_string(), verif_info.clone());
    meta.insert("privacy".to_string(), audit_val);
    if let Some(si) = sig_info {
        meta.insert("signals_detail".to_string(), si);
    }

    let now_iso = format_py_isoformat(&Utc::now(), 0);
    let start_iso = parse_iso_ts(input.started_at.as_ref()).unwrap_or(now_iso);
    let end_iso = parse_iso_ts(input.updated_at.as_ref()).unwrap_or_else(|| start_iso.clone());

    let tool_success_count = tool_outcomes
        .values()
        .filter(|v| v.as_str() == "completed")
        .count();
    let tool_error_count = tool_outcomes
        .values()
        .filter(|v| v.as_str() == "error")
        .count();
    let heuristic_score = verdict
        .get("score")
        .and_then(|v| v.as_i64())
        .unwrap_or(3) as i32;
    let has_verification = verif_info
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Some(NormalizedSession {
        id: full_id,
        agent: input.agent.to_string(),
        raw_session_id: input.raw_session_id.to_string(),
        source_key: input.source_key.to_string(),
        parent_session_id: input.parent_session_id,
        is_subagent: input.is_subagent,
        project: safe_project,
        cwd: safe_cwd.to_string(),
        title: effective_title,
        primary_model,
        models_used: ordered_models,
        started_at: Some(start_iso),
        updated_at: Some(end_iso),
        message_count: scrubbed_messages.len(),
        user_turn_count: user_turns,
        assistant_turn_count: assistant_turns,
        tool_call_count: tool_outcomes.len(),
        tool_success_count,
        tool_error_count,
        has_thinking,
        has_verification,
        outcome,
        heuristic_score,
        signals: signals_list,
        privacy_quarantine,
        privacy_risk,
        judge: verdict,
        input_tokens: input.input_tokens,
        output_tokens: input.output_tokens,
        cache_read_tokens: input.cache_read_tokens,
        cache_write_tokens: input.cache_write_tokens,
        estimated_sft_tokens: est_tokens,
        tools_used,
        tool_definitions: tool_defs,
        tech_tags: computed_tech_tags,
        messages: scrubbed_messages,
        metadata: meta,
    })
}
