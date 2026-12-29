//! Dedicated 24/7 Async Background Trace Collector Worker (`atc worker`).
//!
//! 100% behavioral parity with `src/worker.py`:
//! - Advisory-locked single-instance daemon (`pg_try_advisory_lock(8430001)`)
//! - Parallel agent scans across all 7 harnesses (`claude-code`, `codex`, `opencode`, `kilo`,
//!   `antigravity`, `omp`, `copilot-cli`) inside `tokio::task::spawn_blocking` bounded by
//!   `WORKER_CONCURRENCY` (default 3)
//! - Incremental mtime/size skip + OpenCode/Kilo session watermark incremental parsing
//! - Never-delete tombstone sweep with empty-mount safety guard
//! - Optional `corpus-results.jsonl` ground-truth build/test sync (`CORPUS_RESULTS_FILE`)
//! - Quarantined session auto-scrubbing & promotion (`run_auto_scrub_quarantined`)
//! - 2-pass LLM Judge queue with `JUDGE_SETTLE_SEC=600`, pre-flight circuit breaker, lazy message
//!   loading, SHA-256 clean-chunk memoization, live chunk progress heartbeats, and mid-run skip
//! - 1-shot LLM tech-stack verification pass (`run_tech_tag_verification`)
//! - Real-time PostgreSQL `LISTEN trace_scan_wake` listener (SCRAM-SHA-256 / cleartext / trust)
//!   plus DB fallback wake checks and quiet 60s idle heartbeats
//! - Dirty-tracked periodic streaming `.jsonl.gz` backups (`BACKUP_MIN_INTERVAL_SEC=14400`)
//!   with SIGTERM/SIGINT graceful flush

use crate::judge::{
    take_chars, JudgeClient, JudgeSessionRequest, TechVerifyRequest,
};
use atc_core::parsers::antigravity::parse_antigravity_file;
use atc_core::parsers::claude_code::parse_claude_file;
use atc_core::parsers::cline::parse_cline_task_file;
use atc_core::parsers::codex::parse_codex_file;
use atc_core::parsers::copilot::parse_copilot_file;
use atc_core::parsers::crush::{parse_crush_db, CRUSH_DB};
use atc_core::parsers::gemini_cli::parse_gemini_cli_file;
use atc_core::parsers::goose::{parse_goose_db, parse_goose_file, GOOSE_DB};
use atc_core::parsers::hermes::{parse_hermes_db, parse_hermes_file, HERMES_DB};
use atc_core::parsers::kilo::{parse_kilo_db, KILO_DB};
use atc_core::parsers::kimi_code::parse_kimi_file;
use atc_core::parsers::mistral_vibe::parse_vibe_file;
use atc_core::parsers::omp::parse_omp_file;
use atc_core::parsers::openclaw::parse_openclaw_file;
use atc_core::parsers::opencode::{parse_opencode_db, SqliteIncrementalFilter};
use atc_core::parsers::openhands::parse_openhands_path;
use atc_core::parsers::pi::parse_pi_file;
use atc_core::parsers::qwen_code::parse_qwen_file;
use atc_core::parsers::zcode::{parse_zcode_db, ZCODE_DB};
use atc_core::parsers::{scandir_files_with_stat, NormalizedSession, ParseConfig};
use atc_db::{HeartbeatUpdate, ParamBuilder, PostgresTraceStore};
use chrono::{Duration as ChronoDuration, Utc};
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, Mutex, Semaphore};
use tracing::{error, info, warn};

pub const WORKER_ADVISORY_LOCK_ID: i64 = 8_430_001;
pub const DEFAULT_SCAN_INTERVAL_SEC: i32 = 3600;
pub const DEFAULT_JUDGE_SETTLE_SEC: i32 = 600;
pub const DEFAULT_BACKUP_MIN_INTERVAL_SEC: u64 = 14_400;
pub const DEFAULT_WORKER_CONCURRENCY: usize = 3;

pub const FILE_AGENTS: &[&str] = &[
    "claude-code",
    "codex",
    "omp",
    "pi",
    "antigravity",
    "copilot-cli",
    "hermes",
    "cline",
    "gemini-cli",
    "goose",
    "kimi-code",
    "qwen-code",
    "mistral-vibe",
    "openhands",
    "openclaw",
];

pub const SQLITE_AGENTS: &[(&str, &str)] = &[
    ("opencode", "opencode.db"),
    ("kilo", KILO_DB),
    ("hermes", HERMES_DB),
    ("zcode", ZCODE_DB),
    ("goose", GOOSE_DB),
    ("crush", CRUSH_DB),
];

pub const ALL_AGENTS: &[&str] = &[
    "claude-code",
    "codex",
    "opencode",
    "kilo",
    "antigravity",
    "omp",
    "copilot-cli",
    "hermes",
    "zcode",
    "cline",
    "pi",
    "gemini-cli",
    "goose",
    "crush",
    "kimi-code",
    "qwen-code",
    "mistral-vibe",
    "openhands",
    "openclaw",
];

static BACKUP_DIRTY: AtomicBool = AtomicBool::new(false);

pub fn is_archive_backup_dirty() -> bool {
    BACKUP_DIRTY.load(Ordering::SeqCst)
}

pub fn mark_archive_backup_dirty(dirty: bool) {
    BACKUP_DIRTY.store(dirty, Ordering::SeqCst);
}

/// Resolve the user's home directory from `HOST_HOME`, `HOME`, or `USERPROFILE`.
pub fn resolve_home_dir() -> PathBuf {
    for key in ["HOST_HOME", "HOME", "USERPROFILE"] {
        if let Ok(val) = env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    PathBuf::from(".")
}

/// Default local trace root directories across all 7 coding-agent harnesses.
pub fn default_trace_roots() -> HashMap<String, PathBuf> {
    let home = resolve_home_dir();
    let xdg_data = env::var("XDG_DATA_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".local").join("share"));

    let env_or = |key: &str, fallback: PathBuf| -> PathBuf {
        env::var(key)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or(fallback)
    };

    let mut roots = HashMap::new();
    roots.insert(
        "claude-code".to_string(),
        env_or("CLAUDE_DIR", home.join(".claude").join("projects")),
    );
    roots.insert("codex".to_string(), env_or("CODEX_DIR", home.join(".codex")));
    roots.insert(
        "opencode".to_string(),
        env_or("OPENCODE_DIR", home.join(".local").join("share").join("opencode")),
    );
    roots.insert("omp".to_string(), env_or("OMP_DIR", home.join(".omp")));
    roots.insert(
        "antigravity".to_string(),
        env_or(
            "ANTIGRAVITY_DIR",
            home.join(".gemini").join("antigravity-cli").join("brain"),
        ),
    );
    roots.insert(
        "copilot-cli".to_string(),
        env_or("COPILOT_DIR", home.join(".copilot")),
    );
    roots.insert("kilo".to_string(), env_or("KILO_DIR", xdg_data.join("kilo")));
    // Tier 1 & Tier 2 leaderboard harnesses
    roots.insert("hermes".to_string(), env_or("HERMES_DIR", home.join(".hermes")));
    roots.insert("zcode".to_string(), env_or("ZCODE_DIR", home.join(".zcode")));
    roots.insert("cline".to_string(), env_or("CLINE_DIR", home.join(".cline")));
    roots.insert("pi".to_string(), env_or("PI_DIR", home.join(".pi")));
    roots.insert(
        "gemini-cli".to_string(),
        env_or("GEMINI_CLI_DIR", home.join(".gemini").join("tmp")),
    );
    roots.insert(
        "goose".to_string(),
        env_or("GOOSE_DIR", xdg_data.join("goose")),
    );
    roots.insert(
        "crush".to_string(),
        env_or("CRUSH_DIR", xdg_data.join("crush")),
    );
    roots.insert("kimi-code".to_string(), env_or("KIMI_DIR", home.join(".kimi")));
    roots.insert("qwen-code".to_string(), env_or("QWEN_DIR", home.join(".qwen")));
    roots.insert("mistral-vibe".to_string(), env_or("VIBE_DIR", home.join(".vibe")));
    roots.insert(
        "openhands".to_string(),
        env_or("OPENHANDS_DIR", home.join(".openhands")),
    );
    roots.insert(
        "openclaw".to_string(),
        env_or("OPENCLAW_DIR", home.join(".openclaw")),
    );
    roots
}

/// Resolve all root directories for a file-based agent (supporting PATH-style multi-root lists
/// and automatically including Antigravity Desktop `~/.gemini/antigravity/brain` alongside CLI
/// and VS Code Cline globalStorage alongside `~/.cline`).
pub fn resolve_agent_roots(agent: &str, primary: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut push_spec = |spec: &std::ffi::OsStr| {
        for p in env::split_paths(spec) {
            if !p.as_os_str().is_empty() && seen.insert(p.clone()) {
                out.push(p);
            }
        }
    };

    push_spec(primary.as_os_str());

    if agent == "antigravity" {
        if let Ok(raw) = env::var("ANTIGRAVITY_DESKTOP_DIR") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                push_spec(std::ffi::OsStr::new(trimmed));
            }
        } else {
            let desktop_default = resolve_home_dir()
                .join(".gemini")
                .join("antigravity")
                .join("brain");
            if desktop_default.is_dir() && seen.insert(desktop_default.clone()) {
                out.push(desktop_default);
            }
        }
    } else if agent == "cline" {
        if let Ok(raw) = env::var("CLINE_VSCODE_DIR") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                push_spec(std::ffi::OsStr::new(trimmed));
            }
        } else {
            let home = resolve_home_dir();
            for cand in [
                home.join("Library")
                    .join("Application Support")
                    .join("Code")
                    .join("User")
                    .join("globalStorage")
                    .join("saoudrizwan.claude-dev")
                    .join("tasks"),
                home.join(".config")
                    .join("Code")
                    .join("User")
                    .join("globalStorage")
                    .join("saoudrizwan.claude-dev")
                    .join("tasks"),
            ] {
                if cand.is_dir() && seen.insert(cand.clone()) {
                    out.push(cand);
                }
            }
        }
    }

    out
}

/// Build [`ParseConfig`] from process environment matching `src/parsers/__init__.py`.
pub fn parse_config_from_env() -> ParseConfig {
    let home = resolve_home_dir();
    let host_home = home
        .to_string_lossy()
        .trim_end_matches('/')
        .to_string();
    let host_user = env::var("HOST_USER")
        .or_else(|_| env::var("USER"))
        .or_else(|_| env::var("USERNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty());
    let salt = env::var("REDACT_SALT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| Some("sft-surrogate-salt".to_string()));
    let ignore_projects = env::var("TRACE_IGNORE_PROJECTS")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let media_enabled = env::var("MEDIA_CAPTURE_ENABLED")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    let media_root = if media_enabled {
        let base = env::var("EXPORTS_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/app/exports"));
        Some(base.join("_media"))
    } else {
        None
    };

    ParseConfig {
        host_home: if host_home.is_empty() {
            None
        } else {
            Some(host_home)
        },
        host_user,
        salt,
        ignore_projects,
        media_enabled,
        media_root,
    }
}

/// Discover `(path, mtime_ns, size_bytes)` entries for any file-based agent harness.
pub fn discover_file_agent_entries(agent: &str, root: &Path) -> Vec<(String, i64, i64)> {
    if !root.is_dir() {
        return Vec::new();
    }
    match agent {
        "claude-code" => scandir_files_with_stat(root, ".jsonl", &[])
            .into_iter()
            .map(|(p, m, s)| (p, m as i64, s as i64))
            .collect(),
        "codex" => {
            let mut seen: HashMap<String, (String, i64, i64)> = HashMap::new();
            for sub in ["sessions", "archived_sessions"] {
                let sub_dir = root.join(sub);
                if sub_dir.is_dir() {
                    for (p, m, s) in scandir_files_with_stat(&sub_dir, ".jsonl", &[]) {
                        seen.insert(p.clone(), (p, m as i64, s as i64));
                    }
                }
            }
            let mut out: Vec<_> = seen.into_values().collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "omp" | "pi" => {
            let sessions_dir = root.join("agent").join("sessions");
            let search_root = if sessions_dir.is_dir() {
                sessions_dir
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".jsonl", &["changes.jsonl"])
                .into_iter()
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        "antigravity" => {
            let Ok(rd) = fs::read_dir(root) else {
                return Vec::new();
            };
            let mut conv_dirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .collect();
            conv_dirs.sort();
            let mut out = Vec::new();
            for conv in conv_dirs {
                let logs_dir = conv.join(".system_generated").join("logs");
                let full_p = logs_dir.join("transcript_full.jsonl");
                let compact_p = logs_dir.join("transcript.jsonl");
                let chosen = if full_p.is_file() {
                    Some(full_p)
                } else if compact_p.is_file() {
                    Some(compact_p)
                } else {
                    None
                };
                if let Some(p) = chosen {
                    if let Ok(meta) = fs::metadata(&p) {
                        let mtime_ns = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_nanos() as i64)
                            .unwrap_or(0);
                        out.push((
                            p.to_string_lossy().into_owned(),
                            mtime_ns,
                            meta.len() as i64,
                        ));
                    }
                }
            }
            out
        }
        "copilot-cli" => {
            let state_dir = root.join("session-state");
            let search_root = if state_dir.is_dir() {
                state_dir
            } else {
                root.to_path_buf()
            };
            let mut by_sid: HashMap<String, (String, i64, i64)> = HashMap::new();
            for (p, m, s) in scandir_files_with_stat(&search_root, ".jsonl", &[]) {
                let pb = Path::new(&p);
                let base = pb
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                let m_i64 = m as i64;
                let s_i64 = s as i64;
                if base == "events.jsonl" {
                    let sid = pb
                        .parent()
                        .and_then(|par| par.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_string();
                    by_sid.insert(sid, (p, m_i64, s_i64));
                } else {
                    let sid = pb
                        .file_stem()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_string();
                    let replace = match by_sid.get(&sid) {
                        None => true,
                        Some((_, _, prev_sz)) => s_i64 > *prev_sz,
                    };
                    if replace {
                        by_sid.insert(sid, (p, m_i64, s_i64));
                    }
                }
            }
            let mut out: Vec<_> = by_sid.into_values().collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "hermes" => {
            let sessions_dir = root.join("sessions");
            let search_root = if sessions_dir.is_dir() {
                sessions_dir
            } else {
                root.to_path_buf()
            };
            let mut out = Vec::new();
            for suffix in [".json", ".jsonl"] {
                for (p, m, s) in scandir_files_with_stat(&search_root, suffix, &["sessions.json"]) {
                    let base = Path::new(&p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("");
                    if base.starts_with("request_dump_") {
                        continue;
                    }
                    out.push((p, m as i64, s as i64));
                }
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "cline" => {
            let search_root = if root.join("data").join("tasks").is_dir() {
                root.join("data").join("tasks")
            } else if root.join("tasks").is_dir() {
                root.join("tasks")
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".json", &[])
                .into_iter()
                .filter(|(p, _, _)| {
                    Path::new(p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        == Some("api_conversation_history.json")
                })
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        "gemini-cli" => {
            let mut out = Vec::new();
            for suffix in [".json", ".jsonl"] {
                for (p, m, s) in scandir_files_with_stat(root, suffix, &[]) {
                    let pb = Path::new(&p);
                    let base = pb.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let in_chats = pb
                        .parent()
                        .and_then(|par| par.file_name())
                        .and_then(|n| n.to_str())
                        == Some("chats");
                    if in_chats || base.starts_with("session-") {
                        out.push((p, m as i64, s as i64));
                    }
                }
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "goose" => {
            let sessions_dir = root.join("sessions");
            let search_root = if sessions_dir.is_dir() {
                sessions_dir
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".jsonl", &[])
                .into_iter()
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        "kimi-code" => {
            let sessions_dir = root.join("sessions");
            let search_root = if sessions_dir.is_dir() {
                sessions_dir
            } else {
                root.to_path_buf()
            };
            let mut by_dir: HashMap<String, (String, i64, i64)> = HashMap::new();
            for (p, m, s) in scandir_files_with_stat(&search_root, ".jsonl", &[]) {
                let pb = Path::new(&p);
                let base = pb.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if base != "context.jsonl" && base != "wire.jsonl" {
                    continue;
                }
                let dir_key = pb
                    .parent()
                    .map(|d| d.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.clone());
                let replace = match by_dir.get(&dir_key) {
                    None => true,
                    Some((prev_p, _, _)) => {
                        base == "context.jsonl" && !prev_p.ends_with("context.jsonl")
                    }
                };
                if replace {
                    by_dir.insert(dir_key, (p, m as i64, s as i64));
                }
            }
            let mut out: Vec<_> = by_dir.into_values().collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "qwen-code" => {
            let proj_dir = root.join("projects");
            let search_root = if proj_dir.is_dir() {
                proj_dir
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".jsonl", &[])
                .into_iter()
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        "mistral-vibe" => {
            let sess_dir = root.join("logs").join("session");
            let search_root = if sess_dir.is_dir() {
                sess_dir
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".jsonl", &[])
                .into_iter()
                .filter(|(p, _, _)| {
                    Path::new(p).file_name().and_then(|n| n.to_str()) == Some("messages.jsonl")
                })
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        "openhands" => {
            let conv_root = if root.join("conversations").is_dir() {
                root.join("conversations")
            } else {
                root.to_path_buf()
            };
            let mut out = Vec::new();
            let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
            if let Ok(rd) = fs::read_dir(&conv_root) {
                for entry in rd.filter_map(|e| e.ok()) {
                    let p = entry.path();
                    if p.is_dir()
                        && (p.join("base_state.json").is_file() || p.join("events").is_dir())
                    {
                        let mut max_m = 0i64;
                        let mut total_s = 0i64;
                        for (fp, m, s) in scandir_files_with_stat(&p, ".json", &[]) {
                            let _ = fp;
                            max_m = max_m.max(m as i64);
                            total_s += s as i64;
                        }
                        if total_s > 0 {
                            seen_dirs.insert(p.clone());
                            out.push((p.to_string_lossy().into_owned(), max_m, total_s));
                        }
                    }
                }
            }
            for suffix in [".jsonl", ".json"] {
                for (p, m, s) in scandir_files_with_stat(&conv_root, suffix, &["base_state.json"]) {
                    let pb = Path::new(&p);
                    if seen_dirs.iter().any(|d| pb.starts_with(d)) {
                        continue;
                    }
                    let base = pb.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if suffix == ".jsonl" || base == "trajectory.json" {
                        out.push((p, m as i64, s as i64));
                    }
                }
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        }
        "openclaw" => {
            let agents_dir = root.join("agents");
            let search_root = if agents_dir.is_dir() {
                agents_dir
            } else {
                root.to_path_buf()
            };
            scandir_files_with_stat(&search_root, ".jsonl", &["changes.jsonl"])
                .into_iter()
                .map(|(p, m, s)| (p, m as i64, s as i64))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Resolve a SQLite database file inside `root` (checking standard nested subdirectories too)
/// and return `(db_path, combined_mtime_ns, combined_size_bytes)` across `<db>` and `<db>-wal`.
pub fn get_sqlite_signature(root: &Path, db_filename: &str) -> Option<(String, i64, i64)> {
    let candidates = [
        root.join(db_filename),
        root.join("db").join(db_filename),
        root.join("cli").join("db").join(db_filename),
        root.join("sessions").join(db_filename),
    ];
    let db_path = candidates.into_iter().find(|p| p.is_file())?;
    let db_str = db_path.to_string_lossy().into_owned();
    let mut mtime_ns = 0i64;
    let mut size_bytes = 0i64;
    for suffix in ["", "-wal"] {
        let candidate = format!("{db_str}{suffix}");
        if let Ok(meta) = fs::metadata(&candidate) {
            let mt = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0);
            mtime_ns = mtime_ns.max(mt);
            size_bytes += meta.len() as i64;
        }
    }
    Some((db_str, mtime_ns, size_bytes))
}

/// Parse one file-based agent trajectory file synchronously (call inside `spawn_blocking`).
pub fn parse_file_agent_path(
    agent: &str,
    path: &str,
    config: &ParseConfig,
) -> Vec<NormalizedSession> {
    match agent {
        "claude-code" => parse_claude_file(path, config),
        "codex" => parse_codex_file(path, config),
        "omp" => parse_omp_file(path, config),
        "pi" => parse_pi_file(path, config),
        "antigravity" => parse_antigravity_file(path, config),
        "copilot-cli" => parse_copilot_file(path, config),
        "hermes" => parse_hermes_file(path, config),
        "cline" => parse_cline_task_file(path, config),
        "gemini-cli" => parse_gemini_cli_file(path, config),
        "goose" => parse_goose_file(path, config),
        "kimi-code" => parse_kimi_file(path, config),
        "qwen-code" => parse_qwen_file(path, config),
        "mistral-vibe" => parse_vibe_file(path, config),
        "openhands" => parse_openhands_path(path, config),
        "openclaw" => parse_openclaw_file(path, config),
        _ => Vec::new(),
    }
}

/// Parse a SQLite-backed agent database synchronously (call inside `spawn_blocking`).
pub fn parse_sqlite_agent_db(
    agent: &str,
    root: &str,
    filter: &SqliteIncrementalFilter,
    config: &ParseConfig,
) -> Vec<NormalizedSession> {
    let root_p = Path::new(root);
    match agent {
        "opencode" => parse_opencode_db(root, "opencode.db", "opencode", filter, config),
        "kilo" => parse_kilo_db(root, filter, config),
        "hermes" => {
            if let Some((db_path, _, _)) = get_sqlite_signature(root_p, HERMES_DB) {
                parse_hermes_db(&db_path, config, Some(filter))
            } else {
                Vec::new()
            }
        }
        "zcode" => {
            if let Some((db_path, _, _)) = get_sqlite_signature(root_p, ZCODE_DB) {
                parse_zcode_db(&db_path, config, Some(filter))
            } else {
                Vec::new()
            }
        }
        "goose" => {
            if let Some((db_path, _, _)) = get_sqlite_signature(root_p, GOOSE_DB) {
                parse_goose_db(&db_path, config, Some(filter))
            } else {
                Vec::new()
            }
        }
        "crush" => {
            if let Some((db_path, _, _)) = get_sqlite_signature(root_p, CRUSH_DB) {
                parse_crush_db(&db_path, config, Some(filter))
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

/// Resolve the default rolling `.jsonl.gz` archive backup path.
pub fn default_backup_path() -> Option<PathBuf> {
    let exports_dir = match env::var("EXPORTS_DIR").ok().filter(|s| !s.trim().is_empty()) {
        Some(d) => PathBuf::from(d),
        None => {
            let container_dir = PathBuf::from("/app/exports");
            if container_dir.is_dir() {
                container_dir
            } else {
                return None;
            }
        }
    };
    Some(
        exports_dir
            .join("_archive_backup")
            .join("sessions-latest.jsonl.gz"),
    )
}

/// Empty-mount tombstone safety guard matching `src/worker.py`.
pub fn should_tombstone_missing(seen_count: usize, active_known_count: usize) -> bool {
    seen_count > 0 || active_known_count <= 2
}

/// Ask glibc to return freed heap arenas/pages to the OS after large scan/judge/backup bursts.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_process_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc hint with no pointer arguments.
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// No-op heap trim on non-glibc platforms (e.g., macOS / musl).
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_process_heap() {}

/// Write an atomic rolling `.jsonl.gz` snapshot honoring `BACKUP_MIN_INTERVAL_SEC` (default 14400s).
pub async fn maybe_run_archive_backup(
    store: &PostgresTraceStore,
    force: bool,
    dirty: bool,
    min_age_sec: Option<u64>,
    backup_path: Option<&Path>,
) -> usize {
    let bpath = match backup_path {
        Some(p) => p.to_path_buf(),
        None => match default_backup_path() {
            Some(p) => p,
            None => return 0,
        },
    };
    let eff_min_age = min_age_sec.unwrap_or_else(|| {
        env::var("BACKUP_MIN_INTERVAL_SEC")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_BACKUP_MIN_INTERVAL_SEC)
    });

    let file_exists = bpath.is_file();
    if !force {
        if !dirty && file_exists {
            return 0;
        }
        if file_exists {
            if let Ok(meta) = fs::metadata(&bpath) {
                if let Ok(mtime) = meta.modified() {
                    if let Ok(age) = SystemTime::now().duration_since(mtime) {
                        if age.as_secs() < eff_min_age {
                            if dirty {
                                mark_archive_backup_dirty(true);
                            }
                            return 0;
                        }
                    }
                }
            }
        }
    }

    let res = match store.export_backup_snapshot(&bpath, None).await {
        Ok(written) => {
            if written > 0 {
                mark_archive_backup_dirty(false);
                info!(
                    "archive backup snapshot updated: {} session(s) -> {}",
                    written,
                    bpath.display()
                );
            }
            written
        }
        Err(exc) => {
            warn!("archive backup snapshot failed: {exc}");
            0
        }
    };
    trim_process_heap();
    res
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct ScanCycleStats {
    pub files_ingested: usize,
    pub sessions_upserted: usize,
    pub files_rescued: usize,
    pub files_skipped: usize,
    pub elapsed_ms: i32,
    pub errors: usize,
}

/// Run one complete incremental scan & tombstone sweep across all 7 coding-agent harnesses.
pub async fn run_scan_cycle(
    store: &PostgresTraceStore,
    roots: Option<&HashMap<String, PathBuf>>,
    force: bool,
    dry_run: bool,
    concurrency: usize,
    run_backup: bool,
) -> Result<ScanCycleStats, String> {
    let t0 = Instant::now();
    let owned_roots = default_trace_roots();
    let roots = roots.unwrap_or(&owned_roots);
    let parse_cfg = Arc::new(parse_config_from_env());
    let default_iv = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(DEFAULT_SCAN_INTERVAL_SEC);
    let interval_sec = store
        .get_scan_interval(default_iv)
        .await
        .unwrap_or(default_iv);

    let mut total_files_ingested = 0usize;
    let mut total_sessions_upserted = 0usize;
    let mut total_files_rescued = 0usize;
    let mut total_files_skipped = 0usize;
    let mut errors: Vec<String> = Vec::new();

    let eff_conc = concurrency.max(1);

    // 1. File-based agents (claude-code, codex, omp, antigravity, copilot-cli)
    for &agent_name in FILE_AGENTS {
        let Some(primary_root) = roots.get(agent_name) else {
            continue;
        };
        let agent_roots: Vec<PathBuf> = resolve_agent_roots(agent_name, primary_root)
            .into_iter()
            .filter(|r| r.is_dir())
            .collect();
        if agent_roots.is_empty() {
            continue;
        }

        if !dry_run {
            let _ = store
                .upsert_worker_heartbeat(&HeartbeatUpdate {
                    scan_interval_sec: interval_sec,
                    mode: "scanning".to_string(),
                    current_agent: Some(agent_name.to_string()),
                    ..HeartbeatUpdate::default()
                })
                .await;
        }

        let known_sigs = store
            .load_source_signatures(Some(agent_name))
            .await
            .map_err(|e| format!("load_source_signatures({agent_name}) failed: {e}"))?;

        let mut discovered_entries: Vec<(String, i64, i64)> = Vec::new();
        let mut seen_keys: HashSet<String> = HashSet::new();
        let mut safe_seen_keys: HashSet<String> = HashSet::new();
        let mut any_root_tombstone_safe = false;

        for root_dir in &agent_roots {
            let root_clone = root_dir.clone();
            let ag_owned = agent_name.to_string();
            let root_entries = tokio::task::spawn_blocking(move || {
                discover_file_agent_entries(&ag_owned, &root_clone)
            })
            .await
            .map_err(|e| format!("discovery join error for {agent_name}: {e}"))?;

            let root_prefix = format!("{}/", root_dir.to_string_lossy().trim_end_matches('/'));
            let root_active_known: Vec<&String> = known_sigs
                .iter()
                .filter(|(k, v)| v.status == "active" && k.starts_with(&root_prefix))
                .map(|(k, _)| k)
                .collect();

            if should_tombstone_missing(root_entries.len(), root_active_known.len()) {
                any_root_tombstone_safe = true;
            } else {
                warn!(
                    "{agent_name}: mount {} returned 0 files while {} active sources exist; skipping tombstone sweep for this mount",
                    root_dir.display(),
                    root_active_known.len()
                );
                for k in root_active_known {
                    safe_seen_keys.insert(k.clone());
                }
            }

            for (path, mtime_ns, size_b) in root_entries {
                if seen_keys.insert(path.clone()) {
                    safe_seen_keys.insert(path.clone());
                    discovered_entries.push((path, mtime_ns, size_b));
                }
            }
        }

        // Preserve active SQLite DB source keys for hybrid SQLite+file agents (e.g. hermes, goose)
        // so file-agent tombstone sweeps never mark the companion SQLite DB as deleted.
        for &(sq_agent, db_filename) in SQLITE_AGENTS {
            if sq_agent == agent_name {
                for r in &agent_roots {
                    if let Some((db_path, _, _)) = get_sqlite_signature(r, db_filename) {
                        safe_seen_keys.insert(db_path);
                    }
                }
            }
        }

        let active_known = known_sigs
            .values()
            .filter(|v| v.status == "active")
            .count();

        if any_root_tombstone_safe && should_tombstone_missing(safe_seen_keys.len(), active_known) {
            if !dry_run {
                match store
                    .mark_missing_sources_deleted(agent_name, &safe_seen_keys)
                    .await
                {
                    Ok(rescued) => total_files_rescued += rescued,
                    Err(e) => warn!("{agent_name}: mark_missing_sources_deleted failed: {e}"),
                }
            }
        } else if !any_root_tombstone_safe {
            warn!(
                "{agent_name}: all configured mounts returned 0 files while {active_known} active sources exist; skipping tombstone sweep"
            );
        }

        let mut to_parse: Vec<(String, i64, i64)> = Vec::new();
        for (path, mtime_ns, size_b) in discovered_entries {
            if !force {
                if let Some(prev) = known_sigs.get(&path) {
                    if prev.mtime_ns == mtime_ns
                        && prev.size_bytes == size_b
                        && prev.status == "active"
                    {
                        total_files_skipped += 1;
                        continue;
                    }
                }
            }
            to_parse.push((path, mtime_ns, size_b));
        }

        if to_parse.is_empty() {
            continue;
        }

        let total_to_parse = to_parse.len();
        info!(
            "{agent_name}: {total_to_parse} changed/new file(s) to ingest ({total_files_skipped} unchanged skipped)"
        );
        if dry_run {
            info!("{agent_name}: [dry-run] would parse & ingest {total_to_parse} file(s)");
            total_files_ingested += total_to_parse;
            continue;
        }

        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                mode: "scanning".to_string(),
                current_agent: Some(format!("{agent_name} (0/{total_to_parse})")),
                active_items: Some(vec![json!({
                    "id": "",
                    "agent": agent_name,
                    "project": format!("{total_to_parse} changed file(s)"),
                    "title": format!("Ingesting {agent_name} logs..."),
                })]),
                ..HeartbeatUpdate::default()
            })
            .await;

        let sem = Arc::new(Semaphore::new(eff_conc));
        let mut futs = FuturesUnordered::new();
        for (path, mtime_ns, size_b) in to_parse {
            let permit_sem = sem.clone();
            let cfg_clone = parse_cfg.clone();
            let ag = agent_name.to_string();
            futs.push(tokio::spawn(async move {
                let _permit = permit_sem.acquire_owned().await.ok();
                let path_for_parse = path.clone();
                let ag_for_parse = ag.clone();
                let parse_res = tokio::task::spawn_blocking(move || {
                    parse_file_agent_path(&ag_for_parse, &path_for_parse, &cfg_clone)
                })
                .await;
                (path, mtime_ns, size_b, parse_res)
            }));
        }

        let mut done_in_agent = 0usize;
        while let Some(join_res) = futs.next().await {
            done_in_agent += 1;
            let Ok((path, mtime_ns, size_b, parse_res)) = join_res else {
                errors.push(format!("{agent_name}: worker task panicked"));
                continue;
            };
            match parse_res {
                Ok(sessions) => {
                    match store
                        .upsert_ingest_source_and_sessions(
                            agent_name,
                            &path,
                            mtime_ns,
                            size_b,
                            &sessions,
                            None,
                        )
                        .await
                    {
                        Ok(up) => {
                            total_files_ingested += 1;
                            total_sessions_upserted += up;
                        }
                        Err(exc) => {
                            let base = Path::new(&path)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(&path);
                            warn!("upsert error on {path}: {exc}");
                            errors.push(format!("{agent_name}:{base}: {exc}"));
                        }
                    }
                }
                Err(exc) => {
                    let base = Path::new(&path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&path);
                    let err_s = take_chars(&exc.to_string(), 400).to_string();
                    warn!("parse error on {path}: {err_s}");
                    errors.push(format!("{agent_name}:{base}: {err_s}"));
                    let _ = store
                        .upsert_ingest_source_and_sessions(
                            agent_name,
                            &path,
                            mtime_ns,
                            size_b,
                            &[],
                            Some(&err_s),
                        )
                        .await;
                }
            }

            if done_in_agent.is_multiple_of(25) {
                let _ = store
                    .upsert_worker_heartbeat(&HeartbeatUpdate {
                        scan_interval_sec: interval_sec,
                        mode: "scanning".to_string(),
                        current_agent: Some(format!("{agent_name} ({done_in_agent}/{total_to_parse})")),
                        ..HeartbeatUpdate::default()
                    })
                    .await;
            }
        }
    }

    // 2. SQLite-based agents (opencode, kilo)
    for &(sq_agent, db_filename) in SQLITE_AGENTS {
        let Some(sq_root) = roots.get(sq_agent) else {
            continue;
        };
        if !sq_root.is_dir() {
            continue;
        }
        let Some((db_path, mtime_ns, size_b)) = get_sqlite_signature(sq_root, db_filename) else {
            continue;
        };
        let known_sq = store
            .load_source_signatures(Some(sq_agent))
            .await
            .unwrap_or_default();
        let unchanged = !force
            && known_sq.get(&db_path).map(|prev| {
                prev.mtime_ns == mtime_ns && prev.size_bytes == size_b && prev.status == "active"
            }) == Some(true);

        if unchanged {
            total_files_skipped += 1;
            continue;
        }
        if dry_run {
            info!("{sq_agent}: [dry-run] would scan SQLite db {db_path}");
            total_files_ingested += 1;
            continue;
        }

        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                mode: "scanning".to_string(),
                current_agent: Some(sq_agent.to_string()),
                ..HeartbeatUpdate::default()
            })
            .await;

        let filter = if !force {
            match store.load_session_watermarks(sq_agent).await {
                Ok(wm) if !wm.is_empty() => {
                    let map: HashMap<String, (Option<String>, i64)> = wm
                        .into_iter()
                        .map(|(id, w)| (id, (w.updated_at, i64::from(w.message_count))))
                        .collect();
                    SqliteIncrementalFilter {
                        known_sessions: Some(map),
                        ..SqliteIncrementalFilter::default()
                    }
                }
                _ => SqliteIncrementalFilter::default(),
            }
        } else {
            SqliteIncrementalFilter::default()
        };

        let root_str = sq_root.to_string_lossy().into_owned();
        let cfg_clone = parse_cfg.clone();
        let ag_owned = sq_agent.to_string();
        match tokio::task::spawn_blocking(move || {
            parse_sqlite_agent_db(&ag_owned, &root_str, &filter, &cfg_clone)
        })
        .await
        {
            Ok(sq_sessions) => {
                match store
                    .upsert_ingest_source_and_sessions(
                        sq_agent,
                        &db_path,
                        mtime_ns,
                        size_b,
                        &sq_sessions,
                        None,
                    )
                    .await
                {
                    Ok(up) => {
                        total_files_ingested += 1;
                        total_sessions_upserted += up;
                        info!("{sq_agent}: ingested {up} session(s)");
                    }
                    Err(exc) => {
                        warn!("{sq_agent} db upsert error: {exc}");
                        errors.push(format!("{sq_agent}: {exc}"));
                    }
                }
            }
            Err(exc) => {
                warn!("{sq_agent} db parse join error: {exc}");
                errors.push(format!("{sq_agent}: {exc}"));
            }
        }
    }

    // 3. Optional deterministic corpus build/test verification metadata (`corpus-results.jsonl`)
    let corpus_res_path = env::var("CORPUS_RESULTS_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_home_dir().join("src").join("corpus-results.jsonl"));

    if corpus_res_path.is_file() {
        if let Ok(st_cr) = fs::metadata(&corpus_res_path) {
            let cr_mtime = st_cr
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0);
            let cr_size = st_cr.len() as i64;
            let cr_key = corpus_res_path.to_string_lossy().into_owned();
            let known_cr = store
                .load_source_signatures(Some("corpus-meta"))
                .await
                .unwrap_or_default();
            let cr_changed = force
                || known_cr
                    .get(&cr_key)
                    .map(|p| p.mtime_ns != cr_mtime || p.size_bytes != cr_size)
                    .unwrap_or(true);
            if cr_changed && !dry_run {
                match store.sync_corpus_results(&corpus_res_path).await {
                    Ok(synced) => {
                        let _ = store
                            .upsert_ingest_source_and_sessions(
                                "corpus-meta",
                                &cr_key,
                                cr_mtime,
                                cr_size,
                                &[],
                                None,
                            )
                            .await;
                        info!("corpus-meta: linked ground-truth build checks onto {synced} session(s)");
                    }
                    Err(exc) => warn!("corpus-meta sync error: {exc}"),
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_millis() as i32;
    let next_scan = Utc::now() + ChronoDuration::seconds(i64::from(interval_sec));
    let last_err = if errors.is_empty() {
        None
    } else {
        Some(errors.iter().take(3).cloned().collect::<Vec<_>>().join("; "))
    };

    if !dry_run {
        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                next_scan_at: Some(next_scan),
                mode: "idle".to_string(),
                current_agent: None,
                cycles_delta: 1,
                files_ingested_delta: total_files_ingested as i64,
                sessions_upserted_delta: total_sessions_upserted as i64,
                files_rescued_delta: total_files_rescued as i64,
                last_cycle_ms: Some(elapsed_ms),
                last_error: last_err,
                ..HeartbeatUpdate::default()
            })
            .await;
    }

    info!(
        "cycle finished in {elapsed_ms} ms: files_ingested={total_files_ingested} sessions_upserted={total_sessions_upserted} rescued={total_files_rescued} skipped={total_files_skipped}"
    );

    if run_backup && !dry_run {
        maybe_run_archive_backup(
            store,
            false,
            total_sessions_upserted > 0 || total_files_rescued > 0,
            None,
            None,
        )
        .await;
    }

    trim_process_heap();

    Ok(ScanCycleStats {
        files_ingested: total_files_ingested,
        sessions_upserted: total_sessions_upserted,
        files_rescued: total_files_rescued,
        files_skipped: total_files_skipped,
        elapsed_ms,
        errors: errors.len(),
    })
}

/// Evaluate whether deterministic privacy rules forbid auto-promoting a quarantined session.
pub fn regex_must_quarantine_row(row: &Value) -> bool {
    let priv_obj = row
        .get("metadata")
        .and_then(|m| m.get("privacy"))
        .and_then(Value::as_object);

    let sens_written = priv_obj
        .and_then(|p| p.get("sensitive_files_written"))
        .and_then(Value::as_array)
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let fin_or_mail = priv_obj
        .and_then(|p| p.get("financial_records_detected"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || priv_obj
            .and_then(|p| p.get("personal_mail_detected"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || priv_obj
            .and_then(|p| p.get("llm_sensitive_domain"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || row.get("task_type").and_then(Value::as_str) == Some("non_coding");

    let asst_turns = row
        .get("assistant_turn_count")
        .and_then(Value::as_i64)
        .unwrap_or(1)
        .max(1);
    let asst_hits = priv_obj
        .and_then(|p| p.get("assistant_secret_hits"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let asst_sec_turns = priv_obj
        .and_then(|p| p.get("assistant_secret_turns"))
        .and_then(Value::as_i64)
        .unwrap_or(if asst_hits > 0 { 1 } else { 0 });

    sens_written
        || fin_or_mail
        || (asst_turns <= 2 && asst_hits > 0)
        || (asst_sec_turns >= 3 && (asst_sec_turns as f64 / asst_turns as f64) > 0.30)
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct JudgeBatchStats {
    pub scored: usize,
    pub failed: usize,
    pub unreachable: bool,
}

/// Run configured Local/API LLM Quality Judge + Semantic PII Auditor in parallel streams.
pub async fn run_llm_judge_batch(
    store: &PostgresTraceStore,
    force_run: bool,
    drain_backlog: bool,
    run_backup: bool,
    dry_run: bool,
) -> JudgeBatchStats {
    let Ok(cfg) = store.get_llm_config(false).await else {
        return JudgeBatchStats::default();
    };
    let enabled = cfg.get("enabled").and_then(Value::as_bool).unwrap_or(false);
    if !force_run && !enabled {
        return JudgeBatchStats::default();
    }
    let base_url = cfg
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let target_model = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if base_url.is_empty() || target_model.is_empty() {
        return JudgeBatchStats::default();
    }

    let default_iv = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(DEFAULT_SCAN_INTERVAL_SEC);
    let interval_sec = store
        .get_scan_interval(default_iv)
        .await
        .unwrap_or(default_iv);

    let batch_limit = cfg
        .get("batch_size")
        .and_then(Value::as_i64)
        .unwrap_or(25)
        .max(1);
    let rejudge_outdated = cfg
        .get("rejudge_outdated_models")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_subagents = cfg
        .get("include_subagents")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let workers = cfg
        .get("concurrency")
        .and_then(Value::as_u64)
        .unwrap_or(2)
        .clamp(1, 8) as usize;
    let quarantine_on_pii = cfg
        .get("quarantine_on_llm_pii")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let auto_scrub_pii = cfg
        .get("auto_scrub_pii")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let mut eff_cfg = cfg.clone();
    if force_run {
        if let Some(m) = eff_cfg.as_object_mut() {
            m.insert("enabled".to_string(), json!(true));
        }
    }
    let Ok(client) = JudgeClient::from_config(&eff_cfg) else {
        return JudgeBatchStats::default();
    };
    let Ok(uncapped_client) = client.with_overrides(true, 0) else {
        return JudgeBatchStats::default();
    };
    let Ok(pass1_only_client) = client.with_overrides(false, 128) else {
        return JudgeBatchStats::default();
    };

    let settle_sec = if force_run {
        0
    } else {
        env::var("JUDGE_SETTLE_SEC")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(DEFAULT_JUDGE_SETTLE_SEC)
            .max(0)
    };

    let mut total_scored = 0usize;
    let mut total_failed = 0usize;
    let mut attempted_ids: HashSet<String> = HashSet::new();
    let max_rounds = if drain_backlog { 40 } else { 1 };

    for round in 0..max_rounds {
        let pending_raw = match store
            .fetch_unjudged_sessions(
                batch_limit,
                &target_model,
                rejudge_outdated,
                include_subagents,
                settle_sec,
                false, // lazy-load messages per session to bound worker RAM
            )
            .await
        {
            Ok(rows) => rows,
            Err(e) => {
                warn!("fetch_unjudged_sessions failed: {e}");
                break;
            }
        };
        let pending: Vec<Value> = pending_raw
            .into_iter()
            .filter(|r| {
                r.get("id")
                    .and_then(Value::as_str)
                    .map(|id| !attempted_ids.contains(id))
                    .unwrap_or(false)
            })
            .collect();
        if pending.is_empty() {
            break;
        }

        if round == 0 {
            let (ok_reach, reach_err) = client.probe_reachable(2.0).await;
            if !ok_reach {
                info!(
                    "LLM Judge endpoint ({base_url}) not reachable ({reach_err}); skipping LLM batch (deterministic heuristic scores remain active)"
                );
                return JudgeBatchStats {
                    scored: 0,
                    failed: 0,
                    unreachable: true,
                };
            }
        }

        if dry_run {
            info!(
                "LLM judge ({target_model}): [dry-run] would score {} session(s)",
                pending.len()
            );
            break;
        }

        let total_remaining = store
            .count_pending_llm_sessions(
                &target_model,
                rejudge_outdated,
                include_subagents,
                settle_sec,
            )
            .await
            .unwrap_or(pending.len() as i64) as usize;

        info!(
            "LLM judge ({target_model}): scoring batch of {} (remaining={total_remaining}) with concurrency={workers}",
            pending.len()
        );
        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                mode: "judging".to_string(),
                current_agent: Some(format!("{target_model} (0/{total_remaining})")),
                ..HeartbeatUpdate::default()
            })
            .await;

        let active_map: Arc<Mutex<HashMap<String, Value>>> = Arc::new(Mutex::new(HashMap::new()));
        let done_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let session_sem = Arc::new(Semaphore::new(workers));
        let chunk_sem = Arc::new(Semaphore::new((workers * 2).max(2)));
        let bg_chunk_workers = workers.clamp(1, 4);

        let mut futs = FuturesUnordered::new();
        for row in pending {
            let sid = row
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let store_c = store.clone();
            let active_c = active_map.clone();
            let done_c = done_counter.clone();
            let s_sem = session_sem.clone();
            let c_sem = chunk_sem.clone();
            let model_label = target_model.clone();
            let client_c = client.clone();
            let uncapped_c = uncapped_client.clone();
            let pass1_c = pass1_only_client.clone();

            futs.push(tokio::spawn(async move {
                let _spermit = s_sem.acquire_owned().await.ok();
                let judged_by = row
                    .get("judged_by_model")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let is_single_uncapped = judged_by == "pending_single_rejudge";
                let is_targeted_rejudge =
                    is_single_uncapped || judged_by == "pending_privacy_rescan";
                let base_title = take_chars(
                    row.get("title")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&sid),
                    78,
                )
                .to_string();

                let item_entry = json!({
                    "id": sid,
                    "agent": row.get("agent").and_then(Value::as_str).unwrap_or(""),
                    "project": row.get("project").and_then(Value::as_str).unwrap_or(""),
                    "title": base_title,
                    "base_title": base_title,
                    "primary_model": row.get("primary_model").and_then(Value::as_str).unwrap_or(""),
                    "message_count": row.get("message_count").and_then(Value::as_i64).unwrap_or(0),
                    "phase": "judging",
                    "chunk_done": 0,
                    "chunk_total": 0,
                });
                let snap = {
                    let mut map = active_c.lock().await;
                    map.insert(sid.clone(), item_entry);
                    map.values().cloned().collect::<Vec<_>>()
                };
                let cur_done = done_c.load(Ordering::Relaxed);
                let _ = store_c
                    .upsert_worker_heartbeat(&HeartbeatUpdate {
                        scan_interval_sec: interval_sec,
                        mode: "judging".to_string(),
                        current_agent: Some(format!("{model_label} ({cur_done}/{total_remaining})")),
                        active_items: Some(snap),
                        ..HeartbeatUpdate::default()
                    })
                    .await;

                // Throttled chunk progress callback
                let last_hb = Arc::new(std::sync::Mutex::new(None::<Instant>));
                let active_for_cb = active_c.clone();
                let store_for_cb = store_c.clone();
                let done_for_cb = done_c.clone();
                let sid_for_cb = sid.clone();
                let title_for_cb = base_title.clone();
                let model_for_cb = model_label.clone();
                let progress_cb: crate::judge::ProgressCb =
                    Arc::new(move |done_ch: usize, tot_ch: usize| {
                        if tot_ch <= 1 {
                            return;
                        }
                        if tot_ch > 24
                            && done_ch != 0
                            && done_ch != 1
                            && done_ch != tot_ch
                            && !done_ch.is_multiple_of(2)
                        {
                            return;
                        }
                        let is_boundary = done_ch == 0 || done_ch == 1 || done_ch == tot_ch;
                        if !is_boundary {
                            if let Ok(mut guard) = last_hb.lock() {
                                if let Some(prev) = *guard {
                                    if prev.elapsed() < Duration::from_millis(1500) {
                                        return;
                                    }
                                }
                                *guard = Some(Instant::now());
                            }
                        }
                        let active_inner = active_for_cb.clone();
                        let store_inner = store_for_cb.clone();
                        let done_inner = done_for_cb.clone();
                        let sid_inner = sid_for_cb.clone();
                        let title_inner = title_for_cb.clone();
                        let model_inner = model_for_cb.clone();
                        tokio::spawn(async move {
                            let snap = {
                                let mut map = active_inner.lock().await;
                                if let Some(entry) = map.get_mut(&sid_inner).and_then(Value::as_object_mut)
                                {
                                    entry.insert("phase".to_string(), json!("pii_chunks"));
                                    entry.insert("chunk_done".to_string(), json!(done_ch));
                                    entry.insert("chunk_total".to_string(), json!(tot_ch));
                                    entry.insert(
                                        "title".to_string(),
                                        json!(format!("[Chunk {done_ch}/{tot_ch}] {title_inner}")),
                                    );
                                }
                                map.values().cloned().collect::<Vec<_>>()
                            };
                            let d = done_inner.load(Ordering::Relaxed);
                            let _ = store_inner
                                .upsert_worker_heartbeat(&HeartbeatUpdate {
                                    scan_interval_sec: interval_sec,
                                    mode: "judging".to_string(),
                                    current_agent: Some(format!(
                                        "{model_inner} ({d}/{total_remaining} • chunk {done_ch}/{tot_ch})"
                                    )),
                                    active_items: Some(snap),
                                    ..HeartbeatUpdate::default()
                                })
                                .await;
                        });
                    });

                // 2.5s cached mid-run skip check
                let skip_cache = Arc::new(Mutex::new((None::<Instant>, false)));
                let store_for_cancel = store_c.clone();
                let sid_for_cancel = sid.clone();
                let cancel_fn: crate::judge::CancelCheckFn = Arc::new(move || {
                    let sc = skip_cache.clone();
                    let st = store_for_cancel.clone();
                    let s = sid_for_cancel.clone();
                    Box::pin(async move {
                        let mut guard = sc.lock().await;
                        if let Some(prev) = guard.0 {
                            if prev.elapsed() < Duration::from_millis(2500) {
                                return guard.1;
                            }
                        }
                        let val = st.is_session_judge_skipped(&s).await.unwrap_or(false);
                        *guard = (Some(Instant::now()), val);
                        val
                    })
                });

                let verdict_res: Result<Option<Value>, String> = async {
                    if (cancel_fn)().await {
                        return Ok(Some(json!({"pii_cancelled": true})));
                    }

                    let priv_obj = row
                        .get("metadata")
                        .and_then(|m| m.get("privacy"))
                        .and_then(Value::as_object);
                    let is_hard_quarantined = priv_obj
                        .and_then(|p| p.get("sensitive_files_written"))
                        .and_then(Value::as_array)
                        .map(|a| !a.is_empty())
                        .unwrap_or(false)
                        || priv_obj
                            .and_then(|p| p.get("financial_records_detected"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                        || priv_obj
                            .and_then(|p| p.get("personal_mail_detected"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                        || priv_obj
                            .and_then(|p| p.get("llm_sensitive_domain"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);

                    let chosen_client = if is_single_uncapped {
                        &uncapped_c
                    } else if is_hard_quarantined {
                        &pass1_c
                    } else {
                        &client_c
                    };

                    let known_clean_hashes: Option<Vec<String>> = if !is_single_uncapped
                        && judged_by != "pending_privacy_rescan"
                    {
                        row.get("metadata")
                            .and_then(|m| m.get("pii_clean_chunks"))
                            .and_then(Value::as_object)
                            .filter(|cc| {
                                cc.get("model").and_then(Value::as_str) == Some(model_label.as_str())
                            })
                            .and_then(|cc| cc.get("hashes"))
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(str::to_string))
                                    .collect()
                            })
                    } else {
                        None
                    };

                    let row_msgs = store_c
                        .fetch_session_messages_only(&sid)
                        .await
                        .map_err(|e| format!("fetch_session_messages_only failed: {e}"))?;

                    let mut req = JudgeSessionRequest::new(&row_msgs);
                    req.tool_error_count = row
                        .get("tool_error_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    req.chunk_workers = bg_chunk_workers;
                    req.skip_pass2_if_unusable = !is_single_uncapped
                        && row
                            .get("privacy_quarantine")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                    req.project = row.get("project").and_then(Value::as_str).unwrap_or("");
                    req.cwd = row.get("cwd").and_then(Value::as_str).unwrap_or("");
                    req.title = row.get("title").and_then(Value::as_str).unwrap_or("");
                    req.known_clean_chunk_hashes = known_clean_hashes.as_deref();
                    req.chunk_semaphore = Some(c_sem);
                    req.progress_cb = Some(progress_cb);
                    req.cancel_check = Some(cancel_fn);

                    chosen_client.judge_session(req).await
                }
                .await;

                {
                    let mut map = active_c.lock().await;
                    map.remove(&sid);
                }
                (sid, is_targeted_rejudge, verdict_res)
            }));
        }

        while let Some(join_res) = futs.next().await {
            let Ok((sid, is_targeted_rejudge, verdict_res)) = join_res else {
                total_failed += 1;
                continue;
            };
            attempted_ids.insert(sid.clone());
            let done_now = done_counter.fetch_add(1, Ordering::Relaxed) + 1;

            match verdict_res {
                Ok(Some(verdict)) => {
                    if verdict
                        .get("pii_cancelled")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        info!("LLM judge skipped/cancelled mid-run for {sid}");
                    } else {
                        match store
                            .save_llm_verdict(
                                &sid,
                                &verdict,
                                &target_model,
                                quarantine_on_pii,
                                auto_scrub_pii,
                                is_targeted_rejudge,
                            )
                            .await
                        {
                            Ok(_) => total_scored += 1,
                            Err(exc) => {
                                warn!("save_llm_verdict error for {sid}: {exc}");
                                total_failed += 1;
                            }
                        }
                    }
                }
                Ok(None) => total_failed += 1,
                Err(exc) => {
                    warn!("LLM judge error for {sid}: {exc}");
                    total_failed += 1;
                }
            }

            let snap_after = {
                let map = active_map.lock().await;
                map.values().cloned().collect::<Vec<_>>()
            };
            let _ = store
                .upsert_worker_heartbeat(&HeartbeatUpdate {
                    scan_interval_sec: interval_sec,
                    mode: "judging".to_string(),
                    current_agent: Some(format!("{target_model} ({done_now}/{total_remaining})")),
                    active_items: Some(snap_after),
                    ..HeartbeatUpdate::default()
                })
                .await;
        }
    }

    if !dry_run {
        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                mode: "idle".to_string(),
                current_agent: None,
                ..HeartbeatUpdate::default()
            })
            .await;
    }
    if total_scored > 0 || total_failed > 0 {
        info!("LLM judge batch complete: scored={total_scored} failed={total_failed}");
    }
    if run_backup && !dry_run && total_scored > 0 {
        maybe_run_archive_backup(store, false, true, None, None).await;
    }
    trim_process_heap();

    JudgeBatchStats {
        scored: total_scored,
        failed: total_failed,
        unreachable: false,
    }
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct AutoScrubStats {
    pub promoted: usize,
    pub kept_quarantined: usize,
}

/// Scrub and promote eligible Quarantined trajectories to `scrubbed`.
pub async fn run_auto_scrub_quarantined(
    store: &PostgresTraceStore,
    dry_run: bool,
) -> AutoScrubStats {
    let cfg = store.get_llm_config(false).await.unwrap_or_else(|_| json!({}));
    let default_iv = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(DEFAULT_SCAN_INTERVAL_SEC);
    let interval_sec = store
        .get_scan_interval(default_iv)
        .await
        .unwrap_or(default_iv);

    let rows = match store.fetch_quarantined_sessions(500, false).await {
        Ok(r) if !r.is_empty() => r,
        _ => return AutoScrubStats::default(),
    };

    let mut promoted = 0usize;
    let mut kept = 0usize;
    let mut needs_llm: Vec<Value> = Vec::new();

    for row in rows {
        if regex_must_quarantine_row(&row) {
            kept += 1;
            continue;
        }
        if row.get("llm_pii_clean").and_then(Value::as_bool) == Some(true) {
            if !dry_run {
                if let Some(sid) = row.get("id").and_then(Value::as_str) {
                    if store.promote_quarantined_to_scrubbed(sid).await.is_ok() {
                        promoted += 1;
                    } else {
                        kept += 1;
                    }
                }
            } else {
                promoted += 1;
            }
        } else {
            needs_llm.push(row);
        }
    }

    let base_url = cfg
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let model_label = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();

    if !needs_llm.is_empty() && !base_url.is_empty() && !model_label.is_empty() && !dry_run {
        let mut scrub_cfg = cfg.clone();
        if let Some(m) = scrub_cfg.as_object_mut() {
            m.insert("enabled".to_string(), json!(true));
            m.insert("enable_pii_audit".to_string(), json!(true));
        }
        if let Ok(client) = JudgeClient::from_config(&scrub_cfg) {
            let workers = cfg
                .get("concurrency")
                .and_then(Value::as_u64)
                .unwrap_or(2)
                .clamp(1, 8) as usize;
            let total_n = needs_llm.len();
            let active_map: Arc<Mutex<HashMap<String, Value>>> =
                Arc::new(Mutex::new(HashMap::new()));
            let done_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let session_sem = Arc::new(Semaphore::new(workers));
            let chunk_sem = Arc::new(Semaphore::new((workers * 2).max(2)));
            let scrub_chunk_workers = workers.clamp(1, 4);

            let _ = store
                .upsert_worker_heartbeat(&HeartbeatUpdate {
                    scan_interval_sec: interval_sec,
                    mode: "judging".to_string(),
                    current_agent: Some(format!("Auto-Scrub {model_label} (0/{total_n})")),
                    active_items: Some(Vec::new()),
                    ..HeartbeatUpdate::default()
                })
                .await;

            let mut futs = FuturesUnordered::new();
            for row in needs_llm {
                let sid = row
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let store_c = store.clone();
                let active_c = active_map.clone();
                let done_c = done_counter.clone();
                let s_sem = session_sem.clone();
                let c_sem = chunk_sem.clone();
                let client_c = client.clone();
                let m_lbl = model_label.clone();

                futs.push(tokio::spawn(async move {
                    let _spermit = s_sem.acquire_owned().await.ok();
                    let base_title = take_chars(
                        row.get("title")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(&sid),
                        78,
                    )
                    .to_string();
                    let snap = {
                        let mut map = active_c.lock().await;
                        map.insert(
                            sid.clone(),
                            json!({
                                "id": sid,
                                "agent": row.get("agent").and_then(Value::as_str).unwrap_or(""),
                                "project": row.get("project").and_then(Value::as_str).unwrap_or(""),
                                "title": base_title,
                                "base_title": base_title,
                                "primary_model": row.get("primary_model").and_then(Value::as_str).unwrap_or(""),
                                "message_count": row.get("message_count").and_then(Value::as_i64).unwrap_or(0),
                                "phase": "auto_scrub",
                                "chunk_done": 0,
                                "chunk_total": 0,
                            }),
                        );
                        map.values().cloned().collect::<Vec<_>>()
                    };
                    let d = done_c.load(Ordering::Relaxed);
                    let _ = store_c
                        .upsert_worker_heartbeat(&HeartbeatUpdate {
                            scan_interval_sec: interval_sec,
                            mode: "judging".to_string(),
                            current_agent: Some(format!("Auto-Scrub {m_lbl} ({d}/{total_n})")),
                            active_items: Some(snap),
                            ..HeartbeatUpdate::default()
                        })
                        .await;

                    let verdict_res = async {
                        let row_msgs = store_c
                            .fetch_session_messages_only(&sid)
                            .await
                            .map_err(|e| format!("fetch_session_messages_only: {e}"))?;
                        let mut req = JudgeSessionRequest::new(&row_msgs);
                        req.tool_error_count = row
                            .get("tool_error_count")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        req.chunk_workers = scrub_chunk_workers;
                        req.chunk_semaphore = Some(c_sem);
                        client_c.judge_session(req).await
                    }
                    .await;

                    {
                        let mut map = active_c.lock().await;
                        map.remove(&sid);
                    }
                    (sid, verdict_res)
                }));
            }

            while let Some(join_res) = futs.next().await {
                let done_now = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok((sid, Ok(Some(verdict)))) = join_res {
                    match store
                        .save_llm_verdict(&sid, &verdict, &model_label, true, true, true)
                        .await
                    {
                        Ok(true) => promoted += 1,
                        Ok(false) => kept += 1,
                        Err(exc) => {
                            warn!("auto-scrub save_llm_verdict error for {sid}: {exc}");
                            kept += 1;
                        }
                    }
                } else {
                    kept += 1;
                }
                let snap_after = {
                    let map = active_map.lock().await;
                    map.values().cloned().collect::<Vec<_>>()
                };
                let _ = store
                    .upsert_worker_heartbeat(&HeartbeatUpdate {
                        scan_interval_sec: interval_sec,
                        mode: "judging".to_string(),
                        current_agent: Some(format!(
                            "Auto-Scrub {model_label} ({done_now}/{total_n})"
                        )),
                        active_items: Some(snap_after),
                        ..HeartbeatUpdate::default()
                    })
                    .await;
            }
        }
    }

    if !dry_run {
        let _ = store
            .upsert_worker_heartbeat(&HeartbeatUpdate {
                scan_interval_sec: interval_sec,
                mode: "idle".to_string(),
                current_agent: None,
                ..HeartbeatUpdate::default()
            })
            .await;
        if promoted > 0 {
            maybe_run_archive_backup(store, false, true, None, None).await;
        }
    }
    info!("Auto-scrub quarantined finished: promoted={promoted} kept_quarantined={kept}");
    trim_process_heap();
    AutoScrubStats {
        promoted,
        kept_quarantined: kept,
    }
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct TechVerifyStats {
    pub verified: usize,
    pub failed: usize,
    pub unreachable: bool,
}

/// Run fast 1-shot LLM SFT tech-stack verification across unverified sessions.
pub async fn run_tech_tag_verification(
    store: &PostgresTraceStore,
    force_all: bool,
    dry_run: bool,
) -> TechVerifyStats {
    let Ok(cfg) = store.get_llm_config(false).await else {
        return TechVerifyStats::default();
    };
    let base_url = cfg
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let model_label = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if base_url.is_empty() || model_label.is_empty() {
        return TechVerifyStats::default();
    }

    let include_subagents = cfg
        .get("include_subagents")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut initial_total = store
        .count_unverified_tech_tag_sessions(include_subagents)
        .await
        .unwrap_or(0);
    if !force_all && initial_total <= 0 {
        return TechVerifyStats::default();
    }

    let mut tv_cfg = cfg.clone();
    if let Some(m) = tv_cfg.as_object_mut() {
        m.insert("enabled".to_string(), json!(true));
    }
    let Ok(client) = JudgeClient::from_config(&tv_cfg) else {
        return TechVerifyStats::default();
    };

    let (ok_reach, reach_err) = client.probe_reachable(2.0).await;
    if !ok_reach {
        info!(
            "LLM Tech-Verifier endpoint ({base_url}) not reachable ({reach_err}); keeping deterministic tech tags v3"
        );
        return TechVerifyStats {
            verified: 0,
            failed: 0,
            unreachable: true,
        };
    }

    if dry_run {
        info!(
            "LLM Tech-Verifier ({model_label}): [dry-run] would verify {initial_total} session(s)"
        );
        return TechVerifyStats::default();
    }

    if force_all {
        if let Ok(reset_n) = store.reset_tech_tag_verification().await {
            info!(
                "Reset tech_tags_verified_version on {reset_n} sessions for full LLM tech-stack verification"
            );
            initial_total = store
                .count_unverified_tech_tag_sessions(include_subagents)
                .await
                .unwrap_or(reset_n as i64);
        }
    }
    if initial_total <= 0 {
        return TechVerifyStats::default();
    }

    let default_iv = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(DEFAULT_SCAN_INTERVAL_SEC);
    let interval_sec = store
        .get_scan_interval(default_iv)
        .await
        .unwrap_or(default_iv);
    let workers = (cfg.get("concurrency").and_then(Value::as_u64).unwrap_or(2) as usize * 2)
        .clamp(2, 6);

    let verified_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut failed_total = 0usize;
    let mut attempted: HashSet<String> = HashSet::new();
    let tv_active: Arc<Mutex<HashMap<String, Value>>> = Arc::new(Mutex::new(HashMap::new()));
    let sem = Arc::new(Semaphore::new(workers));

    for _round in 0..40 {
        let batch_raw = match store
            .fetch_sessions_needing_tech_verify(60, include_subagents, false)
            .await
        {
            Ok(b) => b,
            Err(e) => {
                warn!("fetch_sessions_needing_tech_verify failed: {e}");
                break;
            }
        };
        let batch: Vec<Value> = batch_raw
            .into_iter()
            .filter(|r| {
                r.get("id")
                    .and_then(Value::as_str)
                    .map(|id| !attempted.contains(id))
                    .unwrap_or(false)
            })
            .collect();
        if batch.is_empty() {
            break;
        }

        let mut futs = FuturesUnordered::new();
        for row in batch {
            let sid = row
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let store_c = store.clone();
            let active_c = tv_active.clone();
            let ver_c = verified_counter.clone();
            let sem_c = sem.clone();
            let client_c = client.clone();
            let m_lbl = model_label.clone();

            futs.push(tokio::spawn(async move {
                let _permit = sem_c.acquire_owned().await.ok();
                let base_title = take_chars(
                    row.get("title")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&sid),
                    78,
                )
                .to_string();
                let snap = {
                    let mut map = active_c.lock().await;
                    map.insert(
                        sid.clone(),
                        json!({
                            "id": sid,
                            "agent": row.get("agent").and_then(Value::as_str).unwrap_or(""),
                            "project": row.get("project").and_then(Value::as_str).unwrap_or(""),
                            "title": format!("[Tech Verify] {base_title}"),
                            "base_title": base_title,
                            "primary_model": row.get("primary_model").and_then(Value::as_str).unwrap_or(""),
                            "message_count": row.get("message_count").and_then(Value::as_i64).unwrap_or(0),
                            "phase": "tech_verify",
                            "chunk_done": 0,
                            "chunk_total": 0,
                        }),
                    );
                    map.values().cloned().collect::<Vec<_>>()
                };
                let v_now = ver_c.load(Ordering::Relaxed);
                let _ = store_c
                    .upsert_worker_heartbeat(&HeartbeatUpdate {
                        scan_interval_sec: interval_sec,
                        mode: "judging".to_string(),
                        current_agent: Some(format!("Tech Verify {m_lbl} ({v_now}/{initial_total})")),
                        active_items: Some(snap),
                        ..HeartbeatUpdate::default()
                    })
                    .await;

                let res = async {
                    let row_msgs = store_c
                        .fetch_session_messages_only(&sid)
                        .await
                        .map_err(|e| format!("fetch_session_messages_only: {e}"))?;
                    let cur_tags: Vec<String> = row
                        .get("tech_tags")
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    client_c
                        .verify_tech_tags(TechVerifyRequest {
                            messages: &row_msgs,
                            project: row.get("project").and_then(Value::as_str).unwrap_or(""),
                            cwd: row.get("cwd").and_then(Value::as_str).unwrap_or(""),
                            title: row.get("title").and_then(Value::as_str).unwrap_or(""),
                            topic: row.get("topic").and_then(Value::as_str).unwrap_or(""),
                            judge_reason: row
                                .get("judge_reason")
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                            task_type: row.get("task_type").and_then(Value::as_str).unwrap_or(""),
                            current_tags: &cur_tags,
                        })
                        .await
                }
                .await;

                {
                    let mut map = active_c.lock().await;
                    map.remove(&sid);
                }
                (sid, res)
            }));
        }

        while let Some(join_res) = futs.next().await {
            let Ok((sid, res)) = join_res else {
                failed_total += 1;
                continue;
            };
            attempted.insert(sid.clone());
            match res {
                Ok(Some(tv)) => {
                    match store
                        .save_verified_tech_tags(&sid, &tv.tech_stacks, &model_label, &tv.reason)
                        .await
                    {
                        Ok(_) => {
                            verified_counter.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            warn!("save_verified_tech_tags failed for {sid}: {e}");
                            failed_total += 1;
                        }
                    }
                }
                Ok(None) => failed_total += 1,
                Err(e) => {
                    warn!("Tech-stack LLM verify error for {sid}: {e}");
                    failed_total += 1;
                }
            }
            let v_now = verified_counter.load(Ordering::Relaxed);
            let snap_after = {
                let map = tv_active.lock().await;
                map.values().cloned().collect::<Vec<_>>()
            };
            let _ = store
                .upsert_worker_heartbeat(&HeartbeatUpdate {
                    scan_interval_sec: interval_sec,
                    mode: "judging".to_string(),
                    current_agent: Some(format!(
                        "Tech Verify {model_label} ({v_now}/{initial_total})"
                    )),
                    active_items: Some(snap_after),
                    ..HeartbeatUpdate::default()
                })
                .await;
        }
    }

    let verified_total = verified_counter.load(Ordering::Relaxed);
    let _ = store
        .upsert_worker_heartbeat(&HeartbeatUpdate {
            scan_interval_sec: interval_sec,
            mode: "idle".to_string(),
            current_agent: None,
            ..HeartbeatUpdate::default()
        })
        .await;
    info!(
        "LLM tech-stack verification complete: verified={verified_total} failed={failed_total}"
    );
    trim_process_heap();
    TechVerifyStats {
        verified: verified_total,
        failed: failed_total,
        unreachable: false,
    }
}

/// Options for the full worker CLI runner.
#[derive(Debug, Clone)]
pub struct WorkerOptions {
    pub once: bool,
    pub force: bool,
    pub dry_run: bool,
    pub backup_now: bool,
    pub restore_backup: Option<PathBuf>,
    pub concurrency: usize,
}

impl Default for WorkerOptions {
    fn default() -> Self {
        let conc = env::var("WORKER_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_WORKER_CONCURRENCY)
            .max(1);
        Self {
            once: false,
            force: false,
            dry_run: false,
            backup_now: false,
            restore_backup: None,
            concurrency: conc,
        }
    }
}

/// Docker HEALTHCHECK entrypoint (replaces `python3 -m src.worker --check-heartbeat`).
pub async fn check_heartbeat() -> Result<(), String> {
    let store = PostgresTraceStore::from_env()
        .map_err(|e| format!("failed to construct PostgresTraceStore: {e}"))?;
    let ok = store
        .check_worker_healthy(180)
        .await
        .map_err(|e| format!("heartbeat query failed: {e}"))?;
    if ok {
        Ok(())
    } else {
        Err("worker heartbeat is stale or missing".to_string())
    }
}

/// Extended worker entrypoint supporting `--once`, `--force`, `--dry-run`, `--backup-now`, `--restore-backup`.
pub async fn run_worker_with_options(opts: WorkerOptions) -> Result<(), String> {
    let default_interval = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(DEFAULT_SCAN_INTERVAL_SEC);

    let store = PostgresTraceStore::from_env()
        .map_err(|e| format!("failed to construct PostgresTraceStore: {e}"))?;

    if !opts.dry_run {
        store
            .init_schema(default_interval)
            .await
            .map_err(|e| format!("init_schema failed: {e}"))?;
    }

    if let Some(ref restore_path) = opts.restore_backup {
        if opts.dry_run {
            info!("[dry-run] would restore backup from {}", restore_path.display());
            return Ok(());
        }
        let restored = store
            .restore_backup_snapshot(restore_path)
            .await
            .map_err(|e| format!("restore_backup_snapshot failed: {e}"))?;
        info!(
            "restored/merged {restored} session(s) from {}",
            restore_path.display()
        );
        return Ok(());
    }

    if opts.backup_now {
        let bpath = default_backup_path()
            .unwrap_or_else(|| PathBuf::from("./exports/_archive_backup/sessions-latest.jsonl.gz"));
        if opts.dry_run {
            info!("[dry-run] would write backup snapshot to {}", bpath.display());
            return Ok(());
        }
        let written = maybe_run_archive_backup(&store, true, true, None, Some(&bpath)).await;
        info!("backup complete: {written} session(s) -> {}", bpath.display());
        return Ok(());
    }

    if opts.once {
        run_scan_cycle(&store, None, opts.force, opts.dry_run, opts.concurrency, true).await?;
        return Ok(());
    }

    run_daemon(&store, default_interval, opts.concurrency, opts.dry_run).await
}

async fn run_daemon(
    store: &PostgresTraceStore,
    default_interval: i32,
    concurrency: usize,
    dry_run: bool,
) -> Result<(), String> {
    // Acquire session-level advisory lock on a dedicated pooled connection
    let _lock_conn = if !dry_run {
        let conn = store
            .pool()
            .get()
            .await
            .map_err(|e| format!("failed to acquire lock connection: {e}"))?;
        let mut pb = ParamBuilder::new();
        pb.push(WORKER_ADVISORY_LOCK_ID);
        let params = pb.as_params();
        let row = conn
            .query_one("SELECT pg_try_advisory_lock($1) AS ok", &params)
            .await
            .map_err(|e| format!("pg_try_advisory_lock failed: {e}"))?;
        let got_lock: bool = row.get("ok");
        if !got_lock {
            return Err(format!(
                "Another agent-trace-worker already holds advisory lock {WORKER_ADVISORY_LOCK_ID}"
            ));
        }
        Some(conn)
    } else {
        None
    };

    // Spawn background PostgreSQL `LISTEN trace_scan_wake` listener + signal waiter
    let (wake_tx, mut wake_rx) = mpsc::unbounded_channel::<String>();
    let listen_stop = Arc::new(AtomicBool::new(false));
    let db_url = store.database_url().to_string();
    let listen_handle = {
        let stop_flag = listen_stop.clone();
        let tx = wake_tx.clone();
        tokio::spawn(async move {
            pg_listen_loop(db_url, "trace_scan_wake", tx, stop_flag).await;
        })
    };

    let (sig_tx, mut sig_rx) = mpsc::unbounded_channel::<()>();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = sig_tx.send(());
    });

    info!(
        "agent-trace-worker started (default interval={default_interval}s, concurrency={concurrency}, dry_run={dry_run})"
    );

    let mut stop_requested = false;
    let mut force_next = false;

    while !stop_requested {
        match run_scan_cycle(store, None, force_next, dry_run, concurrency, false).await {
            Ok(scan_res) => {
                force_next = false;
                let judge_res = run_llm_judge_batch(store, false, false, false, dry_run).await;
                let llm_enabled = store
                    .get_llm_config(false)
                    .await
                    .ok()
                    .and_then(|c| c.get("enabled").and_then(Value::as_bool))
                    .unwrap_or(false);
                let tv_res = if llm_enabled {
                    run_tech_tag_verification(store, false, dry_run).await
                } else {
                    TechVerifyStats::default()
                };
                let cycle_dirty = scan_res.sessions_upserted > 0
                    || scan_res.files_rescued > 0
                    || judge_res.scored > 0
                    || tv_res.verified > 0
                    || is_archive_backup_dirty();
                if !dry_run {
                    maybe_run_archive_backup(store, false, cycle_dirty, None, None).await;
                }
            }
            Err(exc) => {
                error!("scan/judge cycle failed: {exc}");
                if !dry_run {
                    let _ = store
                        .upsert_worker_heartbeat(&HeartbeatUpdate {
                            mode: "idle".to_string(),
                            last_error: Some(take_chars(&exc, 400).to_string()),
                            ..HeartbeatUpdate::default()
                        })
                        .await;
                }
            }
        }

        let mut interval_sec = store
            .get_scan_interval(default_interval)
            .await
            .unwrap_or(default_interval);
        let mut deadline = Instant::now() + Duration::from_secs(interval_sec.max(60) as u64);
        let mut next_scan_dt = Utc::now() + ChronoDuration::seconds(i64::from(interval_sec));

        if !dry_run {
            let _ = store
                .upsert_worker_heartbeat(&HeartbeatUpdate {
                    scan_interval_sec: interval_sec,
                    next_scan_at: Some(next_scan_dt),
                    mode: "idle".to_string(),
                    ..HeartbeatUpdate::default()
                })
                .await;
        }

        let mut last_heartbeat = Instant::now();
        let mut last_poll = Instant::now();

        while !stop_requested {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let rem = deadline.saturating_duration_since(now);
            let tick = rem.min(Duration::from_secs(5));

            tokio::select! {
                _ = sig_rx.recv() => {
                    info!("shutdown signal received; finishing gracefully");
                    stop_requested = true;
                    break;
                }
                maybe_payload = wake_rx.recv() => {
                    let Some(first_payload) = maybe_payload else {
                        break;
                    };
                    let mut payloads = vec![first_payload];
                    while let Ok(extra) = wake_rx.try_recv() {
                        payloads.push(extra);
                    }

                    let mut wake_for_scan = false;
                    let mut wake_for_judge_only = false;
                    let mut wake_for_autoscrub = false;
                    let mut wake_for_privacy_rescan = false;
                    let mut wake_for_tech_verify = false;
                    let mut wake_for_tech_verify_force = false;

                    for raw_p in payloads {
                        let p = raw_p.trim();
                        info!("received wake notification: {p}");
                        match p {
                            "force_scan" => {
                                force_next = true;
                                wake_for_scan = true;
                            }
                            "rescan_privacy_all" => wake_for_privacy_rescan = true,
                            "run_llm_judge" => wake_for_judge_only = true,
                            "auto_scrub_quarantined" => wake_for_autoscrub = true,
                            "verify_tech_tags" => wake_for_tech_verify = true,
                            "verify_tech_tags_force" => {
                                wake_for_tech_verify = true;
                                wake_for_tech_verify_force = true;
                            }
                            "config_updated" => {
                                interval_sec = store
                                    .get_scan_interval(default_interval)
                                    .await
                                    .unwrap_or(default_interval);
                                deadline = Instant::now() + Duration::from_secs(interval_sec.max(60) as u64);
                                next_scan_dt = Utc::now() + ChronoDuration::seconds(i64::from(interval_sec));
                                if !dry_run {
                                    let _ = store
                                        .upsert_worker_heartbeat(&HeartbeatUpdate {
                                            scan_interval_sec: interval_sec,
                                            next_scan_at: Some(next_scan_dt),
                                            mode: "idle".to_string(),
                                            ..HeartbeatUpdate::default()
                                        })
                                        .await;
                                }
                            }
                            _ => wake_for_scan = true,
                        }
                    }

                    if wake_for_scan {
                        break;
                    }
                    if wake_for_privacy_rescan && !dry_run {
                        let cfg_now = store.get_llm_config(false).await.unwrap_or_else(|_| json!({}));
                        let llm_on = cfg_now.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                        let inc_sub = cfg_now
                            .get("include_subagents")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let _ = store
                            .upsert_worker_heartbeat(&HeartbeatUpdate {
                                scan_interval_sec: interval_sec,
                                mode: "scanning".to_string(),
                                current_agent: Some("Presidio Rescan".to_string()),
                                ..HeartbeatUpdate::default()
                            })
                            .await;
                        match store
                            .rescrub_all_stored_sessions(llm_on, false, inc_sub)
                            .await
                        {
                            Ok(stats_res) => {
                                info!("Full-corpus Presidio rescan complete: {stats_res}");
                                if llm_on {
                                    run_llm_judge_batch(store, true, true, true, dry_run).await;
                                }
                            }
                            Err(e) => warn!("full-corpus privacy rescan failed: {e}"),
                        }
                        let _ = store
                            .upsert_worker_heartbeat(&HeartbeatUpdate {
                                scan_interval_sec: interval_sec,
                                next_scan_at: Some(next_scan_dt),
                                mode: "idle".to_string(),
                                ..HeartbeatUpdate::default()
                            })
                            .await;
                    }
                    if wake_for_autoscrub {
                        run_auto_scrub_quarantined(store, dry_run).await;
                        if !dry_run {
                            let _ = store
                                .upsert_worker_heartbeat(&HeartbeatUpdate {
                                    scan_interval_sec: interval_sec,
                                    next_scan_at: Some(next_scan_dt),
                                    mode: "idle".to_string(),
                                    ..HeartbeatUpdate::default()
                                })
                                .await;
                        }
                    }
                    if wake_for_judge_only {
                        run_llm_judge_batch(store, true, true, true, dry_run).await;
                        if !dry_run {
                            let _ = store
                                .upsert_worker_heartbeat(&HeartbeatUpdate {
                                    scan_interval_sec: interval_sec,
                                    next_scan_at: Some(next_scan_dt),
                                    mode: "idle".to_string(),
                                    ..HeartbeatUpdate::default()
                                })
                                .await;
                        }
                    }
                    if wake_for_tech_verify {
                        run_tech_tag_verification(store, wake_for_tech_verify_force, dry_run).await;
                        if !dry_run {
                            let _ = store
                                .upsert_worker_heartbeat(&HeartbeatUpdate {
                                    scan_interval_sec: interval_sec,
                                    next_scan_at: Some(next_scan_dt),
                                    mode: "idle".to_string(),
                                    ..HeartbeatUpdate::default()
                                })
                                .await;
                        }
                    }
                }
                _ = tokio::time::sleep(tick) => {
                    // Fallback check every 10s for single-rejudge rows in case a NOTIFY was missed
                    if last_poll.elapsed() >= Duration::from_secs(10) {
                        last_poll = Instant::now();
                        if let Ok(pending_targeted) = store.fetch_unjudged_sessions(1, "", false, true, 0, false).await {
                            let has_targeted = pending_targeted.iter().any(|r| {
                                matches!(
                                    r.get("judged_by_model").and_then(Value::as_str),
                                    Some("pending_single_rejudge" | "pending_privacy_rescan")
                                )
                            });
                            if has_targeted {
                                run_llm_judge_batch(store, true, true, true, dry_run).await;
                            }
                        }
                    }
                    // Quiet 60s idle heartbeat (zero disk I/O on trace mounts)
                    if last_heartbeat.elapsed() >= Duration::from_secs(60) {
                        last_heartbeat = Instant::now();
                        if !dry_run {
                            let _ = store
                                .upsert_worker_heartbeat(&HeartbeatUpdate {
                                    scan_interval_sec: interval_sec,
                                    next_scan_at: Some(next_scan_dt),
                                    mode: "idle".to_string(),
                                    ..HeartbeatUpdate::default()
                                })
                                .await;
                        }
                    }
                }
            }
        }
    }

    listen_stop.store(true, Ordering::SeqCst);
    listen_handle.abort();

    if stop_requested && !dry_run && is_archive_backup_dirty() {
        info!("flushing dirty archive backup before exit...");
        maybe_run_archive_backup(store, true, true, None, None).await;
    }

    Ok(())
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).ok();
        let mut int = signal(SignalKind::interrupt()).ok();
        match (term.as_mut(), int.as_mut()) {
            (Some(t), Some(i)) => {
                tokio::select! {
                    _ = t.recv() => {}
                    _ = i.recv() => {}
                }
            }
            (Some(t), None) => {
                let _ = t.recv().await;
            }
            (None, Some(i)) => {
                let _ = i.recv().await;
            }
            (None, None) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

// =============================================================================
// Lightweight Pure-Rust PostgreSQL v3 `LISTEN` Client (SCRAM-SHA-256/Cleartext/Trust)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct PgConnInfo {
    host: String,
    port: u16,
    user: String,
    password: String,
    database: String,
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_pg_conn_info(url: &str) -> Option<PgConnInfo> {
    let rest = url
        .trim()
        .strip_prefix("postgresql://")
        .or_else(|| url.trim().strip_prefix("postgres://"))?;
    let without_query = rest.split('?').next().unwrap_or(rest);
    let (auth_part, host_db) = match without_query.rsplit_once('@') {
        Some((a, h)) => (Some(a), h),
        None => (None, without_query),
    };
    let (user, password) = match auth_part {
        Some(a) => match a.split_once(':') {
            Some((u, p)) => (percent_decode(u), percent_decode(p)),
            None => (percent_decode(a), String::new()),
        },
        None => ("postgres".to_string(), String::new()),
    };
    let (host_port, db_raw) = match host_db.split_once('/') {
        Some((hp, d)) => (hp, d),
        None => (host_db, user.as_str()),
    };
    let (host, port) = if host_port.starts_with('[') {
        // IPv6 `[::1]:5432`
        if let Some((h, p)) = host_port.rsplit_once("]:") {
            (
                h.trim_start_matches('[').to_string(),
                p.parse::<u16>().unwrap_or(5432),
            )
        } else {
            (host_port.trim_matches(|c| c == '[' || c == ']').to_string(), 5432)
        }
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        (h.to_string(), p.parse::<u16>().unwrap_or(5432))
    } else {
        (host_port.to_string(), 5432)
    };
    if host.is_empty() {
        return None;
    }
    let database = if db_raw.is_empty() {
        user.clone()
    } else {
        percent_decode(db_raw)
    };
    Some(PgConnInfo {
        host,
        port,
        user,
        password,
        database,
    })
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let h = Sha256::digest(key);
        k_block[..32].copy_from_slice(&h);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha256(password, &salt_block);
    let mut acc = u;
    for _ in 1..iterations {
        u = hmac_sha256(password, &u);
        for (a, b) in acc.iter_mut().zip(u.iter()) {
            *a ^= *b;
        }
    }
    acc
}

fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_decode(input: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !clean.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let v0 = val(chunk[0])?;
        let v1 = val(chunk[1])?;
        out.push((v0 << 2) | (v1 >> 4));
        if chunk[2] != b'=' {
            let v2 = val(chunk[2])?;
            out.push((v1 << 4) | (v2 >> 2));
            if chunk[3] != b'=' {
                let v3 = val(chunk[3])?;
                out.push((v2 << 6) | v3);
            }
        }
    }
    Some(out)
}

fn parse_pg_notification_payload(body: &[u8]) -> Option<(String, String)> {
    // NotificationResponse ('A'): 4-byte backend PID + C-string channel + C-string payload
    if body.len() < 6 {
        return None;
    }
    let rest = &body[4..];
    let nul1 = rest.iter().position(|&b| b == 0)?;
    let channel = String::from_utf8_lossy(&rest[..nul1]).into_owned();
    let after = &rest[nul1 + 1..];
    let nul2 = after.iter().position(|&b| b == 0).unwrap_or(after.len());
    let payload = String::from_utf8_lossy(&after[..nul2]).into_owned();
    Some((channel, payload))
}

async fn pg_read_frame(stream: &mut TcpStream) -> Result<(u8, Vec<u8>), String> {
    let mut hdr = [0u8; 5];
    stream
        .read_exact(&mut hdr)
        .await
        .map_err(|e| format!("pg read header: {e}"))?;
    let mtype = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    if !(4..=4 * 1024 * 1024).contains(&len) {
        return Err(format!("invalid pg frame length: {len}"));
    }
    let mut body = vec![0u8; len - 4];
    stream
        .read_exact(&mut body)
        .await
        .map_err(|e| format!("pg read body: {e}"))?;
    Ok((mtype, body))
}

async fn pg_write_msg(stream: &mut TcpStream, mtype: u8, body: &[u8]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(5 + body.len());
    buf.push(mtype);
    buf.extend_from_slice(&((body.len() + 4) as u32).to_be_bytes());
    buf.extend_from_slice(body);
    stream
        .write_all(&buf)
        .await
        .map_err(|e| format!("pg write msg: {e}"))
}

async fn pg_listen_once(
    info: &PgConnInfo,
    channel: &str,
    tx: &mpsc::UnboundedSender<String>,
    stop: &AtomicBool,
) -> Result<(), String> {
    let mut stream = TcpStream::connect((info.host.as_str(), info.port))
        .await
        .map_err(|e| format!("pg connect: {e}"))?;

    // Send v3 StartupMessage
    let mut startup = Vec::new();
    startup.extend_from_slice(&196_608u32.to_be_bytes()); // protocol 3.0
    startup.extend_from_slice(b"user\0");
    startup.extend_from_slice(info.user.as_bytes());
    startup.push(0);
    startup.extend_from_slice(b"database\0");
    startup.extend_from_slice(info.database.as_bytes());
    startup.push(0);
    startup.push(0);
    let mut frame = Vec::with_capacity(4 + startup.len());
    frame.extend_from_slice(&((startup.len() + 4) as u32).to_be_bytes());
    frame.extend_from_slice(&startup);
    stream
        .write_all(&frame)
        .await
        .map_err(|e| format!("pg startup write: {e}"))?;

    let client_nonce = uuid::Uuid::new_v4().simple().to_string();
    let client_first_bare = format!("n=,r={client_nonce}");
    let mut auth_msg_ready = false;

    while !auth_msg_ready {
        let (mtype, body) = pg_read_frame(&mut stream).await?;
        match mtype {
            b'R' => {
                if body.len() < 4 {
                    return Err("short auth frame".to_string());
                }
                let code = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                match code {
                    0 => {} // AuthenticationOk
                    3 => {
                        // CleartextPassword
                        let mut pw = info.password.as_bytes().to_vec();
                        pw.push(0);
                        pg_write_msg(&mut stream, b'p', &pw).await?;
                    }
                    10 => {
                        // SASL (SCRAM-SHA-256)
                        let client_first = format!("n,,{client_first_bare}");
                        let mut resp = Vec::new();
                        resp.extend_from_slice(b"SCRAM-SHA-256\0");
                        resp.extend_from_slice(&(client_first.len() as u32).to_be_bytes());
                        resp.extend_from_slice(client_first.as_bytes());
                        pg_write_msg(&mut stream, b'p', &resp).await?;
                    }
                    11 => {
                        // SASLContinue (server-first-message)
                        let server_first = String::from_utf8_lossy(&body[4..]).into_owned();
                        let mut s_nonce = "";
                        let mut s_salt_b64 = "";
                        let mut iters: u32 = 4096;
                        for part in server_first.split(',') {
                            if let Some(v) = part.strip_prefix("r=") {
                                s_nonce = v;
                            } else if let Some(v) = part.strip_prefix("s=") {
                                s_salt_b64 = v;
                            } else if let Some(v) = part.strip_prefix("i=") {
                                iters = v.parse::<u32>().unwrap_or(4096);
                            }
                        }
                        if !s_nonce.starts_with(&client_nonce) {
                            return Err("SCRAM server nonce mismatch".to_string());
                        }
                        let salt = b64_decode(s_salt_b64)
                            .ok_or_else(|| "invalid SCRAM salt base64".to_string())?;
                        let salted_pw =
                            pbkdf2_hmac_sha256(info.password.as_bytes(), &salt, iters);
                        let client_key = hmac_sha256(&salted_pw, b"Client Key");
                        let stored_key = Sha256::digest(client_key);
                        let client_final_no_proof = format!("c=biws,r={s_nonce}");
                        let auth_message = format!(
                            "{client_first_bare},{server_first},{client_final_no_proof}"
                        );
                        let client_sig = hmac_sha256(&stored_key, auth_message.as_bytes());
                        let mut client_proof = [0u8; 32];
                        for i in 0..32 {
                            client_proof[i] = client_key[i] ^ client_sig[i];
                        }
                        let client_final =
                            format!("{client_final_no_proof},p={}", b64_encode(&client_proof));
                        pg_write_msg(&mut stream, b'p', client_final.as_bytes()).await?;
                    }
                    12 => {} // SASLFinal
                    other => {
                        return Err(format!("unsupported PG auth code {other} for LISTEN"));
                    }
                }
            }
            b'Z' => auth_msg_ready = true,
            b'E' => return Err("PostgreSQL error during LISTEN startup".to_string()),
            _ => {}
        }
    }

    // Issue LISTEN trace_scan_wake;
    let listen_sql = format!("LISTEN {channel};\0");
    pg_write_msg(&mut stream, b'Q', listen_sql.as_bytes()).await?;

    let mut keepalive = tokio::time::interval(Duration::from_secs(45));
    keepalive.tick().await;

    while !stop.load(Ordering::Relaxed) {
        tokio::select! {
            _ = keepalive.tick() => {
                pg_write_msg(&mut stream, b'Q', b";\0").await?;
            }
            frame_res = pg_read_frame(&mut stream) => {
                let (mtype, body) = frame_res?;
                if mtype == b'A' {
                    if let Some((ch, payload)) = parse_pg_notification_payload(&body) {
                        if ch == channel {
                            let _ = tx.send(payload);
                        }
                    }
                } else if mtype == b'E' {
                    return Err("PostgreSQL error on LISTEN connection".to_string());
                }
            }
        }
    }
    Ok(())
}

async fn pg_listen_loop(
    db_url: String,
    channel: &'static str,
    tx: mpsc::UnboundedSender<String>,
    stop: Arc<AtomicBool>,
) {
    let Some(info) = parse_pg_conn_info(&db_url) else {
        warn!("could not parse DATABASE_URL for PG LISTEN; falling back to DB wake polling");
        return;
    };
    let mut backoff = 2u64;
    while !stop.load(Ordering::Relaxed) {
        match pg_listen_once(&info, channel, &tx, &stop).await {
            Ok(()) => break,
            Err(e) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                warn!("PG LISTEN({channel}) disconnected ({e}); reconnecting in {backoff}s");
                tokio::time::sleep(Duration::from_secs(backoff)).await;
                backoff = (backoff * 2).min(30);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn parse_pg_url_and_notification_frame() {
        let info = parse_pg_conn_info(
            "postgresql://traces:my%40pw@127.0.0.1:5433/agent_traces?sslmode=disable",
        )
        .expect("parse url");
        assert_eq!(info.user, "traces");
        assert_eq!(info.password, "my@pw");
        assert_eq!(info.host, "127.0.0.1");
        assert_eq!(info.port, 5433);
        assert_eq!(info.database, "agent_traces");

        let mut frame = Vec::new();
        frame.extend_from_slice(&42u32.to_be_bytes());
        frame.extend_from_slice(b"trace_scan_wake\0force_scan\0");
        let (ch, payload) = parse_pg_notification_payload(&frame).expect("notify");
        assert_eq!(ch, "trace_scan_wake");
        assert_eq!(payload, "force_scan");
    }

    #[test]
    fn scram_base64_and_pbkdf2_match_rfc_vectors() {
        assert_eq!(b64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(b64_decode("Zm9vYmFy").as_deref(), Some(&b"foobar"[..]));
        // RFC 7677 / SCRAM-SHA-256 vector: password="pencil", salt=b64("QSXCR+Q6sek8bf92"), i=4096
        let salt = b64_decode("QSXCR+Q6sek8bf92").expect("salt");
        let salted = pbkdf2_hmac_sha256(b"pencil", &salt, 4096);
        assert_eq!(
            hex::encode(salted),
            "a97517ae572f9dac71586d340dd460562a11da09d4a6e5f9afedc4675add8556"
        );
        // Standard PBKDF2-HMAC-SHA256 vector: password="password", salt="salt", i=4096
        let salted2 = pbkdf2_hmac_sha256(b"password", b"salt", 4096);
        assert_eq!(
            hex::encode(salted2),
            "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
        );
    }

    #[test]
    fn empty_mount_guard_and_regex_quarantine_logic() {
        assert!(!should_tombstone_missing(0, 10));
        assert!(should_tombstone_missing(0, 2));
        assert!(should_tombstone_missing(1, 50));

        let safe_row = json!({
            "assistant_turn_count": 10,
            "task_type": "bugfix",
            "metadata": {"privacy": {"assistant_secret_hits": 1, "assistant_secret_turns": 1}}
        });
        assert!(!regex_must_quarantine_row(&safe_row));

        let sens_row = json!({
            "assistant_turn_count": 10,
            "task_type": "non_coding",
            "metadata": {"privacy": {}}
        });
        assert!(regex_must_quarantine_row(&sens_row));

        let short_secret = json!({
            "assistant_turn_count": 2,
            "task_type": "feature",
            "metadata": {"privacy": {"assistant_secret_hits": 1}}
        });
        assert!(regex_must_quarantine_row(&short_secret));
    }

    #[test]
    fn discover_entries_and_sqlite_signature_in_temp_dir() {
        let tmp = std::env::temp_dir().join(format!("atc_worker_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(tmp.join("claude/proj")).unwrap();
        File::create(tmp.join("claude/proj/s1.jsonl"))
            .unwrap()
            .write_all(b"{}\n")
            .unwrap();
        let claude = discover_file_agent_entries("claude-code", &tmp.join("claude"));
        assert_eq!(claude.len(), 1);

        // Copilot prefers events.jsonl over flat <uuid>.jsonl
        fs::create_dir_all(tmp.join("copilot/session-state/abc")).unwrap();
        File::create(tmp.join("copilot/session-state/abc.jsonl"))
            .unwrap()
            .write_all(b"{}\n")
            .unwrap();
        File::create(tmp.join("copilot/session-state/abc/events.jsonl"))
            .unwrap()
            .write_all(b"{}\n")
            .unwrap();
        let copilot = discover_file_agent_entries("copilot-cli", &tmp.join("copilot"));
        assert_eq!(copilot.len(), 1);
        assert!(copilot[0].0.ends_with("events.jsonl"));

        // Antigravity prefers transcript_full.jsonl over transcript.jsonl
        fs::create_dir_all(tmp.join("agy/conv1/.system_generated/logs")).unwrap();
        File::create(tmp.join("agy/conv1/.system_generated/logs/transcript.jsonl"))
            .unwrap()
            .write_all(b"{}\n")
            .unwrap();
        File::create(tmp.join("agy/conv1/.system_generated/logs/transcript_full.jsonl"))
            .unwrap()
            .write_all(b"{}\n")
            .unwrap();
        let agy = discover_file_agent_entries("antigravity", &tmp.join("agy"));
        assert_eq!(agy.len(), 1);
        assert!(agy[0].0.ends_with("transcript_full.jsonl"));

        // SQLite signature combines db + wal sizes
        fs::create_dir_all(tmp.join("oc")).unwrap();
        File::create(tmp.join("oc/opencode.db"))
            .unwrap()
            .write_all(&[0u8; 100])
            .unwrap();
        File::create(tmp.join("oc/opencode.db-wal"))
            .unwrap()
            .write_all(&[0u8; 50])
            .unwrap();
        let (_, _, sz) = get_sqlite_signature(&tmp.join("oc"), "opencode.db").expect("sig");
        assert_eq!(sz, 150);

        // Multi-root splitting deduplicates and preserves order
        let multi = env::join_paths([tmp.join("agy"), tmp.join("agy_desktop"), tmp.join("agy")])
            .expect("join_paths");
        let resolved = resolve_agent_roots("claude-code", Path::new(&multi));
        assert_eq!(resolved, vec![tmp.join("agy"), tmp.join("agy_desktop")]);

        let _ = fs::remove_dir_all(&tmp);
    }
}
