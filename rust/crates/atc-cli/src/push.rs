//! Native multi-agent laptop trace pusher (`atc push`).
//!
//! Drop-in Rust replacement for `laptop/push_traces.py`, extended across all 7 coding-agent
//! harnesses (`claude-code`, `codex`, `opencode`, `kilo`, `antigravity`, `omp`, `copilot-cli`):
//! - Incremental file/DB tracking (`~/.trace-push-agent/state.json`) checkpointed atomically
//!   after every accepted chunk (100% compatible with `laptop/push_traces.py` state format)
//! - Bounded gzipped JSON chunk uploads (`Content-Encoding: gzip`, default <=15 sessions / <=8 MB)
//! - Bearer token authentication (`Authorization: Bearer <INGEST_TOKEN>`)
//! - Optional `--insecure` for self-signed LAN TLS certificates and `--dry-run` preview

use crate::worker::{
    default_trace_roots, discover_file_agent_entries, get_sqlite_signature, parse_config_from_env,
    parse_file_agent_path, parse_sqlite_agent_db, resolve_agent_roots, resolve_home_dir,
    ALL_AGENTS, FILE_AGENTS, SQLITE_AGENTS,
};
use atc_core::parsers::opencode::SqliteIncrementalFilter;
use atc_core::parsers::NormalizedSession;
use clap::Args;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// CLI arguments for `atc push`.
#[derive(Debug, Clone, Args)]
pub struct PushArgs {
    /// Target collector server base URL (e.g. https://100.x.y.z:8430 or http://...)
    #[arg(long, visible_alias = "url", env = "ATC_SERVER_URL")]
    pub server: String,

    /// Bearer ingest token matching server `INGEST_TOKEN`
    #[arg(long, env = "INGEST_TOKEN")]
    pub token: String,

    /// Device namespace prefix (defaults to local hostname)
    #[arg(long)]
    pub device_id: Option<String>,

    /// Comma-separated agent list (default: all 7 harnesses)
    #[arg(long, value_delimiter = ',')]
    pub agents: Vec<String>,

    /// Checkpoint state JSON file path (default: ~/.trace-push-agent/state.json)
    #[arg(long, visible_alias = "state-path")]
    pub state_file: Option<PathBuf>,

    /// Max sessions per HTTP POST chunk
    #[arg(long, default_value_t = 15)]
    pub batch_sessions: usize,

    /// Max uncompressed MiB per HTTP POST chunk
    #[arg(long, default_value_t = 8.0)]
    pub batch_mb: f64,

    /// Disable gzip request compression
    #[arg(long, default_value_t = false)]
    pub no_gzip: bool,

    /// Allow self-signed LAN HTTPS certificates
    #[arg(long, default_value_t = false)]
    pub insecure: bool,

    /// Discover & parse without uploading or updating the state file
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Ignore state checkpoints and re-push all discovered traces
    #[arg(long, default_value_t = false)]
    pub force: bool,

    /// Override Claude projects directory
    #[arg(long)]
    pub claude_dir: Option<PathBuf>,

    /// Override Codex directory
    #[arg(long)]
    pub codex_dir: Option<PathBuf>,

    /// Override OpenCode directory
    #[arg(long)]
    pub opencode_dir: Option<PathBuf>,

    /// Override Kilo directory
    #[arg(long)]
    pub kilo_dir: Option<PathBuf>,

    /// Override Antigravity CLI brain directory
    #[arg(long)]
    pub antigravity_dir: Option<PathBuf>,

    /// Override Antigravity Desktop brain directory
    #[arg(long)]
    pub antigravity_desktop_dir: Option<PathBuf>,

    /// Override OMP directory
    #[arg(long)]
    pub omp_dir: Option<PathBuf>,

    /// Override Copilot CLI directory
    #[arg(long)]
    pub copilot_dir: Option<PathBuf>,

    /// Override Hermes directory
    #[arg(long)]
    pub hermes_dir: Option<PathBuf>,

    /// Override ZCode directory
    #[arg(long)]
    pub zcode_dir: Option<PathBuf>,

    /// Override Cline directory
    #[arg(long)]
    pub cline_dir: Option<PathBuf>,

    /// Override Pi directory
    #[arg(long)]
    pub pi_dir: Option<PathBuf>,

    /// Override Gemini CLI tmp directory
    #[arg(long)]
    pub gemini_cli_dir: Option<PathBuf>,

    /// Override Goose directory
    #[arg(long)]
    pub goose_dir: Option<PathBuf>,

    /// Override Crush directory
    #[arg(long)]
    pub crush_dir: Option<PathBuf>,

    /// Override Kimi Code directory
    #[arg(long)]
    pub kimi_dir: Option<PathBuf>,

    /// Override Qwen Code directory
    #[arg(long)]
    pub qwen_dir: Option<PathBuf>,

    /// Override Mistral Vibe directory
    #[arg(long)]
    pub vibe_dir: Option<PathBuf>,

    /// Override OpenHands directory
    #[arg(long)]
    pub openhands_dir: Option<PathBuf>,

    /// Override OpenClaw directory
    #[arg(long)]
    pub openclaw_dir: Option<PathBuf>,
}

/// Checkpoint state compatible with `laptop/push_traces.py` (`{"files": {path: [mtime_ns, size]}}`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PushState {
    #[serde(default)]
    pub files: HashMap<String, [i64; 2]>,
}

/// Summary statistics returned by [`run_push_with_stats`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PushStats {
    pub files_scanned: usize,
    pub files_skipped: usize,
    pub sessions_pushed: usize,
    pub chunks_sent: usize,
    pub bytes_sent: usize,
}

pub fn default_state_path() -> PathBuf {
    resolve_home_dir()
        .join(".trace-push-agent")
        .join("state.json")
}

pub fn detect_device_id() -> String {
    for key in ["ATC_DEVICE_ID", "HOSTNAME", "COMPUTERNAME"] {
        if let Ok(v) = std::env::var(key) {
            let clean = v.trim().split('.').next().unwrap_or("").trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    if let Ok(output) = std::process::Command::new("hostname").output() {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout);
            let clean = s.trim().split('.').next().unwrap_or("").trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    "laptop".to_string()
}

pub fn load_state(path: &Path) -> PushState {
    match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str::<PushState>(&raw).unwrap_or_default(),
        Err(_) => PushState::default(),
    }
}

pub fn save_state(state: &PushState, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create state dir {}: {e}", parent.display()))?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let encoded = serde_json::to_string(state)
        .map_err(|e| format!("failed to serialize push state: {e}"))?;
    fs::write(&tmp, encoded)
        .map_err(|e| format!("failed to write temp state {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to rename state file {}: {e}", path.display())
    })?;
    Ok(())
}

/// Convert a parsed [`NormalizedSession`] into the JSON item schema expected by `POST /api/ingest`.
pub fn session_to_ingest_payload(session: &NormalizedSession) -> Value {
    let mut obj = Map::new();
    obj.insert("agent".to_string(), json!(session.agent));
    obj.insert("raw_session_id".to_string(), json!(session.raw_session_id));
    obj.insert("cwd".to_string(), json!(session.cwd));
    obj.insert("title".to_string(), json!(session.title));
    obj.insert("model".to_string(), json!(session.primary_model));
    obj.insert("messages".to_string(), Value::Array(session.messages.clone()));
    obj.insert("input_tokens".to_string(), json!(session.input_tokens));
    obj.insert("output_tokens".to_string(), json!(session.output_tokens));
    if let Some(ref st) = session.started_at {
        obj.insert("started_at".to_string(), json!(st));
    }
    if let Some(ref up) = session.updated_at {
        obj.insert("updated_at".to_string(), json!(up));
    }
    if session.is_subagent {
        obj.insert("is_subagent".to_string(), json!(true));
    }
    if let Some(ref parent) = session.parent_session_id {
        if !parent.is_empty() {
            obj.insert("parent_session_id".to_string(), json!(parent));
        }
    }
    Value::Object(obj)
}

/// Encode an ingest batch into raw or gzipped JSON bytes. Returns `(body_bytes, is_gzipped)`.
pub fn build_ingest_body(
    sessions: &[Value],
    device_id: &str,
    use_gzip: bool,
) -> Result<(Vec<u8>, bool), String> {
    let mut payload = Map::new();
    payload.insert("sessions".to_string(), Value::Array(sessions.to_vec()));
    if !device_id.is_empty() {
        payload.insert("device_id".to_string(), json!(device_id));
    }
    let raw_bytes = serde_json::to_vec(&Value::Object(payload))
        .map_err(|e| format!("failed to serialize ingest payload: {e}"))?;

    if use_gzip && raw_bytes.len() >= 512 {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::new(5));
        encoder
            .write_all(&raw_bytes)
            .map_err(|e| format!("gzip write failed: {e}"))?;
        let compressed = encoder
            .finish()
            .map_err(|e| format!("gzip finish failed: {e}"))?;
        Ok((compressed, true))
    } else {
        Ok((raw_bytes, false))
    }
}

/// A planned upload chunk pairing serialized session objects with the source file signatures
/// that can be checkpointed once the chunk is accepted by the server.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PlannedChunk {
    pub sessions: Vec<Value>,
    pub completed_sigs: Vec<(String, [i64; 2])>,
    pub estimated_bytes: usize,
}

/// Group `(source_key, sig, parsed_sessions)` items into bounded chunks respecting
/// `max_sessions` and `max_chunk_bytes`. A source file's checkpoint signature is attached to the
/// LAST chunk containing its sessions so partial crashes never skip un-uploaded sessions!
pub fn plan_push_chunks(
    source_batches: Vec<(String, [i64; 2], Vec<Value>)>,
    max_sessions: usize,
    max_chunk_bytes: usize,
) -> (Vec<PlannedChunk>, Vec<(String, [i64; 2])>) {
    let max_sessions = max_sessions.max(1);
    let max_chunk_bytes = max_chunk_bytes.max(256 * 1024);

    let mut chunks: Vec<PlannedChunk> = Vec::new();
    let mut empty_sigs: Vec<(String, [i64; 2])> = Vec::new();

    let mut cur_sessions: Vec<Value> = Vec::new();
    let mut cur_sigs: Vec<(String, [i64; 2])> = Vec::new();
    let mut cur_bytes = 0usize;

    for (src_key, sig, sessions) in source_batches {
        if sessions.is_empty() {
            empty_sigs.push((src_key, sig));
            continue;
        }
        let total_in_src = sessions.len();
        for (idx, item) in sessions.into_iter().enumerate() {
            let est_sz = serde_json::to_vec(&item).map(|b| b.len()).unwrap_or(512);
            if !cur_sessions.is_empty()
                && (cur_sessions.len() >= max_sessions || cur_bytes + est_sz > max_chunk_bytes)
            {
                chunks.push(PlannedChunk {
                    sessions: std::mem::take(&mut cur_sessions),
                    completed_sigs: std::mem::take(&mut cur_sigs),
                    estimated_bytes: cur_bytes,
                });
                cur_bytes = 0;
            }
            cur_sessions.push(item);
            cur_bytes += est_sz;
            if idx + 1 == total_in_src {
                cur_sigs.push((src_key.clone(), sig));
            }
        }
    }

    if !cur_sessions.is_empty() {
        chunks.push(PlannedChunk {
            sessions: cur_sessions,
            completed_sigs: cur_sigs,
            estimated_bytes: cur_bytes,
        });
    }

    (chunks, empty_sigs)
}

async fn post_ingest_chunk(
    http: &reqwest::Client,
    server_url: &str,
    token: &str,
    sessions: &[Value],
    device_id: &str,
    use_gzip: bool,
) -> Result<(usize, usize), String> {
    let (body, is_gzipped) = build_ingest_body(sessions, device_id, use_gzip)?;
    let bytes_len = body.len();
    let endpoint = format!("{}/api/ingest", server_url.trim_end_matches('/'));

    let mut req = http
        .post(&endpoint)
        .header("Content-Type", "application/json")
        .bearer_auth(token);
    if is_gzipped {
        req = req.header("Content-Encoding", "gzip");
    }

    let resp = req
        .body(body)
        .send()
        .await
        .map_err(|e| format!("POST {endpoint} failed: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!(
            "POST {endpoint} returned HTTP {}: {}",
            status.as_u16(),
            text.chars().take(300).collect::<String>()
        ));
    }
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON from {endpoint}: {e}"))?;
    let accepted = parsed
        .get("accepted")
        .and_then(Value::as_u64)
        .unwrap_or(sessions.len() as u64) as usize;
    Ok((accepted, bytes_len))
}

fn resolve_roots(args: &PushArgs) -> HashMap<String, PathBuf> {
    let mut roots = default_trace_roots();
    if let Some(ref d) = args.claude_dir {
        roots.insert("claude-code".to_string(), d.clone());
    }
    if let Some(ref d) = args.codex_dir {
        roots.insert("codex".to_string(), d.clone());
    }
    if let Some(ref d) = args.opencode_dir {
        roots.insert("opencode".to_string(), d.clone());
    }
    if let Some(ref d) = args.kilo_dir {
        roots.insert("kilo".to_string(), d.clone());
    }
    if let Some(ref d) = args.antigravity_dir {
        roots.insert("antigravity".to_string(), d.clone());
    }
    if let Some(ref d) = args.omp_dir {
        roots.insert("omp".to_string(), d.clone());
    }
    if let Some(ref d) = args.copilot_dir {
        roots.insert("copilot-cli".to_string(), d.clone());
    }
    if let Some(ref d) = args.hermes_dir {
        roots.insert("hermes".to_string(), d.clone());
    }
    if let Some(ref d) = args.zcode_dir {
        roots.insert("zcode".to_string(), d.clone());
    }
    if let Some(ref d) = args.cline_dir {
        roots.insert("cline".to_string(), d.clone());
    }
    if let Some(ref d) = args.pi_dir {
        roots.insert("pi".to_string(), d.clone());
    }
    if let Some(ref d) = args.gemini_cli_dir {
        roots.insert("gemini-cli".to_string(), d.clone());
    }
    if let Some(ref d) = args.goose_dir {
        roots.insert("goose".to_string(), d.clone());
    }
    if let Some(ref d) = args.crush_dir {
        roots.insert("crush".to_string(), d.clone());
    }
    if let Some(ref d) = args.kimi_dir {
        roots.insert("kimi-code".to_string(), d.clone());
    }
    if let Some(ref d) = args.qwen_dir {
        roots.insert("qwen-code".to_string(), d.clone());
    }
    if let Some(ref d) = args.vibe_dir {
        roots.insert("mistral-vibe".to_string(), d.clone());
    }
    if let Some(ref d) = args.openhands_dir {
        roots.insert("openhands".to_string(), d.clone());
    }
    if let Some(ref d) = args.openclaw_dir {
        roots.insert("openclaw".to_string(), d.clone());
    }
    roots
}

fn selected_agents(args: &PushArgs) -> Result<HashSet<String>, String> {
    if args.agents.is_empty() {
        return Ok(ALL_AGENTS.iter().map(|s| s.to_string()).collect());
    }
    let mut set = HashSet::new();
    for raw in &args.agents {
        let a = raw.trim().to_ascii_lowercase();
        if a.is_empty() {
            continue;
        }
        if !ALL_AGENTS.contains(&a.as_str()) {
            return Err(format!(
                "unknown agent '{a}' (supported: {})",
                ALL_AGENTS.join(", ")
            ));
        }
        set.insert(a);
    }
    if set.is_empty() {
        return Ok(ALL_AGENTS.iter().map(|s| s.to_string()).collect());
    }
    Ok(set)
}

/// Run the native laptop trace push and return detailed stats.
pub async fn run_push_with_stats(args: PushArgs) -> Result<PushStats, String> {
    if args.server.trim().is_empty() {
        return Err("--server must not be empty".to_string());
    }
    if args.token.trim().is_empty() && !args.dry_run {
        return Err("--token (or INGEST_TOKEN) must not be empty".to_string());
    }

    let agents = selected_agents(&args)?;
    let roots = resolve_roots(&args);
    let state_path = args.state_file.clone().unwrap_or_else(default_state_path);
    let device_id = args
        .device_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(detect_device_id);
    let max_sessions = args.batch_sessions.max(1);
    let max_chunk_bytes = ((args.batch_mb.max(0.25)) * 1024.0 * 1024.0) as usize;
    let use_gzip = !args.no_gzip;

    let mut state = if args.force {
        PushState::default()
    } else {
        load_state(&state_path)
    };
    let parse_cfg = Arc::new(parse_config_from_env());

    let mut stats = PushStats::default();
    let mut source_batches: Vec<(String, [i64; 2], Vec<Value>)> = Vec::new();

    // 1. File-based agents
    for &agent_name in FILE_AGENTS {
        if !agents.contains(agent_name) {
            continue;
        }
        let Some(root_dir) = roots.get(agent_name) else {
            continue;
        };
        let mut agent_roots = resolve_agent_roots(agent_name, root_dir);
        if agent_name == "antigravity" {
            if let Some(ref d) = args.antigravity_desktop_dir {
                if !agent_roots.contains(d) {
                    agent_roots.push(d.clone());
                }
            }
        }
        let mut entries: Vec<(String, i64, i64)> = Vec::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        for rdir in agent_roots {
            if !rdir.is_dir() {
                continue;
            }
            let root_clone = rdir.clone();
            let ag_owned = agent_name.to_string();
            let part = tokio::task::spawn_blocking(move || {
                discover_file_agent_entries(&ag_owned, &root_clone)
            })
            .await
            .map_err(|e| format!("discovery error for {agent_name}: {e}"))?;
            for item in part {
                if seen_paths.insert(item.0.clone()) {
                    entries.push(item);
                }
            }
        }
        if entries.is_empty() {
            continue;
        }

        for (path, mtime_ns, size_b) in entries {
            let sig = [mtime_ns, size_b];
            if !args.force && state.files.get(&path) == Some(&sig) {
                stats.files_skipped += 1;
                continue;
            }
            stats.files_scanned += 1;
            let p_clone = path.clone();
            let ag_clone = agent_name.to_string();
            let cfg_clone = parse_cfg.clone();
            let parsed = tokio::task::spawn_blocking(move || {
                parse_file_agent_path(&ag_clone, &p_clone, &cfg_clone)
            })
            .await
            .map_err(|e| format!("parse join error for {path}: {e}"))?;

            let payload_items: Vec<Value> = parsed.iter().map(session_to_ingest_payload).collect();
            source_batches.push((path, sig, payload_items));
        }
    }

    // 2. SQLite-based agents (opencode, kilo)
    for &(sq_agent, db_filename) in SQLITE_AGENTS {
        if !agents.contains(sq_agent) {
            continue;
        }
        let Some(sq_root) = roots.get(sq_agent) else {
            continue;
        };
        if !sq_root.is_dir() {
            continue;
        }
        let Some((db_path, mtime_ns, size_b)) = get_sqlite_signature(sq_root, db_filename) else {
            continue;
        };
        let sig = [mtime_ns, size_b];
        if !args.force && state.files.get(&db_path) == Some(&sig) {
            stats.files_skipped += 1;
            continue;
        }
        stats.files_scanned += 1;
        let root_str = sq_root.to_string_lossy().into_owned();
        let ag_clone = sq_agent.to_string();
        let cfg_clone = parse_cfg.clone();
        let parsed = tokio::task::spawn_blocking(move || {
            parse_sqlite_agent_db(
                &ag_clone,
                &root_str,
                &SqliteIncrementalFilter::default(),
                &cfg_clone,
            )
        })
        .await
        .map_err(|e| format!("sqlite parse join error for {sq_agent}: {e}"))?;

        let payload_items: Vec<Value> = parsed.iter().map(session_to_ingest_payload).collect();
        source_batches.push((db_path, sig, payload_items));
    }

    let (chunks, empty_sigs) = plan_push_chunks(source_batches, max_sessions, max_chunk_bytes);

    if args.dry_run {
        let total_sessions: usize = chunks.iter().map(|c| c.sessions.len()).sum();
        info!(
            "[dry-run] would push {total_sessions} session(s) in {} chunk(s) to {} (device_id={device_id}, skipped {} unchanged file(s))",
            chunks.len(),
            args.server,
            stats.files_skipped
        );
        stats.sessions_pushed = total_sessions;
        stats.chunks_sent = chunks.len();
        return Ok(stats);
    }

    for (k, sig) in empty_sigs {
        state.files.insert(k, sig);
    }

    if chunks.is_empty() {
        if let Err(e) = save_state(&state, &state_path) {
            warn!("failed to persist push state: {e}");
        }
        println!("0 new/updated sessions");
        return Ok(stats);
    }

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .connect_timeout(Duration::from_secs(15))
        .danger_accept_invalid_certs(args.insecure)
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))?;

    for chunk in chunks {
        let (accepted, bytes_sent) = post_ingest_chunk(
            &http,
            &args.server,
            &args.token,
            &chunk.sessions,
            &device_id,
            use_gzip,
        )
        .await?;
        stats.sessions_pushed += accepted;
        stats.chunks_sent += 1;
        stats.bytes_sent += bytes_sent;
        for (k, sig) in chunk.completed_sigs {
            state.files.insert(k, sig);
        }
        save_state(&state, &state_path)?;
    }

    println!(
        "pushed {} session(s) in {} chunk(s)",
        stats.sessions_pushed, stats.chunks_sent
    );
    Ok(stats)
}

/// Primary CLI entrypoint for `atc push`.
pub async fn run_push(args: PushArgs) -> Result<(), String> {
    run_push_with_stats(args).await.map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use std::io::Read;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn build_ingest_body_compresses_large_payloads_and_skips_tiny_ones() {
        let small = vec![json!({"agent": "claude-code", "raw_session_id": "s1", "messages": []})];
        let (raw_small, gz_small) = build_ingest_body(&small, "macbook", true).expect("small");
        assert!(!gz_small, "<512 byte payloads should not be gzipped");
        let parsed: Value = serde_json::from_slice(&raw_small).expect("json");
        assert_eq!(parsed["device_id"], "macbook");

        let large_msg = "hello world ".repeat(100);
        let big = vec![json!({
            "agent": "claude-code",
            "raw_session_id": "s2",
            "messages": [{"role": "user", "content": large_msg}]
        })];
        let (gz_bytes, is_gz) = build_ingest_body(&big, "macbook", true).expect("big gz");
        assert!(is_gz);
        let mut decoder = GzDecoder::new(&gz_bytes[..]);
        let mut decoded = String::new();
        decoder.read_to_string(&mut decoded).expect("gunzip");
        let parsed_big: Value = serde_json::from_str(&decoded).expect("parsed big");
        assert_eq!(parsed_big["sessions"][0]["raw_session_id"], "s2");

        let (_, no_gz) = build_ingest_body(&big, "macbook", false).expect("no_gzip");
        assert!(!no_gz);
    }

    #[test]
    fn plan_push_chunks_respects_session_and_byte_limits() {
        let mut batches = Vec::new();
        for i in 0..5 {
            batches.push((
                format!("/tmp/file_{i}.jsonl"),
                [1000 + i, 500],
                vec![json!({"raw_session_id": format!("s{i}"), "content": "a".repeat(100)})],
            ));
        }
        batches.push(("/tmp/empty.jsonl".to_string(), [999, 10], vec![]));

        let (chunks, empty_sigs) = plan_push_chunks(batches, 2, 1024 * 1024);
        assert_eq!(empty_sigs.len(), 1);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].sessions.len(), 2);
        assert_eq!(chunks[1].sessions.len(), 2);
        assert_eq!(chunks[2].sessions.len(), 1);
        assert_eq!(chunks[0].completed_sigs.len(), 2);
    }

    #[test]
    fn state_save_and_load_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("atc_push_state_{}.json", uuid::Uuid::new_v4()));
        let mut st = PushState::default();
        st.files.insert("/tmp/a.jsonl".to_string(), [123456, 789]);
        save_state(&st, &tmp).expect("save");
        let loaded = load_state(&tmp);
        assert_eq!(loaded, st);
        let _ = fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn end_to_end_push_gzipped_chunks_and_resume_checkpoints() {
        let tmp = std::env::temp_dir().join(format!("atc_push_e2e_{}", uuid::Uuid::new_v4()));
        let claude_dir = tmp.join("claude_projects/demo");
        fs::create_dir_all(&claude_dir).unwrap();
        let state_path = tmp.join("state.json");

        // Write two minimal Claude Code JSONL sessions (large enough to trigger gzip >= 512 bytes)
        let pad = "verify_rust_push_payload_".repeat(30);
        for sid in ["sess-alpha", "sess-beta"] {
            let p = claude_dir.join(format!("{sid}.jsonl"));
            let lines = format!(
                "{}\n{}\n",
                json!({
                    "type": "user",
                    "uuid": "u1",
                    "cwd": "/tmp/demo-proj",
                    "timestamp": "2026-04-01T10:00:00Z",
                    "message": {"role": "user", "content": format!("Please inspect {sid}: {pad}")}
                }),
                json!({
                    "type": "assistant",
                    "uuid": "a1",
                    "parentUuid": "u1",
                    "timestamp": "2026-04-01T10:00:05Z",
                    "message": {
                        "id": "msg_1",
                        "model": "claude-sonnet-4-5",
                        "content": [{"type": "text", "text": format!("Finished inspecting {sid}: {pad}")}],
                        "usage": {"input_tokens": 120, "output_tokens": 80}
                    }
                })
            );
            fs::write(&p, lines).unwrap();
        }

        // Mock /api/ingest server capturing headers and decompressed payloads
        let received: Arc<Mutex<Vec<(bool, String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recv_clone = received.clone();
        let server_handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let rec = recv_clone.clone();
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 8192];
                    let header_end;
                    let mut content_len = 0usize;
                    let mut auth_hdr = String::new();
                    let mut is_gz = false;
                    loop {
                        let n = stream.read(&mut buf).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        raw.extend_from_slice(&buf[..n]);
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            let hdr_str = String::from_utf8_lossy(&raw[..pos]);
                            for line in hdr_str.lines() {
                                let low = line.to_ascii_lowercase();
                                if let Some(v) = low.strip_prefix("content-length:") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                } else if low.starts_with("authorization:") {
                                    auth_hdr = line.split_once(':').map(|(_, v)| v.trim().to_string()).unwrap_or_default();
                                } else if low.starts_with("content-encoding:") && low.contains("gzip") {
                                    is_gz = true;
                                }
                            }
                            break;
                        }
                    }
                    while raw.len() < header_end + content_len {
                        let n = stream.read(&mut buf).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..n]);
                    }
                    let body_bytes = &raw[header_end..raw.len().min(header_end + content_len)];
                    let json_bytes = if is_gz {
                        let mut dec = GzDecoder::new(body_bytes);
                        let mut out = Vec::new();
                        dec.read_to_end(&mut out).unwrap();
                        out
                    } else {
                        body_bytes.to_vec()
                    };
                    let val: Value = serde_json::from_slice(&json_bytes).unwrap();
                    let accepted = val["sessions"].as_array().map(|a| a.len()).unwrap_or(0);
                    rec.lock().unwrap().push((is_gz, auth_hdr, val));
                    let resp_body = json!({"ok": true, "accepted": accepted}).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let args = PushArgs {
            server: format!("http://{addr}"),
            token: "secret-ingest-tok".to_string(),
            device_id: Some("test-laptop".to_string()),
            agents: vec!["claude-code".to_string()],
            state_file: Some(state_path.clone()),
            batch_sessions: 1, // force 2 chunks!
            batch_mb: 8.0,
            no_gzip: false,
            insecure: false,
            dry_run: false,
            force: false,
            claude_dir: Some(tmp.join("claude_projects")),
            codex_dir: None,
            opencode_dir: None,
            kilo_dir: None,
            antigravity_dir: None,
            antigravity_desktop_dir: None,
            omp_dir: None,
            copilot_dir: None,
            hermes_dir: None,
            zcode_dir: None,
            cline_dir: None,
            pi_dir: None,
            gemini_cli_dir: None,
            goose_dir: None,
            crush_dir: None,
            kimi_dir: None,
            qwen_dir: None,
            vibe_dir: None,
            openhands_dir: None,
            openclaw_dir: None,
        };

        // First push: 2 sessions across 2 gzipped chunks
        let stats1 = run_push_with_stats(args.clone()).await.expect("push 1");
        assert_eq!(stats1.sessions_pushed, 2);
        assert_eq!(stats1.chunks_sent, 2);
        {
            let got = received.lock().unwrap();
            assert_eq!(got.len(), 2);
            for (is_gz, auth, payload) in got.iter() {
                assert!(*is_gz, "chunks >= 512 bytes must be gzipped");
                assert_eq!(auth, "Bearer secret-ingest-tok");
                assert_eq!(payload["device_id"], "test-laptop");
            }
        }

        // Second push: state checkpoint skips both unchanged files!
        let stats2 = run_push_with_stats(args).await.expect("push 2");
        assert_eq!(stats2.sessions_pushed, 0);
        assert_eq!(stats2.chunks_sent, 0);
        assert_eq!(stats2.files_skipped, 2);

        server_handle.abort();
        let _ = fs::remove_dir_all(&tmp);
    }
}
