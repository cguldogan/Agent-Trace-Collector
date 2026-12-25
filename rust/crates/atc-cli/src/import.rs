//! Universal External Dataset Importer (`atc import <source>` & async web background jobs).
//!
//! **CRITICAL INVARIANT — STRICT CORPUS ISOLATION:**
//! This module ONLY writes to `external_datasets` and `external_records` via `atc_db` external
//! methods. It NEVER reads from or writes to `sessions`, `ingest_sources`, `worker_heartbeats`,
//! or local archive backups.

use atc_core::curation::{
    classify_infra_error, detect_reasoning_fidelity, detect_text_repetition_loop,
    split_inline_think,
};
use atc_core::privacy::{verify_zero_leaks, SessionPrivacyFirewall};
use atc_core::tech_tags::detect_tech_tags_external;
use atc_db::{ExternalDatasetManifest, ExternalRecordInput, PostgresTraceStore};
use chrono::Utc;
use clap::Args;
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

const IMPORT_BATCH_SIZE: usize = 300;
const MAX_TRACKED_JOBS: usize = 200;

/// CLI arguments for `atc import <source>`.
#[derive(Args, Debug, Clone)]
pub struct ImportArgs {
    /// Source URI or local path (`hf://owner/repo`, `hf://owner/repo:subset`,
    /// `https://huggingface.co/datasets/owner/repo`, or local `.parquet`/`.jsonl`/`.jsonl.gz` file or dir)
    pub source: String,
    /// Optional display name for the imported external dataset
    #[arg(long)]
    pub name: Option<String>,
    /// Comma-separated list of subsets/configs to import (imports all discovered subsets if omitted)
    #[arg(long)]
    pub subsets: Option<String>,
    /// Optional cap on total rows imported across subsets
    #[arg(long)]
    pub max_rows: Option<usize>,
    /// Disable automatic PII firewall scrubbing during import (scrubbing is enabled by default)
    #[arg(long)]
    pub no_scrub: bool,
}

/// Normalized import request shared between the CLI and `POST /api/external/import`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportRequest {
    pub source: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub subsets: Vec<String>,
    #[serde(default)]
    pub max_rows: Option<usize>,
    #[serde(default = "default_true")]
    pub scrub_pii: bool,
    #[serde(default)]
    pub dataset_id: Option<String>,
}

fn default_true() -> bool {
    true
}

/// Live status snapshot for an async external dataset import job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportJobStatus {
    pub job_id: String,
    pub status: String,
    pub source: String,
    pub phase: String,
    pub rows_processed: usize,
    pub rows_total: Option<usize>,
    pub dataset_id: Option<String>,
    pub error: Option<String>,
    pub started_at: String,
    pub finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset: Option<Value>,
}

/// Thread-safe registry tracking background external import jobs for the web server.
#[derive(Default)]
pub struct ImportJobRegistry {
    jobs: Mutex<HashMap<String, ImportJobStatus>>,
    order: Mutex<Vec<String>>,
}

impl ImportJobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list_jobs(&self) -> Vec<ImportJobStatus> {
        let order = self.order.lock().map(|g| g.clone()).unwrap_or_default();
        let jobs = self.jobs.lock();
        let Ok(map) = jobs else {
            return Vec::new();
        };
        order
            .iter()
            .rev()
            .filter_map(|id| map.get(id).cloned())
            .collect()
    }

    pub fn get_job(&self, job_id: &str) -> Option<ImportJobStatus> {
        self.jobs
            .lock()
            .ok()
            .and_then(|map| map.get(job_id).cloned())
    }

    fn update_job(&self, job_id: &str, f: impl FnOnce(&mut ImportJobStatus)) {
        if let Ok(mut map) = self.jobs.lock() {
            if let Some(st) = map.get_mut(job_id) {
                f(st);
            }
        }
    }

    /// Spawn a background import task and immediately return its initial `running` status.
    pub fn start_import_job(
        self: &Arc<Self>,
        store: PostgresTraceStore,
        http_client: reqwest::Client,
        req: ImportRequest,
    ) -> ImportJobStatus {
        let job_id = Uuid::new_v4().to_string();
        let initial = ImportJobStatus {
            job_id: job_id.clone(),
            status: "running".to_string(),
            source: req.source.clone(),
            phase: "discovering".to_string(),
            rows_processed: 0,
            rows_total: None,
            dataset_id: req.dataset_id.clone(),
            error: None,
            started_at: Utc::now().to_rfc3339(),
            finished_at: None,
            dataset: None,
        };

        if let (Ok(mut map), Ok(mut order)) = (self.jobs.lock(), self.order.lock()) {
            map.insert(job_id.clone(), initial.clone());
            order.push(job_id.clone());
            while order.len() > MAX_TRACKED_JOBS {
                let oldest = order.remove(0);
                map.remove(&oldest);
            }
        }

        let reg = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            let reg_cb = Arc::clone(&reg);
            let jid_cb = jid.clone();
            let res = run_import_pipeline(&store, &http_client, &req, move |upd| {
                reg_cb.update_job(&jid_cb, |st| {
                    if let Some(ph) = upd.phase {
                        st.phase = ph;
                    }
                    if let Some(rp) = upd.rows_processed {
                        st.rows_processed = rp;
                    }
                    if let Some(rt) = upd.rows_total {
                        st.rows_total = Some(rt);
                    }
                    if let Some(ds) = upd.dataset_id {
                        st.dataset_id = Some(ds);
                    }
                });
            })
            .await;

            crate::worker::trim_process_heap();

            match res {
                Ok(dataset_json) => {
                    let ds_id = dataset_json
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let final_rows = dataset_json
                        .get("row_count")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize);
                    reg.update_job(&jid, |st| {
                        st.status = "completed".to_string();
                        st.phase = "completed".to_string();
                        if let Some(id) = ds_id {
                            st.dataset_id = Some(id);
                        }
                        if let Some(rc) = final_rows {
                            st.rows_processed = st.rows_processed.max(rc);
                        }
                        st.finished_at = Some(Utc::now().to_rfc3339());
                        st.dataset = Some(dataset_json);
                    });
                }
                Err(err) => {
                    warn!(job_id = %jid, source = %req.source, error = %err, "external import failed");
                    reg.update_job(&jid, |st| {
                        st.status = "failed".to_string();
                        st.phase = "failed".to_string();
                        st.error = Some(err);
                        st.finished_at = Some(Utc::now().to_rfc3339());
                    });
                }
            }
        });

        initial
    }
}

/// Progress update emitted during an import run.
#[derive(Debug, Default)]
pub struct ImportProgress {
    pub phase: Option<String>,
    pub rows_processed: Option<usize>,
    pub rows_total: Option<usize>,
    pub dataset_id: Option<String>,
}

/// Execute `atc import <source>` from the CLI.
pub async fn run_import_cli(args: ImportArgs) -> Result<(), String> {
    let store = PostgresTraceStore::from_env().map_err(|e| format!("DB init failed: {e}"))?;
    let default_interval: i32 = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(3600);
    store
        .init_schema(default_interval)
        .await
        .map_err(|e| format!("schema init failed: {e}"))?;

    let subsets: Vec<String> = args
        .subsets
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let req = ImportRequest {
        source: args.source,
        display_name: args.name,
        subsets,
        max_rows: args.max_rows,
        scrub_pii: !args.no_scrub,
        dataset_id: None,
    };

    let http_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| format!("http client error: {e}"))?;

    let summary = run_import_pipeline(&store, &http_client, &req, |upd| {
        if let Some(phase) = upd.phase {
            info!(phase = %phase, rows_processed = ?upd.rows_processed, rows_total = ?upd.rows_total, "import progress");
        }
    })
    .await?;

    crate::worker::trim_process_heap();
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| summary.to_string())
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Source Parsing & Hugging Face Hub Discovery
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedSource {
    HuggingFace {
        owner: String,
        repo: String,
        inline_subset: Option<String>,
        canonical_uri: String,
    },
    LocalPath {
        path: PathBuf,
        canonical_uri: String,
    },
}

/// Parse a user-provided source string (`hf://owner/repo`, `hf://owner/repo:subset`,
/// `https://huggingface.co/datasets/owner/repo`, bare `owner/repo`, or local file/dir path).
pub fn parse_import_source(raw: &str) -> Result<ParsedSource, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("import source must not be empty".to_string());
    }

    if let Some(rest) = trimmed.strip_prefix("hf://") {
        let rest = rest.trim_start_matches("datasets/").trim_matches('/');
        return parse_hf_owner_repo(rest);
    }

    if let Some(rest) = trimmed
        .strip_prefix("https://huggingface.co/datasets/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/datasets/"))
    {
        let clean = rest
            .split('?')
            .next()
            .unwrap_or(rest)
            .split('#')
            .next()
            .unwrap_or(rest)
            .trim_matches('/');
        // Strip `/tree/...` or `/blob/...` or `/viewer/...`
        let mut parts = clean.split('/');
        let owner = parts.next().unwrap_or("").trim();
        let repo_part = parts.next().unwrap_or("").trim();
        if owner.is_empty() || repo_part.is_empty() {
            return Err(format!("invalid Hugging Face dataset URL: {trimmed}"));
        }
        return parse_hf_owner_repo(&format!("{owner}/{repo_part}"));
    }

    let path = PathBuf::from(trimmed);
    if path.exists() {
        return Ok(ParsedSource::LocalPath {
            canonical_uri: path.to_string_lossy().to_string(),
            path,
        });
    }

    // Bare `owner/repo` or `owner/repo:subset` shorthand (when not an existing local path and
    // doesn't look like a filesystem path).
    if !trimmed.starts_with('/')
        && !trimmed.starts_with('.')
        && !trimmed.starts_with('~')
        && !trimmed.contains('\\')
        && trimmed.matches('/').count() == 1
        && !trimmed.ends_with(".parquet")
        && !trimmed.ends_with(".jsonl")
        && !trimmed.ends_with(".gz")
        && !trimmed.ends_with(".json")
    {
        return parse_hf_owner_repo(trimmed);
    }

    Err(format!(
        "import source not found as local path and not a recognized Hugging Face URI: {trimmed}"
    ))
}

fn parse_hf_owner_repo(spec: &str) -> Result<ParsedSource, String> {
    let (repo_part, inline_subset) = match spec.split_once(':') {
        Some((r, sub)) if !sub.trim().is_empty() => (r.trim(), Some(sub.trim().to_string())),
        Some((r, _)) => (r.trim(), None),
        None => (spec.trim(), None),
    };
    let mut parts = repo_part.split('/');
    let owner = parts.next().unwrap_or("").trim();
    let repo = parts.next().unwrap_or("").trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return Err(format!(
            "invalid Hugging Face dataset spec '{spec}' (expected owner/repo or owner/repo:subset)"
        ));
    }
    let valid_seg = |s: &str| {
        s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if !valid_seg(owner) || !valid_seg(repo) {
        return Err(format!("invalid Hugging Face owner/repo characters: {spec}"));
    }
    let canonical_uri = format!("hf://{owner}/{repo}");
    Ok(ParsedSource::HuggingFace {
        owner: owner.to_string(),
        repo: repo.to_string(),
        inline_subset,
        canonical_uri,
    })
}

fn slugify_dataset_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "external-dataset".to_string()
    } else {
        trimmed.chars().take(80).collect()
    }
}

#[derive(Debug, Clone)]
struct DiscoveredFile {
    subset: String,
    format: FileFormat,
    location: FileLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileFormat {
    Parquet,
    Jsonl,
    JsonlGz,
}

#[derive(Debug, Clone)]
enum FileLocation {
    Local(PathBuf),
    HfRemote {
        owner: String,
        repo: String,
        rfilename: String,
    },
}

fn detect_file_format(name: &str) -> Option<FileFormat> {
    let low = name.to_ascii_lowercase();
    if low.ends_with(".parquet") {
        Some(FileFormat::Parquet)
    } else if low.ends_with(".jsonl.gz") || low.ends_with(".ndjson.gz") {
        Some(FileFormat::JsonlGz)
    } else if low.ends_with(".jsonl") || low.ends_with(".ndjson") {
        Some(FileFormat::Jsonl)
    } else {
        None
    }
}

/// Infer subset name from a relative path like `data/preferences/train-00000.parquet`,
/// `preferences/train-00000.parquet`, `data/train-00000.parquet`, or `rollouts.parquet`.
pub fn infer_subset_from_relpath(relpath: &str) -> String {
    let normalized = relpath.replace('\\', "/");
    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|p| !p.is_empty() && *p != ".")
        .collect();
    if parts.is_empty() {
        return "default".to_string();
    }

    let file_name = *parts.last().unwrap_or(&"");
    let stem = file_name
        .strip_suffix(".jsonl.gz")
        .or_else(|| file_name.strip_suffix(".ndjson.gz"))
        .or_else(|| file_name.strip_suffix(".parquet"))
        .or_else(|| file_name.strip_suffix(".jsonl"))
        .or_else(|| file_name.strip_suffix(".ndjson"))
        .unwrap_or(file_name);

    let is_split_shard = |s: &str| {
        let low = s.to_ascii_lowercase();
        low == "train"
            || low == "test"
            || low == "validation"
            || low == "valid"
            || low == "dev"
            || low.starts_with("train-")
            || low.starts_with("test-")
            || low.starts_with("validation-")
            || low.starts_with("valid-")
            || low.starts_with("part-")
    };

    if parts.len() >= 3 && parts[0].eq_ignore_ascii_case("data") {
        let sub = parts[1].trim();
        if !sub.is_empty() && !is_split_shard(sub) {
            return sub.to_string();
        }
    }
    if parts.len() >= 2 {
        let parent = parts[parts.len() - 2].trim();
        if !parent.is_empty()
            && !parent.eq_ignore_ascii_case("data")
            && !parent.eq_ignore_ascii_case("splits")
            && !is_split_shard(parent)
        {
            return parent.to_string();
        }
    }

    if !stem.is_empty() && !is_split_shard(stem) {
        // Handle `preferences-00000-of-00001` -> `preferences`
        if let Some((prefix, _)) = stem.split_once("-0000") {
            if !prefix.is_empty() && !is_split_shard(prefix) {
                return prefix.to_string();
            }
        }
        return stem.to_string();
    }

    "default".to_string()
}

fn discover_local_files(path: &Path) -> Result<Vec<DiscoveredFile>, String> {
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("default");
        let fmt = detect_file_format(name).ok_or_else(|| {
            format!("unsupported local file format (expected .parquet, .jsonl, or .jsonl.gz): {}", path.display())
        })?;
        let subset = infer_subset_from_relpath(name);
        return Ok(vec![DiscoveredFile {
            subset,
            format: fmt,
            location: FileLocation::Local(path.to_path_buf()),
        }]);
    }

    if !path.is_dir() {
        return Err(format!("local path is not a file or directory: {}", path.display()));
    }

    let mut raw_paths: Vec<PathBuf> = Vec::new();
    collect_files_recursive(path, &mut raw_paths, 0);
    raw_paths.sort();

    // If a directory contains both `<stem>.parquet` and `<stem>.jsonl` (e.g. converted scratch dir),
    // prefer `.parquet` so rows aren't imported twice.
    let mut parquet_stems: HashSet<(PathBuf, String)> = HashSet::new();
    for p in &raw_paths {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            if detect_file_format(name) == Some(FileFormat::Parquet) {
                let stem = name.trim_end_matches(".parquet").to_ascii_lowercase();
                parquet_stems.insert((p.parent().unwrap_or(path).to_path_buf(), stem));
            }
        }
    }

    let mut out = Vec::new();
    for p in raw_paths {
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(fmt) = detect_file_format(name) else {
            continue;
        };
        if fmt != FileFormat::Parquet {
            let stem = name
                .strip_suffix(".jsonl.gz")
                .or_else(|| name.strip_suffix(".ndjson.gz"))
                .or_else(|| name.strip_suffix(".jsonl"))
                .or_else(|| name.strip_suffix(".ndjson"))
                .unwrap_or(name)
                .to_ascii_lowercase();
            let parent = p.parent().unwrap_or(path).to_path_buf();
            if parquet_stems.contains(&(parent, stem)) {
                continue;
            }
        }
        let rel = p
            .strip_prefix(path)
            .unwrap_or(&p)
            .to_string_lossy()
            .to_string();
        let subset = infer_subset_from_relpath(&rel);
        out.push(DiscoveredFile {
            subset,
            format: fmt,
            location: FileLocation::Local(p),
        });
    }

    if out.is_empty() {
        return Err(format!(
            "no .parquet, .jsonl, or .jsonl.gz files found in {}",
            path.display()
        ));
    }
    Ok(out)
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_files_recursive(&p, out, depth + 1);
        } else if p.is_file() && detect_file_format(&name_str).is_some() {
            out.push(p);
        }
    }
}

fn hf_auth_header() -> Option<String> {
    env::var("HF_TOKEN")
        .ok()
        .or_else(|| env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|tok| format!("Bearer {tok}"))
}

async fn discover_hf_files(
    http_client: &reqwest::Client,
    owner: &str,
    repo: &str,
) -> Result<(String, Vec<DiscoveredFile>), String> {
    let api_url = format!("https://huggingface.co/api/datasets/{owner}/{repo}");
    let mut req = http_client
        .get(&api_url)
        .header("User-Agent", "agent-trace-collector/2.1");
    if let Some(auth) = hf_auth_header() {
        req = req.header("Authorization", auth);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Hugging Face Hub API request failed ({api_url}): {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face Hub API returned HTTP {} for {owner}/{repo}",
            resp.status()
        ));
    }
    let meta: Value = resp
        .json()
        .await
        .map_err(|e| format!("invalid Hugging Face API JSON: {e}"))?;

    // Extract license from `cardData.license` or `tags` (`license:...`)
    let mut license = String::new();
    if let Some(lic_v) = meta.get("cardData").and_then(|c| c.get("license")) {
        match lic_v {
            Value::String(s) => license = s.trim().to_string(),
            Value::Array(arr) => {
                let parts: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
                license = parts.join(", ");
            }
            _ => {}
        }
    }
    if license.is_empty() {
        if let Some(tags) = meta.get("tags").and_then(Value::as_array) {
            for t in tags {
                if let Some(s) = t.as_str().and_then(|x| x.strip_prefix("license:")) {
                    license = s.trim().to_string();
                    break;
                }
            }
        }
    }

    let siblings = meta
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Hugging Face repo {owner}/{repo} has no siblings list"))?;

    let mut parquet_files: Vec<DiscoveredFile> = Vec::new();
    let mut jsonl_files: Vec<DiscoveredFile> = Vec::new();

    for sib in siblings {
        let Some(rfilename) = sib.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        let Some(fmt) = detect_file_format(rfilename) else {
            continue;
        };
        let subset = infer_subset_from_relpath(rfilename);
        let item = DiscoveredFile {
            subset,
            format: fmt,
            location: FileLocation::HfRemote {
                owner: owner.to_string(),
                repo: repo.to_string(),
                rfilename: rfilename.to_string(),
            },
        };
        if fmt == FileFormat::Parquet {
            parquet_files.push(item);
        } else {
            jsonl_files.push(item);
        }
    }

    let mut chosen = if !parquet_files.is_empty() {
        parquet_files
    } else {
        jsonl_files
    };
    chosen.sort_by(|a, b| {
        let ka = match &a.location {
            FileLocation::HfRemote { rfilename, .. } => rfilename.as_str(),
            FileLocation::Local(_) => "",
        };
        let kb = match &b.location {
            FileLocation::HfRemote { rfilename, .. } => rfilename.as_str(),
            FileLocation::Local(_) => "",
        };
        a.subset.cmp(&b.subset).then_with(|| ka.cmp(kb))
    });

    if chosen.is_empty() {
        return Err(format!(
            "no .parquet or .jsonl files discovered in Hugging Face repo {owner}/{repo}"
        ));
    }
    Ok((license, chosen))
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

async fn download_hf_file_to_temp(
    http_client: &reqwest::Client,
    owner: &str,
    repo: &str,
    rfilename: &str,
) -> Result<TempFileGuard, String> {
    let encoded_path = rfilename
        .split('/')
        .map(url_encode_segment)
        .collect::<Vec<_>>()
        .join("/");
    let url = format!("https://huggingface.co/datasets/{owner}/{repo}/resolve/main/{encoded_path}");

    let mut req = http_client
        .get(&url)
        .header("User-Agent", "agent-trace-collector/2.1");
    if let Some(auth) = hf_auth_header() {
        req = req.header("Authorization", auth);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("failed downloading {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {} downloading {url}", resp.status()));
    }

    let ext = if rfilename.ends_with(".parquet") {
        "parquet"
    } else if rfilename.ends_with(".gz") {
        "jsonl.gz"
    } else {
        "jsonl"
    };
    let tmp_path = env::temp_dir().join(format!("atc_ext_{}.{}", Uuid::new_v4(), ext));
    let mut file = File::create(&tmp_path)
        .map_err(|e| format!("failed creating temp file {}: {e}", tmp_path.display()))?;
    let guard = TempFileGuard { path: tmp_path };

    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("download stream error for {rfilename}: {e}"))?;
        file.write_all(&chunk)
            .map_err(|e| format!("temp file write error: {e}"))?;
    }
    file.flush()
        .map_err(|e| format!("temp file flush error: {e}"))?;
    Ok(guard)
}

fn url_encode_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for b in seg.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust Parquet & JSONL Streaming Readers
// ---------------------------------------------------------------------------

/// Convert a single `parquet::record::Field` to `serde_json::Value`.
pub fn parquet_field_to_json(field: &Field) -> Value {
    match field {
        Field::Null => Value::Null,
        Field::Bool(v) => Value::Bool(*v),
        Field::Byte(v) => json!(*v),
        Field::Short(v) => json!(*v),
        Field::Int(v) => json!(*v),
        Field::Long(v) => json!(*v),
        Field::UByte(v) => json!(*v),
        Field::UShort(v) => json!(*v),
        Field::UInt(v) => json!(*v),
        Field::ULong(v) => json!(*v),
        Field::Float16(v) => serde_json::Number::from_f64(f64::from(v.to_f32()))
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Field::Float(v) => serde_json::Number::from_f64(f64::from(*v))
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Field::Double(v) => serde_json::Number::from_f64(*v)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Field::Decimal(d) => Value::String(format!("{d:?}")),
        Field::Str(s) => Value::String(s.clone()),
        Field::Bytes(b) => match String::from_utf8(b.data().to_vec()) {
            Ok(s) => Value::String(s),
            Err(_) => Value::String(hex::encode(b.data())),
        },
        Field::Date(v) => json!(*v),
        Field::TimeMillis(v) => json!(*v),
        Field::TimeMicros(v) => json!(*v),
        Field::TimestampMillis(v) => json!(*v),
        Field::TimestampMicros(v) => json!(*v),
        Field::Group(row) => parquet_row_to_json(row),
        Field::ListInternal(list) => Value::Array(
            list.elements()
                .iter()
                .map(parquet_field_to_json)
                .collect(),
        ),
        Field::MapInternal(map) => {
            let mut obj = Map::new();
            for (k, v) in map.entries() {
                let key_str = match parquet_field_to_json(k) {
                    Value::String(s) => s,
                    other => other.to_string(),
                };
                obj.insert(key_str, parquet_field_to_json(v));
            }
            Value::Object(obj)
        }
    }
}

/// Convert a `parquet::record::Row` to a `serde_json::Value::Object`.
pub fn parquet_row_to_json(row: &Row) -> Value {
    let mut obj = Map::new();
    for (col_name, field) in row.get_column_iter() {
        obj.insert(col_name.clone(), parquet_field_to_json(field));
    }
    Value::Object(obj)
}

/// Read up to `max_rows` rows from a Parquet file into `serde_json::Value` objects.
#[cfg(test)]
pub fn read_parquet_rows(path: &Path, max_rows: Option<usize>) -> Result<Vec<Value>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed opening parquet file {}: {e}", path.display()))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| format!("failed reading parquet metadata {}: {e}", path.display()))?;
    let iter = reader
        .get_row_iter(None)
        .map_err(|e| format!("failed creating parquet row iter {}: {e}", path.display()))?;
    let cap = max_rows.unwrap_or(usize::MAX);
    let mut rows = Vec::new();
    for row_res in iter {
        if rows.len() >= cap {
            break;
        }
        let row = row_res.map_err(|e| format!("parquet row decode error: {e}"))?;
        rows.push(parquet_row_to_json(&row));
    }
    Ok(rows)
}

fn stream_file_batches<F>(
    path: &Path,
    fmt: FileFormat,
    batch_size: usize,
    remaining_cap: Option<usize>,
    mut on_batch: F,
) -> Result<(usize, Option<usize>), String>
where
    F: FnMut(Vec<Value>, Option<usize>) -> Result<(), String>,
{
    let cap = remaining_cap.unwrap_or(usize::MAX);
    if cap == 0 {
        return Ok((0, Some(0)));
    }

    match fmt {
        FileFormat::Parquet => {
            let file = File::open(path)
                .map_err(|e| format!("failed opening parquet {}: {e}", path.display()))?;
            let reader = SerializedFileReader::new(file)
                .map_err(|e| format!("failed reading parquet {}: {e}", path.display()))?;
            let total_in_file = reader.metadata().file_metadata().num_rows().max(0) as usize;
            let iter = reader
                .get_row_iter(None)
                .map_err(|e| format!("failed iterating parquet {}: {e}", path.display()))?;

            let mut batch = Vec::with_capacity(batch_size);
            let mut count = 0usize;
            for row_res in iter {
                if count >= cap {
                    break;
                }
                let row = row_res.map_err(|e| format!("parquet row error: {e}"))?;
                batch.push(parquet_row_to_json(&row));
                count += 1;
                if batch.len() >= batch_size {
                    let send = std::mem::replace(&mut batch, Vec::with_capacity(batch_size));
                    on_batch(send, Some(total_in_file))?;
                }
            }
            if !batch.is_empty() {
                on_batch(batch, Some(total_in_file))?;
            }
            Ok((count, Some(total_in_file)))
        }
        FileFormat::Jsonl | FileFormat::JsonlGz => {
            let file = File::open(path)
                .map_err(|e| format!("failed opening {}: {e}", path.display()))?;
            let reader: Box<dyn BufRead> = match fmt {
                FileFormat::JsonlGz => Box::new(BufReader::new(GzDecoder::new(file))),
                _ => Box::new(BufReader::new(file)),
            };
            let mut batch = Vec::with_capacity(batch_size);
            let mut count = 0usize;
            for line_res in reader.lines() {
                if count >= cap {
                    break;
                }
                let line = line_res.map_err(|e| format!("read line error: {e}"))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(v) if v.is_object() => {
                        batch.push(v);
                        count += 1;
                        if batch.len() >= batch_size {
                            let send =
                                std::mem::replace(&mut batch, Vec::with_capacity(batch_size));
                            on_batch(send, None)?;
                        }
                    }
                    Ok(_) => continue,
                    Err(e) => {
                        warn!(error = %e, "skipping malformed JSONL line during external import");
                        continue;
                    }
                }
            }
            if !batch.is_empty() {
                on_batch(batch, None)?;
            }
            Ok((count, None))
        }
    }
}

// ---------------------------------------------------------------------------
// Row Schema Auto-Detection & Normalization
// ---------------------------------------------------------------------------

fn value_as_nonempty_str(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        }
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn value_as_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                if let Some(s) = p.as_str() {
                    Some(s.to_string())
                } else if p.get("type").and_then(Value::as_str) == Some("text") {
                    p.get("text").and_then(Value::as_str).map(str::to_string)
                } else {
                    p.get("content").and_then(Value::as_str).map(str::to_string)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn normalize_role(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "system" | "developer" => "system",
        "user" | "human" | "prompter" => "user",
        "assistant" | "gpt" | "model" | "bot" | "agent" => "assistant",
        "tool" | "function" | "observation" => "tool",
        _ => "user",
    }
}

fn normalize_single_message(msg: &Value) -> Option<Value> {
    let obj = msg.as_object()?;
    let raw_role = obj
        .get("role")
        .or_else(|| obj.get("from"))
        .and_then(Value::as_str)?;
    let role = normalize_role(raw_role);

    let mut content = value_as_text(obj.get("content").or_else(|| obj.get("value")));
    let mut reasoning = value_as_nonempty_str(
        obj.get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("thought")),
    );

    if role == "assistant" {
        let (inline_think, visible) = split_inline_think(&content);
        if let Some(th) = inline_think {
            if reasoning.is_none() {
                reasoning = Some(th);
            }
            content = visible;
        }
    }

    let mut out = Map::new();
    out.insert("role".to_string(), Value::String(role.to_string()));
    out.insert("content".to_string(), Value::String(content));
    if let Some(rc) = reasoning {
        out.insert("reasoning_content".to_string(), Value::String(rc));
    }
    if let Some(tc) = obj.get("tool_calls").filter(|v| v.is_array()) {
        out.insert("tool_calls".to_string(), tc.clone());
    }
    if let Some(tcid) = obj.get("tool_call_id").and_then(Value::as_str) {
        out.insert("tool_call_id".to_string(), Value::String(tcid.to_string()));
    }
    if let Some(name) = obj.get("name").and_then(Value::as_str) {
        out.insert("name".to_string(), Value::String(name.to_string()));
    }
    if let Some(is_err) = obj.get("is_error").and_then(Value::as_bool) {
        out.insert("is_error".to_string(), Value::Bool(is_err));
    }
    Some(Value::Object(out))
}

fn normalize_message_list(val: &Value, fallback_prompt: Option<&str>) -> Vec<Value> {
    match val {
        Value::Array(arr) => {
            let mut msgs: Vec<Value> = arr.iter().filter_map(normalize_single_message).collect();
            let has_user = msgs
                .iter()
                .any(|m| m.get("role").and_then(Value::as_str) == Some("user"));
            if !has_user {
                if let Some(p) = fallback_prompt.filter(|s| !s.trim().is_empty()) {
                    msgs.insert(0, json!({"role": "user", "content": p}));
                }
            }
            msgs
        }
        Value::String(s) => {
            let mut msgs = Vec::new();
            if let Some(p) = fallback_prompt.filter(|p| !p.trim().is_empty()) {
                msgs.push(json!({"role": "user", "content": p}));
            }
            let (think, visible) = split_inline_think(s);
            let mut asst = Map::new();
            asst.insert("role".to_string(), Value::String("assistant".to_string()));
            asst.insert("content".to_string(), Value::String(visible));
            if let Some(rc) = think {
                asst.insert("reasoning_content".to_string(), Value::String(rc));
            }
            msgs.push(Value::Object(asst));
            msgs
        }
        _ => Vec::new(),
    }
}

fn derive_title_from_messages(msgs: &[Value], fallback_prompt: Option<&str>) -> String {
    let raw = msgs
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|m| m.get("content").and_then(Value::as_str))
        .or(fallback_prompt)
        .unwrap_or("");
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let collapsed: String = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(140).collect()
}

fn estimate_tokens_from_messages(msgs: &[Value]) -> i32 {
    let chars: usize = msgs
        .iter()
        .map(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .map(str::len)
                .unwrap_or(0)
                + m.get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(str::len)
                    .unwrap_or(0)
        })
        .sum();
    ((chars / 4).max(1)) as i32
}

fn compute_messages_reasoning_fidelity(model: &str, msgs: &[Value]) -> &'static str {
    let mut saw_full = false;
    for m in msgs {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str) {
            match detect_reasoning_fidelity(model, rc) {
                "summarized" => return "summarized",
                "full_cot" => saw_full = true,
                _ => {}
            }
        }
    }
    if saw_full {
        "full_cot"
    } else {
        "none"
    }
}

fn check_messages_repetition_loop(msgs: &[Value]) -> (bool, Option<String>, usize) {
    for m in msgs {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str) {
            let res = detect_text_repetition_loop(rc);
            if res.detected {
                return (true, res.reason, res.repeat_count);
            }
        }
        if let Some(content) = m.get("content").and_then(Value::as_str) {
            let res = detect_text_repetition_loop(content);
            if res.detected {
                return (true, res.reason, res.repeat_count);
            }
        }
    }
    (false, None, 0)
}

fn collect_assistant_and_tool_text(msgs: &[Value]) -> String {
    let mut buf = String::new();
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if matches!(role, "assistant" | "tool") {
            if let Some(c) = m.get("content").and_then(Value::as_str) {
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(c);
            }
            if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str) {
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(rc);
            }
            if buf.len() > 24_000 {
                break;
            }
        }
    }
    buf
}

fn build_search_text(
    msgs: &[Value],
    rejected: &[Value],
    domain: &str,
    source: &str,
    model: &str,
    rejected_reason: &str,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !domain.is_empty() {
        parts.push(domain.to_string());
    }
    if !source.is_empty() {
        parts.push(source.to_string());
    }
    if !model.is_empty() {
        parts.push(model.to_string());
    }
    if !rejected_reason.is_empty() {
        parts.push(rejected_reason.to_string());
    }
    for m in msgs.iter().take(4) {
        if let Some(c) = m.get("content").and_then(Value::as_str) {
            let snippet: String = c.chars().take(1200).collect();
            if !snippet.trim().is_empty() {
                parts.push(snippet);
            }
        }
    }
    if !rejected.is_empty() {
        if let Some(asst) = rejected
            .iter()
            .find(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        {
            if let Some(c) = asst.get("content").and_then(Value::as_str) {
                let snippet: String = c.chars().take(600).collect();
                if !snippet.trim().is_empty() {
                    parts.push(snippet);
                }
            }
        }
    }
    let joined = parts.join("\n");
    joined.chars().take(4000).collect()
}

/// Auto-detect schema (SFT / ShareGPT / DPO / GRPO / ATIF-v1.7) and normalize a single raw
/// external row into an [`ExternalRecordInput`] ready for `external_records`.
pub fn normalize_external_row(
    raw_row: &Value,
    dataset_id: &str,
    subset: &str,
    row_idx: usize,
    scrub_pii: bool,
    salt: &str,
) -> Option<ExternalRecordInput> {
    let obj = raw_row.as_object()?;

    let external_id = value_as_nonempty_str(
        obj.get("id")
            .or_else(|| obj.get("row_id"))
            .or_else(|| obj.get("sample_id"))
            .or_else(|| obj.get("session_id"))
            .or_else(|| obj.get("conversation_id")),
    )
    .unwrap_or_else(|| format!("row_{row_idx:06}"));

    let id = format!("{dataset_id}::{subset}::{external_id}");

    let domain = value_as_nonempty_str(
        obj.get("domain")
            .or_else(|| obj.get("category"))
            .or_else(|| obj.get("task_type"))
            .or_else(|| obj.get("ability")),
    )
    .unwrap_or_default();
    let source = value_as_nonempty_str(
        obj.get("source")
            .or_else(|| obj.get("datasource"))
            .or_else(|| obj.get("origin")),
    )
    .unwrap_or_default();
    let difficulty = value_as_nonempty_str(
        obj.get("difficulty").or_else(|| obj.get("level")),
    )
    .unwrap_or_default();
    let mut verified = obj
        .get("verified")
        .or_else(|| obj.get("is_verified"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let prompt_opt = value_as_nonempty_str(
        obj.get("prompt")
            .or_else(|| obj.get("instruction"))
            .or_else(|| obj.get("question"))
            .or_else(|| obj.get("input")),
    );
    let top_reasoning = value_as_nonempty_str(
        obj.get("reasoning")
            .or_else(|| obj.get("reasoning_content"))
            .or_else(|| obj.get("thought"))
            .or_else(|| obj.get("cot")),
    );

    let record_kind: String;
    let mut model = value_as_nonempty_str(
        obj.get("model").or_else(|| obj.get("primary_model")),
    )
    .unwrap_or_default();
    let mut rejected_model = String::new();
    let mut rejected_reason = value_as_nonempty_str(
        obj.get("rejected_reason").or_else(|| obj.get("reason")),
    )
    .unwrap_or_default();
    let mut group_id = String::new();
    let mut passed: Option<bool> = obj.get("passed").and_then(Value::as_bool);
    let mut reward: Option<f64> = obj.get("reward").and_then(Value::as_f64);
    let mut advantage: Option<f64> = obj.get("advantage").and_then(Value::as_f64);
    let mut messages: Vec<Value> = Vec::new();
    let mut chosen: Vec<Value> = Vec::new();
    let mut rejected: Vec<Value> = Vec::new();
    let mut explicit_title = value_as_nonempty_str(obj.get("title")).unwrap_or_default();
    let mut explicit_output_tokens = obj
        .get("output_tokens")
        .or_else(|| obj.get("completion_tokens"))
        .and_then(Value::as_i64)
        .map(|n| n.clamp(0, i32::MAX as i64) as i32);

    // Schema 1: DPO / Preferences (`chosen` & `rejected`)
    if obj.get("chosen").is_some() && obj.get("rejected").is_some() {
        record_kind = "dpo".to_string();
        chosen = normalize_message_list(&obj["chosen"], prompt_opt.as_deref());
        rejected = normalize_message_list(&obj["rejected"], prompt_opt.as_deref());
        if chosen.is_empty() && rejected.is_empty() {
            return None;
        }
        if let Some(cm) = value_as_nonempty_str(obj.get("chosen_model")) {
            model = cm;
        }
        rejected_model = value_as_nonempty_str(obj.get("rejected_model")).unwrap_or_default();
    }
    // Schema 2: GRPO / Rollouts (`group_id` or `prompt` + `completion`/`response` + RL fields)
    else if obj.get("group_id").is_some()
        || (prompt_opt.is_some()
            && (obj.get("completion").is_some() || obj.get("response").is_some())
            && (reward.is_some() || passed.is_some() || advantage.is_some()))
    {
        record_kind = "grpo".to_string();
        group_id = value_as_nonempty_str(obj.get("group_id")).unwrap_or_else(|| {
            let mut hasher = Sha256::new();
            hasher.update(prompt_opt.as_deref().unwrap_or("").as_bytes());
            format!("grp_{}", &hex::encode(hasher.finalize())[..12])
        });
        if let Some(p) = passed {
            verified = verified || p;
        }
        if let Some(arr) = obj.get("messages").filter(|v| v.is_array()) {
            messages = normalize_message_list(arr, prompt_opt.as_deref());
        } else {
            if let Some(sys) = value_as_nonempty_str(obj.get("system")) {
                messages.push(json!({"role": "system", "content": sys}));
            }
            if let Some(p) = prompt_opt.as_deref() {
                messages.push(json!({"role": "user", "content": p}));
            }
            let comp = value_as_text(
                obj.get("completion")
                    .or_else(|| obj.get("response"))
                    .or_else(|| obj.get("solution"))
                    .or_else(|| obj.get("answer")),
            );
            let (inline_think, visible) = split_inline_think(&comp);
            let mut asst = Map::new();
            asst.insert("role".to_string(), Value::String("assistant".to_string()));
            asst.insert("content".to_string(), Value::String(visible));
            if let Some(rc) = top_reasoning.clone().or(inline_think) {
                asst.insert("reasoning_content".to_string(), Value::String(rc));
            }
            messages.push(Value::Object(asst));
        }
        if messages.is_empty() {
            return None;
        }
    }
    // Schema 3: ATIF-v1.7 (`steps` array)
    else if obj
        .get("steps")
        .and_then(Value::as_array)
        .is_some_and(|s| !s.is_empty())
    {
        record_kind = "sft".to_string();
        match crate::proxy::parse_atif_payload(raw_row, Some(dataset_id)) {
            Ok(norm) => {
                messages = norm
                    .messages
                    .iter()
                    .filter_map(normalize_single_message)
                    .collect();
                if model.is_empty() && !norm.primary_model.is_empty() {
                    model = norm.primary_model;
                }
                if explicit_title.is_empty() {
                    explicit_title = norm.title;
                }
                if explicit_output_tokens.is_none() && norm.output_tokens > 0 {
                    explicit_output_tokens =
                        Some(norm.output_tokens.min(i32::MAX as i64) as i32);
                }
            }
            Err(_) => return None,
        }
        if messages.is_empty() {
            return None;
        }
    }
    // Schema 4: Chat SFT (`messages`, ShareGPT `conversations`, or `prompt` + `solution`/`completion`/`response`/`answer`)
    else {
        record_kind = "sft".to_string();
        if let Some(arr) = obj.get("messages").filter(|v| v.is_array()) {
            messages = normalize_message_list(arr, prompt_opt.as_deref());
            // Preserve separate top-level `reasoning` field if assistant message lacks one
            if let Some(rc) = top_reasoning.as_deref() {
                if let Some(last_asst) = messages
                    .iter_mut()
                    .rev()
                    .find(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
                {
                    if let Some(m_obj) = last_asst.as_object_mut() {
                        if m_obj
                            .get("reasoning_content")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().is_empty())
                            .unwrap_or(true)
                        {
                            m_obj.insert(
                                "reasoning_content".to_string(),
                                Value::String(rc.to_string()),
                            );
                        }
                    }
                }
            }
        } else if let Some(arr) = obj.get("conversations").filter(|v| v.is_array()) {
            messages = normalize_message_list(arr, prompt_opt.as_deref());
        } else {
            let answer_opt = value_as_nonempty_str(
                obj.get("solution")
                    .or_else(|| obj.get("completion"))
                    .or_else(|| obj.get("response"))
                    .or_else(|| obj.get("answer"))
                    .or_else(|| obj.get("output")),
            );
            if prompt_opt.is_none() && answer_opt.is_none() {
                return None;
            }
            if let Some(sys) = value_as_nonempty_str(obj.get("system")) {
                messages.push(json!({"role": "system", "content": sys}));
            }
            if let Some(p) = prompt_opt.as_deref() {
                messages.push(json!({"role": "user", "content": p}));
            }
            if let Some(ans) = answer_opt {
                let (inline_think, visible) = split_inline_think(&ans);
                let mut asst = Map::new();
                asst.insert("role".to_string(), Value::String("assistant".to_string()));
                asst.insert("content".to_string(), Value::String(visible));
                if let Some(rc) = top_reasoning.clone().or(inline_think) {
                    asst.insert("reasoning_content".to_string(), Value::String(rc));
                }
                messages.push(Value::Object(asst));
            }
        }
        if messages.is_empty() {
            return None;
        }
    }

    let primary_msgs_ref = if record_kind == "dpo" {
        &chosen
    } else {
        &messages
    };

    let mut title = if explicit_title.is_empty() {
        derive_title_from_messages(primary_msgs_ref, prompt_opt.as_deref())
    } else {
        explicit_title.chars().take(140).collect()
    };

    // Reasoning fidelity (over primary messages / chosen)
    let reasoning_fidelity = compute_messages_reasoning_fidelity(&model, primary_msgs_ref);

    // Privacy Firewall scrubbing + zero-leak verification
    let (privacy_status, privacy_quarantine, privacy_audit) = if scrub_pii {
        let mut fw = SessionPrivacyFirewall::new(&id, None, &[], None, None, Some(salt));
        if !messages.is_empty() {
            fw.scrub_messages_in_place(&mut messages);
        }
        if !chosen.is_empty() {
            fw.scrub_messages_in_place(&mut chosen);
        }
        if !rejected.is_empty() {
            fw.scrub_messages_in_place(&mut rejected);
        }
        if !title.is_empty() {
            title = fw.scrub_text(&title, false);
        }
        if !rejected_reason.is_empty() {
            rejected_reason = fw.scrub_text(&rejected_reason, false);
        }

        let mut audit_json = fw.audit.to_json();
        let mut quarantine = fw.audit.privacy_quarantine();
        let mut status = fw.audit.privacy_risk().to_string();

        let serialized = serde_json::to_string(&json!({
            "messages": &messages,
            "chosen": &chosen,
            "rejected": &rejected,
        }))
        .unwrap_or_default();
        let residual_leaks = verify_zero_leaks(&serialized, None);
        if !residual_leaks.is_empty() {
            quarantine = true;
            status = "quarantined".to_string();
            if let Some(a_obj) = audit_json.as_object_mut() {
                a_obj.insert("residual_leaks".to_string(), json!(residual_leaks));
                a_obj.insert("privacy_quarantine".to_string(), Value::Bool(true));
                a_obj.insert("privacy_risk".to_string(), Value::String("quarantined".to_string()));
            }
        }
        (status, quarantine, audit_json)
    } else {
        (
            "clean".to_string(),
            false,
            json!({"scrub_skipped": true, "privacy_risk": "clean", "privacy_quarantine": false}),
        )
    };

    // Repetition loop detection (for DPO check rejected first, then chosen)
    let (has_repetition_loop, loop_reason, loop_count) = if record_kind == "dpo" {
        let rej_loop = check_messages_repetition_loop(&rejected);
        if rej_loop.0 {
            rej_loop
        } else {
            check_messages_repetition_loop(&chosen)
        }
    } else {
        check_messages_repetition_loop(&messages)
    };

    // Infra-error classification (OR-ed with dataset's `is_infra_error` flag)
    let raw_is_infra = obj
        .get("is_infra_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let check_text = if record_kind == "dpo" {
        collect_assistant_and_tool_text(&rejected)
    } else {
        collect_assistant_and_tool_text(&messages)
    };
    let rr_opt = if rejected_reason.trim().is_empty() {
        None
    } else {
        Some(rejected_reason.as_str())
    };
    let detected_infra = classify_infra_error(&check_text, rr_opt);
    let is_infra_error = raw_is_infra || detected_infra.is_some();
    let infra_error_kind = detected_infra
        .map(str::to_string)
        .unwrap_or_else(|| {
            if raw_is_infra {
                "dataset_flagged".to_string()
            } else {
                String::new()
            }
        });

    // Tech tags via upgraded external single-shot + GPU kernel detector
    let tag_msgs = if record_kind == "dpo" {
        &chosen
    } else {
        &messages
    };
    let tech_tags = detect_tech_tags_external(tag_msgs, &domain, &title);

    // Output token count
    let output_tokens = explicit_output_tokens
        .unwrap_or_else(|| estimate_tokens_from_messages(tag_msgs));

    // Signals JSONB
    let signals = json!({
        "repetition_loop": has_repetition_loop,
        "repetition_loop_reason": loop_reason,
        "repetition_loop_count": loop_count,
        "infra_error": is_infra_error,
        "infra_error_kind": if infra_error_kind.is_empty() { Value::Null } else { Value::String(infra_error_kind.clone()) },
        "reasoning_fidelity": reasoning_fidelity,
    });

    // Extra metadata (preserve small scalar fields without duplicating large text blobs)
    const SKIP_META_KEYS: &[&str] = &[
        "messages",
        "conversations",
        "chosen",
        "rejected",
        "prompt",
        "instruction",
        "question",
        "input",
        "solution",
        "completion",
        "response",
        "answer",
        "output",
        "reasoning",
        "reasoning_content",
        "thought",
        "cot",
        "steps",
    ];
    let mut meta_map = Map::new();
    meta_map.insert(
        "corpus_origin".to_string(),
        Value::String("external".to_string()),
    );
    meta_map.insert(
        "external_dataset_id".to_string(),
        Value::String(dataset_id.to_string()),
    );
    for (k, v) in obj {
        if SKIP_META_KEYS.contains(&k.as_str()) {
            continue;
        }
        match v {
            Value::String(s) if s.len() > 512 => continue,
            Value::Array(_) | Value::Object(_) => continue,
            _ => {
                meta_map.insert(k.clone(), v.clone());
            }
        }
    }

    let search_text = build_search_text(
        tag_msgs,
        &rejected,
        &domain,
        &source,
        &model,
        &rejected_reason,
    );

    // Normalize GRPO passed/reward defaults if only one was supplied
    if record_kind == "grpo" && reward.is_none() {
        if let Some(p) = passed {
            reward = Some(if has_repetition_loop {
                -0.5
            } else if p {
                1.0
            } else {
                0.0
            });
        }
    }
    if record_kind == "grpo" && passed.is_none() {
        if let Some(r) = reward {
            passed = Some(r > 0.0);
        }
    }
    if record_kind != "grpo" {
        advantage = None;
    }

    Some(ExternalRecordInput {
        id,
        dataset_id: dataset_id.to_string(),
        external_id,
        subset: subset.to_string(),
        record_kind,
        domain,
        source,
        model,
        rejected_model,
        difficulty,
        verified,
        reasoning_fidelity: reasoning_fidelity.to_string(),
        title,
        messages: Value::Array(messages),
        chosen: Value::Array(chosen),
        rejected: Value::Array(rejected),
        rejected_reason,
        is_infra_error,
        infra_error_kind,
        group_id,
        passed,
        reward,
        advantage,
        output_tokens,
        privacy_status,
        privacy_quarantine,
        privacy_audit,
        has_repetition_loop,
        tech_tags,
        signals,
        metadata: Value::Object(meta_map),
        search_text,
    })
}

/// Process a batch of raw JSON rows in parallel across CPU cores using `std::thread::scope`.
pub fn normalize_external_batch_parallel(
    raw_rows: &[Value],
    dataset_id: &str,
    subset: &str,
    start_idx: usize,
    scrub_pii: bool,
    salt: &str,
) -> Vec<ExternalRecordInput> {
    if raw_rows.is_empty() {
        return Vec::new();
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8);

    if raw_rows.len() < 16 || threads == 1 {
        return raw_rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                normalize_external_row(row, dataset_id, subset, start_idx + i, scrub_pii, salt)
            })
            .collect();
    }

    let chunk_len = raw_rows.len().div_ceil(threads);
    let mut results: Vec<Vec<ExternalRecordInput>> = Vec::with_capacity(threads);

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (chunk_idx, chunk) in raw_rows.chunks(chunk_len).enumerate() {
            let offset = start_idx + chunk_idx * chunk_len;
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .enumerate()
                    .filter_map(|(i, row)| {
                        normalize_external_row(row, dataset_id, subset, offset + i, scrub_pii, salt)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                results.push(part);
            }
        }
    });

    let total_len: usize = results.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total_len);
    for mut part in results {
        merged.append(&mut part);
    }
    merged
}

// ---------------------------------------------------------------------------
// Full Async Import Pipeline (Isolated to `external_datasets` / `external_records`)
// ---------------------------------------------------------------------------

pub async fn run_import_pipeline<F>(
    store: &PostgresTraceStore,
    http_client: &reqwest::Client,
    req: &ImportRequest,
    mut on_progress: F,
) -> Result<Value, String>
where
    F: FnMut(ImportProgress),
{
    let parsed = parse_import_source(&req.source)?;

    let mut requested_subsets: HashSet<String> = req
        .subsets
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let (default_slug, default_display, source_uri, license, mut files) = match &parsed {
        ParsedSource::HuggingFace {
            owner,
            repo,
            inline_subset,
            canonical_uri,
        } => {
            if let Some(sub) = inline_subset {
                requested_subsets.insert(sub.to_ascii_lowercase());
            }
            on_progress(ImportProgress {
                phase: Some(format!("discovering {owner}/{repo} on Hugging Face Hub")),
                ..Default::default()
            });
            let (lic, discovered) = discover_hf_files(http_client, owner, repo).await?;
            let slug = slugify_dataset_id(&format!("{owner}-{repo}"));
            let display = format!("{owner}/{repo}");
            (slug, display, canonical_uri.clone(), lic, discovered)
        }
        ParsedSource::LocalPath {
            path,
            canonical_uri,
        } => {
            on_progress(ImportProgress {
                phase: Some(format!("scanning local path {}", path.display())),
                ..Default::default()
            });
            let discovered = discover_local_files(path)?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-dataset");
            let slug = slugify_dataset_id(stem);
            let display = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("local-dataset")
                .to_string();
            (slug, display, canonical_uri.clone(), String::new(), discovered)
        }
    };

    if !requested_subsets.is_empty() {
        files.retain(|f| requested_subsets.contains(&f.subset.to_ascii_lowercase()));
        if files.is_empty() {
            return Err(format!(
                "no files matched requested subsets: {:?}",
                req.subsets
            ));
        }
    }

    let dataset_id = req
        .dataset_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slugify_dataset_id)
        .unwrap_or_else(|| default_slug.clone());

    let display_name = req
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or(default_display);

    let subsets_found: Vec<String> = files
        .iter()
        .map(|f| f.subset.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let manifest = ExternalDatasetManifest {
        id: dataset_id.clone(),
        slug: default_slug,
        display_name,
        source_uri,
        license,
        record_kind: "mixed".to_string(),
        subsets: subsets_found,
        audit_report: json!({
            "scrub_pii": req.scrub_pii,
            "file_count": files.len(),
        }),
    };

    store
        .upsert_external_dataset_manifest(&manifest)
        .await
        .map_err(|e| format!("failed upserting external dataset manifest: {e}"))?;

    on_progress(ImportProgress {
        dataset_id: Some(dataset_id.clone()),
        phase: Some(format!("importing {} file(s)", files.len())),
        rows_processed: Some(0),
        ..Default::default()
    });

    let salt = env::var("REDACT_SALT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "sft-surrogate-salt".to_string());

    let mut total_processed = 0usize;
    let mut known_total_rows = 0usize;
    let mut has_known_total = true;

    for (file_idx, dfile) in files.iter().enumerate() {
        if let Some(max_r) = req.max_rows {
            if total_processed >= max_r {
                break;
            }
        }

        let (_guard, local_path) = match &dfile.location {
            FileLocation::Local(p) => (None, p.clone()),
            FileLocation::HfRemote {
                owner,
                repo,
                rfilename,
            } => {
                on_progress(ImportProgress {
                    phase: Some(format!(
                        "downloading [{}/{}] {rfilename}",
                        file_idx + 1,
                        files.len()
                    )),
                    rows_processed: Some(total_processed),
                    ..Default::default()
                });
                let g = download_hf_file_to_temp(http_client, owner, repo, rfilename).await?;
                let p = g.path.clone();
                (Some(g), p)
            }
        };

        on_progress(ImportProgress {
            phase: Some(format!(
                "importing [{}/{}] subset '{}'",
                file_idx + 1,
                files.len(),
                dfile.subset
            )),
            rows_processed: Some(total_processed),
            ..Default::default()
        });

        let remaining = req.max_rows.map(|m| m.saturating_sub(total_processed));
        let subset_name = dfile.subset.clone();
        let ds_id = dataset_id.clone();
        let salt_clone = salt.clone();
        let scrub_pii = req.scrub_pii;
        let fmt = dfile.format;
        let lp = local_path.clone();

        // Stream file in batches via a bounded channel from spawn_blocking -> async DB upserts
        // so memory stays strictly bounded even for 100MB+ Parquet files.
        let (tx, mut rx) =
            tokio::sync::mpsc::channel::<Result<(Vec<ExternalRecordInput>, Option<usize>), String>>(
                3,
            );
        let start_row_offset = total_processed;

        let reader_task = tokio::task::spawn_blocking(move || {
            let mut local_offset = start_row_offset;
            let res = stream_file_batches(&lp, fmt, IMPORT_BATCH_SIZE, remaining, |raw_batch, file_total| {
                let batch_len = raw_batch.len();
                let normalized = normalize_external_batch_parallel(
                    &raw_batch,
                    &ds_id,
                    &subset_name,
                    local_offset,
                    scrub_pii,
                    &salt_clone,
                );
                local_offset += batch_len;
                tx.blocking_send(Ok((normalized, file_total)))
                    .map_err(|_| "import receiver dropped".to_string())
            });
            if let Err(err) = res {
                let _ = tx.blocking_send(Err(err));
            }
        });

        let mut counted_this_file_total = false;
        while let Some(msg) = rx.recv().await {
            let (batch, file_total) = msg?;
            if !counted_this_file_total {
                counted_this_file_total = true;
                match file_total {
                    Some(ft) => known_total_rows += ft,
                    None => has_known_total = false,
                }
            }
            if !batch.is_empty() {
                store
                    .upsert_external_records_batch(&batch)
                    .await
                    .map_err(|e| format!("failed upserting external records batch: {e}"))?;
                total_processed += batch.len();
                let reported_total = if let Some(max_r) = req.max_rows {
                    Some(max_r)
                } else if has_known_total && known_total_rows > 0 {
                    Some(known_total_rows)
                } else {
                    None
                };
                on_progress(ImportProgress {
                    rows_processed: Some(total_processed),
                    rows_total: reported_total,
                    ..Default::default()
                });
            }
        }

        reader_task
            .await
            .map_err(|e| format!("import reader task panicked: {e}"))?;
        // `_guard` drops here, immediately cleaning up downloaded temp file
    }

    on_progress(ImportProgress {
        phase: Some("finalizing dataset stats".to_string()),
        rows_processed: Some(total_processed),
        ..Default::default()
    });

    let updated = store
        .recompute_external_dataset_stats(&dataset_id)
        .await
        .map_err(|e| format!("failed recomputing external dataset stats: {e}"))?;

    Ok(updated)
}

// ---------------------------------------------------------------------------
// Conversion of `external_records` Rows -> Export Pipeline Session JSON Shape
// ---------------------------------------------------------------------------

/// Convert an `external_records` JSON row into `(positive_session_row, optional_negative_session_row)`
/// in the standard session JSON shape expected by `atc_core::exporters::export_sft_dataset`.
///
/// Always tags `metadata.corpus_origin = "external"` and `metadata.external_dataset_id` so
/// provenance is preserved across both standalone external exports and opt-in blended exports.
///
/// For `record_kind == "dpo"` records, when `include_negative_for_pref` is true and `rejected`
/// is non-empty, also returns a negative session row (`effective_score = 1`) carrying
/// `is_infra_error` and `rejected_reason` so `preference` / `nemo_rl_preference` / `kto`
/// exporters pair `chosen` vs `rejected` cleanly and honor `exclude_infra_errors`.
pub fn external_record_to_export_rows(
    rec: &Value,
    include_negative_for_pref: bool,
) -> Option<(Value, Option<Value>)> {
    let obj = rec.as_object()?;
    let id = obj.get("id").and_then(Value::as_str).unwrap_or("ext_row");
    let dataset_id = obj
        .get("dataset_id")
        .and_then(Value::as_str)
        .unwrap_or("external");
    let external_id = obj
        .get("external_id")
        .and_then(Value::as_str)
        .unwrap_or(id);
    let subset = obj
        .get("subset")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let record_kind = obj
        .get("record_kind")
        .and_then(Value::as_str)
        .unwrap_or("sft");
    let domain = obj.get("domain").and_then(Value::as_str).unwrap_or("");
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let rejected_model = obj
        .get("rejected_model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(model);
    let difficulty = obj
        .get("difficulty")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("medium");
    let verified = obj.get("verified").and_then(Value::as_bool).unwrap_or(false);
    let reasoning_fidelity = obj
        .get("reasoning_fidelity")
        .and_then(Value::as_str)
        .unwrap_or("none");
    let has_repetition_loop = obj
        .get("has_repetition_loop")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let is_infra_error = obj
        .get("is_infra_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let rejected_reason = obj
        .get("rejected_reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    let group_id = obj.get("group_id").and_then(Value::as_str).unwrap_or("");
    let passed = obj.get("passed").and_then(Value::as_bool);
    let reward = obj.get("reward").and_then(Value::as_f64);
    let advantage = obj.get("advantage").and_then(Value::as_f64);
    let output_tokens = obj
        .get("output_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let signals = obj.get("signals").cloned().unwrap_or_else(|| json!({}));

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_chosen = obj
        .get("chosen")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_rejected = obj
        .get("rejected")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let primary_messages = if !raw_messages.is_empty() {
        raw_messages
    } else if !raw_chosen.is_empty() {
        raw_chosen.clone()
    } else {
        return None;
    };

    let project = if domain.is_empty() {
        format!("ext:{dataset_id}")
    } else {
        format!("ext:{dataset_id}:{domain}")
    };
    let agent = format!("external/{dataset_id}");

    let (eff_score, outcome) = match record_kind {
        "dpo" => (5, "completed"),
        "grpo" => {
            let ok = passed.unwrap_or_else(|| reward.unwrap_or(0.0) > 0.0);
            if ok {
                (5, "completed")
            } else if reward.unwrap_or(0.0) < 0.0 {
                (1, "error")
            } else {
                (2, "failed")
            }
        }
        _ => (if verified { 5 } else { 4 }, "completed"),
    };

    let mut meta = obj
        .get("metadata")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    meta.insert(
        "corpus_origin".to_string(),
        Value::String("external".to_string()),
    );
    meta.insert(
        "external_dataset_id".to_string(),
        Value::String(dataset_id.to_string()),
    );
    meta.insert(
        "external_subset".to_string(),
        Value::String(subset.to_string()),
    );
    meta.insert(
        "external_id".to_string(),
        Value::String(external_id.to_string()),
    );
    meta.insert(
        "record_kind".to_string(),
        Value::String(record_kind.to_string()),
    );

    let mut pos = Map::new();
    pos.insert("id".to_string(), Value::String(id.to_string()));
    pos.insert("agent".to_string(), Value::String(agent.clone()));
    pos.insert(
        "raw_session_id".to_string(),
        Value::String(external_id.to_string()),
    );
    pos.insert("project".to_string(), Value::String(project.clone()));
    pos.insert("primary_model".to_string(), Value::String(model.to_string()));
    pos.insert("outcome".to_string(), Value::String(outcome.to_string()));
    pos.insert("heuristic_score".to_string(), json!(eff_score));
    pos.insert("effective_score".to_string(), json!(eff_score));
    pos.insert("has_verification".to_string(), Value::Bool(verified));
    pos.insert("verified".to_string(), Value::Bool(verified));
    pos.insert("is_subagent".to_string(), Value::Bool(false));
    pos.insert(
        "task_type".to_string(),
        Value::String(if domain.is_empty() {
            "external".to_string()
        } else {
            domain.to_string()
        }),
    );
    pos.insert("difficulty".to_string(), Value::String(difficulty.to_string()));
    pos.insert("output_tokens".to_string(), json!(output_tokens));
    pos.insert(
        "reasoning_fidelity".to_string(),
        Value::String(reasoning_fidelity.to_string()),
    );
    pos.insert(
        "has_repetition_loop".to_string(),
        Value::Bool(has_repetition_loop),
    );
    pos.insert("is_infra_error".to_string(), Value::Bool(is_infra_error));
    if !rejected_reason.is_empty() {
        pos.insert(
            "rejected_reason".to_string(),
            Value::String(rejected_reason.to_string()),
        );
    }
    if !group_id.is_empty() {
        pos.insert("group_id".to_string(), Value::String(group_id.to_string()));
    }
    if let Some(r) = reward {
        pos.insert("reward".to_string(), json!(r));
    }
    if let Some(a) = advantage {
        pos.insert("advantage".to_string(), json!(a));
    }
    pos.insert("signals".to_string(), signals.clone());
    pos.insert("messages".to_string(), Value::Array(primary_messages));
    if !raw_chosen.is_empty() {
        pos.insert("chosen".to_string(), Value::Array(raw_chosen));
    }
    if !raw_rejected.is_empty() {
        pos.insert("rejected".to_string(), Value::Array(raw_rejected.clone()));
    }
    pos.insert("tool_definitions".to_string(), Value::Array(Vec::new()));
    pos.insert("metadata".to_string(), Value::Object(meta.clone()));

    let neg = if include_negative_for_pref && !raw_rejected.is_empty() {
        let mut neg_map = Map::new();
        neg_map.insert("id".to_string(), Value::String(format!("{id}::rejected")));
        neg_map.insert("agent".to_string(), Value::String(agent));
        neg_map.insert(
            "raw_session_id".to_string(),
            Value::String(format!("{external_id}::rejected")),
        );
        neg_map.insert("project".to_string(), Value::String(project));
        neg_map.insert(
            "primary_model".to_string(),
            Value::String(rejected_model.to_string()),
        );
        neg_map.insert("outcome".to_string(), Value::String("failed".to_string()));
        neg_map.insert("heuristic_score".to_string(), json!(1));
        neg_map.insert("effective_score".to_string(), json!(1));
        neg_map.insert("has_verification".to_string(), Value::Bool(false));
        neg_map.insert("is_subagent".to_string(), Value::Bool(false));
        neg_map.insert(
            "task_type".to_string(),
            Value::String(if domain.is_empty() {
                "external".to_string()
            } else {
                domain.to_string()
            }),
        );
        neg_map.insert("difficulty".to_string(), Value::String(difficulty.to_string()));
        neg_map.insert(
            "has_repetition_loop".to_string(),
            Value::Bool(has_repetition_loop),
        );
        neg_map.insert("is_infra_error".to_string(), Value::Bool(is_infra_error));
        if !rejected_reason.is_empty() {
            neg_map.insert(
                "rejected_reason".to_string(),
                Value::String(rejected_reason.to_string()),
            );
        }
        neg_map.insert("signals".to_string(), signals);
        neg_map.insert("messages".to_string(), Value::Array(raw_rejected));
        neg_map.insert("tool_definitions".to_string(), Value::Array(Vec::new()));
        neg_map.insert("metadata".to_string(), Value::Object(meta));
        Some(Value::Object(neg_map))
    } else {
        None
    };

    Some((Value::Object(pos), neg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use atc_core::exporters::{export_sft_dataset, ExportConfig};

    #[test]
    fn source_parsing_handles_hf_urls_shorthand_and_local() {
        let p1 = parse_import_source("hf://aimar00/OpenFrontier-10K").unwrap();
        assert_eq!(
            p1,
            ParsedSource::HuggingFace {
                owner: "aimar00".to_string(),
                repo: "OpenFrontier-10K".to_string(),
                inline_subset: None,
                canonical_uri: "hf://aimar00/OpenFrontier-10K".to_string(),
            }
        );

        let p2 = parse_import_source("hf://aimar00/OpenFrontier-10K:preferences").unwrap();
        assert_eq!(
            p2,
            ParsedSource::HuggingFace {
                owner: "aimar00".to_string(),
                repo: "OpenFrontier-10K".to_string(),
                inline_subset: Some("preferences".to_string()),
                canonical_uri: "hf://aimar00/OpenFrontier-10K".to_string(),
            }
        );

        let p3 =
            parse_import_source("https://huggingface.co/datasets/aimar00/OpenFrontier-10K/tree/main")
                .unwrap();
        assert_eq!(
            p3,
            ParsedSource::HuggingFace {
                owner: "aimar00".to_string(),
                repo: "OpenFrontier-10K".to_string(),
                inline_subset: None,
                canonical_uri: "hf://aimar00/OpenFrontier-10K".to_string(),
            }
        );

        let p4 = parse_import_source("aimar00/OpenFrontier-10K").unwrap();
        assert_eq!(p4, p1);

        assert_eq!(
            infer_subset_from_relpath("data/preferences/train-00000-of-00001.parquet"),
            "preferences"
        );
        assert_eq!(
            infer_subset_from_relpath("data/train-00000-of-00001.parquet"),
            "default"
        );
        assert_eq!(infer_subset_from_relpath("rollouts.parquet"), "rollouts");
    }

    #[test]
    fn normalize_auto_detects_sft_sharegpt_dpo_grpo_and_scrubs_pii() {
        // 1. SFT with inline <think>, PII email, and Triton CUDA kernel code
        let sft_row = json!({
            "id": "sft_01",
            "domain": "kernel",
            "model": "google/gemini-4-neon",
            "verified": true,
            "messages": [
                {"role": "user", "content": "Write a fused Triton kernel for alice.smith@acme-corp.io using @triton.jit and tl.load."},
                {"role": "assistant", "content": "<think>Let's derive the block offsets using tl.program_id(0) and tl.load carefully.</think>\n```python\nimport triton\nimport triton.language as tl\n@triton.jit\ndef add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    x = tl.load(x_ptr + offs, mask=offs < n)\n    tl.store(out_ptr + offs, x, mask=offs < n)\n```"}
            ]
        });
        let rec = normalize_external_row(&sft_row, "test-ds", "default", 0, true, "test-salt")
            .expect("sft normalized");
        assert_eq!(rec.id, "test-ds::default::sft_01");
        assert_eq!(rec.record_kind, "sft");
        assert_eq!(rec.reasoning_fidelity, "full_cot");
        assert_eq!(rec.privacy_status, "scrubbed");
        assert!(!rec.privacy_quarantine);
        let msgs = rec.messages.as_array().unwrap();
        assert!(!msgs[0]["content"].as_str().unwrap().contains("alice.smith@acme-corp.io"));
        assert!(msgs[1]["reasoning_content"]
            .as_str()
            .unwrap()
            .contains("tl.program_id(0)"));
        assert!(!msgs[1]["content"].as_str().unwrap().contains("<think>"));
        assert!(
            rec.tech_tags.contains(&"shaders-gpu".to_string())
                || rec.tech_tags.contains(&"python".to_string())
        );

        // 2. ShareGPT conversations format
        let sharegpt_row = json!({
            "id": "sg_01",
            "conversations": [
                {"from": "human", "value": "How do I create a Vec in Rust?"},
                {"from": "gpt", "value": "Use `let v: Vec<i32> = Vec::new();` or `vec![1, 2, 3]`."}
            ]
        });
        let sg_rec =
            normalize_external_row(&sharegpt_row, "test-ds", "default", 1, true, "test-salt")
                .expect("sharegpt normalized");
        assert_eq!(sg_rec.record_kind, "sft");
        assert_eq!(sg_rec.messages[0]["role"], "user");
        assert_eq!(sg_rec.messages[1]["role"], "assistant");

        // 3. DPO with infra error + repetition loop in rejected
        let loop_phrase = "Let me double check this step carefully before continuing again.\n".repeat(12);
        let dpo_row = json!({
            "id": "pref_01",
            "prompt": "Implement a fast matrix transpose in Python and verify with pytest.",
            "chosen": [
                {"role": "user", "content": "Implement a fast matrix transpose in Python and verify with pytest."},
                {"role": "assistant", "content": "```python\ndef transpose(m):\n    return [list(row) for row in zip(*m)]\n```"}
            ],
            "rejected": [
                {"role": "user", "content": "Implement a fast matrix transpose in Python and verify with pytest."},
                {"role": "assistant", "content": format!("ModuleNotFoundError: No module named 'numpy'\n{loop_phrase}")}
            ],
            "chosen_model": "claude-opus-4-6",
            "rejected_model": "claude-sonnet-4-6",
            "rejected_reason": "env_error",
            "is_infra_error": false
        });
        let dpo_rec =
            normalize_external_row(&dpo_row, "test-ds", "preferences", 2, true, "test-salt")
                .expect("dpo normalized");
        assert_eq!(dpo_rec.record_kind, "dpo");
        assert_eq!(dpo_rec.model, "claude-opus-4-6");
        assert_eq!(dpo_rec.rejected_model, "claude-sonnet-4-6");
        assert!(dpo_rec.is_infra_error, "should classify ModuleNotFoundError as infra error");
        assert!(dpo_rec.has_repetition_loop, "should detect repetition loop in rejected");

        // 4. GRPO rollout with group_id, reward, advantage
        let grpo_row = json!({
            "id": "rl_01",
            "group_id": "grp_42",
            "prompt": "Compute 2 + 2.",
            "completion": "<think>2 + 2 equals 4.</think>\n4",
            "passed": true,
            "reward": 1.0,
            "advantage": 0.75,
            "model": "google/gemini-4-neon",
            "domain": "ml_math"
        });
        let grpo_rec =
            normalize_external_row(&grpo_row, "test-ds", "rollouts", 3, true, "test-salt")
                .expect("grpo normalized");
        assert_eq!(grpo_rec.record_kind, "grpo");
        assert_eq!(grpo_rec.group_id, "grp_42");
        assert_eq!(grpo_rec.passed, Some(true));
        assert_eq!(grpo_rec.reward, Some(1.0));
        assert_eq!(grpo_rec.advantage, Some(0.75));
        assert_eq!(grpo_rec.reasoning_fidelity, "full_cot");

        // 5. ATIF-v1.7 payload auto-detection
        let atif_row = json!({
            "schema_version": "ATIF-v1.7",
            "session_id": "atif_01",
            "agent": {"name": "harbor", "version": "1.0", "model_name": "claude-sonnet-4-6"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Fix the failing unit test in src/lib.rs."},
                {"step_id": 2, "source": "agent", "model_name": "claude-sonnet-4-6", "reasoning_content": "Let's inspect src/lib.rs.", "message": "Fixed the off-by-one error in src/lib.rs and re-ran cargo test (all passing)."}
            ]
        });
        let atif_rec =
            normalize_external_row(&atif_row, "test-ds", "atif", 4, true, "test-salt")
                .expect("atif normalized");
        assert_eq!(atif_rec.record_kind, "sft");
        assert_eq!(atif_rec.model, "claude-sonnet-4-6");
        assert!(atif_rec.messages.as_array().unwrap().len() >= 2);
    }

    #[test]
    fn parallel_batch_and_export_rows_integration_work_for_sft_dpo_grpo() {
        let mut raw_batch = Vec::new();
        for i in 0..24 {
            raw_batch.push(json!({
                "id": format!("row_{i}"),
                "prompt": format!("Write a concise Python helper function number {i} that computes square({i})."),
                "solution": format!("<think>Compute x * x for example {i}.</think>\n```python\ndef square_{i}(x):\n    return x * x\n```"),
                "domain": "python_code",
                "model": "google/gemini-4-neon",
                "verified": true
            }));
        }
        let normalized =
            normalize_external_batch_parallel(&raw_batch, "ext-demo", "default", 0, true, "salt");
        assert_eq!(normalized.len(), 24);
        assert_eq!(normalized[0].external_id, "row_0");
        assert_eq!(normalized[23].external_id, "row_23");

        // Verify external_record_to_export_rows -> export_sft_dataset for DPO (`preference`)
        // including `exclude_infra_errors: true` filtering out infra-error pairs.
        let clean_dpo = json!({
            "id": "ext-demo::preferences::p1",
            "dataset_id": "ext-demo",
            "external_id": "p1",
            "subset": "preferences",
            "record_kind": "dpo",
            "domain": "ml_math",
            "model": "claude-opus-4-6",
            "rejected_model": "claude-sonnet-4-6",
            "verified": true,
            "reasoning_fidelity": "full_cot",
            "has_repetition_loop": false,
            "is_infra_error": false,
            "rejected_reason": "math_mismatch",
            "chosen": [
                {"role": "user", "content": "Prove that the sum of the first n positive integers equals n(n+1)/2 by induction."},
                {"role": "assistant", "reasoning_content": "Base case n=1 gives 1=1. Inductive step adds n+1.", "content": "By induction, base case n=1 holds; assuming sum up to k is k(k+1)/2, adding k+1 yields (k+1)(k+2)/2."}
            ],
            "rejected": [
                {"role": "user", "content": "Prove that the sum of the first n positive integers equals n(n+1)/2 by induction."},
                {"role": "assistant", "content": "The sum is n^2 / 2 because each term averages to n/2."}
            ],
            "messages": []
        });
        let infra_dpo = json!({
            "id": "ext-demo::preferences::p2",
            "dataset_id": "ext-demo",
            "external_id": "p2",
            "subset": "preferences",
            "record_kind": "dpo",
            "domain": "kernel",
            "model": "claude-opus-4-6",
            "rejected_model": "claude-sonnet-4-6",
            "verified": true,
            "reasoning_fidelity": "full_cot",
            "has_repetition_loop": false,
            "is_infra_error": true,
            "rejected_reason": "ModuleNotFoundError: No module named triton",
            "chosen": [
                {"role": "user", "content": "Write a vector addition Triton kernel with proper boundary masking for arbitrary length vectors."},
                {"role": "assistant", "content": "```python\n@triton.jit\ndef add_kernel(x, y, out, n, BLOCK: tl.constexpr): pass\n```"}
            ],
            "rejected": [
                {"role": "user", "content": "Write a vector addition Triton kernel with proper boundary masking for arbitrary length vectors."},
                {"role": "assistant", "content": "ModuleNotFoundError: No module named 'triton'"}
            ],
            "messages": []
        });

        let mut pos_rows = Vec::new();
        let mut neg_rows = Vec::new();
        for rec in [&clean_dpo, &infra_dpo] {
            let (p, n) = external_record_to_export_rows(rec, true).expect("export rows");
            assert_eq!(p["metadata"]["corpus_origin"], "external");
            assert_eq!(p["metadata"]["external_dataset_id"], "ext-demo");
            pos_rows.push(p);
            if let Some(nr) = n {
                neg_rows.push(nr);
            }
        }
        assert_eq!(pos_rows.len(), 2);
        assert_eq!(neg_rows.len(), 2);

        let tmp = env::temp_dir().join(format!("atc_ext_dpo_export_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = ExportConfig {
            dataset_format: "preference".to_string(),
            valid_ratio: 0.0,
            exclude_infra_errors: true,
            ..ExportConfig::default()
        };
        let rep = export_sft_dataset(&pos_rows, &neg_rows, &tmp, &cfg).expect("dpo export");
        assert_eq!(rep.emitted_total, 1, "infra-error DPO pair must be excluded");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parquet_reader_roundtrips_generated_parquet_and_reads_scratch_if_present() {
        // 1. Always verify pure-Rust Parquet reader against a freshly written Parquet file from atc-core!
        let tmp = env::temp_dir().join(format!("atc_parquet_read_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let sample_sessions = vec![
            json!({
                "id": "s1",
                "agent": "claude-code",
                "project": "demo-repo",
                "primary_model": "claude-sonnet-4-6",
                "outcome": "completed",
                "effective_score": 5,
                "messages": [
                    {"role": "user", "content": "Write a hello world function in Rust and explain it briefly."},
                    {"role": "assistant", "reasoning_content": "Simple Rust fn.", "content": "```rust\nfn main() { println!(\"hello\"); }\n```"}
                ]
            }),
            json!({
                "id": "s2",
                "agent": "claude-code",
                "project": "demo-repo-2",
                "primary_model": "claude-sonnet-4-6",
                "outcome": "completed",
                "effective_score": 5,
                "messages": [
                    {"role": "user", "content": "Write a Fibonacci function in Python with memoization."},
                    {"role": "assistant", "reasoning_content": "Use functools.lru_cache.", "content": "```python\nfrom functools import lru_cache\n@lru_cache\ndef fib(n): return n if n < 2 else fib(n-1)+fib(n-2)\n```"}
                ]
            }),
        ];
        let cfg = ExportConfig {
            dataset_format: "sft".to_string(),
            write_parquet: Some(true),
            valid_ratio: 0.0,
            reasoning_mode: "field".to_string(),
            ..ExportConfig::default()
        };
        let rep = export_sft_dataset(&sample_sessions, &[], &tmp, &cfg).expect("export parquet");
        assert!(rep.parquet_exported);
        let pq_path = tmp.join("train.parquet");
        assert!(pq_path.is_file());

        let rows = read_parquet_rows(&pq_path, Some(10)).expect("read generated parquet");
        assert_eq!(rows.len(), 2);
        let _ = fs::remove_dir_all(&tmp);

        // 2. Also verify reading the real HF Parquet files in scratch if present on this machine!
        let scratch_dir = PathBuf::from(
            "/Users/cguldogan/.gemini/antigravity-cli/brain/c4e2be08-ddbc-47c8-b1cc-4cc759b2f9ff/scratch/of10k_data",
        );
        for (fname, expected_kind) in [
            ("default.parquet", "sft"),
            ("preferences.parquet", "dpo"),
            ("rollouts.parquet", "grpo"),
        ] {
            let fp = scratch_dir.join(fname);
            if fp.is_file() {
                let sample = read_parquet_rows(&fp, Some(3))
                    .unwrap_or_else(|e| panic!("failed reading real HF parquet {fname}: {e}"));
                assert_eq!(sample.len(), 3, "expected 3 rows from {fname}");
                let subset = fname.trim_end_matches(".parquet");
                let norm = normalize_external_row(&sample[0], "of10k", subset, 0, true, "salt")
                    .unwrap_or_else(|| panic!("failed normalizing row 0 of {fname}"));
                assert_eq!(
                    norm.record_kind, expected_kind,
                    "wrong record_kind for {fname}"
                );
            }
        }
    }
}
