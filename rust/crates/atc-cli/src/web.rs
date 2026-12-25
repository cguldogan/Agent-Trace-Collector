//! Async Axum HTTP/HTTPS Web & Dashboard Server (`web.rs`).
//!
//! Full API & behavioral parity with `src/server.py`:
//! - Dual-protocol HTTP + HTTPS on the same TCP port via [`crate::tls::DualProtocolListener`]
//! - Automatic HTTPS 307 redirect for trusted SAN-covered hosts (with bootstrap exemptions)
//! - Dashboard HTML serving with mtime+size ETag / `304 Not Modified` and gzip compression
//! - Brand favicons (`/favicon.svg`, `/favicon.ico`, `/apple-touch-icon.png`)
//! - Local & remote changelog version check (`/api/version`, `/api/version/seen`)
//! - TLS status, Root CA `.crt` & Apple `.mobileconfig` download, prompt preference, regeneration
//! - Corpus stats, health checks, paginated session explorer, Postgres-side mega-session slicing,
//!   SFT preview, session family, privacy approval, tech-tag pinning, sync/async LLM judge &
//!   tech-stack verification
//! - 17-format dataset export execution (`spawn_blocking`), run history, preview, streaming
//!   raw/gzip downloads (JSONL, Parquet, packed, report, YAML configs), and safe deletion
//! - Bearer-authenticated gzip/plain `/api/ingest` & `/api/ingest/atif`
//! - Opt-in token-first capture proxy (`/api/proxy/status`, `/proxy/v1/*`)

use crate::import::{external_record_to_export_rows, ImportJobRegistry, ImportRequest};
use crate::proxy::{
    handle_proxy_models, handle_proxy_post, parse_atif_payload, proxy_status_json, ProxyConfig,
    ProxyState,
};
use crate::tls::{
    build_apple_mobileconfig, cert_covers_host, ensure_tls_certs, extract_tailscale_dns_san,
    is_valid_host_header, regenerate_local_ca_leaf, resolve_canonical_https_host,
    split_host_and_port, DualProtocolListener, IsTlsConnection, TlsConfigState,
};
use atc_core::exporters::{
    export_sft_dataset, prepare_portable_record, ExportConfig, DEFAULT_PARQUET_ROW_GROUP_SIZE,
    SUPPORTED_DATASET_FORMATS,
};
use atc_core::parsers::{
    fast_msgs_chars, finalize_session, FinalizeInput, OrderedCounter, ParseConfig,
};
use atc_db::{
    normalize_llm_tech_list, normalize_tech_tag, ExternalRecordFilters, PostgresTraceStore,
    SessionFilters, JUDGE_SYSTEM,
};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, RawQuery, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::compression::CompressionLayer;
use tracing::{info, warn};

const DEFAULT_LLM_BASE_URL: &str = "http://host.docker.internal:4000/v1";
const HTTP_BOOTSTRAP_EXEMPT_PATHS: &[&str] = &[
    "/healthz",
    "/ping",
    "/favicon.ico",
    "/favicon.svg",
    "/apple-touch-icon.png",
    "/api/tls/ca.crt",
    "/api/ssl/ca.crt",
    "/api/tls/ca.mobileconfig",
    "/api/tls/status",
    "/api/ssl/status",
    "/api/tls/prompt-preference",
    "/api/tls/prompt-dismiss",
];

static SAFE_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^A-Za-z0-9._-]+").expect("safe name re"));
static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("think block re"));
static JSON_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\{.*\}").expect("json block re"));
static BASE64_BLOB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:data:[a-zA-Z0-9.+/-]+;base64,)?[A-Za-z0-9+/]{180,}={0,2}")
        .expect("base64 blob re")
});

const TECH_VERIFY_SYSTEM: &str = concat!(
    "You are a strict SFT dataset tech-stack verifier for coding-agent trajectories. ",
    "Your job is to determine WHICH programming languages/frameworks this trajectory would genuinely train a stack-specialized coding model on. ",
    "Reply with ONLY a JSON object matching this exact structure:\n",
    r#"{"reason": "<one concise sentence explaining which stacks were substantively worked on vs dropped>", "tech_stacks": ["<canonical_slug>"]}"#,
    "\n\nCanonical slugs (use these exact names whenever applicable):\n",
    "`python, mlx, pytorch, swift, android-kotlin, java, dotnet, react, typescript, javascript, web-html-css, rust, go, cpp-c, godot, blender-3d, unity, flutter-dart, ruby, php, elixir, zig, lua, shaders-gpu, terraform-iac, docker-devops, sql-db, scala, clojure, haskell, julia, solidity, astro, svelte, vue, r-lang, nim, ocaml`\n\n",
    "Include a stack ONLY if the agent substantively wrote, edited, debugged, queried, or built/tested code in that stack. ",
    "Drop speculative probes, untouched monorepo sibling stacks, ephemeral shell helper one-liners, and non-coding operational runs (`[]`)."
);

const PII_CHUNK_SYSTEM: &str = concat!(
    "You are a dedicated full-coverage semantic PII & sensitive-domain scanner for software-agent trajectories. ",
    "Inspect EVERY line of this transcript chunk and reply with ONLY JSON:\n",
    r#"{"pii_clean": <true|false>, "sensitive_domain": <true|false>, "pii_findings": ["<category-only description — NEVER echo raw names, companies, or digits>"], "pii_replacements": [{"find": "<exact literal substring >= 4 chars>", "replace": "<realistic synthetic surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}"#,
    "\n\nIgnore programming syntax, library names, UUIDs, git SHAs, and already-sanitized surrogates (`/workspace/project`, `*@example.com`, `10.10.0.*`, `sk-test-0000*`, `local_dev_pw`). ",
    "Flag `pii_clean: false` and list exact raw literals in `pii_replacements` if ANY real person name, private company, address, financial/tax ID, private hostname, or live secret appears."
);

#[derive(Clone)]
struct DashboardCache {
    mtime_ns: u128,
    size: u64,
    raw: Bytes,
    etag: String,
}

/// Shared application state for the Axum web server.
pub struct AppState {
    pub store: PostgresTraceStore,
    pub tls: TlsConfigState,
    pub proxy: Arc<ProxyState>,
    pub import_jobs: Arc<ImportJobRegistry>,
    pub app_dir: PathBuf,
    pub exports_dir: PathBuf,
    pub ingest_token: String,
    pub max_post_body_bytes: usize,
    pub port: u16,
    pub http_client: reqwest::Client,
    sync_active_map: Mutex<HashMap<String, Value>>,
    ssl_pref_cache: Mutex<(Option<Instant>, bool)>,
    export_disk_cache: Mutex<HashMap<String, (Instant, bool, bool)>>,
    dashboard_cache: Mutex<Option<DashboardCache>>,
    remote_changelog_cache: Mutex<(Option<Instant>, Option<Value>)>,
}

impl AppState {
    pub fn new(
        store: PostgresTraceStore,
        tls: TlsConfigState,
        proxy_config: ProxyConfig,
        app_dir: PathBuf,
        exports_dir: PathBuf,
        port: u16,
    ) -> Self {
        let ingest_token = env::var("INGEST_TOKEN").unwrap_or_default();
        let max_post_body_bytes = env::var("MAX_POST_BODY_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(64 * 1024 * 1024)
            .max(1024 * 1024);
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let proxy = Arc::new(ProxyState::new(proxy_config, store.clone()));
        let import_jobs = Arc::new(ImportJobRegistry::new());

        Self {
            store,
            tls,
            proxy,
            import_jobs,
            app_dir,
            exports_dir,
            ingest_token,
            max_post_body_bytes,
            port,
            http_client,
            sync_active_map: Mutex::new(HashMap::new()),
            ssl_pref_cache: Mutex::new((None, false)),
            export_disk_cache: Mutex::new(HashMap::new()),
            dashboard_cache: Mutex::new(None),
            remote_changelog_cache: Mutex::new((None, None)),
        }
    }

    fn merge_active_items(&self, db_items: Option<&Value>) -> Vec<Value> {
        let mut by_id: HashMap<String, Value> = HashMap::new();
        let mut anon: Vec<Value> = Vec::new();
        if let Some(arr) = db_items.and_then(Value::as_array) {
            for it in arr {
                if !it.is_object() {
                    continue;
                }
                let sid = it.get("id").and_then(Value::as_str).unwrap_or("");
                if !sid.is_empty() {
                    by_id.insert(sid.to_string(), it.clone());
                } else {
                    anon.push(it.clone());
                }
            }
        }
        if let Ok(guard) = self.sync_active_map.lock() {
            for (k, v) in guard.iter() {
                by_id.insert(k.clone(), v.clone());
            }
        }
        let mut out: Vec<Value> = by_id.into_values().collect();
        out.extend(anon);
        out
    }

    fn has_sync_active(&self) -> bool {
        self.sync_active_map
            .lock()
            .map(|g| !g.is_empty())
            .unwrap_or(false)
    }

    async fn get_cached_ssl_rejected(&self, force: bool) -> bool {
        if !force {
            if let Ok(guard) = self.ssl_pref_cache.lock() {
                if let Some(ts) = guard.0 {
                    if ts.elapsed() < Duration::from_secs(5) {
                        return guard.1;
                    }
                }
            }
        }
        let rejected = self
            .store
            .get_ssl_prompt_state()
            .await
            .ok()
            .and_then(|v| v.get("rejected").and_then(Value::as_bool))
            .unwrap_or(false);
        if let Ok(mut guard) = self.ssl_pref_cache.lock() {
            *guard = (Some(Instant::now()), rejected);
        }
        rejected
    }

    async fn set_cached_ssl_rejected(&self, rejected: bool) -> Value {
        let saved = self
            .store
            .set_ssl_prompt_state(rejected)
            .await
            .unwrap_or_else(|_| json!({"rejected": rejected}));
        if let Ok(mut guard) = self.ssl_pref_cache.lock() {
            *guard = (Some(Instant::now()), rejected);
        }
        saved
    }

    fn get_export_disk_flags(&self, out_d: &str) -> (bool, bool) {
        if out_d.is_empty() {
            return (false, false);
        }
        if let Ok(guard) = self.export_disk_cache.lock() {
            if let Some((ts, ht, hv)) = guard.get(out_d) {
                if ts.elapsed() < Duration::from_secs(15) {
                    return (*ht, *hv);
                }
            }
        }
        let p = Path::new(out_d);
        let has_train = p.join("train.jsonl").is_file();
        let has_valid = p.join("valid.jsonl").is_file();
        if let Ok(mut guard) = self.export_disk_cache.lock() {
            guard.insert(out_d.to_string(), (Instant::now(), has_train, has_valid));
        }
        (has_train, has_valid)
    }

    fn invalidate_export_disk_cache(&self, out_d: Option<&str>) {
        if let Ok(mut guard) = self.export_disk_cache.lock() {
            match out_d {
                Some(k) if !k.is_empty() => {
                    guard.remove(k);
                }
                _ => guard.clear(),
            }
        }
    }
}

/// Resolve the `src/` directory containing `dashboard.html`, `changelog.json`, and favicons.
pub fn resolve_app_dir() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = env::var("APP_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    candidates.push(PathBuf::from("/app/src"));
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("src"));
        candidates.push(cwd.join("..").join("src"));
        candidates.push(cwd);
    }
    for cand in &candidates {
        if cand.join("dashboard.html").is_file() || cand.join("changelog.json").is_file() {
            return cand.clone();
        }
    }
    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from("/app/src"))
}

/// Build the complete Axum `Router` (exported publicly for integration & unit tests).
pub fn build_router(state: Arc<AppState>) -> Router {
    let max_body = state.max_post_body_bytes;
    Router::new()
        // Core & static dashboard assets
        .route("/", get(handle_dashboard_html))
        .route("/index.html", get(handle_dashboard_html))
        .route("/healthz", get(handle_healthz))
        .route("/ping", get(handle_healthz))
        .route("/favicon.svg", get(handle_favicon_svg))
        .route("/favicon.ico", get(handle_favicon_ico))
        .route("/apple-touch-icon.png", get(handle_apple_touch_icon))
        // Version & changelog
        .route("/api/version", get(handle_get_version))
        .route("/api/version/seen", post(handle_post_version_seen))
        // Health checks & stats
        .route("/api/health/checks", get(handle_health_checks))
        .route("/api/corpus-health", get(handle_health_checks))
        .route("/api/stats", get(handle_get_stats))
        // TLS & Local CA
        .route("/api/tls/status", get(handle_tls_status))
        .route("/api/ssl/status", get(handle_tls_status))
        .route("/api/tls/ca.crt", get(handle_tls_ca_crt))
        .route("/api/ssl/ca.crt", get(handle_tls_ca_crt))
        .route("/api/tls/ca.mobileconfig", get(handle_tls_mobileconfig))
        .route(
            "/api/tls/prompt-preference",
            post(handle_tls_prompt_preference),
        )
        .route(
            "/api/tls/prompt-dismiss",
            post(handle_tls_prompt_preference),
        )
        .route("/api/tls/regenerate", post(handle_tls_regenerate))
        // Worker control & config
        .route("/api/wake", post(handle_wake))
        .route("/api/refresh", post(handle_wake))
        .route("/api/worker/scan-now", post(handle_wake))
        .route(
            "/api/worker/config",
            get(handle_get_worker_config).post(handle_post_worker_config),
        )
        .route("/api/worker/backup-now", post(handle_worker_backup_now))
        // LLM config, models, test, batch actions
        .route(
            "/api/llm/config",
            get(handle_get_llm_config).post(handle_post_llm_config),
        )
        .route(
            "/api/llm/models",
            get(handle_get_llm_models).post(handle_post_llm_models),
        )
        .route("/api/llm/test", post(handle_post_llm_test))
        .route("/api/llm/run", post(handle_post_llm_run))
        .route(
            "/api/llm/rescan-partial-coverage",
            get(handle_rescan_partial_coverage).post(handle_rescan_partial_coverage),
        )
        .route("/api/llm/rejudge-all", post(handle_llm_rejudge_all))
        .route("/api/llm/rescrub-all", post(handle_llm_rescrub_all))
        .route(
            "/api/llm/recompute-tech-tags",
            post(handle_llm_recompute_tech_tags),
        )
        .route(
            "/api/llm/verify-tech-tags-reset",
            post(handle_llm_verify_tech_tags_reset),
        )
        .route("/api/judge", post(handle_batch_judge))
        // Privacy & tech-tag batch triggers
        .route("/api/privacy/rescan-all", post(handle_privacy_rescan_all))
        .route("/api/privacy/auto-scrub", post(handle_privacy_auto_scrub))
        .route(
            "/api/privacy/rescan-partial",
            post(handle_privacy_rescan_partial),
        )
        .route("/api/tech-tags/verify", post(handle_tech_tags_verify))
        // Sessions explorer & detail actions
        .route("/api/sessions", get(handle_list_sessions))
        .route("/api/sessions/{id}", get(handle_get_session))
        .route("/api/sessions/{id}/family", get(handle_get_session_family))
        .route(
            "/api/sessions/{id}/skip-judge",
            post(handle_session_skip_judge),
        )
        .route(
            "/api/sessions/{id}/queue-judge",
            post(handle_session_queue_judge),
        )
        .route(
            "/api/sessions/{id}/rejudge",
            post(handle_session_queue_judge),
        )
        .route("/api/sessions/{id}/judge", post(handle_session_judge))
        .route(
            "/api/sessions/{id}/verify-tech-tags",
            post(handle_session_verify_tech_tags),
        )
        .route(
            "/api/sessions/{id}/tech-tags",
            post(handle_session_tech_tags),
        )
        .route("/api/sessions/{id}/privacy", post(handle_session_privacy))
        .route("/api/sessions/{id}/approve", post(handle_session_privacy))
        // Exports
        .route("/api/export", post(handle_post_export))
        .route(
            "/api/exports",
            get(handle_list_exports).post(handle_post_export),
        )
        .route("/api/exports/{id}", delete(handle_delete_export_run))
        .route(
            "/api/exports/{id}/delete",
            post(handle_post_delete_export_run),
        )
        .route("/api/exports/{id}/preview", get(handle_preview_export))
        .route("/api/exports/{id}/download", get(handle_download_export))
        // Strictly isolated external datasets explorer, importer & refinery
        .route(
            "/api/external/datasets",
            get(handle_list_external_datasets).delete(handle_delete_external_dataset),
        )
        .route(
            "/api/external/datasets/delete",
            post(handle_post_delete_external_dataset),
        )
        .route(
            "/api/external/datasets/{id}",
            delete(handle_delete_external_dataset_by_path),
        )
        .route(
            "/api/external/datasets/{id}/records",
            get(handle_list_external_records_by_path),
        )
        .route(
            "/api/external/datasets/{id}/export",
            post(handle_post_external_export_by_path),
        )
        .route("/api/external/import", post(handle_post_external_import))
        .route("/api/external/imports", get(handle_list_external_imports))
        .route(
            "/api/external/import/{job_id}",
            get(handle_get_external_import_job),
        )
        .route("/api/external/records", get(handle_list_external_records))
        .route("/api/external/record", get(handle_get_external_record))
        .route("/api/external/export", post(handle_post_external_export))
        // External ingestion
        .route("/api/ingest", post(handle_post_ingest))
        .route("/api/ingest/atif", post(handle_post_ingest_atif))
        // Capture proxy
        .route("/api/proxy/status", get(handle_proxy_status_route))
        .route("/proxy/v1/models", get(handle_proxy_models_route))
        .route(
            "/proxy/v1/chat/completions",
            post(handle_proxy_chat_completions),
        )
        .route("/proxy/v1/responses", post(handle_proxy_responses))
        .route("/proxy/v1/messages", post(handle_proxy_messages))
        .fallback(handle_not_found)
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            https_redirect_middleware,
        ))
        .layer(CompressionLayer::new())
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

/// Start the standalone Rust web server (HTTP + HTTPS dual-protocol on `0.0.0.0:{port}`).
pub async fn run_web_server(port: u16) -> Result<(), String> {
    let store = PostgresTraceStore::from_env().map_err(|e| format!("DB init failed: {e}"))?;
    let default_interval: i32 = env::var("SCAN_INTERVAL_SEC")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(3600);
    store
        .init_schema(default_interval)
        .await
        .map_err(|e| format!("schema init failed: {e}"))?;

    // Background session enrichment backfill (non-blocking, advisory-locked)
    let backfill_store = store.clone();
    tokio::spawn(async move {
        if let Err(err) = backfill_store.backfill_session_enrichment(40).await {
            warn!("Background session enrichment backfill error: {err}");
        }
    });

    let app_dir = resolve_app_dir();
    let exports_dir = PathBuf::from(
        env::var("EXPORTS_DIR").unwrap_or_else(|_| "/app/exports".to_string()),
    );
    let _ = fs::create_dir_all(&exports_dir);

    let certs_dir = PathBuf::from(
        env::var("CERTS_DIR").unwrap_or_else(|_| "/app/certs".to_string()),
    );
    let tls_state = ensure_tls_certs(&certs_dir);
    let has_tls = tls_state.has_tls();

    let proxy_config = ProxyConfig::from_env();
    let state = Arc::new(AppState::new(
        store,
        tls_state.clone(),
        proxy_config,
        app_dir,
        exports_dir,
        port,
    ));
    let router = build_router(state);

    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port);
    let listener = DualProtocolListener::bind(addr, tls_state).await?;
    let proto_desc = if has_tls {
        "http+https (TLS enabled)"
    } else {
        "http"
    };
    info!("agent-trace-web (rust) listening on 0.0.0.0:{port} [{proto_desc}]");
    listener.serve(router).await
}

// ---------------------------------------------------------------------------
// Middleware: HTTPS Redirect (exact parity with `src/server.py`)
// ---------------------------------------------------------------------------

async fn https_redirect_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if !matches!(*req.method(), Method::GET | Method::HEAD) {
        return next.run(req).await;
    }
    if !state.tls.has_tls() {
        return next.run(req).await;
    }
    if !parse_bool_env("HTTPS_REDIRECT", true) {
        return next.run(req).await;
    }

    let path = req.uri().path();
    if HTTP_BOOTSTRAP_EXEMPT_PATHS.contains(&path) {
        return next.run(req).await;
    }

    let qs = parse_query_map(req.uri().query());
    if parse_bool_str(first_q(&qs, "no_https"), false) {
        return next.run(req).await;
    }

    let cookie_hdr = req
        .headers()
        .get(header::COOKIE)
        .and_then(|v| v.to_str().ok());
    if has_cookie_flag(cookie_hdr, "atc_ssl_rejected")
        || state.get_cached_ssl_rejected(false).await
    {
        return next.run(req).await;
    }

    let tls_info = state.tls.current_info();
    if tls_info.auto_fallback
        || tls_info.mode == "self_signed"
        || !tls_info.apple_398d_compliant
    {
        return next.run(req).await;
    }

    let raw_host_hdr = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    let raw_host = if !raw_host_hdr.is_empty() && is_valid_host_header(raw_host_hdr) {
        raw_host_hdr.to_string()
    } else if state.port != 80 && state.port != 443 {
        format!("localhost:{}", state.port)
    } else {
        "localhost".to_string()
    };

    let target_host = resolve_canonical_https_host(&raw_host, &tls_info.sans, state.port);
    let (target_hostname, _) = split_host_and_port(&target_host);
    let env_override = env::var("HTTPS_REDIRECT_HOST").unwrap_or_default();
    if env_override.trim().is_empty()
        && !tls_info.sans.is_empty()
        && !cert_covers_host(&target_hostname, &tls_info.sans)
    {
        return next.run(req).await;
    }

    let is_tls = is_tls_request(req.headers(), req.extensions().get::<IsTlsConnection>());
    if is_tls && target_host.eq_ignore_ascii_case(&raw_host) {
        return next.run(req).await;
    }

    let sec_fetch_mode = req
        .headers()
        .get("sec-fetch-mode")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let accept = req
        .headers()
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_ui_or_nav = path == "/"
        || path == "/index.html"
        || !path.starts_with("/api/")
        || sec_fetch_mode == "navigate"
        || accept.contains("text/html");
    let redirect_api = !is_tls
        && parse_bool_env("HTTPS_REDIRECT_API", false)
        && path != "/api/wake"
        && path != "/api/ingest";
    if !(is_ui_or_nav || redirect_api) {
        return next.run(req).await;
    }

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let safe_rel = format!("/{}", path_and_query.trim_start_matches('/'));
    let location = format!("https://{target_host}{safe_rel}");
    let html = format!(
        "<!doctype html><html><head><meta http-equiv=\"refresh\" content=\"0;url={location}\"></head><body>Redirecting to <a href=\"{location}\">{location}</a></body></html>"
    );

    let mut resp = Response::new(Body::from(html));
    *resp.status_mut() = StatusCode::TEMPORARY_REDIRECT;
    if let Ok(hv) = HeaderValue::from_str(&location) {
        resp.headers_mut().insert(header::LOCATION, hv);
    }
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    resp
}

// ---------------------------------------------------------------------------
// Core / Static / Health Handlers
// ---------------------------------------------------------------------------

async fn handle_not_found() -> Response {
    json_resp(StatusCode::NOT_FOUND, json!({"error": "not found"}))
}

async fn handle_healthz(State(state): State<Arc<AppState>>) -> Response {
    match state.store.pool().get().await {
        Ok(client) => match client.query_one("SELECT 1", &[]).await {
            Ok(_) => json_resp(StatusCode::OK, json!({"ok": true, "runtime": "rust"})),
            Err(err) => json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"ok": false, "error": err.to_string()}),
            ),
        },
        Err(err) => json_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"ok": false, "error": err.to_string()}),
        ),
    }
}

async fn handle_dashboard_html(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let html_path = state.app_dir.join("dashboard.html");
    let meta = match fs::metadata(&html_path) {
        Ok(m) => m,
        Err(err) => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": format!("dashboard.html not found: {err}")}),
            );
        }
    };
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let size = meta.len();

    let cached = {
        let guard = state.dashboard_cache.lock().ok();
        guard.and_then(|g| {
            g.as_ref()
                .filter(|c| c.mtime_ns == mtime_ns && c.size == size)
                .cloned()
        })
    };

    let entry = match cached {
        Some(c) => c,
        None => {
            let raw = match fs::read(&html_path) {
                Ok(b) => Bytes::from(b),
                Err(err) => {
                    return json_resp(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({"error": format!("failed to read dashboard.html: {err}")}),
                    );
                }
            };
            let etag = format!("\"{mtime_ns:x}-{size:x}\"");
            let fresh = DashboardCache {
                mtime_ns,
                size,
                raw,
                etag,
            };
            if let Ok(mut guard) = state.dashboard_cache.lock() {
                *guard = Some(fresh.clone());
            }
            fresh
        }
    };

    if let Some(inm) = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
    {
        let matched = inm == entry.etag
            || inm == format!("W/{}", entry.etag)
            || inm
                .split(',')
                .any(|tok| tok.trim().trim_start_matches("W/") == entry.etag);
        if matched {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::NOT_MODIFIED;
            if let Ok(hv) = HeaderValue::from_str(&entry.etag) {
                resp.headers_mut().insert(header::ETAG, hv);
            }
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-cache"),
            );
            resp.headers_mut()
                .insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
            return resp;
        }
    }

    let mut resp = Response::new(Body::from(entry.raw));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    if let Ok(hv) = HeaderValue::from_str(&entry.etag) {
        resp.headers_mut().insert(header::ETAG, hv);
    }
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp.headers_mut()
        .insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
    resp
}

async fn serve_static_asset(app_dir: &Path, filename: &str, mime: &'static str) -> Response {
    let fpath = app_dir.join(filename);
    match fs::read(&fpath) {
        Ok(bytes) => {
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("public, max-age=86400"),
            );
            resp
        }
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

async fn handle_favicon_svg(State(state): State<Arc<AppState>>) -> Response {
    serve_static_asset(&state.app_dir, "favicon.svg", "image/svg+xml").await
}

async fn handle_favicon_ico(State(state): State<Arc<AppState>>) -> Response {
    serve_static_asset(&state.app_dir, "favicon.ico", "image/x-icon").await
}

async fn handle_apple_touch_icon(State(state): State<Arc<AppState>>) -> Response {
    serve_static_asset(&state.app_dir, "apple-touch-icon.png", "image/png").await
}

// ---------------------------------------------------------------------------
// Version & Changelog (`/api/version`, `/api/version/seen`)
// ---------------------------------------------------------------------------

pub fn parse_semver_tuple(ver: &str) -> (u64, u64, u64) {
    let s = ver
        .trim()
        .trim_start_matches(['v', 'V'])
        .split('-')
        .next()
        .unwrap_or("0.0.0");
    let mut parts = s.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

fn sanitize_changelog_doc(raw: &Value) -> Option<Value> {
    let obj = raw.as_object()?;
    let ver = obj.get("version").and_then(Value::as_str)?;
    let mut releases_out = Vec::new();
    if let Some(rels) = obj.get("releases").and_then(Value::as_array) {
        for rel in rels.iter().take(20) {
            let Some(ro) = rel.as_object() else { continue };
            let Some(rv) = ro.get("version").and_then(Value::as_str) else {
                continue;
            };
            let mut highlights_out = Vec::new();
            if let Some(hs) = ro.get("highlights").and_then(Value::as_array) {
                for h in hs.iter().take(12) {
                    if let Some(ho) = h.as_object() {
                        if let Some(title) = ho.get("title").and_then(Value::as_str) {
                            highlights_out.push(json!({
                                "tag": truncate_chars(ho.get("tag").and_then(Value::as_str).unwrap_or("New"), 24),
                                "title": truncate_chars(title, 140),
                                "desc": truncate_chars(ho.get("desc").and_then(Value::as_str).unwrap_or(""), 420),
                            }));
                        }
                    }
                }
            }
            releases_out.push(json!({
                "version": truncate_chars(rv, 24),
                "date": truncate_chars(ro.get("date").and_then(Value::as_str).unwrap_or(""), 24),
                "title": truncate_chars(ro.get("title").and_then(Value::as_str).unwrap_or(""), 160),
                "highlights": highlights_out,
            }));
        }
    }
    Some(json!({
        "version": truncate_chars(ver, 24),
        "released_at": truncate_chars(obj.get("released_at").and_then(Value::as_str).unwrap_or(""), 24),
        "repo_url": truncate_chars(obj.get("repo_url").and_then(Value::as_str).unwrap_or(""), 200),
        "releases": releases_out,
    }))
}

fn load_local_changelog(app_dir: &Path) -> Value {
    let path = app_dir.join("changelog.json");
    if let Ok(text) = fs::read_to_string(&path) {
        if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
            if let Some(doc) = sanitize_changelog_doc(&parsed) {
                return doc;
            }
        }
    }
    json!({"version": "1.0.0", "released_at": "", "repo_url": "", "releases": []})
}

fn resolve_remote_changelog_urls() -> (String, String) {
    let explicit = env::var("CHANGELOG_REMOTE_URL")
        .unwrap_or_default()
        .trim()
        .to_string();
    let owner = env::var("GITHUB_OWNER")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env::var("HOST_USER").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_default()
        .trim()
        .to_string();
    let repo_name = env::var("GITHUB_REPO_NAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Agent-Trace-Collector".to_string())
        .trim()
        .to_string();
    let repo_url = if !owner.is_empty() {
        format!("https://github.com/{owner}/{repo_name}")
    } else {
        String::new()
    };
    if !explicit.is_empty() {
        return (explicit, repo_url);
    }
    if !owner.is_empty() {
        return (
            format!("https://raw.githubusercontent.com/{owner}/{repo_name}/main/src/changelog.json"),
            repo_url,
        );
    }
    (String::new(), String::new())
}

async fn fetch_remote_changelog(state: &AppState, force: bool) -> Option<Value> {
    let (remote_url, _) = resolve_remote_changelog_urls();
    if parse_bool_env("DISABLE_UPDATE_CHECK", false) || remote_url.is_empty() {
        return None;
    }
    if !force {
        if let Ok(guard) = state.remote_changelog_cache.lock() {
            if let Some(ts) = guard.0 {
                if ts.elapsed() < Duration::from_secs(1800) {
                    return guard.1.clone();
                }
            }
        }
    }
    let fetched = match state
        .http_client
        .get(&remote_url)
        .header("User-Agent", "Agent-Trace-Collector-VersionCheck/1.0")
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp
            .bytes()
            .await
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b[..b.len().min(131072)]).ok())
            .and_then(|v| sanitize_changelog_doc(&v)),
        _ => None,
    };
    if let Ok(mut guard) = state.remote_changelog_cache.lock() {
        *guard = (Some(Instant::now()), fetched.clone());
    }
    fetched
}

async fn handle_get_version(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let check_remote = parse_bool_str(first_q(&qs, "check_remote"), false);
    let force_remote = parse_bool_str(first_q(&qs, "force"), false);

    let loc = load_local_changelog(&state.app_dir);
    let cur_ver = loc
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("1.0.0")
        .to_string();
    let cur_tup = parse_semver_tuple(&cur_ver);
    let rem = if check_remote {
        fetch_remote_changelog(&state, force_remote).await
    } else {
        None
    };

    let mut latest_ver = cur_ver.clone();
    let mut update_available = false;
    let mut upstream_releases: Vec<Value> = Vec::new();
    if let Some(ref rem_doc) = rem {
        if let Some(rem_ver) = rem_doc.get("version").and_then(Value::as_str) {
            if parse_semver_tuple(rem_ver) > cur_tup {
                update_available = true;
                latest_ver = rem_ver.to_string();
                if let Some(rels) = rem_doc.get("releases").and_then(Value::as_array) {
                    upstream_releases = rels
                        .iter()
                        .filter(|r| {
                            r.get("version")
                                .and_then(Value::as_str)
                                .map(|v| parse_semver_tuple(v) > cur_tup)
                                .unwrap_or(false)
                        })
                        .cloned()
                        .collect();
                }
            }
        }
    }

    let (_, default_repo_url) = resolve_remote_changelog_urls();
    let repo_url = loc
        .get("repo_url")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or(default_repo_url);

    let mut payload = json!({
        "version": cur_ver,
        "released_at": loc.get("released_at").and_then(Value::as_str).unwrap_or(""),
        "repo_url": repo_url,
        "releases": loc.get("releases").cloned().unwrap_or_else(|| json!([])),
        "latest_version": latest_ver,
        "update_available": update_available,
        "upstream_releases": upstream_releases,
        "remote_checked": rem.is_some(),
        "upgrade_command": "git pull origin main && docker compose up -d --build",
    });

    if let Ok(seen) = state.store.get_seen_version().await {
        if let (Some(dst), Some(src)) = (payload.as_object_mut(), seen.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
    json_resp(StatusCode::OK, payload)
}

async fn handle_post_version_seen(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let ver = body
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let rem = body
        .get("remote_version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    match state.store.set_seen_version(ver, rem).await {
        Ok(saved) => {
            let mut map = saved.as_object().cloned().unwrap_or_default();
            map.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(map))
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

// ---------------------------------------------------------------------------
// TLS & Local CA Handlers
// ---------------------------------------------------------------------------

async fn handle_tls_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ext: Option<axum::Extension<IsTlsConnection>>,
) -> Response {
    state.tls.maybe_reload();
    let has_tls = state.tls.has_tls();
    let tls_info = state.tls.current_info();
    let ts_dns = extract_tailscale_dns_san(&tls_info.sans);
    let req_host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim();
    let (req_hostname, _) = split_host_and_port(req_host);
    let host_covered = if !req_hostname.is_empty() {
        cert_covers_host(&req_hostname, &tls_info.sans)
    } else {
        false
    };
    let cookie_hdr = headers.get(header::COOKIE).and_then(|v| v.to_str().ok());
    let prompt_rejected = has_cookie_flag(cookie_hdr, "atc_ssl_rejected")
        || state.get_cached_ssl_rejected(false).await;
    let redirect_ready = has_tls
        && parse_bool_env("HTTPS_REDIRECT", true)
        && !prompt_rejected
        && !tls_info.auto_fallback
        && tls_info.mode != "self_signed"
        && tls_info.apple_398d_compliant;
    let tls_ext = ext.map(|e| e.0);
    let is_tls = is_tls_request(&headers, tls_ext.as_ref());

    let mut payload = tls_info.to_json().as_object().cloned().unwrap_or_default();
    payload.insert("https_available".to_string(), json!(has_tls));
    payload.insert("https_redirect".to_string(), json!(redirect_ready));
    payload.insert("ssl_prompt_rejected".to_string(), json!(prompt_rejected));
    payload.insert("host_covered_by_san".to_string(), json!(host_covered));
    payload.insert("tailscale_https_domain".to_string(), json!(ts_dns));
    payload.insert("is_tls_request".to_string(), json!(is_tls));
    payload.insert("has_local_ca".to_string(), json!(tls_info.ca_present));
    payload.insert("ca_crt_url".to_string(), json!("/api/tls/ca.crt"));
    payload.insert(
        "mobileconfig_url".to_string(),
        json!("/api/tls/ca.mobileconfig"),
    );
    payload.insert(
        "setup_commands".to_string(),
        json!({
            "local_ca": "./scripts/setup-trusted-ssl.sh --trust-macos",
            "tailscale": "./scripts/setup-trusted-ssl.sh --tailscale",
        }),
    );

    let mut resp = json_resp(StatusCode::OK, Value::Object(payload));
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    resp
}

async fn handle_tls_ca_crt(State(state): State<Arc<AppState>>) -> Response {
    let ca_file = state.tls.certs_dir().join("ca.crt");
    match fs::read(&ca_file) {
        Ok(bytes) => {
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/x-x509-ca-cert"),
            );
            resp.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("inline; filename=\"agent-trace-collector-ca.crt\""),
            );
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            );
            resp
        }
        Err(_) => json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": "Local Root CA not present (using external/Tailscale cert)"}),
        ),
    }
}

async fn handle_tls_mobileconfig(State(state): State<Arc<AppState>>) -> Response {
    let ca_file = state.tls.certs_dir().join("ca.crt");
    let ca_bytes = match fs::read(&ca_file) {
        Ok(b) => b,
        Err(_) => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": "Local Root CA not present (using external/Tailscale cert)"}),
            );
        }
    };
    match build_apple_mobileconfig(&ca_bytes) {
        Ok(profile_bytes) => {
            let mut resp = Response::new(Body::from(profile_bytes));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/x-apple-aspen-config"),
            );
            resp.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static(
                    "attachment; filename=\"agent-trace-collector-ca.mobileconfig\"",
                ),
            );
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            );
            resp
        }
        Err(err) => json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": err})),
    }
}

async fn handle_tls_prompt_preference(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let rejected = match body.get("rejected") {
        Some(Value::Bool(b)) => *b,
        Some(other) => parse_bool_str(other.as_str(), false),
        None => parse_bool_val(body.get("dismissed"), true),
    };
    let saved = state.set_cached_ssl_rejected(rejected).await;
    let mut map = saved.as_object().cloned().unwrap_or_default();
    map.insert("ok".to_string(), Value::Bool(true));

    let cookie_val = if rejected {
        "atc_ssl_rejected=1; Max-Age=31536000; Path=/; SameSite=Lax"
    } else {
        "atc_ssl_rejected=0; Max-Age=0; Path=/; SameSite=Lax"
    };
    let mut resp = json_resp(StatusCode::OK, Value::Object(map));
    if let Ok(hv) = HeaderValue::from_str(cookie_val) {
        resp.headers_mut().insert(header::SET_COOKIE, hv);
    }
    resp
}

async fn handle_tls_regenerate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let extra_sans: Vec<String> = body
        .get("sans")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    match regenerate_local_ca_leaf(&state.tls, &extra_sans) {
        Ok(info) => json_resp(StatusCode::OK, json!({"ok": true, "tls": info.to_json()})),
        Err(err) => json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": err})),
    }
}

// ---------------------------------------------------------------------------
// Corpus Health & Dashboard Stats
// ---------------------------------------------------------------------------

async fn handle_health_checks(State(state): State<Arc<AppState>>) -> Response {
    match state.store.get_corpus_health_checks().await {
        Ok(payload) => json_resp(StatusCode::OK, payload),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_get_stats(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let exclude_local = parse_bool_str(first_q(&qs, "exclude_local_models"), false);
    let include_subagents = parse_bool_str(first_q(&qs, "include_subagents"), true);

    let mut stats = match state.store.get_stats(exclude_local, include_subagents).await {
        Ok(v) => v,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    if let Some(obj) = stats.as_object_mut() {
        let merged_active = state.merge_active_items(
            obj.get("worker_queue").and_then(|wq| wq.get("active_items")),
        );
        if let Some(wq) = obj.get_mut("worker_queue").and_then(Value::as_object_mut) {
            wq.insert("active_items".to_string(), Value::Array(merged_active));
        }

        if let Some(exports) = obj.get_mut("recent_exports").and_then(Value::as_array_mut) {
            for exp_item in exports {
                if let Some(eo) = exp_item.as_object_mut() {
                    let out_d = eo
                        .get("output_dir")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let (has_train, has_valid) = state.get_export_disk_flags(&out_d);
                    eo.insert("files_on_disk".to_string(), Value::Bool(has_train));
                    eo.insert("valid_on_disk".to_string(), Value::Bool(has_valid));
                }
            }
        }

        if state.has_sync_active() {
            if let Some(w) = obj.get_mut("worker").and_then(Value::as_object_mut) {
                if w.get("mode").and_then(Value::as_str) == Some("idle") {
                    w.insert("mode".to_string(), Value::String("judging".to_string()));
                    w.insert(
                        "current_agent".to_string(),
                        Value::String("Sync Re-Judge".to_string()),
                    );
                }
            }
        }
    }

    json_resp(StatusCode::OK, stats)
}

// ---------------------------------------------------------------------------
// Worker Config & Wake Triggers
// ---------------------------------------------------------------------------

async fn handle_wake(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let reason = if parse_bool_val(body.get("force"), false) {
        "force_scan"
    } else {
        "manual_scan"
    };
    match state.store.notify_wake(reason).await {
        Ok(()) => json_resp(StatusCode::OK, json!({"ok": true, "notified": reason})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_get_worker_config(State(state): State<Arc<AppState>>) -> Response {
    match state.store.get_worker_config().await {
        Ok(cfg) => json_resp(StatusCode::OK, cfg),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_post_worker_config(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let interval = body
        .get("scan_interval_sec")
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()))
        })
        .unwrap_or(3600) as i32;
    match state.store.set_scan_interval(interval).await {
        Ok(saved) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "scan_interval_sec": saved}),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_worker_backup_now(State(state): State<Arc<AppState>>) -> Response {
    let backup_path = state
        .exports_dir
        .join("_archive_backup")
        .join("sessions-latest.jsonl.gz");
    match state.store.export_backup_snapshot(&backup_path, None).await {
        Ok(written) => json_resp(
            StatusCode::OK,
            json!({
                "ok": true,
                "sessions_written": written,
                "path": backup_path.to_string_lossy(),
            }),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

// ---------------------------------------------------------------------------
// LLM Config, Models, Connection Test, & Batch Actions
// ---------------------------------------------------------------------------

async fn handle_get_llm_config(State(state): State<Arc<AppState>>) -> Response {
    match state.store.get_llm_config(true).await {
        Ok(cfg) => json_resp(StatusCode::OK, cfg),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_post_llm_config(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    match state.store.set_llm_config(&body).await {
        Ok(saved) => json_resp(StatusCode::OK, json!({"ok": true, "llm_config": saved})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_get_llm_models(State(state): State<Arc<AppState>>) -> Response {
    let cfg = match state.store.get_llm_config(false).await {
        Ok(c) => c,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let active_model = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match llm_list_models(&state.http_client, &cfg).await {
        Ok(models) => json_resp(
            StatusCode::OK,
            json!({"models": models, "active_model": active_model}),
        ),
        Err(err) => json_resp(StatusCode::BAD_GATEWAY, json!({"error": err})),
    }
}

async fn handle_post_llm_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let stored = match state.store.get_llm_config(false).await {
        Ok(c) => c,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let merged = merge_llm_override(&stored, &body);
    match llm_list_models(&state.http_client, &merged).await {
        Ok(models) => json_resp(StatusCode::OK, json!({"ok": true, "models": models})),
        Err(err) => json_resp(StatusCode::BAD_GATEWAY, json!({"error": err})),
    }
}

async fn handle_post_llm_test(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let stored = match state.store.get_llm_config(false).await {
        Ok(c) => c,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let merged = merge_llm_override(&stored, &body);
    match llm_test_connection(&state.http_client, &merged).await {
        Ok(res) => json_resp(StatusCode::OK, res),
        Err(err) => json_resp(StatusCode::BAD_GATEWAY, json!({"error": err})),
    }
}

async fn handle_post_llm_run(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    if let Some(cfg_patch) = body.get("config").filter(|v| v.is_object()) {
        if let Err(err) = state.store.set_llm_config(cfg_patch).await {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err);
        }
    }
    match state.store.notify_wake("run_llm_judge").await {
        Ok(()) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "notified": "run_llm_judge"}),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_rescan_partial_coverage(State(state): State<Arc<AppState>>) -> Response {
    match state.store.queue_partial_pii_rescan().await {
        Ok(queued) => json_resp(StatusCode::OK, json!({"ok": true, "queued": queued})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_llm_rejudge_all(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let include_sub = parse_bool_val(body.get("include_subagents"), true);
    let mode = body.get("mode").and_then(Value::as_str);
    match state.store.queue_all_rejudge(include_sub, mode).await {
        Ok(queued) => json_resp(StatusCode::OK, json!({"ok": true, "queued": queued})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_llm_rescrub_all(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let queue_llm = parse_bool_val(body.get("queue_llm_rejudge"), false);
    let force_all = parse_bool_val(body.get("force_rejudge_all"), false);
    let include_sub = parse_bool_val(body.get("include_subagents"), true);
    match state
        .store
        .rescrub_all_stored_sessions(queue_llm, force_all, include_sub)
        .await
    {
        Ok(res) => {
            let mut m = res.as_object().cloned().unwrap_or_default();
            m.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(m))
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_llm_recompute_tech_tags(State(state): State<Arc<AppState>>) -> Response {
    match state.store.recompute_all_tech_tags(40).await {
        Ok(res) => {
            let mut m = res.as_object().cloned().unwrap_or_default();
            m.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(m))
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_llm_verify_tech_tags_reset(State(state): State<Arc<AppState>>) -> Response {
    match state.store.reset_tech_tag_verification().await {
        Ok(reset) => json_resp(StatusCode::OK, json!({"ok": true, "reset": reset})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_privacy_rescan_all(State(state): State<Arc<AppState>>) -> Response {
    match state.store.notify_wake("rescan_privacy_all").await {
        Ok(()) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "notified": "rescan_privacy_all"}),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_privacy_auto_scrub(State(state): State<Arc<AppState>>) -> Response {
    match state.store.notify_wake("auto_scrub_quarantined").await {
        Ok(()) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "notified": "auto_scrub_quarantined"}),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_privacy_rescan_partial(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let exclude_ids: Vec<String> = body
        .get("exclude_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let include_sub = parse_bool_val(body.get("include_subagents"), false);
    match state
        .store
        .queue_partial_coverage_rescan(&exclude_ids, include_sub)
        .await
    {
        Ok(res) => {
            if res
                .get("queued_count")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
            {
                let _ = state.store.notify_wake("run_llm_judge").await;
            }
            let mut m = res.as_object().cloned().unwrap_or_default();
            m.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(m))
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_tech_tags_verify(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let force_all = parse_bool_val(body.get("force"), false);
    if force_all {
        let _ = state.store.reset_tech_tag_verification().await;
    }
    let inc_sub = state
        .store
        .get_llm_config(false)
        .await
        .ok()
        .and_then(|c| c.get("include_subagents").and_then(Value::as_bool))
        .unwrap_or(true);
    let pending_cnt = state
        .store
        .count_unverified_tech_tag_sessions(inc_sub)
        .await
        .unwrap_or(0);
    if let Err(err) = state.store.notify_wake("verify_tech_tags").await {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err);
    }
    json_resp(
        StatusCode::OK,
        json!({
            "ok": true,
            "notified": "verify_tech_tags",
            "pending_count": pending_cnt,
            "force": force_all,
        }),
    )
}

// ---------------------------------------------------------------------------
// Sessions Explorer & Single-Session Handlers
// ---------------------------------------------------------------------------

fn query_to_session_filters(qs: &HashMap<String, Vec<String>>) -> SessionFilters {
    let mut map = Map::new();
    for key in [
        "agent",
        "model",
        "model_prefix",
        "project",
        "outcome",
        "tool",
        "q",
        "signal",
        "min_tool_efficiency",
    ] {
        if let Some(v) = first_q(qs, key).filter(|s| !s.is_empty() && *s != "all") {
            map.insert(key.to_string(), Value::String(v.to_string()));
        }
    }
    if let Some(ss) = first_q(qs, "score_source").filter(|s| !s.is_empty() && *s != "all") {
        map.insert(
            "score_source".to_string(),
            Value::String(ss.trim().to_ascii_lowercase()),
        );
    }
    if let Some(v) = first_q(qs, "min_score").and_then(|s| s.parse::<i64>().ok()) {
        map.insert("min_score".to_string(), json!(v));
    }
    if let Some(v) = first_q(qs, "max_score").and_then(|s| s.parse::<i64>().ok()) {
        map.insert("max_score".to_string(), json!(v));
    }
    if let Some(v) = first_q(qs, "min_tool_calls").and_then(|s| s.parse::<i64>().ok()) {
        map.insert("min_tool_calls".to_string(), json!(v));
    }

    if let Some(raw_tts) = qs.get("task_types") {
        let tt_list: Vec<Value> = raw_tts
            .iter()
            .flat_map(|v| v.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "all")
            .map(|s| Value::String(s.to_string()))
            .collect();
        if !tt_list.is_empty() {
            map.insert("task_types".to_string(), Value::Array(tt_list));
        }
    } else if let Some(raw_tt) = first_q(qs, "task_type") {
        if raw_tt.contains(',') {
            let tt_list: Vec<Value> = raw_tt
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != "all")
                .map(|s| Value::String(s.to_string()))
                .collect();
            if !tt_list.is_empty() {
                map.insert("task_types".to_string(), Value::Array(tt_list));
            }
        } else if !raw_tt.is_empty() && raw_tt != "all" {
            map.insert("task_type".to_string(), Value::String(raw_tt.to_string()));
        }
    }

    if let Some(raw_tags) = qs.get("tech_tags") {
        let list: Vec<Value> = raw_tags
            .iter()
            .flat_map(|v| v.split(','))
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s != "all")
            .map(Value::String)
            .collect();
        if !list.is_empty() {
            map.insert("tech_tags".to_string(), Value::Array(list));
        }
    } else if let Some(raw_st) = first_q(qs, "tech_stack").or_else(|| first_q(qs, "tech")) {
        let trimmed = raw_st.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("all") {
            map.insert("tech_stack".to_string(), Value::String(trimmed.to_string()));
        }
    }

    for bkey in [
        "include_subagents",
        "only_rescued",
        "only_quarantined",
        "exclude_quarantined",
        "exclude_local_models",
        "exclude_non_coding",
        "exclude_failed_outcomes",
        "exclude_doom_loops",
        "exclude_frustrated",
    ] {
        map.insert(
            bkey.to_string(),
            Value::Bool(parse_bool_str(first_q(qs, bkey), false)),
        );
    }

    if let Some(ht) = first_q(qs, "has_thinking") {
        if matches!(ht, "1" | "true") {
            map.insert("has_thinking".to_string(), Value::Bool(true));
        }
    }
    if let Some(hv) = first_q(qs, "has_verification") {
        if matches!(hv, "1" | "true") {
            map.insert("has_verification".to_string(), Value::Bool(true));
        }
    }

    SessionFilters::from_json(&Value::Object(map))
}

async fn handle_list_sessions(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let filters = query_to_session_filters(&qs);
    let counts_only = parse_bool_str(first_q(&qs, "counts_only"), false);
    let limit = if counts_only {
        0
    } else {
        first_q(&qs, "limit")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(100)
            .clamp(0, 500)
    };
    let offset = first_q(&qs, "offset")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0)
        .max(0);

    match state.store.list_sessions(&filters, limit, offset).await {
        Ok(mut payload) => {
            if limit > 0 {
                let merged = state.merge_active_items(payload.get("active_items"));
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("active_items".to_string(), Value::Array(merged));
                }
            }
            json_resp(StatusCode::OK, payload)
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_get_session_family(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let row = match state.store.get_session(&sid).await {
        Ok(Some(r)) => r,
        Ok(None) => return json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let parent_id = row
        .get("parent_session_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    match state
        .store
        .get_session_family(&sid, parent_id.as_deref())
        .await
    {
        Ok(fam) => json_resp(StatusCode::OK, fam),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_get_session(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let view = first_q(&qs, "view")
        .unwrap_or("both")
        .trim()
        .to_ascii_lowercase();
    let turn_offset = first_q(&qs, "turn_offset")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0)
        .max(0);
    let turn_limit = first_q(&qs, "turn_limit")
        .and_then(|s| s.parse::<i64>().ok())
        .map(|v| v.clamp(0, 5000))
        .unwrap_or(0);
    let auto_slice_over = first_q(&qs, "auto_slice_over")
        .and_then(|s| s.parse::<i64>().ok())
        .map(|v| v.max(0))
        .unwrap_or(0);

    let row_opt = if (view == "archive" || view == "meta")
        && (turn_limit > 0 || auto_slice_over > 0)
    {
        state
            .store
            .get_session_slice(
                &sid,
                turn_offset,
                if turn_limit > 0 { turn_limit } else { 240 },
                auto_slice_over,
            )
            .await
    } else {
        state.store.get_session(&sid).await
    };

    let row = match row_opt {
        Ok(Some(r)) => r,
        Ok(None) => return json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    let parent_id = row
        .get("parent_session_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let family = state
        .store
        .get_session_family(&sid, parent_id.as_deref())
        .await
        .unwrap_or_else(|_| json!({"parent": null, "children": []}));

    if view == "archive" || view == "raw" || view == "meta" {
        let messages_sliced = row
            .get("messages_sliced")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let messages_total = row
            .get("messages_total")
            .and_then(Value::as_i64)
            .unwrap_or_else(|| {
                row.get("messages")
                    .and_then(Value::as_array)
                    .map(|a| a.len() as i64)
                    .unwrap_or(0)
            });
        let messages_offset = row
            .get("messages_offset")
            .and_then(Value::as_i64)
            .unwrap_or(0);

        let mut sess_out = row;
        if view == "meta" {
            if let Some(o) = sess_out.as_object_mut() {
                o.insert("messages".to_string(), json!([]));
                o.insert("messages_omitted".to_string(), Value::Bool(true));
            }
        }
        return json_resp(
            StatusCode::OK,
            json!({
                "session": sess_out,
                "family": family,
                "sft_preview": Value::Null,
                "sft_validation_errors": [],
                "messages_sliced": messages_sliced,
                "messages_total": messages_total,
                "messages_offset": messages_offset,
            }),
        );
    }

    let reasoning = first_q(&qs, "reasoning").unwrap_or("inline").to_string();
    let raw_tm = first_q(&qs, "tool_mode").unwrap_or("native");
    let tool_mode = if raw_tm == "unified" {
        "unified".to_string()
    } else {
        "native".to_string()
    };
    let fast_preview = view == "sft";

    let row_for_prep = row.clone();
    let prep_cfg = ExportConfig {
        reasoning_mode: reasoning,
        tool_mode,
        fast_preview,
        ..ExportConfig::default()
    };
    let (sft_preview, sft_errors) = match tokio::task::spawn_blocking(move || {
        prepare_portable_record(&row_for_prep, &prep_cfg, None)
    })
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("SFT preview task failed: {err}")}),
            );
        }
    };

    let sess_out = if view == "sft" && sft_preview.is_some() {
        let mut lean = row.as_object().cloned().unwrap_or_default();
        lean.insert("messages".to_string(), json!([]));
        lean.insert("tool_definitions".to_string(), json!([]));
        lean.insert("messages_omitted".to_string(), Value::Bool(true));
        Value::Object(lean)
    } else {
        row
    };

    json_resp(
        StatusCode::OK,
        json!({
            "session": sess_out,
            "family": family,
            "sft_preview": sft_preview,
            "sft_validation_errors": sft_errors,
        }),
    )
}

async fn handle_session_skip_judge(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let skipped = parse_bool_val(body.get("skipped"), true);
    match state.store.skip_session_judge(&sid, skipped).await {
        Ok(true) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "id": sid, "judge_skipped": skipped}),
        ),
        Ok(false) => json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_session_queue_judge(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    match state.store.queue_single_rejudge(&sid, None).await {
        Ok(true) => {
            let _ = state.store.notify_wake("run_llm_judge").await;
            json_resp(
                StatusCode::OK,
                json!({"ok": true, "id": sid, "queued": true}),
            )
        }
        Ok(false) => json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_session_privacy(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let approved = parse_bool_val(body.get("approved"), false);
    match state.store.approve_session_privacy(&sid, approved).await {
        Ok(true) => json_resp(
            StatusCode::OK,
            json!({"ok": true, "id": sid, "privacy_approved": approved}),
        ),
        Ok(false) => json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_session_tech_tags(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let mut raw_add: Vec<Value> = Vec::new();
    let mut raw_remove: Vec<Value> = Vec::new();

    if let Some(tag_val) = body.get("tag") {
        let action = body
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("add")
            .trim()
            .to_ascii_lowercase();
        match action.as_str() {
            "add" => raw_add.push(tag_val.clone()),
            "remove" => raw_remove.push(tag_val.clone()),
            _ => {
                return json_resp(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("invalid action: {action:?} (expected 'add' or 'remove')")}),
                );
            }
        }
    }
    if let Some(v_add) = body.get("add").filter(|v| !v.is_null()) {
        match v_add {
            Value::String(_) => raw_add.push(v_add.clone()),
            Value::Array(arr) => raw_add.extend(arr.iter().cloned()),
            _ => {
                return json_resp(
                    StatusCode::BAD_REQUEST,
                    json!({"error": "'add' must be a list of tag strings"}),
                );
            }
        }
    }
    if let Some(v_rem) = body.get("remove").filter(|v| !v.is_null()) {
        match v_rem {
            Value::String(_) => raw_remove.push(v_rem.clone()),
            Value::Array(arr) => raw_remove.extend(arr.iter().cloned()),
            _ => {
                return json_resp(
                    StatusCode::BAD_REQUEST,
                    json!({"error": "'remove' must be a list of tag strings"}),
                );
            }
        }
    }

    let mut norm_add = Vec::new();
    for item in raw_add {
        let Some(norm) = item.as_str().and_then(normalize_tech_tag) else {
            return json_resp(
                StatusCode::BAD_REQUEST,
                json!({"error": format!("invalid or empty tech tag: {item}")}),
            );
        };
        norm_add.push(norm);
    }
    let mut norm_remove = Vec::new();
    for item in raw_remove {
        let Some(norm) = item.as_str().and_then(normalize_tech_tag) else {
            return json_resp(
                StatusCode::BAD_REQUEST,
                json!({"error": format!("invalid or empty tech tag: {item}")}),
            );
        };
        norm_remove.push(norm);
    }

    if norm_add.is_empty() && norm_remove.is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "at least one valid tech tag is required"}),
        );
    }

    match state
        .store
        .update_session_tech_pins(&sid, &norm_add, &norm_remove)
        .await
    {
        Ok(Some(res)) => {
            let mut map = res.as_object().cloned().unwrap_or_default();
            map.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(map))
        }
        Ok(None) => json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_session_judge(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let row = match state.store.get_session(&sid).await {
        Ok(Some(r)) => r,
        Ok(None) => return json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let mut cfg = match state.store.get_llm_config(false).await {
        Ok(c) => c,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    if let Some(obj) = cfg.as_object_mut() {
        obj.insert("enable_pii_audit".to_string(), Value::Bool(true));
        obj.insert("max_pii_chunks".to_string(), json!(0));
    }

    let base_title = truncate_chars(
        row.get("title")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&sid),
        78,
    );
    let msgs = row
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if let Ok(mut guard) = state.sync_active_map.lock() {
        guard.insert(
            sid.clone(),
            json!({
                "id": &sid,
                "agent": row.get("agent").and_then(Value::as_str).unwrap_or(""),
                "project": row.get("project").and_then(Value::as_str).unwrap_or(""),
                "title": &base_title,
                "base_title": &base_title,
                "primary_model": row.get("primary_model").and_then(Value::as_str).unwrap_or(""),
                "message_count": msgs.len(),
                "phase": "judging",
                "chunk_done": 0,
                "chunk_total": 0,
            }),
        );
    }

    let state_for_prog = Arc::clone(&state);
    let sid_for_prog = sid.clone();
    let title_for_prog = base_title.clone();
    let verdict_res = llm_judge_messages(
        &state.http_client,
        &cfg,
        &msgs,
        row.get("tool_error_count").and_then(Value::as_i64).unwrap_or(0),
        row.get("project").and_then(Value::as_str).unwrap_or(""),
        row.get("cwd").and_then(Value::as_str).unwrap_or(""),
        row.get("title").and_then(Value::as_str).unwrap_or(""),
        move |done_c, tot_c| {
            if tot_c <= 1 {
                return;
            }
            if let Ok(mut guard) = state_for_prog.sync_active_map.lock() {
                if let Some(entry) = guard.get_mut(&sid_for_prog).and_then(Value::as_object_mut) {
                    entry.insert("phase".to_string(), Value::String("pii_chunks".to_string()));
                    entry.insert("chunk_done".to_string(), json!(done_c));
                    entry.insert("chunk_total".to_string(), json!(tot_c));
                    entry.insert(
                        "title".to_string(),
                        Value::String(format!("[Chunk {done_c}/{tot_c}] {title_for_prog}")),
                    );
                }
            }
        },
    )
    .await;

    if let Ok(mut guard) = state.sync_active_map.lock() {
        guard.remove(&sid);
    }

    let verdict = match verdict_res {
        Ok(Some(v)) => v,
        Ok(None) => {
            return json_resp(
                StatusCode::BAD_GATEWAY,
                json!({"error": "LLM Judge returned empty or invalid JSON verdict"}),
            );
        }
        Err(err) => {
            return json_resp(StatusCode::BAD_GATEWAY, json!({"error": err}));
        }
    };

    let judge_model = cfg
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("llm");
    let q_on_pii = parse_bool_val(cfg.get("quarantine_on_llm_pii"), true);
    let auto_scrub = parse_bool_val(cfg.get("auto_scrub_pii"), true);

    let now_clean = match state
        .store
        .save_llm_verdict(&sid, &verdict, judge_model, q_on_pii, auto_scrub, true)
        .await
    {
        Ok(clean) => clean,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let updated = state
        .store
        .get_session(&sid)
        .await
        .ok()
        .flatten()
        .unwrap_or_else(|| json!({}));

    json_resp(
        StatusCode::OK,
        json!({
            "ok": true,
            "id": sid,
            "now_clean": now_clean,
            "judge": updated.get("judge"),
            "tech_tags": updated.get("tech_tags"),
            "privacy_risk": updated.get("privacy_risk"),
            "privacy_quarantine": updated.get("privacy_quarantine"),
            "task_type": updated.get("task_type"),
            "llm_score": updated.get("llm_score"),
        }),
    )
}

async fn handle_session_verify_tech_tags(
    State(state): State<Arc<AppState>>,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let row = match state.store.get_session(&sid).await {
        Ok(Some(r)) => r,
        Ok(None) => return json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let cfg = match state.store.get_llm_config(false).await {
        Ok(c) => c,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let msgs = row
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let judge_obj = row.get("judge").and_then(Value::as_object);
    let topic = judge_obj
        .and_then(|j| j.get("topic"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let judge_reason = judge_obj
        .and_then(|j| j.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let task_type = row
        .get("task_type")
        .and_then(Value::as_str)
        .or_else(|| judge_obj.and_then(|j| j.get("task_type")).and_then(Value::as_str))
        .unwrap_or("");
    let current_tags: Vec<String> = row
        .get("tech_tags")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let verified = match llm_verify_tech_stacks(
        &state.http_client,
        &cfg,
        &msgs,
        row.get("project").and_then(Value::as_str).unwrap_or(""),
        row.get("title").and_then(Value::as_str).unwrap_or(""),
        topic,
        judge_reason,
        task_type,
        &current_tags,
    )
    .await
    {
        Ok(Some(v)) => v,
        Ok(None) => {
            return json_resp(
                StatusCode::BAD_GATEWAY,
                json!({"error": "LLM Tech-Stack Verifier returned invalid JSON"}),
            );
        }
        Err(err) => return json_resp(StatusCode::BAD_GATEWAY, json!({"error": err})),
    };

    let model_name = cfg
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("llm");
    match state
        .store
        .save_verified_tech_tags(&sid, &verified.0, model_name, &verified.1)
        .await
    {
        Ok(Some(saved)) => {
            let mut m = saved.as_object().cloned().unwrap_or_default();
            m.insert("ok".to_string(), Value::Bool(true));
            json_resp(StatusCode::OK, Value::Object(m))
        }
        Ok(None) => json_resp(StatusCode::NOT_FOUND, json!({"error": "session not found"})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_batch_judge(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let filters = SessionFilters::from_json(body.get("filters").unwrap_or(&json!({})));
    let limit = body
        .get("limit")
        .and_then(Value::as_i64)
        .unwrap_or(20)
        .clamp(1, 100);
    let api_key = body
        .get("api_key")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| env::var("LITELLM_MASTER_KEY").ok())
        .or_else(|| env::var("OPENAI_API_KEY").ok())
        .unwrap_or_default();
    let cfg = json!({
        "base_url": body.get("base_url").and_then(Value::as_str).unwrap_or(DEFAULT_LLM_BASE_URL),
        "model": body.get("model").and_then(Value::as_str).unwrap_or("qwen3-coder-30b"),
        "api_key": api_key,
        "enable_pii_audit": true,
        "max_input_chars": 24000,
        "max_pii_chunks": 128,
        "system_prompt": JUDGE_SYSTEM,
    });
    let rows = match state.store.fetch_sessions_for_export(&filters, limit).await {
        Ok(r) => r,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    let mut scored = 0usize;
    let mut failed = 0usize;
    let model = cfg.get("model").and_then(Value::as_str).unwrap_or("llm");
    for r in rows {
        let sid = r.get("id").and_then(Value::as_str).unwrap_or("");
        let msgs = r
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let err_cnt = r
            .get("metadata")
            .and_then(|m| m.get("tool_error_count"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        match llm_judge_messages(
            &state.http_client,
            &cfg,
            &msgs,
            err_cnt,
            r.get("project").and_then(Value::as_str).unwrap_or(""),
            r.get("cwd").and_then(Value::as_str).unwrap_or(""),
            r.get("title").and_then(Value::as_str).unwrap_or(""),
            |_, _| {},
        )
        .await
        {
            Ok(Some(verdict)) => {
                if state
                    .store
                    .save_llm_verdict(sid, &verdict, model, true, true, false)
                    .await
                    .is_ok()
                {
                    scored += 1;
                } else {
                    failed += 1;
                }
            }
            _ => failed += 1,
        }
    }
    json_resp(
        StatusCode::OK,
        json!({"ok": true, "scored": scored, "failed": failed}),
    )
}

// ---------------------------------------------------------------------------
// Exports Handlers (`/api/export`, `/api/exports`, preview, download, delete)
// ---------------------------------------------------------------------------

async fn handle_list_exports(State(state): State<Arc<AppState>>) -> Response {
    match state.store.list_export_runs(50).await {
        Ok(mut runs) => {
            for r in &mut runs {
                if let Some(o) = r.as_object_mut() {
                    let out_d = o
                        .get("output_dir")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let (ht, hv) = state.get_export_disk_flags(&out_d);
                    o.insert("files_on_disk".to_string(), Value::Bool(ht));
                    o.insert("valid_on_disk".to_string(), Value::Bool(hv));
                }
            }
            json_resp(StatusCode::OK, json!({"exports": runs}))
        }
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_post_export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let mut filters_map = body
        .get("filters")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if !filters_map.contains_key("exclude_quarantined") {
        filters_map.insert("exclude_quarantined".to_string(), Value::Bool(true));
    }
    if parse_bool_val(
        filters_map
            .get("exclude_failed_outcomes")
            .or_else(|| body.get("exclude_failed_outcomes")),
        false,
    ) {
        filters_map.insert("exclude_failed_outcomes".to_string(), Value::Bool(true));
    }
    if parse_bool_val(
        filters_map
            .get("exclude_doom_loops")
            .or_else(|| body.get("exclude_doom_loops")),
        false,
    ) {
        filters_map.insert("exclude_doom_loops".to_string(), Value::Bool(true));
    } else if filters_map.contains_key("exclude_doom_loops") {
        filters_map.insert("exclude_doom_loops".to_string(), Value::Bool(false));
    }
    if parse_bool_val(
        filters_map
            .get("exclude_frustrated")
            .or_else(|| body.get("exclude_frustrated")),
        false,
    ) {
        filters_map.insert("exclude_frustrated".to_string(), Value::Bool(true));
    } else if filters_map.contains_key("exclude_frustrated") {
        filters_map.insert("exclude_frustrated".to_string(), Value::Bool(false));
    }
    let raw_sig = filters_map
        .get("signal")
        .or_else(|| body.get("signal"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !raw_sig.is_empty() && raw_sig != "all" {
        filters_map.insert("signal".to_string(), Value::String(raw_sig));
    } else {
        filters_map.remove("signal");
    }
    let raw_eff = filters_map
        .get("min_tool_efficiency")
        .or_else(|| body.get("min_tool_efficiency"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if matches!(raw_eff.as_str(), "high" | "medium") {
        filters_map.insert(
            "min_tool_efficiency".to_string(),
            Value::String(raw_eff),
        );
    } else {
        filters_map.remove("min_tool_efficiency");
    }

    let raw_fmt = body
        .get("dataset_format")
        .and_then(Value::as_str)
        .unwrap_or("sft");
    let dataset_format = if SUPPORTED_DATASET_FORMATS.contains(&raw_fmt) {
        raw_fmt.to_string()
    } else {
        "sft".to_string()
    };
    let raw_reasoning = body
        .get("reasoning_mode")
        .and_then(Value::as_str)
        .unwrap_or("drop");
    let reasoning_mode = if matches!(raw_reasoning, "drop" | "inline" | "field") {
        raw_reasoning.to_string()
    } else {
        "drop".to_string()
    };
    let raw_tm = body
        .get("tool_mode")
        .and_then(Value::as_str)
        .unwrap_or("native");
    let tool_mode = if matches!(raw_tm, "native" | "unified") {
        raw_tm.to_string()
    } else {
        "native".to_string()
    };
    let raw_ss = body
        .get("split_strategy")
        .and_then(Value::as_str)
        .unwrap_or("repo_grouped");
    let split_strategy = if matches!(raw_ss, "repo_grouped" | "random" | "deterministic_hash") {
        raw_ss.to_string()
    } else {
        "repo_grouped".to_string()
    };
    let deduplicate_prefixes = parse_bool_val(body.get("deduplicate_prefixes"), true);
    let deduplicate_near_duplicates =
        parse_bool_val(body.get("deduplicate_near_duplicates"), false);
    let split_long_sessions = parse_bool_val(body.get("split_long_sessions"), true);
    let strip_harness_scaffolding = parse_bool_val(body.get("strip_harness_scaffolding"), true);
    let raw_rhm = body
        .get("reasoning_history_mode")
        .and_then(Value::as_str)
        .unwrap_or("all");
    let reasoning_history_mode = if matches!(raw_rhm, "all" | "last_turn_only") {
        raw_rhm.to_string()
    } else {
        "all".to_string()
    };
    let raw_taf = body
        .get("tool_args_format")
        .and_then(Value::as_str)
        .unwrap_or("json_string");
    let tool_args_format = if matches!(raw_taf, "json_string" | "object") {
        raw_taf.to_string()
    } else {
        "json_string".to_string()
    };
    let raw_spm = body
        .get("system_prompt_mode")
        .and_then(Value::as_str)
        .unwrap_or("portable");
    let system_prompt_mode = if matches!(raw_spm, "portable" | "preserve") {
        raw_spm.to_string()
    } else {
        "portable".to_string()
    };
    let emit_loss_mask = parse_bool_val(body.get("emit_loss_mask"), false);
    let mask_errored_turns = parse_bool_val(body.get("mask_errored_turns"), true);
    let drop_absent_inputs = parse_bool_val(body.get("drop_absent_inputs"), false);
    let drop_last_user_placeholders =
        parse_bool_val(body.get("drop_last_user_placeholders"), false);
    let drop_flattened_tool_history =
        parse_bool_val(body.get("drop_flattened_tool_history"), false);
    let max_rows_per_session = body
        .get("max_rows_per_session")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let include_media = parse_bool_val(body.get("include_media"), false);
    let write_parquet = body
        .get("write_parquet")
        .filter(|v| !v.is_null())
        .map(|v| parse_bool_val(Some(v), false));
    let student_context = body
        .get("student_context")
        .and_then(Value::as_u64)
        .unwrap_or(32768) as usize;
    let valid_ratio = body
        .get("valid_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.05);
    let test_ratio = body
        .get("test_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let system_prompt = body
        .get("system_prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let exclude_infra_errors = parse_bool_val(body.get("exclude_infra_errors"), true);
    let exclude_repetition_loops = parse_bool_val(body.get("exclude_repetition_loops"), false);
    let raw_rff = body
        .get("reasoning_fidelity_filter")
        .and_then(Value::as_str)
        .unwrap_or("any");
    let reasoning_fidelity_filter = if matches!(raw_rff, "any" | "full_cot_only") {
        raw_rff.to_string()
    } else {
        "any".to_string()
    };
    let decontam_lockbox_paths = parse_string_list_val(body.get("decontam_lockbox_paths"));
    let parquet_row_group_size = body
        .get("parquet_row_group_size")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_PARQUET_ROW_GROUP_SIZE);

    let ts_slug = Utc::now().format("%Y%m%d-%H%M%S").to_string();
    let default_name = format!("{dataset_format}-{ts_slug}");
    let raw_name = body
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_name);
    let safe_name = SAFE_NAME_RE
        .replace_all(raw_name, "-")
        .trim_matches('-')
        .to_string();
    let safe_name = if safe_name.is_empty() {
        default_name
    } else {
        safe_name
    };
    let out_dir = state.exports_dir.join(&safe_name);

    let filters_val = Value::Object(filters_map.clone());
    let parsed_filters = SessionFilters::from_json(&filters_val);
    let mut rows = match state
        .store
        .fetch_sessions_for_export(&parsed_filters, 50_000)
        .await
    {
        Ok(r) => r,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    let need_negative_rows = matches!(
        dataset_format.as_str(),
        "preference" | "kto" | "nemo_rl_preference"
    );
    let mut negative_rows = if need_negative_rows {
        let mut neg_map = filters_map.clone();
        neg_map.insert("min_score".to_string(), json!(1));
        neg_map.insert("max_score".to_string(), json!(2));
        neg_map.insert("min_tool_calls".to_string(), json!(0));
        neg_map.remove("exclude_failed_outcomes");
        neg_map.remove("has_verification");
        neg_map.remove("exclude_doom_loops");
        neg_map.remove("exclude_frustrated");
        neg_map.remove("min_tool_efficiency");
        let neg_filters = SessionFilters::from_json(&Value::Object(neg_map));
        state
            .store
            .fetch_sessions_for_export(&neg_filters, 50_000)
            .await
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    // STRICTLY OPT-IN external corpus blending: ZERO external rows are queried or touched
    // unless `external_blend` is a non-empty array.
    let mut external_blend_rows = 0usize;
    let blend_specs: Vec<Value> = body
        .get("external_blend")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !blend_specs.is_empty() {
        for spec in &blend_specs {
            let Some(ds_id) = spec
                .get("dataset_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let mut ext_filters = ExternalRecordFilters::from_json(spec);
            if spec.get("exclude_quarantined").is_none() {
                ext_filters.exclude_quarantined = true;
            }
            let max_rows = spec
                .get("max_rows")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let ext_rows = match state
                .store
                .fetch_external_records_for_export(ds_id, &ext_filters, max_rows)
                .await
            {
                Ok(r) => r,
                Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
            };
            for rec in &ext_rows {
                if let Some((pos_row, neg_opt)) =
                    external_record_to_export_rows(rec, need_negative_rows)
                {
                    rows.push(pos_row);
                    external_blend_rows += 1;
                    if let Some(neg_row) = neg_opt {
                        negative_rows.push(neg_row);
                    }
                }
            }
        }
    }

    let export_cfg = ExportConfig {
        reasoning_mode: reasoning_mode.clone(),
        student_context,
        valid_ratio,
        seed,
        system_prompt,
        tool_mode: tool_mode.clone(),
        split_strategy: split_strategy.clone(),
        deduplicate_prefixes,
        dataset_format: dataset_format.clone(),
        test_ratio,
        split_long_sessions,
        trust_pre_scrubbed: true,
        strip_harness_scaffolding,
        write_parquet,
        reasoning_history_mode: reasoning_history_mode.clone(),
        tool_args_format: tool_args_format.clone(),
        system_prompt_mode: system_prompt_mode.clone(),
        emit_loss_mask,
        mask_errored_turns,
        drop_absent_inputs,
        drop_last_user_placeholders,
        drop_flattened_tool_history,
        deduplicate_near_duplicates,
        max_rows_per_session,
        include_media,
        media_root: Some(state.exports_dir.join("_media")),
        fast_preview: false,
        host_user: None,
        host_home: None,
        salt: env::var("REDACT_SALT").ok().filter(|s| !s.is_empty()),
        exclude_infra_errors,
        exclude_repetition_loops,
        reasoning_fidelity_filter: reasoning_fidelity_filter.clone(),
        decontam_lockbox_paths: decontam_lockbox_paths.clone(),
        parquet_row_group_size,
    };

    let out_dir_clone = out_dir.clone();
    let report = match tokio::task::spawn_blocking(move || {
        export_sft_dataset(&rows, &negative_rows, &out_dir_clone, &export_cfg)
    })
    .await
    {
        Ok(Ok(rep)) => rep,
        Ok(Err(err)) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("export failed: {err}")}),
            );
        }
        Err(err) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("export task panicked: {err}")}),
            );
        }
    };

    let mut report_val = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
    if external_blend_rows > 0 {
        if let Some(obj) = report_val.as_object_mut() {
            obj.insert("external_blend_rows".to_string(), json!(external_blend_rows));
        }
    }
    let options_val = json!({
        "dataset_format": dataset_format,
        "reasoning_mode": reasoning_mode,
        "reasoning_history_mode": reasoning_history_mode,
        "tool_mode": tool_mode,
        "tool_args_format": tool_args_format,
        "system_prompt_mode": system_prompt_mode,
        "emit_loss_mask": emit_loss_mask,
        "mask_errored_turns": mask_errored_turns,
        "drop_absent_inputs": drop_absent_inputs,
        "drop_last_user_placeholders": drop_last_user_placeholders,
        "drop_flattened_tool_history": drop_flattened_tool_history,
        "deduplicate_near_duplicates": deduplicate_near_duplicates,
        "max_rows_per_session": max_rows_per_session,
        "split_strategy": split_strategy,
        "deduplicate_prefixes": deduplicate_prefixes,
        "split_long_sessions": split_long_sessions,
        "strip_harness_scaffolding": strip_harness_scaffolding,
        "write_parquet": report.parquet_exported,
        "student_context": student_context,
        "valid_ratio": valid_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "exclude_infra_errors": exclude_infra_errors,
        "exclude_repetition_loops": exclude_repetition_loops,
        "reasoning_fidelity_filter": reasoning_fidelity_filter,
        "decontam_lockbox_paths": decontam_lockbox_paths,
        "parquet_row_group_size": parquet_row_group_size,
        "external_blend_rows": external_blend_rows,
    });

    let out_dir_str = out_dir.to_string_lossy().to_string();
    crate::worker::trim_process_heap();
    let run_row = match state
        .store
        .record_export_run(
            &safe_name,
            &filters_val,
            &options_val,
            &report_val,
            &out_dir_str,
        )
        .await
    {
        Ok(r) => r,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    state.invalidate_export_disk_cache(Some(&out_dir_str));

    json_resp(
        StatusCode::OK,
        json!({"ok": true, "export_run": run_row, "report": report_val}),
    )
}

async fn handle_preview_export(
    State(state): State<Arc<AppState>>,
    AxumPath(id_str): AxumPath<String>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let Ok(run_id) = id_str.parse::<i64>() else {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "invalid export run id"}),
        );
    };
    let qs = parse_query_map(raw_q.as_deref());
    let raw_which = first_q(&qs, "file")
        .unwrap_or("train")
        .trim()
        .to_ascii_lowercase();
    let which = if matches!(raw_which.as_str(), "train" | "valid" | "test") {
        raw_which
    } else {
        "train".to_string()
    };
    let limit = first_q(&qs, "limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(1, 20);
    let offset = first_q(&qs, "offset")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);

    let run = match state.store.get_export_run(run_id).await {
        Ok(Some(r)) => r,
        Ok(None) => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": "export run not found"}),
            );
        }
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    const FNAME_MAP: &[(&str, &str)] = &[
        ("train", "train.jsonl"),
        ("valid", "valid.jsonl"),
        ("test", "test.jsonl"),
        ("train_parquet", "train.parquet"),
        ("valid_parquet", "valid.parquet"),
        ("test_parquet", "test.parquet"),
        ("dataset_info", "dataset_info.json"),
        ("report", "report.json"),
    ];

    let out_dir_str = run
        .get("output_dir")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let out_dir_path = if out_dir_str.is_empty() {
        None
    } else {
        Some(Path::new(out_dir_str))
    };

    let mut files_status = Map::new();
    for (fkey, fname) in FNAME_MAP {
        let fp = out_dir_path.map(|d| d.join(fname));
        let (exists, size_bytes) = match fp.as_ref().and_then(|p| fs::metadata(p).ok()) {
            Some(m) if m.is_file() => (true, m.len()),
            _ => (false, 0),
        };
        files_status.insert(
            (*fkey).to_string(),
            json!({"exists": exists, "size_bytes": size_bytes}),
        );
    }

    let target_fname = FNAME_MAP
        .iter()
        .find(|(k, _)| *k == which.as_str())
        .map(|(_, f)| *f)
        .unwrap_or("train.jsonl");
    let mut records: Vec<Value> = Vec::new();
    if let Some(target_fp) = out_dir_path.map(|d| d.join(target_fname)) {
        if let Ok(file) = File::open(&target_fp) {
            let mut seen_idx = 0usize;
            for line_res in BufReader::new(file).lines() {
                let Ok(raw_line) = line_res else { break };
                let trimmed = raw_line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if seen_idx < offset {
                    seen_idx += 1;
                    continue;
                }
                if records.len() >= limit {
                    break;
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(v) => records.push(v),
                    Err(_) => records.push(json!({"_raw": truncate_chars(trimmed, 2000)})),
                }
                seen_idx += 1;
            }
        }
    }

    let report_obj = run.get("report").cloned().unwrap_or_else(|| json!({}));
    let total_in_file = report_obj
        .get(format!("{which}_records"))
        .or_else(|| run.get(format!("{which}_records")))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let mut export_run_summary = run.as_object().cloned().unwrap_or_default();
    export_run_summary.remove("report");

    json_resp(
        StatusCode::OK,
        json!({
            "export_run": Value::Object(export_run_summary),
            "report": report_obj,
            "files_status": Value::Object(files_status),
            "file": which,
            "offset": offset,
            "limit": limit,
            "total": total_in_file,
            "records": records,
        }),
    )
}

async fn handle_download_export(
    State(state): State<Arc<AppState>>,
    AxumPath(id_str): AxumPath<String>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let Ok(run_id) = id_str.parse::<i64>() else {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "invalid export run id"}),
        );
    };
    let qs = parse_query_map(raw_q.as_deref());
    let which = first_q(&qs, "file")
        .unwrap_or("train")
        .trim()
        .to_ascii_lowercase();

    let fixed_fname: Option<&str> = match which.as_str() {
        "train" => Some("train.jsonl"),
        "valid" => Some("valid.jsonl"),
        "test" => Some("test.jsonl"),
        "train_packed" => Some("train.jsonl.packed"),
        "valid_packed" => Some("valid.jsonl.packed"),
        "train_parquet" => Some("train.parquet"),
        "valid_parquet" => Some("valid.parquet"),
        "test_parquet" => Some("test.parquet"),
        "dataset_info" => Some("dataset_info.json"),
        "nemo_automodel_config" => Some("nemo_automodel_sft.yaml"),
        "compass_config" => Some("compass_config.yaml"),
        "report" => Some("report.json"),
        "nemo_rl_config" => None,
        _ => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                json!({"error": format!("invalid export file key: {which}")}),
            );
        }
    };

    let run = match state.store.get_export_run(run_id).await {
        Ok(Some(r)) => r,
        Ok(None) => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": "export run not found"}),
            );
        }
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    let out_dir_str = run
        .get("output_dir")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if out_dir_str.is_empty() {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": format!("{which} not found on disk")}),
        );
    }

    let Ok(base_dir) = fs::canonicalize(out_dir_str) else {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": format!("{which} not found on disk")}),
        );
    };

    let (fpath, fname) = match fixed_fname {
        Some(fnm) => match fs::canonicalize(base_dir.join(fnm)) {
            Ok(p) => (p, fnm.to_string()),
            Err(_) => {
                return json_resp(
                    StatusCode::NOT_FOUND,
                    json!({"error": format!("{fnm} not found on disk")}),
                );
            }
        },
        None => {
            let raw_fp = run
                .get("report")
                .and_then(|r| r.get("files"))
                .and_then(|f| f.get(&which))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_fp.is_empty() {
                return json_resp(
                    StatusCode::NOT_FOUND,
                    json!({"error": format!("{which} not found on disk")}),
                );
            }
            match fs::canonicalize(raw_fp) {
                Ok(p) => {
                    let nm = p
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| format!("{which}.yaml"));
                    (p, nm)
                }
                Err(_) => {
                    return json_resp(
                        StatusCode::NOT_FOUND,
                        json!({"error": format!("{which} not found on disk")}),
                    );
                }
            }
        }
    };

    if !fpath.starts_with(&base_dir) || !fpath.is_file() {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": format!("{fname} not found on disk")}),
        );
    }

    let run_name = run.get("name").and_then(Value::as_str).unwrap_or("export");
    let dl_name = format!("{run_name}-{fname}");
    let want_gzip = parse_bool_str(first_q(&qs, "gzip"), false)
        || first_q(&qs, "compress")
            .map(|s| s.eq_ignore_ascii_case("gzip"))
            .unwrap_or(false);

    if want_gzip {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
        let fpath_bg = fpath.clone();
        tokio::task::spawn_blocking(move || {
            let Ok(mut file) = File::open(&fpath_bg) else {
                return;
            };
            let mut enc = GzEncoder::new(Vec::with_capacity(64 * 1024), Compression::new(4));
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                match file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if enc.write_all(&buf[..n]).is_err() {
                            return;
                        }
                        if enc.get_ref().len() >= 64 * 1024 {
                            let chunk = std::mem::take(enc.get_mut());
                            if tx.blocking_send(Ok(Bytes::from(chunk))).is_err() {
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        return;
                    }
                }
            }
            if let Ok(tail) = enc.finish() {
                if !tail.is_empty() {
                    let _ = tx.blocking_send(Ok(Bytes::from(tail)));
                }
            }
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/gzip"),
        );
        if let Ok(hv) = HeaderValue::from_str(&format!("attachment; filename=\"{dl_name}.gz\"")) {
            resp.headers_mut().insert(header::CONTENT_DISPOSITION, hv);
        }
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-store"),
        );
        return resp;
    }

    let file_len = fs::metadata(&fpath).map(|m| m.len()).unwrap_or(0);
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::task::spawn_blocking(move || {
        let Ok(mut file) = File::open(&fpath) else {
            return;
        };
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if tx.blocking_send(Ok(Bytes::copy_from_slice(&buf[..n]))).is_err() {
                        return;
                    }
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(e));
                    return;
                }
            }
        }
    });

    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    if let Ok(hv) = HeaderValue::from_str(&file_len.to_string()) {
        resp.headers_mut().insert(header::CONTENT_LENGTH, hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&format!("attachment; filename=\"{dl_name}\"")) {
        resp.headers_mut().insert(header::CONTENT_DISPOSITION, hv);
    }
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    resp
}

async fn delete_export_run_inner(state: &AppState, run_id: i64, delete_files: bool) -> Response {
    let deleted = match state.store.delete_export_run(run_id).await {
        Ok(Some(d)) => d,
        Ok(None) => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": "export run not found"}),
            );
        }
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    let out_dir_str = deleted
        .get("output_dir")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let shared_remaining = deleted
        .get("shared_dir_remaining")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let mut files_deleted = false;
    if delete_files && !out_dir_str.is_empty() && shared_remaining == 0 {
        if let (Ok(target_dir), Ok(exports_root)) = (
            fs::canonicalize(out_dir_str),
            fs::canonicalize(&state.exports_dir),
        ) {
            if target_dir.starts_with(&exports_root)
                && target_dir != exports_root
                && target_dir.exists()
            {
                let _ = fs::remove_dir_all(&target_dir);
                files_deleted = !target_dir.exists();
            }
        }
    }
    state.invalidate_export_disk_cache(if out_dir_str.is_empty() {
        None
    } else {
        Some(out_dir_str)
    });
    json_resp(
        StatusCode::OK,
        json!({"ok": true, "deleted_id": run_id, "files_deleted": files_deleted}),
    )
}

async fn handle_post_delete_export_run(
    State(state): State<Arc<AppState>>,
    AxumPath(id_str): AxumPath<String>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let Ok(run_id) = id_str.parse::<i64>() else {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "invalid export run id"}),
        );
    };
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let delete_files = parse_bool_val(body.get("delete_files"), true);
    delete_export_run_inner(&state, run_id, delete_files).await
}

async fn handle_delete_export_run(
    State(state): State<Arc<AppState>>,
    AxumPath(id_str): AxumPath<String>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let Ok(run_id) = id_str.parse::<i64>() else {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "invalid export run id"}),
        );
    };
    let qs = parse_query_map(raw_q.as_deref());
    let delete_files = parse_bool_str(first_q(&qs, "delete_files"), true);
    delete_export_run_inner(&state, run_id, delete_files).await
}

// ---------------------------------------------------------------------------
// Strictly Isolated External Datasets REST API (`/api/external/*`)
// ---------------------------------------------------------------------------

fn parse_string_list_val(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn query_to_external_filters(qs: &HashMap<String, Vec<String>>) -> ExternalRecordFilters {
    let mut tech_tags: Vec<String> = Vec::new();
    if let Some(vals) = qs.get("tech_tags") {
        for v in vals {
            for part in v.split(',') {
                let t = part.trim();
                if !t.is_empty() {
                    tech_tags.push(t.to_string());
                }
            }
        }
    }
    ExternalRecordFilters {
        subset: first_q(qs, "subset").map(str::to_string),
        record_kind: first_q(qs, "record_kind").map(str::to_string),
        domain: first_q(qs, "domain").map(str::to_string),
        model: first_q(qs, "model").map(str::to_string),
        tech_tag: first_q(qs, "tech_tag").map(str::to_string),
        tech_tags,
        privacy_status: first_q(qs, "privacy_status").map(str::to_string),
        exclude_quarantined: parse_bool_str(first_q(qs, "exclude_quarantined"), false),
        verified_only: parse_bool_str(first_q(qs, "verified_only"), false),
        reasoning_fidelity: first_q(qs, "reasoning_fidelity").map(str::to_string),
        exclude_loops: parse_bool_str(first_q(qs, "exclude_loops"), false),
        only_loops: parse_bool_str(first_q(qs, "only_loops"), false),
        exclude_infra_errors: parse_bool_str(first_q(qs, "exclude_infra_errors"), false),
        only_infra_errors: parse_bool_str(first_q(qs, "only_infra_errors"), false),
        group_id: first_q(qs, "group_id").map(str::to_string),
        search: first_q(qs, "search")
            .or_else(|| first_q(qs, "q"))
            .map(str::to_string),
        limit: first_q(qs, "limit").and_then(|s| s.parse::<i64>().ok()),
        offset: first_q(qs, "offset").and_then(|s| s.parse::<i64>().ok()),
    }
}

async fn handle_list_external_datasets(State(state): State<Arc<AppState>>) -> Response {
    match state.store.list_external_datasets().await {
        Ok(datasets) => json_resp(StatusCode::OK, json!({"datasets": datasets})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_post_external_import(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let source = body
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    if source.is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing required 'source' field (e.g. hf://owner/repo or local path)"}),
        );
    }

    let display_name = body
        .get("name")
        .or_else(|| body.get("display_name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let subsets = parse_string_list_val(body.get("subsets"));
    let max_rows = body
        .get("max_rows")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let scrub_pii = if let Some(no_scrub) = body.get("no_scrub") {
        !parse_bool_val(Some(no_scrub), false)
    } else {
        parse_bool_val(body.get("scrub_pii"), true)
    };
    let dataset_id = body
        .get("dataset_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let req = ImportRequest {
        source: source.clone(),
        display_name,
        subsets,
        max_rows,
        scrub_pii,
        dataset_id,
    };

    let job = state
        .import_jobs
        .start_import_job(state.store.clone(), state.http_client.clone(), req);

    json_resp(
        StatusCode::ACCEPTED,
        json!({
            "ok": true,
            "job_id": job.job_id,
            "status": job.status,
            "source": job.source,
            "job": job,
        }),
    )
}

async fn handle_list_external_imports(State(state): State<Arc<AppState>>) -> Response {
    let jobs = state.import_jobs.list_jobs();
    json_resp(StatusCode::OK, json!({"jobs": jobs}))
}

async fn handle_get_external_import_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.import_jobs.get_job(&job_id) {
        Some(job) => json_resp(StatusCode::OK, serde_json::to_value(job).unwrap_or_else(|_| json!({}))),
        None => json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": format!("import job not found: {job_id}")}),
        ),
    }
}

async fn list_external_records_inner(
    state: &AppState,
    dataset_id: &str,
    qs: &HashMap<String, Vec<String>>,
) -> Response {
    if dataset_id.trim().is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing required 'dataset_id' query parameter"}),
        );
    }
    let filters = query_to_external_filters(qs);
    match state.store.list_external_records(dataset_id.trim(), &filters).await {
        Ok(payload) => json_resp(StatusCode::OK, payload),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_list_external_records(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let dataset_id = first_q(&qs, "dataset_id").unwrap_or("");
    list_external_records_inner(&state, dataset_id, &qs).await
}

async fn handle_list_external_records_by_path(
    State(state): State<Arc<AppState>>,
    AxumPath(dataset_id): AxumPath<String>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    list_external_records_inner(&state, &dataset_id, &qs).await
}

async fn handle_get_external_record(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let record_id = first_q(&qs, "id").unwrap_or("").trim();
    if record_id.is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing required 'id' query parameter"}),
        );
    }
    match state.store.get_external_record(record_id).await {
        Ok(Some(record)) => json_resp(StatusCode::OK, json!({"record": record})),
        Ok(None) => json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": format!("external record not found: {record_id}")}),
        ),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn delete_external_dataset_inner(state: &AppState, dataset_id: &str) -> Response {
    let id = dataset_id.trim();
    if id.is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing required 'id' parameter"}),
        );
    }
    match state.store.delete_external_dataset(id).await {
        Ok(deleted) => json_resp(StatusCode::OK, json!({"ok": true, "deleted": deleted, "id": id})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_delete_external_dataset(
    State(state): State<Arc<AppState>>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let qs = parse_query_map(raw_q.as_deref());
    let id = first_q(&qs, "id").unwrap_or("");
    delete_external_dataset_inner(&state, id).await
}

async fn handle_delete_external_dataset_by_path(
    State(state): State<Arc<AppState>>,
    AxumPath(dataset_id): AxumPath<String>,
) -> Response {
    delete_external_dataset_inner(&state, &dataset_id).await
}

async fn handle_post_delete_external_dataset(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let id = body
        .get("id")
        .or_else(|| body.get("dataset_id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    delete_external_dataset_inner(&state, id).await
}

async fn handle_external_export_inner(
    state: &AppState,
    dataset_id_override: Option<String>,
    body: Value,
) -> Response {
    let dataset_id = dataset_id_override
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            body.get("dataset_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_default();
    if dataset_id.is_empty() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing required 'dataset_id'"}),
        );
    }

    let filters_obj = body
        .get("filters")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| body.clone());
    let mut ext_filters = ExternalRecordFilters::from_json(&filters_obj);
    // Default to excluding quarantined rows unless caller explicitly opts in
    let explicit_quarantine = filters_obj
        .get("exclude_quarantined")
        .or_else(|| body.get("exclude_quarantined"));
    if explicit_quarantine.is_none() {
        ext_filters.exclude_quarantined = true;
    }

    let max_rows = body
        .get("max_rows")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let raw_fmt = body
        .get("dataset_format")
        .and_then(Value::as_str)
        .unwrap_or("sft");
    let dataset_format = if SUPPORTED_DATASET_FORMATS.contains(&raw_fmt) {
        raw_fmt.to_string()
    } else {
        "sft".to_string()
    };
    let raw_reasoning = body
        .get("reasoning_mode")
        .and_then(Value::as_str)
        .unwrap_or("field");
    let reasoning_mode = if matches!(raw_reasoning, "drop" | "inline" | "field") {
        raw_reasoning.to_string()
    } else {
        "field".to_string()
    };
    let raw_tm = body
        .get("tool_mode")
        .and_then(Value::as_str)
        .unwrap_or("native");
    let tool_mode = if matches!(raw_tm, "native" | "unified") {
        raw_tm.to_string()
    } else {
        "native".to_string()
    };
    let raw_ss = body
        .get("split_strategy")
        .and_then(Value::as_str)
        .unwrap_or("deterministic_hash");
    let split_strategy = if matches!(raw_ss, "repo_grouped" | "random" | "deterministic_hash") {
        raw_ss.to_string()
    } else {
        "deterministic_hash".to_string()
    };
    let deduplicate_prefixes = parse_bool_val(body.get("deduplicate_prefixes"), true);
    let deduplicate_near_duplicates =
        parse_bool_val(body.get("deduplicate_near_duplicates"), false);
    let split_long_sessions = parse_bool_val(body.get("split_long_sessions"), true);
    let strip_harness_scaffolding = parse_bool_val(body.get("strip_harness_scaffolding"), false);
    let raw_rhm = body
        .get("reasoning_history_mode")
        .and_then(Value::as_str)
        .unwrap_or("all");
    let reasoning_history_mode = if matches!(raw_rhm, "all" | "last_turn_only") {
        raw_rhm.to_string()
    } else {
        "all".to_string()
    };
    let raw_taf = body
        .get("tool_args_format")
        .and_then(Value::as_str)
        .unwrap_or("json_string");
    let tool_args_format = if matches!(raw_taf, "json_string" | "object") {
        raw_taf.to_string()
    } else {
        "json_string".to_string()
    };
    let raw_spm = body
        .get("system_prompt_mode")
        .and_then(Value::as_str)
        .unwrap_or("portable");
    let system_prompt_mode = if matches!(raw_spm, "portable" | "preserve") {
        raw_spm.to_string()
    } else {
        "portable".to_string()
    };
    let emit_loss_mask = parse_bool_val(body.get("emit_loss_mask"), false);
    let mask_errored_turns = parse_bool_val(body.get("mask_errored_turns"), true);
    let drop_absent_inputs = parse_bool_val(body.get("drop_absent_inputs"), false);
    let drop_last_user_placeholders =
        parse_bool_val(body.get("drop_last_user_placeholders"), false);
    let drop_flattened_tool_history =
        parse_bool_val(body.get("drop_flattened_tool_history"), false);
    let max_rows_per_session = body
        .get("max_rows_per_session")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let write_parquet = body
        .get("write_parquet")
        .filter(|v| !v.is_null())
        .map(|v| parse_bool_val(Some(v), false));
    let student_context = body
        .get("student_context")
        .and_then(Value::as_u64)
        .unwrap_or(32768) as usize;
    let valid_ratio = body
        .get("valid_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.05);
    let test_ratio = body
        .get("test_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let system_prompt = body
        .get("system_prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let exclude_infra_errors = parse_bool_val(body.get("exclude_infra_errors"), true);
    let exclude_repetition_loops = parse_bool_val(
        body.get("exclude_repetition_loops")
            .or_else(|| body.get("exclude_loops")),
        false,
    );
    let raw_rff = body
        .get("reasoning_fidelity_filter")
        .and_then(Value::as_str)
        .unwrap_or("any");
    let reasoning_fidelity_filter = if matches!(raw_rff, "any" | "full_cot_only") {
        raw_rff.to_string()
    } else {
        "any".to_string()
    };
    let decontam_lockbox_paths = parse_string_list_val(body.get("decontam_lockbox_paths"));
    let parquet_row_group_size = body
        .get("parquet_row_group_size")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_PARQUET_ROW_GROUP_SIZE);
    let trust_pre_scrubbed = parse_bool_val(body.get("trust_pre_scrubbed"), false);

    let ts_slug = Utc::now().format("%Y%m%d-%H%M%S").to_string();
    let default_name = format!("ext-{dataset_id}-{dataset_format}-{ts_slug}");
    let raw_name = body
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_name);
    let safe_name = SAFE_NAME_RE
        .replace_all(raw_name, "-")
        .trim_matches('-')
        .to_string();
    let safe_name = if safe_name.is_empty() {
        default_name
    } else {
        safe_name
    };
    let out_dir = state.exports_dir.join(&safe_name);

    // Fetch strictly from `external_records` (NEVER touches `sessions`).
    let ext_records = match state
        .store
        .fetch_external_records_for_export(&dataset_id, &ext_filters, max_rows)
        .await
    {
        Ok(r) => r,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };

    let need_negative_rows = matches!(
        dataset_format.as_str(),
        "preference" | "kto" | "nemo_rl_preference"
    );
    let mut rows: Vec<Value> = Vec::with_capacity(ext_records.len());
    let mut negative_rows: Vec<Value> = Vec::new();
    for rec in &ext_records {
        if let Some((pos, neg_opt)) = external_record_to_export_rows(rec, need_negative_rows) {
            rows.push(pos);
            if let Some(neg) = neg_opt {
                negative_rows.push(neg);
            }
        }
    }

    let export_cfg = ExportConfig {
        reasoning_mode: reasoning_mode.clone(),
        student_context,
        valid_ratio,
        seed,
        system_prompt,
        tool_mode: tool_mode.clone(),
        split_strategy: split_strategy.clone(),
        deduplicate_prefixes,
        dataset_format: dataset_format.clone(),
        test_ratio,
        split_long_sessions,
        trust_pre_scrubbed,
        strip_harness_scaffolding,
        write_parquet,
        reasoning_history_mode: reasoning_history_mode.clone(),
        tool_args_format: tool_args_format.clone(),
        system_prompt_mode: system_prompt_mode.clone(),
        emit_loss_mask,
        mask_errored_turns,
        drop_absent_inputs,
        drop_last_user_placeholders,
        drop_flattened_tool_history,
        deduplicate_near_duplicates,
        max_rows_per_session,
        include_media: false,
        media_root: None,
        fast_preview: false,
        host_user: None,
        host_home: None,
        salt: env::var("REDACT_SALT").ok().filter(|s| !s.is_empty()),
        exclude_infra_errors,
        exclude_repetition_loops,
        reasoning_fidelity_filter: reasoning_fidelity_filter.clone(),
        decontam_lockbox_paths: decontam_lockbox_paths.clone(),
        parquet_row_group_size,
    };

    let out_dir_clone = out_dir.clone();
    let report = match tokio::task::spawn_blocking(move || {
        export_sft_dataset(&rows, &negative_rows, &out_dir_clone, &export_cfg)
    })
    .await
    {
        Ok(Ok(rep)) => rep,
        Ok(Err(err)) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("external export failed: {err}")}),
            );
        }
        Err(err) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("external export task panicked: {err}")}),
            );
        }
    };

    crate::worker::trim_process_heap();

    let report_val = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
    let mut recorded_filters = serde_json::to_value(&ext_filters)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    recorded_filters.insert(
        "external_dataset_id".to_string(),
        Value::String(dataset_id.clone()),
    );
    recorded_filters.insert(
        "corpus_origin".to_string(),
        Value::String("external".to_string()),
    );
    if let Some(m) = max_rows {
        recorded_filters.insert("max_rows".to_string(), json!(m));
    }

    let options_val = json!({
        "corpus_origin": "external",
        "external_dataset_id": dataset_id,
        "dataset_format": dataset_format,
        "reasoning_mode": reasoning_mode,
        "reasoning_history_mode": reasoning_history_mode,
        "tool_mode": tool_mode,
        "tool_args_format": tool_args_format,
        "system_prompt_mode": system_prompt_mode,
        "emit_loss_mask": emit_loss_mask,
        "mask_errored_turns": mask_errored_turns,
        "drop_absent_inputs": drop_absent_inputs,
        "drop_last_user_placeholders": drop_last_user_placeholders,
        "drop_flattened_tool_history": drop_flattened_tool_history,
        "deduplicate_near_duplicates": deduplicate_near_duplicates,
        "max_rows_per_session": max_rows_per_session,
        "split_strategy": split_strategy,
        "deduplicate_prefixes": deduplicate_prefixes,
        "split_long_sessions": split_long_sessions,
        "strip_harness_scaffolding": strip_harness_scaffolding,
        "write_parquet": report.parquet_exported,
        "student_context": student_context,
        "valid_ratio": valid_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "exclude_infra_errors": exclude_infra_errors,
        "exclude_repetition_loops": exclude_repetition_loops,
        "reasoning_fidelity_filter": reasoning_fidelity_filter,
        "decontam_lockbox_paths": decontam_lockbox_paths,
        "parquet_row_group_size": parquet_row_group_size,
    });

    let out_dir_str = out_dir.to_string_lossy().to_string();
    let run_row = match state
        .store
        .record_export_run(
            &safe_name,
            &Value::Object(recorded_filters),
            &options_val,
            &report_val,
            &out_dir_str,
        )
        .await
    {
        Ok(r) => r,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    state.invalidate_export_disk_cache(Some(&out_dir_str));

    json_resp(
        StatusCode::OK,
        json!({"ok": true, "export_run": run_row, "report": report_val}),
    )
}

async fn handle_post_external_export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    handle_external_export_inner(&state, None, body).await
}

async fn handle_post_external_export_by_path(
    State(state): State<Arc<AppState>>,
    AxumPath(dataset_id): AxumPath<String>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    handle_external_export_inner(&state, Some(dataset_id), body).await
}

// ---------------------------------------------------------------------------
// External Ingest (`/api/ingest`, `/api/ingest/atif`) & Proxy Routes
// ---------------------------------------------------------------------------

fn check_ingest_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    if state.ingest_token.is_empty() {
        return Err(json_resp(
            StatusCode::FORBIDDEN,
            json!({"error": "ingest disabled: set INGEST_TOKEN"}),
        ));
    }
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected = format!("Bearer {}", state.ingest_token);
    if !constant_time_eq(auth.as_bytes(), expected.as_bytes()) {
        return Err(json_resp(
            StatusCode::UNAUTHORIZED,
            json!({"error": "unauthorized"}),
        ));
    }
    Ok(())
}

async fn handle_post_ingest_atif(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    if let Err(resp) = check_ingest_auth(&state, &headers) {
        return resp;
    }
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let incoming: Vec<Value> = if let Some(arr) = body.get("trajectories").and_then(Value::as_array)
    {
        arr.clone()
    } else if body.get("steps").map(Value::is_array).unwrap_or(false) {
        vec![body]
    } else {
        Vec::new()
    };

    let now_ns = Utc::now().timestamp_nanos_opt().unwrap_or(0);
    let mut ingested = 0usize;
    for item in incoming {
        let tid = item
            .get("trajectory_id")
            .or_else(|| item.get("session_id"))
            .and_then(Value::as_str)
            .unwrap_or("ingest");
        let src_key = format!("atif://{tid}");
        let Ok(norm) = parse_atif_payload(&item, Some(&src_key)) else {
            continue;
        };
        let sz = serde_json::to_string(&item)
            .map(|s| s.len() as i64)
            .unwrap_or(1)
            .max(1);
        match state
            .store
            .upsert_session(&norm, &norm.source_key, now_ns, sz)
            .await
        {
            Ok(_) => ingested += 1,
            Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
        }
    }
    json_resp(StatusCode::OK, json!({"ok": true, "ingested": ingested}))
}

async fn handle_post_ingest(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    if let Err(resp) = check_ingest_auth(&state, &headers) {
        return resp;
    }
    let body = match parse_json_body(&headers, raw_body, state.max_post_body_bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let Some(incoming) = body.get("sessions").and_then(Value::as_array) else {
        return json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "sessions must be an array"}),
        );
    };

    let batch_device_id = SAFE_NAME_RE
        .replace_all(
            body.get("device_id").and_then(Value::as_str).unwrap_or(""),
            "-",
        )
        .trim_matches('-')
        .to_string();

    let pcfg = ParseConfig {
        host_home: env::var("HOST_HOME").ok().filter(|s| !s.is_empty()),
        host_user: env::var("HOST_USER").ok().filter(|s| !s.is_empty()),
        salt: env::var("REDACT_SALT").ok().filter(|s| !s.is_empty()),
        ignore_projects: env::var("TRACE_IGNORE_PROJECTS")
            .ok()
            .filter(|s| !s.is_empty()),
        media_enabled: parse_bool_env("CAPTURE_MEDIA_ENABLED", false),
        media_root: Some(state.exports_dir.join("_media")),
    };

    let now_ns = Utc::now().timestamp_nanos_opt().unwrap_or(0);
    let mut ready_items: Vec<(String, String, i64, i64, atc_core::parsers::NormalizedSession)> =
        Vec::new();

    for item in incoming {
        let Some(obj) = item.as_object() else { continue };
        let agent = obj
            .get("agent")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("remote");
        let raw_sid = obj
            .get("raw_session_id")
            .or_else(|| obj.get("session_id"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(msgs) = obj.get("messages").and_then(Value::as_array) else {
            continue;
        };
        if raw_sid.is_empty() {
            continue;
        }
        let item_dev = obj
            .get("device_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&batch_device_id);
        let dev_id = SAFE_NAME_RE
            .replace_all(item_dev, "-")
            .trim_matches('-')
            .to_string();
        let src_key = if !dev_id.is_empty() {
            format!("remote:{dev_id}:{agent}:{raw_sid}")
        } else {
            format!("remote:{agent}:{raw_sid}")
        };
        let scoped_raw_sid = if !dev_id.is_empty() && !raw_sid.starts_with(&format!("{dev_id}:")) {
            format!("{dev_id}:{raw_sid}")
        } else {
            raw_sid.to_string()
        };

        let parent_sid = obj
            .get("parent_session_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|p_val| {
                if let Some((p_ag, p_rest)) = p_val.split_once(':') {
                    if !dev_id.is_empty() && !p_rest.starts_with(&format!("{dev_id}:")) {
                        format!("{p_ag}:{dev_id}:{p_rest}")
                    } else {
                        p_val.to_string()
                    }
                } else if !dev_id.is_empty() {
                    format!("{agent}:{dev_id}:{p_val}")
                } else {
                    format!("{agent}:{p_val}")
                }
            });

        let mut extra_meta = Map::new();
        if !dev_id.is_empty() {
            extra_meta.insert("device_id".to_string(), Value::String(dev_id));
        }

        let mut models_counter = OrderedCounter::new();
        let model_name = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        models_counter.inc(model_name);

        let is_sub =
            parse_bool_val(obj.get("is_subagent"), false) || parent_sid.is_some();
        let sz_bytes = fast_msgs_chars(msgs) as i64;
        if let Some(norm) = finalize_session(
            FinalizeInput {
                agent,
                raw_session_id: &scoped_raw_sid,
                source_key: &src_key,
                raw_messages: msgs.clone(),
                parent_session_id: parent_sid,
                is_subagent: is_sub,
                raw_cwd: obj.get("cwd").and_then(Value::as_str).unwrap_or(""),
                raw_title: obj.get("title").and_then(Value::as_str).unwrap_or(""),
                models_counter,
                started_at: obj.get("started_at").cloned(),
                updated_at: obj.get("updated_at").cloned(),
                input_tokens: obj.get("input_tokens").and_then(Value::as_i64).unwrap_or(0),
                output_tokens: obj
                    .get("output_tokens")
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
                cache_read_tokens: 0,
                cache_write_tokens: 0,
                captured_tools: Vec::new(),
                extra_metadata: extra_meta,
            },
            &pcfg,
        ) {
            ready_items.push((
                norm.source_key.clone(),
                agent.to_string(),
                now_ns,
                sz_bytes,
                norm,
            ));
        }
    }

    match state.store.upsert_external_sessions(&ready_items).await {
        Ok(accepted) => json_resp(StatusCode::OK, json!({"ok": true, "accepted": accepted})),
        Err(err) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

async fn handle_proxy_status_route(State(state): State<Arc<AppState>>) -> Response {
    json_resp(StatusCode::OK, proxy_status_json(&state.proxy.config))
}

async fn handle_proxy_models_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    handle_proxy_models(&state.proxy, &headers).await
}

async fn handle_proxy_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    handle_proxy_post(&state.proxy, "chat/completions", &headers, raw_body).await
}

async fn handle_proxy_responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    handle_proxy_post(&state.proxy, "responses", &headers, raw_body).await
}

async fn handle_proxy_messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    handle_proxy_post(&state.proxy, "messages", &headers, raw_body).await
}

// ---------------------------------------------------------------------------
// Self-Contained Async OpenAI-Compatible LLM Judge Helper
// ---------------------------------------------------------------------------

fn merge_llm_override(stored: &Value, body: &Value) -> Value {
    let mut out = stored.as_object().cloned().unwrap_or_default();
    if let Some(b_obj) = body.as_object() {
        for (k, v) in b_obj {
            if k == "api_key" {
                if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    out.insert(k.clone(), Value::String(s.to_string()));
                }
            } else if !v.is_null() {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

fn llm_base_url(cfg: &Value) -> String {
    cfg.get("base_url")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(DEFAULT_LLM_BASE_URL)
        .trim()
        .trim_end_matches('/')
        .to_string()
}

fn llm_auth_headers(cfg: &Value) -> reqwest::header::HeaderMap {
    let mut h = reqwest::header::HeaderMap::new();
    h.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if let Some(key) = cfg
        .get("api_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Ok(hv) = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}")) {
            h.insert(reqwest::header::AUTHORIZATION, hv);
        }
    }
    h
}

async fn llm_list_models(client: &reqwest::Client, cfg: &Value) -> Result<Vec<Value>, String> {
    let url = format!("{}/models", llm_base_url(cfg));
    let resp = client
        .get(&url)
        .headers(llm_auth_headers(cfg))
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("failed to reach {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {} from {url}", resp.status()));
    }
    let payload: Value = resp
        .json()
        .await
        .map_err(|e| format!("invalid JSON from /models: {e}"))?;
    let mut out = Vec::new();
    if let Some(items) = payload.get("data").and_then(Value::as_array) {
        for item in items {
            let Some(id) = item.get("id").and_then(Value::as_str) else {
                continue;
            };
            let mode = item.get("mode").and_then(Value::as_str).unwrap_or("");
            if matches!(
                mode,
                "image_generation" | "embedding" | "audio_transcription" | "tts"
            ) {
                continue;
            }
            out.push(json!({
                "id": id,
                "max_input_tokens": item.get("max_input_tokens"),
                "max_output_tokens": item.get("max_output_tokens"),
            }));
        }
    }
    Ok(out)
}

async fn llm_post_chat(
    client: &reqwest::Client,
    cfg: &Value,
    payload: &Value,
) -> Result<Value, String> {
    let url = format!("{}/chat/completions", llm_base_url(cfg));
    let hdrs = llm_auth_headers(cfg);
    let resp = client
        .post(&url)
        .headers(hdrs.clone())
        .json(payload)
        .send()
        .await
        .map_err(|e| format!("LLM request failed: {e}"))?;
    let status = resp.status();
    if (status == reqwest::StatusCode::BAD_REQUEST
        || status == reqwest::StatusCode::UNPROCESSABLE_ENTITY)
        && (payload.get("reasoning_effort").is_some() || payload.get("response_format").is_some())
    {
        let mut fallback = payload.as_object().cloned().unwrap_or_default();
        fallback.remove("reasoning_effort");
        fallback.remove("response_format");
        let resp2 = client
            .post(&url)
            .headers(hdrs)
            .json(&Value::Object(fallback))
            .send()
            .await
            .map_err(|e| format!("LLM fallback request failed: {e}"))?;
        if !resp2.status().is_success() {
            let err_txt = resp2.text().await.unwrap_or_default();
            return Err(format!("LLM error: {}", truncate_chars(&err_txt, 240)));
        }
        return resp2
            .json::<Value>()
            .await
            .map_err(|e| format!("invalid LLM JSON: {e}"));
    }
    if !status.is_success() {
        let err_txt = resp.text().await.unwrap_or_default();
        return Err(format!(
            "LLM HTTP {}: {}",
            status.as_u16(),
            truncate_chars(&err_txt, 240)
        ));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| format!("invalid LLM JSON: {e}"))
}

async fn llm_test_connection(client: &reqwest::Client, cfg: &Value) -> Result<Value, String> {
    let model = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("GLM-5.3-Flash-EXL3");
    let reasoning_effort = cfg
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .unwrap_or("low");
    let mut payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": r#"Reply ONLY with JSON: {"ok": true, "score": 5}"#},
            {"role": "user", "content": "Health probe"},
        ],
    });
    if !reasoning_effort.is_empty() && reasoning_effort != "default" {
        if let Some(o) = payload.as_object_mut() {
            o.insert(
                "reasoning_effort".to_string(),
                Value::String(reasoning_effort.to_string()),
            );
        }
    }
    let t0 = Instant::now();
    let data = llm_post_chat(client, cfg, &payload).await?;
    let latency_ms = t0.elapsed().as_millis() as i64;
    let reply = data
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    Ok(json!({
        "ok": true,
        "model": data.get("model").and_then(Value::as_str).unwrap_or(model),
        "latency_ms": latency_ms,
        "reply_preview": truncate_chars(reply, 160),
        "usage": data.get("usage").cloned().unwrap_or_else(|| json!({})),
    }))
}

fn condense_messages_for_judge(
    messages: &[Value],
    tool_error_count: i64,
    max_chars: usize,
    project: &str,
    cwd: &str,
    title: &str,
) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "PROJECT: {} | CWD: {} | TITLE: {} | TURNS: {} | TOOL_ERRORS: {}",
        if project.is_empty() { "(none)" } else { project },
        if cwd.is_empty() { "(none)" } else { cwd },
        if title.is_empty() { "(none)" } else { title },
        messages.len(),
        tool_error_count,
    ));
    let mut total = lines[0].len();
    for (idx, m) in messages.iter().enumerate() {
        if total >= max_chars {
            break;
        }
        let role = m.get("role").and_then(Value::as_str).unwrap_or("unknown");
        let cap = match role {
            "user" => 1200,
            "assistant" => 700,
            "tool" => 450,
            _ => 300,
        };
        let content = m.get("content").and_then(Value::as_str).unwrap_or("");
        let clean = BASE64_BLOB_RE.replace_all(content, "<BASE64_BLOB>");
        let mut piece = format!("[{idx} {role}] {}", truncate_chars(&clean, cap));
        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs.iter().take(4) {
                let fn_obj = tc.get("function");
                let nm = fn_obj
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                let ar = fn_obj
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                piece.push_str(&format!(" | {nm}({})", truncate_chars(ar, 220)));
            }
        }
        total += piece.len() + 1;
        lines.push(piece);
    }
    truncate_chars(&lines.join("\n"), max_chars)
}

fn build_pii_chunks(messages: &[Value], chunk_chars: usize) -> (Vec<String>, bool) {
    let budget = chunk_chars.max(6000);
    let mut had_trunc = messages.len() > 20;
    let mut seen_lines: HashSet<String> = HashSet::new();
    let mut segments: Vec<String> = Vec::new();

    for (idx, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("unknown");
        let mut pieces = Vec::new();
        for (label, key, thresh) in [
            ("Think", "reasoning_content", 400usize),
            (role, "content", if role == "tool" { 450 } else { 600 }),
        ] {
            if let Some(raw) = m.get(key).and_then(Value::as_str) {
                let cleaned = BASE64_BLOB_RE.replace_all(raw, "<BASE64_BLOB>");
                let mut kept = Vec::new();
                for ln in cleaned.lines() {
                    let s = ln.trim();
                    if s.len() >= 20 && !seen_lines.insert(s.to_string()) {
                        continue;
                    }
                    kept.push(truncate_chars(ln, 2500));
                }
                let joined = kept.join("\n").trim().to_string();
                if !joined.is_empty() {
                    if joined.len() > thresh {
                        had_trunc = true;
                    }
                    pieces.push(format!("[{label} {idx}] {joined}"));
                }
            }
        }
        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let nm = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                if let Some(ar) = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                {
                    if ar.len() > 350 {
                        had_trunc = true;
                    }
                    if !ar.is_empty() {
                        pieces.push(format!("[ToolCall {idx}:{nm}] {}", truncate_chars(ar, 2500)));
                    }
                }
            }
        }
        if pieces.is_empty() {
            continue;
        }
        let block = pieces.join("\n");
        if block.len() <= budget {
            segments.push(block);
        } else {
            had_trunc = true;
            let mut cur = String::new();
            for ln in block.lines() {
                if !cur.is_empty() && cur.len() + ln.len() + 1 > budget {
                    segments.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push('\n');
                }
                cur.push_str(ln);
            }
            if !cur.is_empty() {
                segments.push(cur);
            }
        }
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();
    for seg in segments {
        if !cur.is_empty() && cur.len() + seg.len() + 2 > budget {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(&seg);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    let needs_multi = chunks.len() > 1 || had_trunc;
    (chunks, needs_multi)
}

fn parse_judge_json(reply: &str, model_name: &str) -> Option<Value> {
    let cleaned = THINK_BLOCK_RE.replace_all(reply, "");
    let m = JSON_BLOCK_RE.find(&cleaned)?;
    let obj: Value = serde_json::from_str(m.as_str()).ok()?;
    let map = obj.as_object()?;
    let raw_score = map.get("score").and_then(Value::as_f64)?;
    if !(1.0..=5.0).contains(&raw_score) {
        return None;
    }
    let mut int_score = raw_score as i64;
    let raw_tt = map
        .get("task_type")
        .and_then(Value::as_str)
        .unwrap_or("other")
        .trim()
        .to_ascii_lowercase();
    let task_type = match raw_tt.as_str() {
        "bugfix" | "feature" | "refactor" | "devops" | "testing" | "research" | "config"
        | "non_coding" | "other" => raw_tt,
        _ => "other".to_string(),
    };
    if task_type == "non_coding" {
        int_score = int_score.min(2);
    }
    let raw_diff = map
        .get("difficulty")
        .and_then(Value::as_str)
        .unwrap_or("medium")
        .trim()
        .to_ascii_lowercase();
    let difficulty = if matches!(raw_diff.as_str(), "easy" | "medium" | "hard") {
        raw_diff
    } else {
        "medium".to_string()
    };
    let sensitive_domain = map
        .get("sensitive_domain")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut repls = Vec::new();
    if let Some(arr) = map.get("pii_replacements").and_then(Value::as_array) {
        for r in arr.iter().take(60) {
            if let Some(find_s) = r
                .get("find")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| s.len() >= 4)
            {
                repls.push(json!({
                    "find": truncate_chars(find_s, 120),
                    "replace": truncate_chars(r.get("replace").and_then(Value::as_str).unwrap_or("").trim(), 80),
                    "category": truncate_chars(r.get("category").and_then(Value::as_str).unwrap_or("semantic_pii").trim(), 40),
                }));
            }
        }
    }
    let mut pii_clean = map
        .get("pii_clean")
        .and_then(Value::as_bool)
        .unwrap_or(repls.is_empty());
    if !repls.is_empty() {
        pii_clean = false;
    }
    let mut findings: Vec<String> = map
        .get("pii_findings")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .take(20)
                .filter_map(|x| x.as_str().map(|s| truncate_chars(s, 200)))
                .collect()
        })
        .unwrap_or_default();
    if pii_clean && !sensitive_domain {
        findings.clear();
        repls.clear();
    }
    let completed = map
        .get("completed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let is_non_coding = task_type == "non_coding";
    let mut out = json!({
        "score": int_score,
        "completed": completed,
        "task_type": task_type,
        "difficulty": difficulty,
        "sensitive_domain": sensitive_domain,
        "topic": truncate_chars(map.get("topic").and_then(Value::as_str).unwrap_or(""), 90),
        "reason": truncate_chars(map.get("reason").and_then(Value::as_str).unwrap_or(""), 350),
        "tool_efficiency": map.get("tool_efficiency").and_then(Value::as_str).unwrap_or(if int_score >= 4 { "high" } else { "medium" }),
        "tool_correctness": map.get("tool_correctness").and_then(Value::as_str).unwrap_or(if int_score >= 4 { "yes" } else { "partial" }),
        "user_frustration": map.get("user_frustration").and_then(Value::as_str).unwrap_or("none"),
        "goal_completeness": map.get("goal_completeness").and_then(Value::as_str).unwrap_or(if completed { "full" } else { "partial" }),
        "pii_clean": pii_clean,
        "pii_findings": findings,
        "pii_replacements": repls,
        "method": "llm",
        "model": model_name,
    });
    if let Some(stacks) = normalize_llm_tech_list(map.get("tech_stacks")) {
        let eff_stacks = if is_non_coding {
            Vec::new()
        } else {
            stacks
        };
        if let Some(o) = out.as_object_mut() {
            o.insert("tech_stacks".to_string(), json!(eff_stacks));
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
async fn llm_judge_messages<F>(
    client: &reqwest::Client,
    cfg: &Value,
    messages: &[Value],
    tool_error_count: i64,
    project: &str,
    cwd: &str,
    title: &str,
    progress_cb: F,
) -> Result<Option<Value>, String>
where
    F: Fn(usize, usize),
{
    let model = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("GLM-5.3-Flash-EXL3");
    let reasoning_effort = cfg
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .unwrap_or("low");
    let max_chars = cfg
        .get("max_input_chars")
        .and_then(Value::as_u64)
        .unwrap_or(24000) as usize;
    let enable_pii = parse_bool_val(cfg.get("enable_pii_audit"), true);
    let raw_mpc = cfg
        .get("max_pii_chunks")
        .and_then(Value::as_i64)
        .unwrap_or(128);
    let max_pii_chunks = if raw_mpc <= 0 {
        10_000usize
    } else {
        raw_mpc as usize
    };
    let sys_prompt = cfg
        .get("system_prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(JUDGE_SYSTEM);

    let condensed =
        condense_messages_for_judge(messages, tool_error_count, max_chars, project, cwd, title);
    let mut payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1500,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": condensed},
        ],
    });
    if !reasoning_effort.is_empty() && reasoning_effort != "default" {
        if let Some(o) = payload.as_object_mut() {
            o.insert(
                "reasoning_effort".to_string(),
                Value::String(reasoning_effort.to_string()),
            );
        }
    }
    let data = llm_post_chat(client, cfg, &payload).await?;
    let reply = data
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(mut verdict) = parse_judge_json(reply, model) else {
        return Ok(None);
    };

    if !enable_pii {
        if let Some(o) = verdict.as_object_mut() {
            o.insert("pii_clean".to_string(), Value::Bool(true));
            o.insert("sensitive_domain".to_string(), Value::Bool(false));
            o.insert("pii_findings".to_string(), json!([]));
            o.insert("pii_replacements".to_string(), json!([]));
            o.insert("pii_chunks_scanned".to_string(), json!(0));
            o.insert("pii_chunks_total".to_string(), json!(0));
            o.insert("pii_full_coverage".to_string(), Value::Bool(false));
        }
        return Ok(Some(verdict));
    }

    let chunk_budget = ((max_chars as f64) * 1.25).clamp(12_000.0, 36_000.0) as usize;
    let (chunks, needs_multi) = build_pii_chunks(messages, chunk_budget);
    let total_chunks = chunks.len().max(1);
    if !needs_multi {
        if let Some(o) = verdict.as_object_mut() {
            o.insert("pii_chunks_scanned".to_string(), json!(total_chunks));
            o.insert("pii_chunks_total".to_string(), json!(total_chunks));
            o.insert("pii_full_coverage".to_string(), Value::Bool(true));
        }
        return Ok(Some(verdict));
    }

    let to_scan = &chunks[..chunks.len().min(max_pii_chunks)];
    progress_cb(0, to_scan.len());

    let mut all_repls: Vec<Value> = verdict
        .get("pii_replacements")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut all_findings: Vec<String> = verdict
        .get("pii_findings")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let mut any_pii = !verdict
        .get("pii_clean")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut any_sens = verdict
        .get("sensitive_domain")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut scanned_ok = 0usize;
    let mut clean_hashes = Vec::new();

    for (idx, ct) in to_scan.iter().enumerate() {
        let chash = hex::encode(Sha256::digest(ct.as_bytes()));
        let ch20 = chash[..20].to_string();
        if ct.trim().len() < 16 {
            scanned_ok += 1;
            progress_cb(idx + 1, to_scan.len());
            continue;
        }
        let mut c_payload = json!({
            "model": model,
            "temperature": 0.0,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": PII_CHUNK_SYSTEM},
                {"role": "user", "content": format!("TRANSCRIPT CHUNK {} OF {}:\n\n{ct}", idx + 1, chunks.len())},
            ],
        });
        if !reasoning_effort.is_empty() && reasoning_effort != "default" {
            if let Some(o) = c_payload.as_object_mut() {
                o.insert(
                    "reasoning_effort".to_string(),
                    Value::String(reasoning_effort.to_string()),
                );
            }
        }
        if let Ok(cdata) = llm_post_chat(client, cfg, &c_payload).await {
            let creply = cdata
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let stripped = THINK_BLOCK_RE.replace_all(creply, "");
            if let Some(cm) = JSON_BLOCK_RE.find(&stripped) {
                if let Ok(cobj) = serde_json::from_str::<Value>(cm.as_str()) {
                    scanned_ok += 1;
                    let c_clean = cobj
                        .get("pii_clean")
                        .and_then(Value::as_bool)
                        .unwrap_or(true);
                    let c_sens = cobj
                        .get("sensitive_domain")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !c_clean {
                        any_pii = true;
                    }
                    if c_sens {
                        any_sens = true;
                    }
                    if c_clean && !c_sens {
                        clean_hashes.push(ch20);
                    }
                    if let Some(farr) = cobj.get("pii_findings").and_then(Value::as_array) {
                        for f in farr {
                            if let Some(fs) = f.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                                if !all_findings.iter().any(|e| e.eq_ignore_ascii_case(fs)) {
                                    all_findings.push(truncate_chars(fs, 200));
                                }
                            }
                        }
                    }
                    if let Some(rarr) = cobj.get("pii_replacements").and_then(Value::as_array) {
                        for r in rarr {
                            if let Some(find_s) = r
                                .get("find")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| s.len() >= 4)
                            {
                                any_pii = true;
                                all_repls.push(json!({
                                    "find": truncate_chars(find_s, 120),
                                    "replace": truncate_chars(r.get("replace").and_then(Value::as_str).unwrap_or("").trim(), 80),
                                    "category": truncate_chars(r.get("category").and_then(Value::as_str).unwrap_or("semantic_pii").trim(), 40),
                                }));
                            }
                        }
                    }
                }
            }
        }
        progress_cb(idx + 1, to_scan.len());
    }

    let full_cov = scanned_ok == chunks.len() && to_scan.len() == chunks.len();
    if let Some(o) = verdict.as_object_mut() {
        o.insert("pii_clean".to_string(), Value::Bool(!any_pii));
        o.insert("sensitive_domain".to_string(), Value::Bool(any_sens));
        all_findings.truncate(30);
        all_repls.truncate(200);
        o.insert("pii_findings".to_string(), json!(all_findings));
        o.insert("pii_replacements".to_string(), Value::Array(all_repls));
        o.insert("pii_chunks_scanned".to_string(), json!(scanned_ok));
        o.insert("pii_chunks_total".to_string(), json!(chunks.len()));
        o.insert("pii_full_coverage".to_string(), Value::Bool(full_cov));
        if !clean_hashes.is_empty() {
            clean_hashes.truncate(256);
            o.insert("pii_clean_chunk_hashes".to_string(), json!(clean_hashes));
        }
    }
    Ok(Some(verdict))
}

#[allow(clippy::too_many_arguments)]
async fn llm_verify_tech_stacks(
    client: &reqwest::Client,
    cfg: &Value,
    messages: &[Value],
    project: &str,
    title: &str,
    topic: &str,
    judge_reason: &str,
    task_type: &str,
    current_tags: &[String],
) -> Result<Option<(Vec<String>, String)>, String> {
    let model = cfg
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("GLM-5.3-Flash-EXL3");
    let reasoning_effort = cfg
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .unwrap_or("low");
    let condensed = condense_messages_for_judge(messages, 0, 5000, project, "", title);
    let digest = format!(
        "TASK TYPE: {task_type} | PRIOR JUDGE TOPIC: {topic}\nPRIOR JUDGE SUMMARY: {judge_reason}\nHEURISTIC CANDIDATE TAGS: {}\n\n{condensed}",
        if current_tags.is_empty() {
            "(none)".to_string()
        } else {
            current_tags.join(", ")
        }
    );
    let mut payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 384,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": TECH_VERIFY_SYSTEM},
            {"role": "user", "content": digest},
        ],
    });
    if !reasoning_effort.is_empty() && reasoning_effort != "default" {
        if let Some(o) = payload.as_object_mut() {
            o.insert(
                "reasoning_effort".to_string(),
                Value::String(reasoning_effort.to_string()),
            );
        }
    }
    let data = llm_post_chat(client, cfg, &payload).await?;
    let reply = data
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let stripped = THINK_BLOCK_RE.replace_all(reply, "");
    let Some(m) = JSON_BLOCK_RE.find(&stripped) else {
        return Ok(None);
    };
    let Ok(obj) = serde_json::from_str::<Value>(m.as_str()) else {
        return Ok(None);
    };
    let raw_stacks = obj.get("tech_stacks").or_else(|| obj.get("tech_tags"));
    let Some(mut stacks) = normalize_llm_tech_list(raw_stacks) else {
        return Ok(None);
    };
    if task_type.trim().eq_ignore_ascii_case("non_coding") {
        stacks.clear();
    }
    let reason = truncate_chars(obj.get("reason").and_then(Value::as_str).unwrap_or(""), 300);
    Ok(Some((stacks, reason)))
}

// ---------------------------------------------------------------------------
// Utility Helpers (Query Parsing, Gzip Body Decoding, Constant-Time Auth)
// ---------------------------------------------------------------------------

fn json_resp(status: StatusCode, payload: Value) -> Response {
    let mut resp = (status, Json(payload)).into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    resp
}

fn err_resp<E: std::fmt::Display>(status: StatusCode, err: E) -> Response {
    json_resp(status, json!({"error": err.to_string()}))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn parse_bool_str(val: Option<&str>, default: bool) -> bool {
    match val {
        None => default,
        Some(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
    }
}

fn parse_bool_env(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => parse_bool_str(Some(&v), default),
        Err(_) => default,
    }
}

fn parse_bool_val(v: Option<&Value>, default: bool) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => parse_bool_str(Some(s), default),
        _ => default,
    }
}

fn has_cookie_flag(cookie_header: Option<&str>, cookie_name: &str) -> bool {
    let Some(hdr) = cookie_header else {
        return false;
    };
    for part in hdr.split(';') {
        if let Some((k, v)) = part.split_once('=') {
            if k.trim() == cookie_name && parse_bool_str(Some(v.trim()), false) {
                return true;
            }
        }
    }
    false
}

fn is_tls_request(headers: &HeaderMap, ext: Option<&IsTlsConnection>) -> bool {
    if matches!(ext, Some(IsTlsConnection(true))) {
        return true;
    }
    headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim().eq_ignore_ascii_case("https"))
        .unwrap_or(false)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_query_map(raw_query: Option<&str>) -> HashMap<String, Vec<String>> {
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    let Some(q) = raw_query else {
        return out;
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        out.entry(k).or_default().push(v);
    }
    out
}

fn first_q<'a>(qs: &'a HashMap<String, Vec<String>>, key: &str) -> Option<&'a str> {
    qs.get(key).and_then(|v| v.first()).map(String::as_str)
}

fn parse_json_body(
    headers: &HeaderMap,
    raw_body: Bytes,
    max_post_body_bytes: usize,
) -> Result<Value, Response> {
    if raw_body.is_empty() {
        return Ok(json!({}));
    }
    if raw_body.len() > max_post_body_bytes {
        return Err(json_resp(
            StatusCode::PAYLOAD_TOO_LARGE,
            json!({"error": format!("request payload exceeds {max_post_body_bytes} bytes")}),
        ));
    }

    let is_gzip = headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().eq_ignore_ascii_case("gzip"))
        .unwrap_or(false);

    let decoded_vec: Vec<u8>;
    let slice: &[u8] = if is_gzip {
        let max_uncompressed = max_post_body_bytes.saturating_mul(4);
        let mut decoder = GzDecoder::new(raw_body.as_ref());
        let mut out = Vec::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            match decoder.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() + n > max_uncompressed {
                        return Err(json_resp(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            json!({"error": format!("decompressed payload exceeds {max_uncompressed} bytes")}),
                        ));
                    }
                    out.extend_from_slice(&buf[..n]);
                }
                Err(err) => {
                    return Err(json_resp(
                        StatusCode::BAD_REQUEST,
                        json!({"error": format!("invalid gzip request body: {err}")}),
                    ));
                }
            }
        }
        decoded_vec = out;
        &decoded_vec
    } else {
        raw_body.as_ref()
    };

    match serde_json::from_slice::<Value>(slice) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": "invalid JSON body: JSON body must be an object"}),
        )),
        Err(err) => Err(json_resp(
            StatusCode::BAD_REQUEST,
            json!({"error": format!("invalid JSON body: {err}")}),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parsing_and_semver_match_python() {
        let qs = parse_query_map(Some(
            "agent=claude-code&task_types=bugfix,feature&tech_tags=rust&tech_tags=swift&min_score=4&q=hello+world%21",
        ));
        let filters = query_to_session_filters(&qs);
        assert_eq!(filters.agent.as_deref(), Some("claude-code"));
        assert_eq!(filters.task_types, vec!["bugfix", "feature"]);
        assert_eq!(filters.tech_tags, vec!["rust", "swift"]);
        assert_eq!(filters.min_score, Some(4));
        assert_eq!(filters.q.as_deref(), Some("hello world!"));

        assert!(parse_semver_tuple("1.11.0") > parse_semver_tuple("1.10.2"));
        assert_eq!(parse_semver_tuple("v2.3.4-beta"), (2, 3, 4));
    }

    #[test]
    fn gzip_json_body_and_constant_time_auth_work() {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(br#"{"sessions": [], "device_id": "mac-1"}"#)
            .unwrap();
        let gz = enc.finish().unwrap();

        let mut hdrs = HeaderMap::new();
        hdrs.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        let parsed = parse_json_body(&hdrs, Bytes::from(gz), 1024 * 1024).unwrap();
        assert_eq!(parsed["device_id"], "mac-1");

        assert!(constant_time_eq(b"Bearer secret123", b"Bearer secret123"));
        assert!(!constant_time_eq(b"Bearer secret123", b"Bearer secret124"));
        assert!(!constant_time_eq(b"short", b"longer"));
    }

    #[tokio::test]
    async fn router_serves_dashboard_etag_tls_proxy_and_auth_routes() {
        use axum::body::to_bytes;
        use tower::ServiceExt;

        let tmp = std::env::temp_dir().join(format!("atc_web_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let app_dir = tmp.join("src");
        let certs_dir = tmp.join("certs");
        let exports_dir = tmp.join("exports");
        fs::create_dir_all(&app_dir).unwrap();
        fs::create_dir_all(&exports_dir).unwrap();
        fs::write(app_dir.join("dashboard.html"), "<html><body>ATC Dashboard</body></html>").unwrap();
        fs::write(app_dir.join("favicon.svg"), "<svg></svg>").unwrap();
        fs::write(
            app_dir.join("changelog.json"),
            r#"{"version":"1.99.0","released_at":"2026-12-24","releases":[]}"#,
        )
        .unwrap();

        let tls_state = ensure_tls_certs(&certs_dir);
        let store = PostgresTraceStore::new("postgresql://unused:unused@127.0.0.1:1/unused")
            .expect("lazy pool");
        let mut state = AppState::new(
            store,
            tls_state,
            ProxyConfig::default(),
            app_dir,
            exports_dir,
            8430,
        );
        state.ingest_token = "tok-test-999".to_string();
        let router = build_router(Arc::new(state));

        // 1. GET / returns dashboard HTML + ETag, and If-None-Match returns 304
        let resp = router
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let etag = resp
            .headers()
            .get(header::ETAG)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        let resp_304 = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/")
                    .header(header::IF_NONE_MATCH, &etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

        // 2. Favicon SVG
        let fav = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/favicon.svg")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fav.status(), StatusCode::OK);

        // 3. Proxy status & disabled 503
        let pstat = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/proxy/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pstat.status(), StatusCode::OK);
        let pbytes = to_bytes(pstat.into_body(), 1024 * 1024).await.unwrap();
        let pjson: Value = serde_json::from_slice(&pbytes).unwrap();
        assert_eq!(pjson["enabled"], false);

        let p503 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/proxy/v1/chat/completions")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(p503.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 4. TLS CA & Apple mobileconfig download
        let mc = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tls/ca.mobileconfig")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mc.status(), StatusCode::OK);
        let mc_bytes = to_bytes(mc.into_body(), 1024 * 1024).await.unwrap();
        assert!(String::from_utf8_lossy(&mc_bytes).contains("com.apple.security.root"));

        // 5. Ingest auth rejects bad token with 401
        let unauth = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/ingest")
                    .header(header::AUTHORIZATION, "Bearer wrong")
                    .body(Body::from(r#"{"sessions":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 6. External dataset routes smoke tests (validation, job registry, 400/404/202)
        let ext_imports = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/external/imports")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_imports.status(), StatusCode::OK);
        let imp_bytes = to_bytes(ext_imports.into_body(), 1024 * 1024).await.unwrap();
        let imp_json: Value = serde_json::from_slice(&imp_bytes).unwrap();
        assert_eq!(imp_json["jobs"], json!([]));

        let ext_job_404 = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/external/import/nonexistent-job-id")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_job_404.status(), StatusCode::NOT_FOUND);

        let ext_imp_400 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/external/import")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_imp_400.status(), StatusCode::BAD_REQUEST);

        let ext_imp_202 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/external/import")
                    .body(Body::from(r#"{"source":"/nonexistent/path.parquet"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_imp_202.status(), StatusCode::ACCEPTED);
        let imp202_bytes = to_bytes(ext_imp_202.into_body(), 1024 * 1024).await.unwrap();
        let imp202_json: Value = serde_json::from_slice(&imp202_bytes).unwrap();
        assert_eq!(imp202_json["ok"], true);
        let jid = imp202_json["job_id"].as_str().unwrap().to_string();

        let ext_job_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/external/import/{jid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_job_ok.status(), StatusCode::OK);

        let ext_recs_400 = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/external/records")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_recs_400.status(), StatusCode::BAD_REQUEST);

        let ext_rec_400 = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/external/record")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_rec_400.status(), StatusCode::BAD_REQUEST);

        let ext_del_400 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/external/datasets")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_del_400.status(), StatusCode::BAD_REQUEST);

        let ext_exp_400 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/external/export")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ext_exp_400.status(), StatusCode::BAD_REQUEST);

        let _ = fs::remove_dir_all(&tmp);
    }
}
