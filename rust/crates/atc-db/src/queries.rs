//! Production async PostgreSQL 16 JSONB repository (`PostgresTraceStore`).
//!
//! 100% schema & behavioral parity with `src/db.py`.

use crate::backup;
use crate::error::{DbError, DbResult};
use crate::pii_scrub::{apply_llm_pii_replacements, scrub_strings_with_replacements};
use crate::schema::{
    self, default_llm_config, filter_tech_tag_synonyms, is_legacy_judge_prompt, mask_llm_config,
    merge_pinned_and_hidden_tech_tags, normalize_llm_tech_list, normalize_llm_tech_slice,
    normalize_tech_tag, BACKFILL_ADVISORY_LOCK_ID, JUDGE_SYSTEM, KNOWN_AUTO_TECH_TAGS,
    LOCAL_STUDENT_MODEL_PATTERNS, TECH_TAGS_ALGO_VERSION, TECH_VERIFY_VERSION,
};
use crate::types::{
    parse_opt_timestamptz, row_to_json, row_to_json_map, HeartbeatUpdate, IngestSourceInfo,
    ParamBuilder, SessionFilters, SessionWatermark,
};
use atc_core::curation::detect_trajectory_signals;
use atc_core::parsers::NormalizedSession;
use atc_core::pricing::{estimate_session_cost, CostRequest};
use atc_core::privacy::SessionPrivacyFirewall;
use atc_core::tech_tags::detect_tech_tags;
use chrono::{DateTime, Utc};
use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Instant;
use tokio_postgres::{NoTls, Transaction};

static PG_RE_ESCAPE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([.\\+*?\[\]^$(){}=!<>|:-])").expect("pg re escape"));

#[derive(Debug, Clone, PartialEq, Eq)]
struct StatsWatermark {
    cnt: i64,
    ing: Option<DateTime<Utc>>,
    upd: Option<DateTime<Utc>>,
    jud: Option<DateTime<Utc>>,
    llm: i64,
    app: i64,
    quar: i64,
    del: i64,
    sc: i64,
    tok: i64,
    tags: i64,
    exclude_local_models: bool,
    include_subagents: bool,
}

#[derive(Debug, Default)]
struct StatsCacheEntry {
    sig: Option<StatsWatermark>,
    fetched_at: Option<Instant>,
    rollups: Option<Map<String, Value>>,
}

/// Thread-safe async PostgreSQL 16 JSONB repository backed by `deadpool-postgres`.
#[derive(Clone)]
pub struct PostgresTraceStore {
    database_url: String,
    pool: Pool,
    stats_cache: Arc<RwLock<StatsCacheEntry>>,
}

impl PostgresTraceStore {
    /// Construct a new pooled store for the given PostgreSQL connection URL.
    pub fn new(database_url: &str) -> DbResult<Self> {
        let trimmed = database_url.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidConfig(
                "DATABASE_URL must not be empty".to_string(),
            ));
        }
        let pg_cfg = tokio_postgres::Config::from_str(trimmed)
            .map_err(|e| DbError::InvalidConfig(format!("Invalid PostgreSQL URL: {e}")))?;

        let max_sz: usize = env::var("PG_POOL_MAX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(12)
            .max(2);

        let mgr_cfg = ManagerConfig {
            recycling_method: RecyclingMethod::Fast,
        };
        let mgr = Manager::from_config(pg_cfg, NoTls, mgr_cfg);
        let pool = Pool::builder(mgr)
            .max_size(max_sz)
            .runtime(Runtime::Tokio1)
            .build()?;

        Ok(Self {
            database_url: trimmed.to_string(),
            pool,
            stats_cache: Arc::new(RwLock::new(StatsCacheEntry::default())),
        })
    }

    /// Construct a new pooled store reading `DATABASE_URL` from the process environment.
    pub fn from_env() -> DbResult<Self> {
        let url = env::var("DATABASE_URL")
            .map_err(|_| DbError::InvalidConfig("DATABASE_URL is not set".to_string()))?;
        Self::new(&url)
    }

    /// Expose the underlying connection pool (used by `backup.rs` and LISTEN/NOTIFY callers).
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Expose the configured connection URL.
    pub fn database_url(&self) -> &str {
        &self.database_url
    }

    /// Invalidate the in-memory watermark-cached dashboard rollup cache.
    pub fn invalidate_stats_cache(&self) {
        if let Ok(mut guard) = self.stats_cache.write() {
            guard.sig = None;
            guard.fetched_at = None;
            guard.rollups = None;
        }
    }

    /// Idempotently initialize all 5 PostgreSQL tables, indexes, and default `worker_config` keys.
    pub async fn init_schema(&self, default_interval_sec: i32) -> DbResult<()> {
        schema::init_schema(&self.pool, default_interval_sec).await
    }

    // =========================================================================
    // Configuration (`worker_config`) & Wake Notifications
    // =========================================================================

    pub async fn get_llm_config(&self, mask_secret: bool) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let cfg = self.get_llm_config_on_client(&client, mask_secret).await?;
        Ok(Value::Object(cfg))
    }

    async fn get_llm_config_on_client(
        &self,
        client: &deadpool_postgres::Client,
        mask_secret: bool,
    ) -> DbResult<Map<String, Value>> {
        let mut cfg = default_llm_config();
        let row = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'llm_config'",
                &[],
            )
            .await?;
        if let Some(r) = row {
            if let Some(obj) = r
                .try_get::<_, Option<Value>>("value")
                .ok()
                .flatten()
                .and_then(|v| v.as_object().cloned())
            {
                for (k, v) in obj {
                    cfg.insert(k, v);
                }
            }
        }
        let raw_sp = cfg
            .get("system_prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if raw_sp.is_empty() || is_legacy_judge_prompt(&raw_sp) {
            cfg.insert(
                "system_prompt".to_string(),
                Value::String(JUDGE_SYSTEM.to_string()),
            );
        }
        Ok(if mask_secret {
            mask_llm_config(&cfg)
        } else {
            cfg
        })
    }

    pub async fn set_llm_config(&self, patch: &Value) -> DbResult<Value> {
        let patch_obj = patch.as_object().cloned().unwrap_or_default();
        let client = self.pool.get().await?;
        let mut cur = self.get_llm_config_on_client(&client, false).await?;

        for k in [
            "enabled",
            "base_url",
            "model",
            "reasoning_effort",
            "max_input_chars",
            "max_pii_chunks",
            "concurrency",
            "batch_size",
            "enable_pii_audit",
            "auto_scrub_pii",
            "quarantine_on_llm_pii",
            "rejudge_outdated_models",
            "include_subagents",
        ] {
            if let Some(v) = patch_obj.get(k) {
                if !v.is_null() {
                    cur.insert(k.to_string(), v.clone());
                }
            }
        }

        if patch_obj
            .get("clear_api_key")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            cur.insert("api_key".to_string(), Value::String(String::new()));
        } else if let Some(new_key) = patch_obj.get("api_key").and_then(Value::as_str) {
            let trimmed = new_key.trim();
            if !trimmed.is_empty() {
                cur.insert("api_key".to_string(), Value::String(trimmed.to_string()));
            }
        }

        let enabled = json_as_bool(cur.get("enabled"), true);
        let base_url = cur
            .get("base_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_string();
        let model = cur
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let reasoning_effort = cur
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("low")
            .to_string();
        let max_input_chars = json_as_i64(cur.get("max_input_chars"), 24000).clamp(2000, 400000);
        let raw_mpc = json_as_i64(cur.get("max_pii_chunks"), 128);
        let max_pii_chunks = if raw_mpc <= 0 {
            0
        } else {
            raw_mpc.min(5000)
        };
        let concurrency = json_as_i64(cur.get("concurrency"), 2).clamp(1, 8);
        let batch_size = json_as_i64(cur.get("batch_size"), 25).clamp(1, 500);
        let enable_pii_audit = json_as_bool(cur.get("enable_pii_audit"), true);
        let auto_scrub_pii = json_as_bool(cur.get("auto_scrub_pii"), true);
        let quarantine_on_llm_pii = json_as_bool(cur.get("quarantine_on_llm_pii"), true);
        let rejudge_outdated_models = json_as_bool(cur.get("rejudge_outdated_models"), false);
        let include_subagents = json_as_bool(cur.get("include_subagents"), false);

        let system_prompt = if patch_obj
            .get("reset_system_prompt")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            JUDGE_SYSTEM.to_string()
        } else if let Some(sp_val) = patch_obj.get("system_prompt") {
            let raw_sp = sp_val.as_str().unwrap_or("").trim();
            if raw_sp.is_empty() {
                JUDGE_SYSTEM.to_string()
            } else {
                raw_sp.chars().take(16000).collect()
            }
        } else {
            let existing_sp = cur
                .get("system_prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if existing_sp.is_empty() {
                JUDGE_SYSTEM.to_string()
            } else {
                existing_sp.to_string()
            }
        };

        cur.insert("enabled".to_string(), Value::Bool(enabled));
        cur.insert("base_url".to_string(), Value::String(base_url));
        cur.insert("model".to_string(), Value::String(model));
        cur.insert(
            "reasoning_effort".to_string(),
            Value::String(reasoning_effort),
        );
        cur.insert("max_input_chars".to_string(), json!(max_input_chars));
        cur.insert("max_pii_chunks".to_string(), json!(max_pii_chunks));
        cur.insert("concurrency".to_string(), json!(concurrency));
        cur.insert("batch_size".to_string(), json!(batch_size));
        cur.insert("enable_pii_audit".to_string(), Value::Bool(enable_pii_audit));
        cur.insert("auto_scrub_pii".to_string(), Value::Bool(auto_scrub_pii));
        cur.insert(
            "quarantine_on_llm_pii".to_string(),
            Value::Bool(quarantine_on_llm_pii),
        );
        cur.insert(
            "rejudge_outdated_models".to_string(),
            Value::Bool(rejudge_outdated_models),
        );
        cur.insert(
            "include_subagents".to_string(),
            Value::Bool(include_subagents),
        );
        cur.insert("system_prompt".to_string(), Value::String(system_prompt));

        let val = Value::Object(cur.clone());
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('llm_config', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[&val],
            )
            .await?;
        let _ = client
            .execute("SELECT pg_notify('trace_scan_wake', 'config_updated')", &[])
            .await;

        Ok(Value::Object(mask_llm_config(&cur)))
    }

    pub async fn get_scan_interval(&self, fallback: i32) -> DbResult<i32> {
        let client = self.pool.get().await?;
        self.get_scan_interval_on_client(&client, fallback).await
    }

    async fn get_scan_interval_on_client(
        &self,
        client: &deadpool_postgres::Client,
        fallback: i32,
    ) -> DbResult<i32> {
        let row = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'scan_interval_sec'",
                &[],
            )
            .await?;
        if let Some(r) = row {
            if let Some(v) = r
                .try_get::<_, Option<Value>>("value")
                .ok()
                .flatten()
                .and_then(|v| v.as_i64())
            {
                if v >= 60 {
                    return Ok(v as i32);
                }
            }
        }
        Ok(fallback)
    }

    pub async fn set_scan_interval(&self, interval_sec: i32) -> DbResult<i32> {
        let clamped = interval_sec.clamp(60, 86400 * 7);
        let client = self.pool.get().await?;
        let val = json!(clamped);
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('scan_interval_sec', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[&val],
            )
            .await?;
        let _ = client
            .execute("SELECT pg_notify('trace_scan_wake', 'config_updated')", &[])
            .await;
        Ok(clamped)
    }

    pub async fn get_seen_version(&self) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'ui_seen_version'",
                &[],
            )
            .await?;
        let obj = row
            .and_then(|r| r.try_get::<_, Option<Value>>("value").ok().flatten())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        Ok(json!({
            "seen_version": obj.get("version").and_then(Value::as_str).unwrap_or(""),
            "seen_remote_version": obj.get("remote_version").and_then(Value::as_str).unwrap_or(""),
        }))
    }

    pub async fn set_seen_version(&self, version: &str, remote_version: &str) -> DbResult<Value> {
        let clean_v: String = version.trim().chars().take(32).collect();
        let clean_r: String = remote_version.trim().chars().take(32).collect();
        let client = self.pool.get().await?;
        let prev = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'ui_seen_version'",
                &[],
            )
            .await?
            .and_then(|r| r.try_get::<_, Option<Value>>("value").ok().flatten())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();

        let merged_v = if !clean_v.is_empty() {
            clean_v
        } else {
            prev.get("version")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let merged_r = if !clean_r.is_empty() {
            clean_r
        } else {
            prev.get("remote_version")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let merged = json!({
            "version": merged_v,
            "remote_version": merged_r,
        });
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('ui_seen_version', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[&merged],
            )
            .await?;
        Ok(json!({
            "seen_version": merged["version"],
            "seen_remote_version": merged["remote_version"],
        }))
    }

    pub async fn get_ssl_prompt_state(&self) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'ui_ssl_prompt'",
                &[],
            )
            .await?;
        let obj = row
            .and_then(|r| r.try_get::<_, Option<Value>>("value").ok().flatten())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        Ok(json!({
            "rejected": obj.get("rejected").and_then(Value::as_bool).unwrap_or(false),
            "updated_at": obj.get("updated_at").and_then(Value::as_str).unwrap_or(""),
        }))
    }

    pub async fn set_ssl_prompt_state(&self, rejected: bool) -> DbResult<Value> {
        let payload = json!({
            "rejected": rejected,
            "updated_at": Utc::now().to_rfc3339(),
        });
        let client = self.pool.get().await?;
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('ui_ssl_prompt', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[&payload],
            )
            .await?;
        Ok(payload)
    }

    pub async fn get_pricing_overrides(&self) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt(
                "SELECT value FROM worker_config WHERE key = 'pricing_overrides'",
                &[],
            )
            .await?;
        Ok(row
            .and_then(|r| r.try_get::<_, Option<Value>>("value").ok().flatten())
            .unwrap_or_else(|| json!({})))
    }

    pub async fn set_pricing_overrides(&self, overrides: &Value) -> DbResult<Value> {
        let client = self.pool.get().await?;
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('pricing_overrides', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[overrides],
            )
            .await?;
        Ok(overrides.clone())
    }

    /// Unified worker config getter returning all keys from `worker_config` plus normalized
    /// flat aliases (`scan_interval_sec`, `llm_enabled`, `llm_base_url`, `llm_api_key`,
    /// `llm_model`, `llm_judge_system_prompt`, `llm_config`, `pricing_overrides`, `seen_version`).
    pub async fn get_worker_config(&self) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let scan_interval = self.get_scan_interval_on_client(&client, 3600).await?;
        let llm_cfg = self.get_llm_config_on_client(&client, false).await?;
        let rows = client
            .query("SELECT key, value FROM worker_config", &[])
            .await?;
        let mut raw_map = Map::new();
        for r in rows {
            let k: String = r.get("key");
            let v: Value = r.get("value");
            raw_map.insert(k, v);
        }
        let pricing_overrides = raw_map
            .get("pricing_overrides")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let ui_seen = raw_map
            .get("ui_seen_version")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let seen_version = ui_seen
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let seen_remote_version = ui_seen
            .get("remote_version")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        Ok(json!({
            "scan_interval_sec": scan_interval,
            "llm_enabled": llm_cfg.get("enabled").cloned().unwrap_or(Value::Bool(true)),
            "llm_base_url": llm_cfg.get("base_url").cloned().unwrap_or(Value::String(String::new())),
            "llm_api_key": llm_cfg.get("api_key").cloned().unwrap_or(Value::String(String::new())),
            "llm_model": llm_cfg.get("model").cloned().unwrap_or(Value::String(String::new())),
            "llm_judge_system_prompt": llm_cfg.get("system_prompt").cloned().unwrap_or(Value::String(JUDGE_SYSTEM.to_string())),
            "llm_config": Value::Object(llm_cfg),
            "pricing_overrides": pricing_overrides,
            "seen_version": seen_version,
            "seen_remote_version": seen_remote_version,
            "raw": Value::Object(raw_map),
        }))
    }

    /// Unified worker config patcher supporting both structured `llm_config` and flat keys
    /// (`scan_interval_sec`, `llm_enabled`, `llm_base_url`, `llm_api_key`, `llm_model`,
    /// `llm_judge_system_prompt`, `pricing_overrides`, `seen_version`, `seen_remote_version`).
    pub async fn save_worker_config(&self, patch: &Value) -> DbResult<Value> {
        if let Some(obj) = patch.as_object() {
            if let Some(iv) = obj.get("scan_interval_sec").and_then(Value::as_i64) {
                self.set_scan_interval(iv as i32).await?;
            }
            if let Some(po) = obj.get("pricing_overrides") {
                self.set_pricing_overrides(po).await?;
            }
            if obj.contains_key("seen_version") || obj.contains_key("seen_remote_version") {
                let sv = obj
                    .get("seen_version")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let srv = obj
                    .get("seen_remote_version")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                self.set_seen_version(sv, srv).await?;
            }

            let mut llm_patch = obj
                .get("llm_config")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if let Some(v) = obj.get("llm_enabled") {
                llm_patch.insert("enabled".to_string(), v.clone());
            }
            if let Some(v) = obj.get("llm_base_url") {
                llm_patch.insert("base_url".to_string(), v.clone());
            }
            if let Some(v) = obj.get("llm_api_key") {
                llm_patch.insert("api_key".to_string(), v.clone());
            }
            if let Some(v) = obj.get("llm_model") {
                llm_patch.insert("model".to_string(), v.clone());
            }
            if let Some(v) = obj.get("llm_judge_system_prompt") {
                llm_patch.insert("system_prompt".to_string(), v.clone());
            }
            if !llm_patch.is_empty() {
                self.set_llm_config(&Value::Object(llm_patch)).await?;
            }
        }
        self.get_worker_config().await
    }

    pub async fn notify_wake(&self, reason: &str) -> DbResult<()> {
        let client = self.pool.get().await?;
        client
            .execute("SELECT pg_notify('trace_scan_wake', $1)", &[&reason])
            .await?;
        Ok(())
    }

    // =========================================================================
    // Ingestion & Worker Methods
    // =========================================================================

    /// Load source tracking signatures (`source_key`, `mtime_ns`, `size_bytes`, `status`)
    /// from `ingest_sources` (filtered by `agent` when provided).
    pub async fn get_active_ingest_sources(
        &self,
        agent: Option<&str>,
    ) -> DbResult<HashMap<String, IngestSourceInfo>> {
        let client = self.pool.get().await?;
        let rows = match agent {
            Some(ag) if !ag.is_empty() => {
                client
                    .query(
                        "SELECT source_key, mtime_ns, size_bytes, status \
                         FROM ingest_sources WHERE agent = $1",
                        &[&ag],
                    )
                    .await?
            }
            _ => {
                client
                    .query(
                        "SELECT source_key, mtime_ns, size_bytes, status FROM ingest_sources",
                        &[],
                    )
                    .await?
            }
        };

        let mut out = HashMap::with_capacity(rows.len());
        for r in rows {
            let source_key: String = r.get("source_key");
            let info = IngestSourceInfo {
                source_key: source_key.clone(),
                mtime_ns: r.get("mtime_ns"),
                size_bytes: r.get("size_bytes"),
                status: r.get("status"),
            };
            out.insert(source_key, info);
        }
        Ok(out)
    }

    /// Alias matching `src/db.py::load_source_signatures`.
    pub async fn load_source_signatures(
        &self,
        agent: Option<&str>,
    ) -> DbResult<HashMap<String, IngestSourceInfo>> {
        self.get_active_ingest_sources(agent).await
    }

    /// Return `{session_id: SessionWatermark}` for incremental SQLite/file ingestion.
    pub async fn load_session_watermarks(
        &self,
        agent: &str,
    ) -> DbResult<HashMap<String, SessionWatermark>> {
        let client = self.pool.get().await?;
        let rows = client
            .query(
                "SELECT id, updated_at, message_count FROM sessions WHERE agent = $1",
                &[&agent],
            )
            .await?;
        let mut out = HashMap::with_capacity(rows.len());
        for r in rows {
            let id: String = r.get("id");
            let upd: Option<DateTime<Utc>> = r.get("updated_at");
            let msg_cnt: i32 = r.get("message_count");
            out.insert(
                id,
                SessionWatermark {
                    updated_at: upd.map(|t| t.to_rfc3339()),
                    message_count: msg_cnt,
                },
            );
        }
        Ok(out)
    }

    /// Atomically upsert extracted sessions for a source file with per-session `SAVEPOINT` isolation,
    /// mid-stream growth capture, pinned/hidden tech-tag preservation, and monotonic anti-truncation
    /// protection. Exact SQL parity with `src/db.py::upsert_source_and_sessions`.
    pub async fn upsert_ingest_source_and_sessions(
        &self,
        agent: &str,
        source_key: &str,
        mtime_ns: i64,
        size_bytes: i64,
        sessions: &[NormalizedSession],
        error: Option<&str>,
    ) -> DbResult<usize> {
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let upserted = self
            .upsert_source_and_sessions_on_tx(
                &tx, agent, source_key, mtime_ns, size_bytes, sessions, error,
            )
            .await?;
        tx.commit().await?;
        if size_bytes >= 8 * 1024 * 1024 {
            let _ = deadpool_postgres::Object::take(client);
        }
        if upserted > 0 {
            self.invalidate_stats_cache();
        }
        Ok(upserted)
    }

    /// Convenience single-session upsert matching `store.upsert_session(...)` in `src/server.py`.
    pub async fn upsert_session(
        &self,
        session: &NormalizedSession,
        source_key: &str,
        mtime_ns: i64,
        size_bytes: i64,
    ) -> DbResult<usize> {
        self.upsert_ingest_source_and_sessions(
            &session.agent,
            source_key,
            mtime_ns,
            size_bytes,
            std::slice::from_ref(session),
            None,
        )
        .await
    }

    /// Persist a live-captured proxy session (`/proxy/v1/*`).
    pub async fn upsert_proxy_session(&self, session: &NormalizedSession) -> DbResult<usize> {
        let now_ns = Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let size_bytes = serde_json::to_string(&session.messages)
            .map(|s| s.len() as i64)
            .unwrap_or(1)
            .max(1);
        self.upsert_session(session, &session.source_key, now_ns, size_bytes)
            .await
    }

    /// Upsert a batch of external/remote `/api/ingest` or `/api/ingest/atif` sessions inside ONE
    /// PostgreSQL connection & transaction (matches `upsert_remote_sessions_batch`).
    pub async fn upsert_external_sessions(
        &self,
        items: &[(String, String, i64, i64, NormalizedSession)],
    ) -> DbResult<usize> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let mut total = 0usize;
        for (source_key, agent, mtime_ns, size_bytes, norm) in items {
            total += self
                .upsert_source_and_sessions_on_tx(
                    &tx,
                    agent,
                    source_key,
                    *mtime_ns,
                    *size_bytes,
                    std::slice::from_ref(norm),
                    None,
                )
                .await?;
        }
        tx.commit().await?;
        if total > 0 {
            self.invalidate_stats_cache();
        }
        Ok(total)
    }

    #[allow(clippy::too_many_arguments)]
    async fn upsert_source_and_sessions_on_tx(
        &self,
        tx: &Transaction<'_>,
        agent: &str,
        source_key: &str,
        mtime_ns: i64,
        size_bytes: i64,
        sessions: &[NormalizedSession],
        error: Option<&str>,
    ) -> DbResult<usize> {
        let mut upserted = 0usize;
        let mut first_err: Option<String> = error.map(str::to_string);

        const SESSION_UPSERT_SQL: &str = r#"
INSERT INTO sessions (
    id, agent, raw_session_id, parent_session_id, is_subagent,
    source_key, source_deleted, source_deleted_at,
    project, cwd, title, primary_model, models_used,
    started_at, updated_at, ingested_at,
    message_count, user_turn_count, assistant_turn_count,
    tool_call_count, tool_success_count, tool_error_count,
    has_thinking, has_verification, outcome, heuristic_score,
    privacy_quarantine, privacy_risk, judge,
    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
    estimated_sft_tokens, estimated_cost_usd, cache_savings_usd,
    tools_used, tool_definitions, tech_tags, signals, messages, metadata
) VALUES (
    $1, $2, $3, $4, $5,
    $6, FALSE, NULL,
    $7, $8, $9, $10, $11,
    $12, $13, NOW(),
    $14, $15, $16,
    $17, $18, $19,
    $20, $21, $22, $23,
    $24, $25, $26,
    $27, $28, $29, $30,
    $31, $32, $33,
    $34, $35, $36, $37, $38, $39
)
ON CONFLICT (id) DO UPDATE SET
    source_key = COALESCE(EXCLUDED.source_key, sessions.source_key),
    source_deleted = FALSE,
    source_deleted_at = NULL,
    parent_session_id = COALESCE(EXCLUDED.parent_session_id, sessions.parent_session_id),
    is_subagent = sessions.is_subagent OR EXCLUDED.is_subagent,
    project = CASE WHEN EXCLUDED.project <> '' AND (sessions.project = '' OR EXCLUDED.message_count > sessions.message_count) THEN EXCLUDED.project ELSE sessions.project END,
    cwd = CASE WHEN EXCLUDED.cwd <> '' AND (sessions.cwd = '' OR EXCLUDED.message_count > sessions.message_count) THEN EXCLUDED.cwd ELSE sessions.cwd END,
    title = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR sessions.title = '') AND EXCLUDED.title <> '' THEN EXCLUDED.title ELSE sessions.title END,
    primary_model = CASE WHEN EXCLUDED.primary_model <> 'unknown' THEN EXCLUDED.primary_model ELSE sessions.primary_model END,
    models_used = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR sessions.models_used = '[]'::jsonb OR sessions.primary_model = 'unknown') AND EXCLUDED.models_used <> '[]'::jsonb THEN EXCLUDED.models_used ELSE sessions.models_used END,
    updated_at = GREATEST(sessions.updated_at, EXCLUDED.updated_at),
    ingested_at = NOW(),
    messages = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)))) THEN EXCLUDED.messages ELSE sessions.messages END,
    tool_definitions = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_definitions ELSE sessions.tool_definitions END,
    tools_used = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tools_used ELSE sessions.tools_used END,
    tech_tags = CASE
        WHEN sessions.tech_tags IS NULL OR (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN
            COALESCE(
                (
                    SELECT jsonb_agg(DISTINCT t ORDER BY t)
                    FROM (
                        SELECT jsonb_array_elements_text(COALESCE(EXCLUDED.tech_tags, '[]'::jsonb)) AS t
                        UNION
                        SELECT jsonb_array_elements_text(
                            CASE
                                WHEN jsonb_typeof(sessions.metadata->'pinned_tech_tags') = 'array' THEN sessions.metadata->'pinned_tech_tags'
                                ELSE '[]'::jsonb
                            END
                        ) AS t
                    ) AS combined_tags
                    WHERE NOT (
                        (CASE
                            WHEN jsonb_typeof(sessions.metadata->'hidden_tech_tags') = 'array' THEN sessions.metadata->'hidden_tech_tags'
                            ELSE '[]'::jsonb
                        END) ? t
                    )
                ),
                '[]'::jsonb
            )
        ELSE sessions.tech_tags
    END,
    signals = CASE WHEN sessions.signals IS NULL OR (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.signals ELSE sessions.signals END,
    metadata = CASE
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)))) THEN
            EXCLUDED.metadata
            || CASE WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) THEN '{"judge_skipped": true}'::jsonb ELSE '{}'::jsonb END
            || CASE WHEN jsonb_typeof(sessions.metadata->'pinned_tech_tags') = 'array' THEN jsonb_build_object('pinned_tech_tags', sessions.metadata->'pinned_tech_tags') ELSE '{}'::jsonb END
            || CASE WHEN jsonb_typeof(sessions.metadata->'hidden_tech_tags') = 'array' THEN jsonb_build_object('hidden_tech_tags', sessions.metadata->'hidden_tech_tags') ELSE '{}'::jsonb END
            || CASE WHEN jsonb_typeof(sessions.metadata->'pii_clean_chunks') = 'object' THEN jsonb_build_object('pii_clean_chunks', sessions.metadata->'pii_clean_chunks') ELSE '{}'::jsonb END
        ELSE sessions.metadata
    END,
    message_count = GREATEST(sessions.message_count, EXCLUDED.message_count),
    user_turn_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.user_turn_count ELSE sessions.user_turn_count END,
    assistant_turn_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.assistant_turn_count ELSE sessions.assistant_turn_count END,
    tool_call_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_call_count ELSE sessions.tool_call_count END,
    tool_success_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_success_count ELSE sessions.tool_success_count END,
    tool_error_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_error_count ELSE sessions.tool_error_count END,
    has_thinking = sessions.has_thinking OR EXCLUDED.has_thinking,
    has_verification = CASE
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.has_verification
        ELSE sessions.has_verification OR EXCLUDED.has_verification
    END,
    outcome = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.outcome ELSE sessions.outcome END,
    heuristic_score = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.heuristic_score ELSE sessions.heuristic_score END,
    llm_score = CASE
        WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.llm_score
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
        ELSE sessions.llm_score
    END,
    judged_by_model = CASE
        WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.judged_by_model
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
        ELSE sessions.judged_by_model
    END,
    judged_at = CASE
        WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.judged_at
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
        ELSE sessions.judged_at
    END,
    llm_pii_clean = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL ELSE sessions.llm_pii_clean END,
    llm_pii_findings = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN '[]'::jsonb ELSE sessions.llm_pii_findings END,
    privacy_quarantine = CASE
        WHEN COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE) THEN TRUE
        WHEN sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE)) THEN TRUE
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.privacy_quarantine
        ELSE sessions.privacy_quarantine
    END,
    privacy_risk = CASE
        WHEN COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE) THEN 'quarantined'
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.privacy_risk
        ELSE sessions.privacy_risk
    END,
    judge = CASE
        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine)) THEN EXCLUDED.judge
        ELSE sessions.judge - 'pii_replacements'
    END,
    input_tokens = GREATEST(sessions.input_tokens, EXCLUDED.input_tokens),
    output_tokens = GREATEST(sessions.output_tokens, EXCLUDED.output_tokens),
    cache_read_tokens = GREATEST(sessions.cache_read_tokens, EXCLUDED.cache_read_tokens),
    cache_write_tokens = GREATEST(sessions.cache_write_tokens, EXCLUDED.cache_write_tokens),
    estimated_sft_tokens = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.estimated_sft_tokens ELSE sessions.estimated_sft_tokens END,
    estimated_cost_usd = CASE WHEN (sessions.estimated_cost_usd IS NULL OR EXCLUDED.estimated_cost_usd > COALESCE(sessions.estimated_cost_usd, 0) OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens OR EXCLUDED.input_tokens > sessions.input_tokens OR EXCLUDED.output_tokens > sessions.output_tokens OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown') OR EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.estimated_cost_usd ELSE sessions.estimated_cost_usd END,
    cache_savings_usd = CASE WHEN (sessions.cache_savings_usd IS NULL OR EXCLUDED.cache_savings_usd > COALESCE(sessions.cache_savings_usd, 0) OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens OR EXCLUDED.input_tokens > sessions.input_tokens OR EXCLUDED.output_tokens > sessions.output_tokens OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown') OR EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.cache_savings_usd ELSE sessions.cache_savings_usd END
WHERE (
    sessions.source_deleted = TRUE
    OR (sessions.source_key IS NULL AND EXCLUDED.source_key IS NOT NULL)
    OR EXCLUDED.message_count > sessions.message_count
    OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)
    OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (
        COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE)
        OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)
    ))
    OR (sessions.parent_session_id IS NULL AND EXCLUDED.parent_session_id IS NOT NULL)
    OR (NOT sessions.is_subagent AND EXCLUDED.is_subagent)
    OR (sessions.project = '' AND EXCLUDED.project <> '')
    OR (sessions.cwd = '' AND EXCLUDED.cwd <> '')
    OR (sessions.title = '' AND EXCLUDED.title <> '')
    OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown')
    OR (sessions.models_used = '[]'::jsonb AND EXCLUDED.models_used <> '[]'::jsonb)
    OR sessions.tech_tags IS NULL
    OR sessions.signals IS NULL
    OR (NOT sessions.has_thinking AND EXCLUDED.has_thinking)
    OR (NOT sessions.has_verification AND EXCLUDED.has_verification)
    OR EXCLUDED.input_tokens > sessions.input_tokens
    OR EXCLUDED.output_tokens > sessions.output_tokens
    OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens
    OR EXCLUDED.cache_write_tokens > sessions.cache_write_tokens
    OR sessions.estimated_cost_usd IS NULL
    OR EXCLUDED.estimated_cost_usd > COALESCE(sessions.estimated_cost_usd, 0)
    OR sessions.cache_savings_usd IS NULL
    OR EXCLUDED.cache_savings_usd > COALESCE(sessions.cache_savings_usd, 0)
    OR (sessions.judge ? 'pii_replacements')
    OR (EXCLUDED.updated_at IS NOT NULL AND (sessions.updated_at IS NULL OR EXCLUDED.updated_at > sessions.updated_at))
)
"#;

        let stmt = tx.prepare(SESSION_UPSERT_SQL).await?;

        for (idx, s) in sessions.iter().enumerate() {
            let sp_name = format!("sp_sess_{idx}");
            tx.execute(&format!("SAVEPOINT {sp_name}"), &[]).await?;

            let sig_list: Vec<String> = if !s.signals.is_empty() {
                s.signals.clone()
            } else {
                detect_trajectory_signals(&s.messages, None, None, None, None)
                    .get("flags")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let usage_bd = s.metadata.get("usage_breakdown");
            let cost_est = estimate_session_cost(&CostRequest {
                model_name: &s.primary_model,
                agent: &s.agent,
                input_tokens: s.input_tokens,
                output_tokens: s.output_tokens,
                cache_read_tokens: s.cache_read_tokens,
                cache_write_tokens: s.cache_write_tokens,
                assistant_turn_count: (s.assistant_turn_count as i64).max(1),
                usage_breakdown: usage_bd,
                overrides: None,
            });
            let est_cost_usd = cost_est.estimated_cost_usd;
            let cache_sav_usd = cost_est.cache_savings_usd;

            let models_used_val = Value::Array(
                s.models_used
                    .iter()
                    .map(|m| Value::String(m.clone()))
                    .collect(),
            );
            let started_at_dt = parse_opt_timestamptz(s.started_at.as_deref());
            let updated_at_dt = parse_opt_timestamptz(s.updated_at.as_deref());
            let message_count = s.message_count as i32;
            let user_turn_count = s.user_turn_count as i32;
            let assistant_turn_count = s.assistant_turn_count as i32;
            let tool_call_count = s.tool_call_count as i32;
            let tool_success_count = s.tool_success_count as i32;
            let tool_error_count = s.tool_error_count as i32;
            let heuristic_score = s.heuristic_score as i16;
            let estimated_sft_tokens = s.estimated_sft_tokens as i32;
            let tools_used_val = Value::Array(
                s.tools_used
                    .iter()
                    .map(|t| Value::String(t.clone()))
                    .collect(),
            );
            let tool_defs_val = Value::Array(s.tool_definitions.clone());
            let tech_tags_vec = match &s.tech_tags {
                Some(tags) => tags.clone(),
                None => detect_tech_tags(&s.messages, &s.project, &s.title, &s.cwd, ""),
            };
            let tech_tags_val = Value::Array(
                tech_tags_vec
                    .into_iter()
                    .map(Value::String)
                    .collect(),
            );
            let signals_val = Value::Array(sig_list.into_iter().map(Value::String).collect());
            let messages_val = Value::Array(s.messages.clone());
            let metadata_val = Value::Object(s.metadata.clone());
            let src_key_opt: Option<&str> = if s.source_key.is_empty() {
                Some(source_key)
            } else {
                Some(s.source_key.as_str())
            };

            let res = tx
                .execute(
                    &stmt,
                    &[
                        &s.id,
                        &s.agent,
                        &s.raw_session_id,
                        &s.parent_session_id,
                        &s.is_subagent,
                        &src_key_opt,
                        &s.project,
                        &s.cwd,
                        &s.title,
                        &s.primary_model,
                        &models_used_val,
                        &started_at_dt,
                        &updated_at_dt,
                        &message_count,
                        &user_turn_count,
                        &assistant_turn_count,
                        &tool_call_count,
                        &tool_success_count,
                        &tool_error_count,
                        &s.has_thinking,
                        &s.has_verification,
                        &s.outcome,
                        &heuristic_score,
                        &s.privacy_quarantine,
                        &s.privacy_risk,
                        &s.judge,
                        &s.input_tokens,
                        &s.output_tokens,
                        &s.cache_read_tokens,
                        &s.cache_write_tokens,
                        &estimated_sft_tokens,
                        &est_cost_usd,
                        &cache_sav_usd,
                        &tools_used_val,
                        &tool_defs_val,
                        &tech_tags_val,
                        &signals_val,
                        &messages_val,
                        &metadata_val,
                    ],
                )
                .await;

            match res {
                Ok(changed) => {
                    tx.execute(&format!("RELEASE SAVEPOINT {sp_name}"), &[])
                        .await?;
                    if changed > 0 {
                        upserted += 1;
                    }
                }
                Err(sess_exc) => {
                    tx.execute(&format!("ROLLBACK TO SAVEPOINT {sp_name}"), &[])
                        .await?;
                    tx.execute(&format!("RELEASE SAVEPOINT {sp_name}"), &[])
                        .await?;
                    if first_err.is_none() {
                        let msg: String = sess_exc.to_string().chars().take(300).collect();
                        first_err = Some(format!("{}: {msg}", s.id));
                    }
                }
            }
        }

        let parsed_session_count = sessions.len() as i32;
        let status = if first_err.is_some() && parsed_session_count == 0 {
            "error"
        } else {
            "active"
        };
        tx.execute(
            r#"
            INSERT INTO ingest_sources (
                source_key, agent, mtime_ns, size_bytes, session_count,
                status, first_seen_at, last_scanned_at, deleted_on_host_at, last_error
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, NOW(), NOW(), NULL, $7
            )
            ON CONFLICT (source_key) DO UPDATE SET
                mtime_ns = EXCLUDED.mtime_ns,
                size_bytes = EXCLUDED.size_bytes,
                session_count = EXCLUDED.session_count,
                status = EXCLUDED.status,
                last_scanned_at = NOW(),
                deleted_on_host_at = NULL,
                last_error = EXCLUDED.last_error
            "#,
            &[
                &source_key,
                &agent,
                &mtime_ns,
                &size_bytes,
                &parsed_session_count,
                &status,
                &first_err,
            ],
        )
        .await?;

        Ok(upserted)
    }

    /// Never-delete tombstone rule: when host files disappear, mark them rescued in Postgres.
    ///
    /// Empty-mount safety guard: if `seen_keys` is empty, refuses to tombstone active sources
    /// so an unmounted/offline host bind-mount never falsely marks the entire corpus deleted!
    pub async fn mark_missing_sources_deleted(
        &self,
        agent: &str,
        seen_keys: &HashSet<String>,
    ) -> DbResult<usize> {
        if seen_keys.is_empty() {
            return Ok(0);
        }
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let rows = tx
            .query(
                "SELECT source_key FROM ingest_sources \
                 WHERE agent = $1 AND status = 'active' AND source_key NOT LIKE 'remote:%'",
                &[&agent],
            )
            .await?;

        let missing: Vec<String> = rows
            .into_iter()
            .map(|r| r.get::<_, String>("source_key"))
            .filter(|k| !seen_keys.contains(k))
            .collect();

        if missing.is_empty() {
            tx.commit().await?;
            return Ok(0);
        }

        tx.execute(
            "UPDATE ingest_sources \
             SET status = 'deleted_on_host', \
                 deleted_on_host_at = COALESCE(deleted_on_host_at, NOW()), \
                 last_scanned_at = NOW() \
             WHERE source_key = ANY($1)",
            &[&missing],
        )
        .await?;
        tx.execute(
            "UPDATE sessions \
             SET source_deleted = TRUE, \
                 source_deleted_at = COALESCE(source_deleted_at, NOW()) \
             WHERE source_key = ANY($1)",
            &[&missing],
        )
        .await?;
        tx.commit().await?;
        self.invalidate_stats_cache();
        Ok(missing.len())
    }

    /// Upsert worker heartbeat telemetry row in `worker_heartbeats`.
    pub async fn upsert_worker_heartbeat(&self, update: &HeartbeatUpdate) -> DbResult<()> {
        let effective_items: Option<Value> = match &update.active_items {
            Some(items) => Some(Value::Array(items.clone())),
            None if update.mode == "idle" => Some(Value::Array(Vec::new())),
            None => None,
        };

        let client = self.pool.get().await?;
        client
            .execute(
                r#"
                INSERT INTO worker_heartbeats (
                    worker_id, started_at, last_heartbeat_at, scan_interval_sec, next_scan_at,
                    mode, current_agent, active_items, cycles_completed, files_ingested, sessions_upserted,
                    files_rescued, last_cycle_ms, last_error
                ) VALUES (
                    $1, NOW(), NOW(), $2, $3,
                    $4, $5, COALESCE($6, '[]'::jsonb), $7, $8, $9,
                    $10, COALESCE($11, 0), $12
                )
                ON CONFLICT (worker_id) DO UPDATE SET
                    last_heartbeat_at = NOW(),
                    scan_interval_sec = EXCLUDED.scan_interval_sec,
                    next_scan_at = COALESCE(EXCLUDED.next_scan_at, worker_heartbeats.next_scan_at),
                    mode = EXCLUDED.mode,
                    current_agent = EXCLUDED.current_agent,
                    active_items = COALESCE($6, worker_heartbeats.active_items),
                    cycles_completed = worker_heartbeats.cycles_completed + $7,
                    files_ingested = worker_heartbeats.files_ingested + $8,
                    sessions_upserted = worker_heartbeats.sessions_upserted + $9,
                    files_rescued = worker_heartbeats.files_rescued + $10,
                    last_cycle_ms = COALESCE($11, worker_heartbeats.last_cycle_ms),
                    last_error = $12
                "#,
                &[
                    &update.worker_id,
                    &update.scan_interval_sec,
                    &update.next_scan_at,
                    &update.mode,
                    &update.current_agent,
                    &effective_items,
                    &update.cycles_delta,
                    &update.files_ingested_delta,
                    &update.sessions_upserted_delta,
                    &update.files_rescued_delta,
                    &update.last_cycle_ms,
                    &update.last_error,
                ],
            )
            .await?;
        Ok(())
    }

    pub async fn get_worker_heartbeat(&self, worker_id: &str) -> DbResult<Option<Value>> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt(
                "SELECT * FROM worker_heartbeats WHERE worker_id = $1",
                &[&worker_id],
            )
            .await?;
        Ok(row.map(|r| row_to_json(&r)))
    }

    pub async fn check_worker_healthy(&self, max_age_sec: i32) -> DbResult<bool> {
        let client = self.pool.get().await?;
        let secs = f64::from(max_age_sec);
        let row = client
            .query_opt(
                "SELECT (last_heartbeat_at > NOW() - ($1 * INTERVAL '1 second')) AS ok \
                 FROM worker_heartbeats WHERE worker_id = 'primary'",
                &[&secs],
            )
            .await?;
        Ok(row
            .and_then(|r| r.try_get::<_, Option<bool>>("ok").ok().flatten())
            .unwrap_or(false))
    }

    // =========================================================================
    // LLM Judge, PII Scrubbing & Tech-Tag Verification Queue Methods
    // =========================================================================

    pub async fn fetch_unjudged_sessions(
        &self,
        limit: i64,
        target_model: &str,
        rejudge_outdated: bool,
        include_subagents: bool,
        settle_sec: i32,
        include_messages: bool,
    ) -> DbResult<Vec<Value>> {
        let mut clauses: Vec<String> = vec![
            "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))".to_string(),
        ];
        let mut pb = ParamBuilder::new();
        if !include_subagents {
            clauses.push("(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')".to_string());
        }
        if rejudge_outdated && !target_model.is_empty() {
            let p = pb.push(target_model.to_string());
            clauses.push(format!(
                "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM {p})"
            ));
        } else {
            clauses.push("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))".to_string());
        }
        if settle_sec > 0 {
            let p = pb.push(f64::from(settle_sec));
            clauses.push(format!(
                "(COALESCE(judged_by_model, '') IN ('pending_single_rejudge', 'pending_privacy_rescan') \
                 OR COALESCE(updated_at, started_at, ingested_at) <= NOW() - ({p} * INTERVAL '1 second'))"
            ));
        }
        let lim_p = pb.push(limit.max(1));
        let where_sql = clauses.join(" AND ");
        let msg_col = if include_messages { ", messages" } else { "" };

        let sql = format!(
            "SELECT id, agent, primary_model, project, cwd, title, message_count, \
                    judged_by_model, privacy_quarantine, is_subagent, tool_error_count{msg_col}, metadata \
             FROM sessions \
             WHERE {where_sql} \
             ORDER BY (COALESCE(judged_by_model, '') = 'pending_single_rejudge') DESC, \
                      (privacy_quarantine = FALSE) DESC, \
                      (COALESCE(estimated_sft_tokens, 0) <= 65536) DESC, \
                      (is_subagent = FALSE) DESC, \
                      (COALESCE(judged_by_model, '') = 'pending_privacy_rescan') DESC, \
                      COALESCE(estimated_sft_tokens, 0) ASC, \
                      COALESCE(started_at, ingested_at) DESC \
             LIMIT {lim_p}"
        );
        let client = self.pool.get().await?;
        let params = pb.as_params();
        let rows = client.query(&sql, &params).await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    pub async fn count_unjudged_sessions(
        &self,
        target_model: &str,
        rejudge_outdated: bool,
        include_subagents: bool,
        settle_sec: i32,
    ) -> DbResult<i64> {
        let mut clauses: Vec<String> = vec![
            "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))".to_string(),
        ];
        let mut pb = ParamBuilder::new();
        if !include_subagents {
            clauses.push("(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')".to_string());
        }
        if rejudge_outdated && !target_model.is_empty() {
            let p = pb.push(target_model.to_string());
            clauses.push(format!(
                "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM {p})"
            ));
        } else {
            clauses.push("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))".to_string());
        }
        if settle_sec > 0 {
            let p = pb.push(f64::from(settle_sec));
            clauses.push(format!(
                "(COALESCE(judged_by_model, '') IN ('pending_single_rejudge', 'pending_privacy_rescan') \
                 OR COALESCE(updated_at, started_at, ingested_at) <= NOW() - ({p} * INTERVAL '1 second'))"
            ));
        }
        let sql = format!("SELECT COUNT(*) AS c FROM sessions WHERE {}", clauses.join(" AND "));
        let client = self.pool.get().await?;
        let params = pb.as_params();
        let row = client.query_one(&sql, &params).await?;
        Ok(row.get("c"))
    }

    /// Alias matching `src/db.py::count_pending_llm_sessions`.
    pub async fn count_pending_llm_sessions(
        &self,
        target_model: &str,
        rejudge_outdated: bool,
        include_subagents: bool,
        settle_sec: i32,
    ) -> DbResult<i64> {
        self.count_unjudged_sessions(target_model, rejudge_outdated, include_subagents, settle_sec)
            .await
    }

    pub async fn fetch_quarantined_sessions(
        &self,
        limit: i64,
        include_messages: bool,
    ) -> DbResult<Vec<Value>> {
        let msg_col = if include_messages { ", messages" } else { "" };
        let sql = format!(
            "SELECT id, agent, primary_model, project, title, message_count, assistant_turn_count, \
                    tool_error_count, llm_score, task_type, llm_pii_clean, llm_pii_findings{msg_col}, metadata \
             FROM sessions \
             WHERE privacy_quarantine = TRUE AND privacy_approved = FALSE \
             ORDER BY effective_score DESC, COALESCE(started_at, ingested_at) DESC \
             LIMIT $1"
        );
        let client = self.pool.get().await?;
        let lim = limit.max(1);
        let rows = client.query(&sql, &[&lim]).await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    pub async fn promote_quarantined_to_scrubbed(&self, session_id: &str) -> DbResult<()> {
        let client = self.pool.get().await?;
        client
            .execute(
                "UPDATE sessions \
                 SET privacy_quarantine = FALSE, privacy_risk = 'scrubbed' \
                 WHERE id = $1",
                &[&session_id],
            )
            .await?;
        self.invalidate_stats_cache();
        Ok(())
    }

    pub async fn fetch_sessions_needing_tech_verify(
        &self,
        limit: i64,
        include_subagents: bool,
        include_messages: bool,
    ) -> DbResult<Vec<Value>> {
        let mut clauses = vec![
            "COALESCE((metadata->>'tech_tags_verified_version')::int, 0) < $1".to_string(),
            "COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE".to_string(),
            "COALESCE(judged_by_model, '') <> 'skipped_by_user'".to_string(),
        ];
        if !include_subagents {
            clauses.push("is_subagent = FALSE".to_string());
        }
        let msg_col = if include_messages { ", messages" } else { "" };
        let sql = format!(
            "SELECT id, agent, primary_model, project, cwd, title, task_type, message_count, \
                    COALESCE(judge->>'topic', '') AS topic, \
                    COALESCE(judge->>'reason', '') AS judge_reason, \
                    COALESCE(tech_tags, '[]'::jsonb) AS tech_tags{msg_col}, metadata \
             FROM sessions \
             WHERE {} \
             ORDER BY (privacy_quarantine = FALSE) DESC, \
                      (effective_score >= 4) DESC, \
                      (is_subagent = FALSE) DESC, \
                      COALESCE(started_at, ingested_at) DESC \
             LIMIT $2",
            clauses.join(" AND ")
        );
        let client = self.pool.get().await?;
        let ver = TECH_VERIFY_VERSION;
        let lim = limit.max(1);
        let rows = client.query(&sql, &[&ver, &lim]).await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    pub async fn count_unverified_tech_tag_sessions(&self, include_subagents: bool) -> DbResult<i64> {
        let mut clauses = vec![
            "COALESCE((metadata->>'tech_tags_verified_version')::int, 0) < $1".to_string(),
            "COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE".to_string(),
            "COALESCE(judged_by_model, '') <> 'skipped_by_user'".to_string(),
        ];
        if !include_subagents {
            clauses.push("is_subagent = FALSE".to_string());
        }
        let sql = format!("SELECT COUNT(*) AS c FROM sessions WHERE {}", clauses.join(" AND "));
        let client = self.pool.get().await?;
        let ver = TECH_VERIFY_VERSION;
        let row = client.query_one(&sql, &[&ver]).await?;
        Ok(row.get("c"))
    }

    pub async fn reset_tech_tag_verification(&self) -> DbResult<u64> {
        let client = self.pool.get().await?;
        let n = client
            .execute(
                "UPDATE sessions \
                 SET metadata = COALESCE(metadata, '{}'::jsonb) - 'tech_tags_verified_version' \
                 WHERE metadata ? 'tech_tags_verified_version'",
                &[],
            )
            .await?;
        Ok(n)
    }

    pub async fn save_verified_tech_tags(
        &self,
        session_id: &str,
        verified_tags: &[String],
        model_name: &str,
        reason: &str,
    ) -> DbResult<Option<Value>> {
        let mut clean_llm = normalize_llm_tech_slice(verified_tags);
        let client = self.pool.get().await?;
        let Some(row) = client
            .query_opt(
                "SELECT task_type, tech_tags, metadata FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            return Ok(None);
        };

        let task_type: Option<String> = row.get("task_type");
        if task_type
            .as_deref()
            .map(|s| s.trim().eq_ignore_ascii_case("non_coding"))
            .unwrap_or(false)
        {
            clean_llm.clear();
        }
        let mut meta = row
            .try_get::<_, Option<Value>>("metadata")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let clean_llm_json = Value::Array(clean_llm.iter().cloned().map(Value::String).collect());
        meta.insert("llm_tech_tags".to_string(), clean_llm_json);
        meta.insert(
            "tech_tags_verified_by".to_string(),
            Value::String(if model_name.is_empty() {
                "llm".to_string()
            } else {
                model_name.to_string()
            }),
        );
        meta.insert(
            "tech_tags_verified_version".to_string(),
            json!(TECH_VERIFY_VERSION),
        );
        meta.insert(
            "tech_tags_verified_at".to_string(),
            Value::String(Utc::now().to_rfc3339()),
        );
        let short_reason: String = reason.chars().take(300).collect();
        if !short_reason.is_empty() {
            meta.insert(
                "tech_tags_verify_reason".to_string(),
                Value::String(short_reason.clone()),
            );
        }

        let merged = merge_pinned_and_hidden_tech_tags(
            clean_llm.iter().map(String::as_str),
            Some(&meta),
        );
        let merged_json = Value::Array(merged.iter().cloned().map(Value::String).collect());
        let pinned_list: Vec<String> = meta
            .get("pinned_tech_tags")
            .and_then(Value::as_array)
            .map(|arr| {
                let set: BTreeSet<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
                    .filter(|s| !s.is_empty())
                    .collect();
                set.into_iter().collect()
            })
            .unwrap_or_default();
        let meta_json = Value::Object(meta);

        client
            .execute(
                "UPDATE sessions SET tech_tags = $1, metadata = $2 WHERE id = $3",
                &[&merged_json, &meta_json, &session_id],
            )
            .await?;
        self.invalidate_stats_cache();
        Ok(Some(json!({
            "id": session_id,
            "tech_tags": merged,
            "llm_tech_tags": clean_llm,
            "pinned_tech_tags": pinned_list,
            "reason": short_reason,
        })))
    }

    /// Lazy on-demand `messages` loader for a single session (keeps worker batch RAM bounded).
    pub async fn fetch_session_messages_only(&self, session_id: &str) -> DbResult<Vec<Value>> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt("SELECT messages FROM sessions WHERE id = $1", &[&session_id])
            .await?;
        let msgs = row
            .and_then(|r| r.try_get::<_, Option<Value>>("messages").ok().flatten())
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        if msgs.len() >= 300 {
            let _ = deadpool_postgres::Object::take(client);
        }
        Ok(msgs)
    }

    /// Save LLM judge verdict and optionally auto-scrub semantic PII spans in-place.
    /// Zero-TOAST clean path: only rewrites the multi-MB TOASTed `messages` column when
    /// `applied_spans` is non-empty!
    /// Returns `true` if the session ended clean/scrubbed (not quarantined).
    pub async fn save_llm_verdict(
        &self,
        session_id: &str,
        verdict_in: &Value,
        judge_model: &str,
        quarantine_on_pii: bool,
        auto_scrub_pii: bool,
        allow_regex_promotion: bool,
    ) -> DbResult<bool> {
        let mut verdict_map = verdict_in.as_object().cloned().unwrap_or_default();
        let mut pii_clean: Option<bool> = verdict_map.get("pii_clean").and_then(Value::as_bool);
        let mut pii_findings: Vec<String> = verdict_map
            .get("pii_findings")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|x| match x {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let replacements: Vec<Value> = verdict_map
            .get("pii_replacements")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let sensitive_domain = verdict_map
            .get("sensitive_domain")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;

        let Some(existing) = tx
            .query_opt(
                "SELECT title, project, cwd, assistant_turn_count, estimated_sft_tokens, \
                        privacy_quarantine, privacy_risk, metadata \
                 FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            tx.rollback().await?;
            return Ok(false);
        };

        let mut title: String = existing.get::<_, String>("title");
        let mut project: String = existing.get::<_, String>("project");
        let cwd_val: String = existing.get::<_, String>("cwd");
        let asst_turns: i32 = existing.get("assistant_turn_count");
        let est_sft_tokens: i32 = existing.get("estimated_sft_tokens");
        let existing_quarantine: bool = existing.get("privacy_quarantine");
        let existing_risk: String = existing.get("privacy_risk");

        let mut meta = existing
            .try_get::<_, Option<Value>>("metadata")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let mut priv_map = meta
            .get("privacy")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();

        let task_type_str = verdict_map
            .get("task_type")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut llm_tech_stacks = normalize_llm_tech_list(verdict_map.get("tech_stacks"));
        if task_type_str
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("non_coding"))
            .unwrap_or(false)
        {
            llm_tech_stacks = Some(Vec::new());
        }

        let need_scrub_msgs = pii_clean == Some(false) && auto_scrub_pii && !replacements.is_empty();
        let need_fallback_tech =
            llm_tech_stacks.is_none() && !meta.get("llm_tech_tags").map(Value::is_array).unwrap_or(false);
        let mut msgs_opt: Option<Vec<Value>> = None;
        if need_scrub_msgs || need_fallback_tech {
            let msg_row = tx
                .query_opt("SELECT messages FROM sessions WHERE id = $1", &[&session_id])
                .await?;
            msgs_opt = Some(
                msg_row
                    .and_then(|r| r.try_get::<_, Option<Value>>("messages").ok().flatten())
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default(),
            );
        }

        let est_chars = (est_sft_tokens.max(0) as usize) * 4;
        let full_transcript_chars = if let Some(ref msgs) = msgs_opt {
            if !verdict_map.contains_key("pii_full_coverage") || need_scrub_msgs {
                serde_json::to_string(msgs).map(|s| s.len()).unwrap_or(est_chars)
            } else {
                est_chars
            }
        } else {
            est_chars
        };
        let pii_full_coverage = verdict_map
            .get("pii_full_coverage")
            .and_then(Value::as_bool)
            .unwrap_or(full_transcript_chars <= 48_000);

        priv_map.insert(
            "llm_sensitive_domain".to_string(),
            Value::Bool(sensitive_domain),
        );
        if verdict_map.contains_key("pii_chunks_scanned") {
            let scanned = verdict_map
                .get("pii_chunks_scanned")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let total = verdict_map
                .get("pii_chunks_total")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            priv_map.insert("pii_chunks_scanned".to_string(), json!(scanned));
            priv_map.insert("pii_chunks_total".to_string(), json!(total));
            priv_map.insert(
                "pii_full_coverage".to_string(),
                Value::Bool(pii_full_coverage),
            );
        }
        let eff_model = if !judge_model.is_empty() {
            judge_model.to_string()
        } else {
            verdict_map
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("llm")
                .to_string()
        };
        if let Some(hashes) = verdict_map
            .get("pii_clean_chunk_hashes")
            .and_then(Value::as_array)
        {
            let clean_hashes: Vec<Value> = hashes
                .iter()
                .take(256)
                .filter_map(|h| h.as_str().filter(|s| !s.is_empty()))
                .map(|s| Value::String(s.to_string()))
                .collect();
            if !clean_hashes.is_empty() {
                meta.insert(
                    "pii_clean_chunks".to_string(),
                    json!({ "model": eff_model, "hashes": clean_hashes }),
                );
            }
        }

        if !replacements.is_empty() {
            pii_findings = scrub_strings_with_replacements(
                &pii_findings,
                &replacements,
                Some(session_id),
                None,
            );
            let diag = vec![
                verdict_map
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                verdict_map
                    .get("topic")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            ];
            let scrubbed_diag =
                scrub_strings_with_replacements(&diag, &replacements, Some(session_id), None);
            verdict_map.insert("reason".to_string(), Value::String(scrubbed_diag[0].clone()));
            verdict_map.insert("topic".to_string(), Value::String(scrubbed_diag[1].clone()));
            verdict_map.insert(
                "pii_findings".to_string(),
                Value::Array(pii_findings.iter().cloned().map(Value::String).collect()),
            );
        }
        verdict_map.remove("pii_replacements");
        verdict_map.remove("pii_clean_chunk_hashes");

        let mut applied_spans: Vec<Value> = Vec::new();
        if need_scrub_msgs {
            if let Some(msgs) = msgs_opt.take() {
                let (new_msgs, new_title, new_proj, applied) = apply_llm_pii_replacements(
                    &msgs,
                    &title,
                    &project,
                    &replacements,
                    Some(session_id),
                    None,
                );
                msgs_opt = Some(new_msgs);
                title = new_title;
                project = new_proj;
                applied_spans = applied;
                if !applied_spans.is_empty() {
                    let mut prev_spans = priv_map
                        .get("llm_scrubbed_spans")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    prev_spans.extend(applied_spans.iter().cloned());
                    priv_map.insert("llm_scrubbed_spans".to_string(), Value::Array(prev_spans));
                    priv_map.insert(
                        "llm_scrubbed_findings".to_string(),
                        Value::Array(pii_findings.iter().cloned().map(Value::String).collect()),
                    );

                    if pii_full_coverage && !sensitive_domain {
                        pii_clean = Some(true);
                        pii_findings.clear();
                        verdict_map.insert("pii_clean".to_string(), Value::Bool(true));
                        verdict_map.insert(
                            "pii_auto_scrubbed".to_string(),
                            Value::Array(applied_spans.clone()),
                        );
                        verdict_map.insert("pii_findings".to_string(), Value::Array(Vec::new()));
                    } else if sensitive_domain {
                        let note =
                            "Sensitive non-coding domain flagged by LLM Judge (held in Quarantine)";
                        if !pii_findings
                            .iter()
                            .any(|f| f.to_ascii_lowercase().contains("sensitive non-coding domain"))
                        {
                            pii_findings.push(note.to_string());
                        }
                        verdict_map.insert("pii_clean".to_string(), Value::Bool(false));
                        verdict_map.insert(
                            "pii_auto_scrubbed".to_string(),
                            Value::Array(applied_spans.clone()),
                        );
                        verdict_map.insert(
                            "pii_findings".to_string(),
                            Value::Array(pii_findings.iter().cloned().map(Value::String).collect()),
                        );
                    } else {
                        let scanned_n = priv_map
                            .get("pii_chunks_scanned")
                            .and_then(Value::as_i64)
                            .unwrap_or(1);
                        let total_s = priv_map
                            .get("pii_chunks_total")
                            .and_then(Value::as_i64)
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "?".to_string());
                        pii_findings.push(format!(
                            "Partial chunk coverage ({scanned_n}/{total_s} chunks, {full_transcript_chars} chars); held in Quarantine for manual verification"
                        ));
                        verdict_map.insert("pii_clean".to_string(), Value::Bool(false));
                        verdict_map.insert(
                            "pii_auto_scrubbed".to_string(),
                            Value::Array(applied_spans.clone()),
                        );
                        verdict_map.insert(
                            "pii_findings".to_string(),
                            Value::Array(pii_findings.iter().cloned().map(Value::String).collect()),
                        );
                    }
                }
            }
        }

        if sensitive_domain
            && !pii_findings
                .iter()
                .any(|f| f.to_ascii_lowercase().contains("sensitive"))
        {
            pii_findings.push(
                "Sensitive non-coding domain flagged by LLM Judge (held in Quarantine)".to_string(),
            );
            verdict_map.insert(
                "pii_findings".to_string(),
                Value::Array(pii_findings.iter().cloned().map(Value::String).collect()),
            );
        }

        let sens_written = priv_map
            .get("sensitive_files_written")
            .and_then(Value::as_array)
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        let fin_or_mail = priv_map
            .get("financial_records_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || priv_map
                .get("personal_mail_detected")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            || sensitive_domain;
        let eff_asst_turns = asst_turns.max(1);
        let asst_hits = priv_map
            .get("assistant_secret_hits")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let asst_sec_turns = priv_map
            .get("assistant_secret_turns")
            .and_then(Value::as_i64)
            .unwrap_or(if asst_hits > 0 { 1 } else { 0 });
        let regex_must_quarantine = sens_written
            || fin_or_mail
            || (eff_asst_turns <= 2 && asst_hits > 0)
            || (asst_sec_turns >= 3
                && (asst_sec_turns as f64 / f64::from(eff_asst_turns)) > 0.30);

        let flag_llm_quarantine =
            quarantine_on_pii && (pii_clean == Some(false) || sensitive_domain);
        let new_quarantine = if allow_regex_promotion
            || !applied_spans.is_empty()
            || (pii_full_coverage && pii_clean == Some(true) && !sensitive_domain)
        {
            regex_must_quarantine || flag_llm_quarantine
        } else {
            existing_quarantine || flag_llm_quarantine
        };

        let total_red = priv_map
            .get("total_redactions")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let new_risk = if new_quarantine {
            "quarantined"
        } else if !applied_spans.is_empty()
            || existing_risk == "scrubbed"
            || existing_risk == "quarantined"
            || total_red > 0
        {
            "scrubbed"
        } else {
            "clean"
        };

        priv_map.insert("privacy_quarantine".to_string(), Value::Bool(new_quarantine));
        priv_map.insert("privacy_risk".to_string(), Value::String(new_risk.to_string()));
        meta.insert("privacy".to_string(), Value::Object(priv_map));

        let base_tech_tags: Vec<String> = if let Some(stacks) = llm_tech_stacks {
            meta.insert(
                "llm_tech_tags".to_string(),
                Value::Array(stacks.iter().cloned().map(Value::String).collect()),
            );
            meta.insert(
                "tech_tags_verified_by".to_string(),
                Value::String(eff_model.clone()),
            );
            meta.insert(
                "tech_tags_verified_version".to_string(),
                json!(TECH_VERIFY_VERSION),
            );
            meta.insert(
                "tech_tags_verified_at".to_string(),
                Value::String(Utc::now().to_rfc3339()),
            );
            stacks
        } else if let Some(existing_llm) = normalize_llm_tech_list(meta.get("llm_tech_tags")) {
            existing_llm
        } else {
            let topic_str = verdict_map
                .get("topic")
                .and_then(Value::as_str)
                .unwrap_or("");
            detect_tech_tags(
                msgs_opt.as_deref().unwrap_or(&[]),
                &project,
                &title,
                &cwd_val,
                topic_str,
            )
        };

        let refreshed_tech_tags = merge_pinned_and_hidden_tech_tags(
            base_tech_tags.iter().map(String::as_str),
            Some(&meta),
        );

        let llm_score = verdict_map
            .get("score")
            .and_then(Value::as_i64)
            .unwrap_or(3)
            .clamp(1, 5) as i16;
        let difficulty_opt = verdict_map
            .get("difficulty")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let meta_json = Value::Object(meta);
        let tech_tags_json = Value::Array(
            refreshed_tech_tags
                .into_iter()
                .map(Value::String)
                .collect(),
        );
        let pii_findings_json =
            Value::Array(pii_findings.into_iter().map(Value::String).collect());
        let verdict_json = Value::Object(verdict_map);

        if !applied_spans.is_empty() {
            if let Some(msgs) = msgs_opt {
                let msgs_json = Value::Array(msgs);
                tx.execute(
                    r#"
                    UPDATE sessions
                    SET title = $1,
                        project = $2,
                        messages = $3,
                        metadata = $4,
                        tech_tags = $5,
                        llm_score = $6,
                        judged_by_model = $7,
                        judged_at = NOW(),
                        task_type = COALESCE($8, task_type),
                        difficulty = COALESCE($9, difficulty),
                        llm_pii_clean = COALESCE($10, llm_pii_clean),
                        llm_pii_findings = $11,
                        privacy_quarantine = $12,
                        privacy_risk = $13,
                        judge = $14
                    WHERE id = $15
                    "#,
                    &[
                        &title,
                        &project,
                        &msgs_json,
                        &meta_json,
                        &tech_tags_json,
                        &llm_score,
                        &eff_model,
                        &task_type_str,
                        &difficulty_opt,
                        &pii_clean,
                        &pii_findings_json,
                        &new_quarantine,
                        &new_risk,
                        &verdict_json,
                        &session_id,
                    ],
                )
                .await?;
            }
        } else {
            tx.execute(
                r#"
                UPDATE sessions
                SET metadata = $1,
                    tech_tags = $2,
                    llm_score = $3,
                    judged_by_model = $4,
                    judged_at = NOW(),
                    task_type = COALESCE($5, task_type),
                    difficulty = COALESCE($6, difficulty),
                    llm_pii_clean = COALESCE($7, llm_pii_clean),
                    llm_pii_findings = $8,
                    privacy_quarantine = $9,
                    privacy_risk = $10,
                    judge = $11
                WHERE id = $12
                "#,
                &[
                    &meta_json,
                    &tech_tags_json,
                    &llm_score,
                    &eff_model,
                    &task_type_str,
                    &difficulty_opt,
                    &pii_clean,
                    &pii_findings_json,
                    &new_quarantine,
                    &new_risk,
                    &verdict_json,
                    &session_id,
                ],
            )
            .await?;
        }

        tx.commit().await?;
        self.invalidate_stats_cache();
        Ok(!new_quarantine)
    }

    /// Directly persist pre-scrubbed LLM PII messages/title/project onto a session.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply_llm_pii_scrub_to_session(
        &self,
        session_id: &str,
        scrubbed_messages: &[Value],
        new_title: &str,
        new_project: &str,
        applied: &[Value],
        privacy_quarantine: Option<bool>,
        privacy_risk: Option<&str>,
    ) -> DbResult<bool> {
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let Some(row) = tx
            .query_opt(
                "SELECT privacy_quarantine, privacy_risk, metadata FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            tx.rollback().await?;
            return Ok(false);
        };

        let mut meta = row
            .try_get::<_, Option<Value>>("metadata")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let mut priv_map = meta
            .get("privacy")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if !applied.is_empty() {
            let mut prev = priv_map
                .get("llm_scrubbed_spans")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            prev.extend(applied.iter().cloned());
            priv_map.insert("llm_scrubbed_spans".to_string(), Value::Array(prev));
        }

        let eff_q = privacy_quarantine.unwrap_or_else(|| row.get("privacy_quarantine"));
        let eff_risk = privacy_risk
            .map(str::to_string)
            .unwrap_or_else(|| {
                if eff_q {
                    "quarantined".to_string()
                } else if !applied.is_empty() {
                    "scrubbed".to_string()
                } else {
                    row.get("privacy_risk")
                }
            });
        priv_map.insert("privacy_quarantine".to_string(), Value::Bool(eff_q));
        priv_map.insert("privacy_risk".to_string(), Value::String(eff_risk.clone()));
        meta.insert("privacy".to_string(), Value::Object(priv_map));

        let msgs_json = Value::Array(scrubbed_messages.to_vec());
        let meta_json = Value::Object(meta);
        let n = tx
            .execute(
                "UPDATE sessions \
                 SET title = $1, project = $2, messages = $3, metadata = $4, \
                     privacy_quarantine = $5, privacy_risk = $6 \
                 WHERE id = $7",
                &[
                    &new_title,
                    &new_project,
                    &msgs_json,
                    &meta_json,
                    &eff_q,
                    &eff_risk,
                    &session_id,
                ],
            )
            .await?;
        tx.commit().await?;
        if n > 0 {
            self.invalidate_stats_cache();
        }
        Ok(n > 0)
    }

    /// Queue ONE specific session at Priority #1 for uncapped 2-pass Local LLM evaluation
    /// (and run a fresh deterministic privacy firewall pass before queuing).
    pub async fn queue_single_rejudge(
        &self,
        session_id: &str,
        mode: Option<&str>,
    ) -> DbResult<bool> {
        let queue_mode = mode
            .filter(|m| !m.trim().is_empty())
            .unwrap_or("pending_single_rejudge");
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let Some(row) = tx
            .query_opt(
                "SELECT id, cwd, title, project, messages, metadata FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            tx.rollback().await?;
            return Ok(false);
        };

        let cwd: String = row.get("cwd");
        let title: String = row.get("title");
        let project: String = row.get("project");
        let orig_msgs = row
            .try_get::<_, Option<Value>>("messages")
            .ok()
            .flatten()
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        let mut meta = row
            .try_get::<_, Option<Value>>("metadata")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();

        let host_home = env::var("HOST_HOME").ok();
        let host_user = env::var("HOST_USER").ok();
        let salt = env::var("REDACT_SALT").ok();
        let mut fw = SessionPrivacyFirewall::new(
            session_id,
            if cwd.is_empty() { None } else { Some(cwd.as_str()) },
            &[],
            host_home.as_deref(),
            host_user.as_deref(),
            salt.as_deref(),
        );
        let new_msgs = fw.scrub_messages(&orig_msgs);
        let new_title = fw.scrub_text(&title, false);
        let new_proj = fw.scrub_text(&project, false);
        let delta_red = fw.audit.total_redactions();

        meta.remove("judge_skipped");
        if delta_red > 0 {
            let mut priv_map = meta
                .get("privacy")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let prev_tot = priv_map
                .get("total_redactions")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            priv_map.insert(
                "total_redactions".to_string(),
                json!(prev_tot + delta_red as i64),
            );
            meta.insert("privacy".to_string(), Value::Object(priv_map));
        }

        let msgs_json = Value::Array(new_msgs);
        let meta_json = Value::Object(meta);
        tx.execute(
            "UPDATE sessions \
             SET title = $1, project = $2, messages = $3, metadata = $4, judged_by_model = $5 \
             WHERE id = $6",
            &[
                &new_title,
                &new_proj,
                &msgs_json,
                &meta_json,
                &queue_mode,
                &session_id,
            ],
        )
        .await?;
        tx.commit().await?;
        Ok(true)
    }

    pub async fn skip_session_judge(&self, session_id: &str, skip: bool) -> DbResult<bool> {
        let client = self.pool.get().await?;
        let n = if skip {
            client
                .execute(
                    r#"
                    UPDATE sessions
                    SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{judge_skipped}', 'true'::jsonb),
                        judged_by_model = CASE
                            WHEN judged_by_model IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan')
                            THEN 'skipped_by_user'
                            ELSE judged_by_model
                        END
                    WHERE id = $1
                    "#,
                    &[&session_id],
                )
                .await?
        } else {
            client
                .execute(
                    r#"
                    UPDATE sessions
                    SET metadata = COALESCE(metadata, '{}'::jsonb) - 'judge_skipped',
                        judged_by_model = CASE
                            WHEN judged_by_model = 'skipped_by_user' AND llm_score IS NULL THEN NULL
                            WHEN judged_by_model = 'skipped_by_user' THEN 'heuristic'
                            ELSE judged_by_model
                        END
                    WHERE id = $1
                    "#,
                    &[&session_id],
                )
                .await?
        };
        Ok(n > 0)
    }

    pub async fn is_session_judge_skipped(&self, session_id: &str) -> DbResult<bool> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt(
                "SELECT (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) \
                 OR COALESCE(judged_by_model, '') = 'skipped_by_user') AS sk \
                 FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?;
        Ok(row
            .and_then(|r| r.try_get::<_, Option<bool>>("sk").ok().flatten())
            .unwrap_or(false))
    }

    pub async fn approve_session_privacy(&self, session_id: &str, approved: bool) -> DbResult<bool> {
        let client = self.pool.get().await?;
        let n = client
            .execute(
                "UPDATE sessions SET privacy_approved = $1 WHERE id = $2",
                &[&approved, &session_id],
            )
            .await?;
        if n > 0 {
            self.invalidate_stats_cache();
        }
        Ok(n > 0)
    }

    /// Manually pin (`add_tags`) or remove (`remove_tags`) tech stack tags on a session.
    /// Persists `metadata.pinned_tech_tags` and `metadata.hidden_tech_tags` across future re-ingests.
    pub async fn update_session_tech_pins(
        &self,
        session_id: &str,
        add_tags: &[String],
        remove_tags: &[String],
    ) -> DbResult<Option<Value>> {
        let add_set: BTreeSet<String> = add_tags
            .iter()
            .filter_map(|raw| normalize_tech_tag(raw))
            .collect();
        let remove_set: BTreeSet<String> = remove_tags
            .iter()
            .filter_map(|raw| normalize_tech_tag(raw))
            .collect();

        let client = self.pool.get().await?;
        let Some(row) = client
            .query_opt(
                "SELECT tech_tags, metadata FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            return Ok(None);
        };

        let current_tags: BTreeSet<String> = row
            .try_get::<_, Option<Value>>("tech_tags")
            .ok()
            .flatten()
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
            .filter(|s| !s.is_empty())
            .collect();

        let mut meta = row
            .try_get::<_, Option<Value>>("metadata")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();

        let mut pinned: BTreeSet<String> = meta
            .get("pinned_tech_tags")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
            .filter(|s| !s.is_empty())
            .collect();
        let mut hidden: BTreeSet<String> = meta
            .get("hidden_tech_tags")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
            .filter(|s| !s.is_empty())
            .collect();

        let effective_add: BTreeSet<String> = add_set.difference(&remove_set).cloned().collect();
        for t in &effective_add {
            pinned.insert(t.clone());
            hidden.remove(t);
        }
        for t in &remove_set {
            pinned.remove(t);
            hidden.insert(t.clone());
        }

        let mut updated_tags = current_tags;
        for t in &effective_add {
            updated_tags.insert(t.clone());
        }
        for t in &remove_set {
            updated_tags.remove(t);
        }

        let updated_vec: Vec<String> = updated_tags.into_iter().collect();
        let pinned_vec: Vec<String> = pinned.into_iter().collect();
        let hidden_vec: Vec<String> = hidden.into_iter().collect();

        meta.insert(
            "pinned_tech_tags".to_string(),
            Value::Array(pinned_vec.iter().cloned().map(Value::String).collect()),
        );
        meta.insert(
            "hidden_tech_tags".to_string(),
            Value::Array(hidden_vec.iter().cloned().map(Value::String).collect()),
        );

        let updated_json = Value::Array(updated_vec.iter().cloned().map(Value::String).collect());
        let meta_json = Value::Object(meta);
        client
            .execute(
                "UPDATE sessions SET tech_tags = $1, metadata = $2 WHERE id = $3",
                &[&updated_json, &meta_json, &session_id],
            )
            .await?;
        self.invalidate_stats_cache();
        Ok(Some(json!({
            "id": session_id,
            "tech_tags": updated_vec,
            "pinned_tech_tags": pinned_vec,
        })))
    }

    /// Queue ONLY coding sessions held in Quarantine due to partial chunk coverage,
    /// excluding real sensitive-domain/non_coding/credential-write quarantines.
    pub async fn queue_partial_coverage_rescan(
        &self,
        exclude_ids: &[String],
        include_subagents: bool,
    ) -> DbResult<Value> {
        let excluded: HashSet<&str> = exclude_ids.iter().map(String::as_str).collect();
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let rows = tx
            .query(
                "SELECT id, is_subagent, task_type, llm_pii_findings, judge, metadata \
                 FROM sessions \
                 WHERE privacy_quarantine = TRUE AND privacy_approved = FALSE \
                 ORDER BY COALESCE(estimated_sft_tokens, 0) ASC",
                &[],
            )
            .await?;

        let mut queued_ids: Vec<String> = Vec::new();
        for r in rows {
            let sid: String = r.get("id");
            if excluded.contains(sid.as_str()) {
                continue;
            }
            let is_sub: bool = r.get("is_subagent");
            if is_sub && !include_subagents {
                continue;
            }
            let task_type: Option<String> = r.get("task_type");
            if task_type.as_deref() == Some("non_coding") {
                continue;
            }
            let meta = r
                .try_get::<_, Option<Value>>("metadata")
                .ok()
                .flatten()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let priv_map = meta
                .get("privacy")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let has_hard_reason = priv_map
                .get("llm_sensitive_domain")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || priv_map
                    .get("financial_records_detected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || priv_map
                    .get("personal_mail_detected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || priv_map
                    .get("sensitive_files_written")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
            if has_hard_reason {
                continue;
            }

            let judge = r
                .try_get::<_, Option<Value>>("judge")
                .ok()
                .flatten()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let findings_val = r
                .try_get::<_, Option<Value>>("llm_pii_findings")
                .ok()
                .flatten()
                .filter(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
                .or_else(|| judge.get("pii_findings").cloned());
            let findings: Vec<String> = findings_val
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default()
                .into_iter()
                .map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string()))
                .collect();

            let is_partial = findings
                .iter()
                .any(|f| f.to_ascii_lowercase().contains("partial chunk coverage"))
                || (priv_map.get("pii_full_coverage").and_then(Value::as_bool) == Some(false)
                    && priv_map
                        .get("pii_chunks_total")
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                        > 1);
            if is_partial {
                queued_ids.push(sid);
            }
        }

        if !queued_ids.is_empty() {
            tx.execute(
                "UPDATE sessions SET judged_by_model = 'pending_single_rejudge' WHERE id = ANY($1)",
                &[&queued_ids],
            )
            .await?;
            tx.commit().await?;
        } else {
            tx.rollback().await?;
        }

        Ok(json!({
            "queued_count": queued_ids.len(),
            "session_ids": queued_ids,
        }))
    }

    /// Queue previously judged sessions with partial PII chunk coverage for full-coverage re-scan.
    pub async fn queue_partial_pii_rescan(&self) -> DbResult<u64> {
        let client = self.pool.get().await?;
        let n = client
            .execute(
                r#"
                UPDATE sessions
                SET judged_by_model = 'pending_privacy_rescan'
                WHERE llm_score IS NOT NULL
                  AND COALESCE((metadata->'privacy'->>'pii_full_coverage')::boolean, TRUE) = FALSE
                  AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                  AND COALESCE(judged_by_model, '') NOT IN ('skipped_by_user', 'pending_single_rejudge', 'pending_privacy_rescan')
                "#,
                &[],
            )
            .await?;
        if n > 0 {
            let _ = client
                .execute("SELECT pg_notify('trace_scan_wake', 'run_llm_judge')", &[])
                .await;
        }
        Ok(n)
    }

    /// Queue all eligible non-skipped sessions for full re-judge/privacy rescan.
    pub async fn queue_all_rejudge(
        &self,
        include_subagents: bool,
        mode: Option<&str>,
    ) -> DbResult<u64> {
        let queue_mode = mode
            .filter(|m| !m.trim().is_empty())
            .unwrap_or("pending_privacy_rescan");
        let sub_clause = if include_subagents {
            ""
        } else {
            " AND is_subagent = FALSE"
        };
        let sql = format!(
            "UPDATE sessions \
             SET judged_by_model = $1 \
             WHERE COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE \
               AND COALESCE(judged_by_model, '') <> 'skipped_by_user'{sub_clause}"
        );
        let client = self.pool.get().await?;
        let n = client.execute(&sql, &[&queue_mode]).await?;
        if n > 0 {
            let _ = client
                .execute("SELECT pg_notify('trace_scan_wake', 'run_llm_judge')", &[])
                .await;
        }
        Ok(n)
    }

    /// Re-run the deterministic privacy firewall across ALL stored sessions in 20-session batches.
    pub async fn rescrub_all_stored_sessions(
        &self,
        queue_llm_rejudge: bool,
        force_rejudge_all: bool,
        include_subagents: bool,
    ) -> DbResult<Value> {
        let mut scanned = 0usize;
        let mut modified = 0usize;
        let mut new_redactions = 0usize;
        let mut newly_quarantined = 0usize;
        let mut queued_llm = 0usize;

        let all_ids: Vec<String> = {
            let client = self.pool.get().await?;
            client
                .query("SELECT id FROM sessions ORDER BY id", &[])
                .await?
                .into_iter()
                .map(|r| r.get("id"))
                .collect()
        };

        let host_home = env::var("HOST_HOME").ok();
        let host_user = env::var("HOST_USER").ok();
        let salt = env::var("REDACT_SALT").ok();

        for batch in all_ids.chunks(20) {
            let batch_vec: Vec<String> = batch.to_vec();
            let mut client = self.pool.get().await?;
            let tx = client.transaction().await?;
            let rows = tx
                .query(
                    "SELECT id, cwd, title, project, is_subagent, judged_by_model, \
                            privacy_quarantine, privacy_risk, messages, metadata \
                     FROM sessions WHERE id = ANY($1) ORDER BY id",
                    &[&batch_vec],
                )
                .await?;

            for row in rows {
                scanned += 1;
                let sid: String = row.get("id");
                let cwd: String = row.get("cwd");
                let orig_title: String = row.get("title");
                let orig_proj: String = row.get("project");
                let is_subagent: bool = row.get("is_subagent");
                let judged_by_model: Option<String> = row.get("judged_by_model");
                let was_quarantined: bool = row.get("privacy_quarantine");
                let prev_risk: String = row.get("privacy_risk");
                let orig_msgs = row
                    .try_get::<_, Option<Value>>("messages")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();

                let mut fw = SessionPrivacyFirewall::new(
                    &sid,
                    if cwd.is_empty() { None } else { Some(cwd.as_str()) },
                    &[],
                    host_home.as_deref(),
                    host_user.as_deref(),
                    salt.as_deref(),
                );
                let new_msgs = fw.scrub_messages(&orig_msgs);
                let new_title = fw.scrub_text(&orig_title, false);
                let new_proj = fw.scrub_text(&orig_proj, false);
                let delta_red = fw.audit.total_redactions();

                let mut meta = row
                    .try_get::<_, Option<Value>>("metadata")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                let mut priv_map = meta
                    .get("privacy")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();

                if delta_red > 0 {
                    let mut prev_counts = priv_map
                        .get("redaction_counts")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    for (k, v) in &fw.audit.counts {
                        let prev_v = prev_counts.get(k).and_then(Value::as_i64).unwrap_or(0);
                        prev_counts.insert(k.clone(), json!(prev_v + *v as i64));
                    }
                    priv_map.insert("redaction_counts".to_string(), Value::Object(prev_counts));
                    let prev_tot = priv_map
                        .get("total_redactions")
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                    priv_map.insert(
                        "total_redactions".to_string(),
                        json!(prev_tot + delta_red as i64),
                    );
                }
                if fw.audit.financial_records_detected {
                    priv_map.insert("financial_records_detected".to_string(), Value::Bool(true));
                }
                if fw.audit.personal_mail_detected {
                    priv_map.insert("personal_mail_detected".to_string(), Value::Bool(true));
                }
                if !fw.audit.sensitive_files_read.is_empty() {
                    let mut s: BTreeSet<String> = priv_map
                        .get("sensitive_files_read")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect();
                    s.extend(fw.audit.sensitive_files_read.iter().cloned());
                    priv_map.insert(
                        "sensitive_files_read".to_string(),
                        Value::Array(s.into_iter().map(Value::String).collect()),
                    );
                }
                if !fw.audit.sensitive_files_written.is_empty() {
                    let mut s: BTreeSet<String> = priv_map
                        .get("sensitive_files_written")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect();
                    s.extend(fw.audit.sensitive_files_written.iter().cloned());
                    priv_map.insert(
                        "sensitive_files_written".to_string(),
                        Value::Array(s.into_iter().map(Value::String).collect()),
                    );
                }

                let must_q = was_quarantined
                    || fw.audit.privacy_quarantine()
                    || priv_map
                        .get("financial_records_detected")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    || priv_map
                        .get("personal_mail_detected")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    || priv_map
                        .get("llm_sensitive_domain")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                if must_q && !was_quarantined {
                    newly_quarantined += 1;
                }

                let total_red = priv_map
                    .get("total_redactions")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let has_llm_spans = priv_map
                    .get("llm_scrubbed_spans")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
                let new_risk = if must_q {
                    "quarantined"
                } else if prev_risk == "scrubbed" || total_red > 0 || has_llm_spans {
                    "scrubbed"
                } else {
                    "clean"
                };

                let had_pii_chunks_total = priv_map.contains_key("pii_chunks_total");
                priv_map.insert("privacy_quarantine".to_string(), Value::Bool(must_q));
                priv_map.insert("privacy_risk".to_string(), Value::String(new_risk.to_string()));
                meta.insert("privacy".to_string(), Value::Object(priv_map));

                let should_queue_llm = queue_llm_rejudge
                    && (include_subagents || !is_subagent)
                    && (force_rejudge_all || !had_pii_chunks_total);
                let new_judged_by = if should_queue_llm {
                    queued_llm += 1;
                    Some("pending_privacy_rescan".to_string())
                } else {
                    judged_by_model.clone()
                };

                let row_changed = delta_red > 0
                    || must_q != was_quarantined
                    || new_risk != prev_risk
                    || new_title != orig_title
                    || new_proj != orig_proj
                    || new_judged_by != judged_by_model;

                if row_changed {
                    if delta_red > 0 || must_q != was_quarantined {
                        modified += 1;
                    }
                    new_redactions += delta_red;
                    let msgs_json = Value::Array(new_msgs);
                    let meta_json = Value::Object(meta);
                    tx.execute(
                        "UPDATE sessions \
                         SET title = $1, project = $2, messages = $3, metadata = $4, \
                             privacy_quarantine = $5, privacy_risk = $6, judged_by_model = $7 \
                         WHERE id = $8",
                        &[
                            &new_title,
                            &new_proj,
                            &msgs_json,
                            &meta_json,
                            &must_q,
                            &new_risk,
                            &new_judged_by,
                            &sid,
                        ],
                    )
                    .await?;
                }
            }
            tx.commit().await?;
        }

        if modified > 0 || newly_quarantined > 0 {
            self.invalidate_stats_cache();
        }
        Ok(json!({
            "sessions_scanned": scanned,
            "sessions_modified": modified,
            "new_redactions": new_redactions,
            "newly_quarantined": newly_quarantined,
            "queued_for_llm": queued_llm,
        }))
    }

    /// Re-evaluate `detect_tech_tags` (v3) across all stored sessions in low-memory batches
    /// while preserving `metadata.llm_tech_tags`, `metadata.pinned_tech_tags`, and
    /// `metadata.hidden_tech_tags`.
    pub async fn recompute_all_tech_tags(&self, batch_size: usize) -> DbResult<Value> {
        let step = batch_size.max(1);
        let all_ids: Vec<String> = {
            let client = self.pool.get().await?;
            client
                .query("SELECT id FROM sessions ORDER BY id", &[])
                .await?
                .into_iter()
                .map(|r| r.get("id"))
                .collect()
        };

        let mut scanned = 0usize;
        let mut changed = 0usize;
        for batch in all_ids.chunks(step) {
            let batch_vec: Vec<String> = batch.to_vec();
            let mut client = self.pool.get().await?;
            let tx = client.transaction().await?;
            let rows = tx
                .query(
                    "SELECT id, project, title, cwd, COALESCE(judge->>'topic', '') AS topic, \
                            tech_tags, messages, metadata \
                     FROM sessions WHERE id = ANY($1)",
                    &[&batch_vec],
                )
                .await?;
            for r in rows {
                scanned += 1;
                let id: String = r.get("id");
                let project: String = r.get("project");
                let title: String = r.get("title");
                let cwd: String = r.get("cwd");
                let topic: String = r.get("topic");
                let existing_tech = r.try_get::<_, Option<Value>>("tech_tags").ok().flatten();
                let msgs = r
                    .try_get::<_, Option<Value>>("messages")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();
                let meta = r
                    .try_get::<_, Option<Value>>("metadata")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();

                let base_tags = if let Some(llm_tags) = normalize_llm_tech_list(meta.get("llm_tech_tags")) {
                    llm_tags
                } else {
                    detect_tech_tags(&msgs, &project, &title, &cwd, &topic)
                };
                let merged = merge_pinned_and_hidden_tech_tags(
                    base_tags.iter().map(String::as_str),
                    Some(&meta),
                );
                let prev_set: BTreeSet<String> = existing_tech
                    .as_ref()
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
                    .filter(|s| !s.is_empty())
                    .collect();
                let prev_vec: Vec<String> = prev_set.into_iter().collect();
                if merged != prev_vec || existing_tech.is_none() {
                    let merged_json = Value::Array(merged.into_iter().map(Value::String).collect());
                    tx.execute(
                        "UPDATE sessions SET tech_tags = $1 WHERE id = $2",
                        &[&merged_json, &id],
                    )
                    .await?;
                    changed += 1;
                }
            }
            tx.commit().await?;
        }

        let client = self.pool.get().await?;
        let ver_val = json!({
            "version": TECH_TAGS_ALGO_VERSION,
            "scanned": scanned,
            "updated": changed,
        });
        client
            .execute(
                "INSERT INTO worker_config (key, value, updated_at) \
                 VALUES ('tech_tags_algo_version', $1, NOW()) \
                 ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                &[&ver_val],
            )
            .await?;

        if changed > 0 {
            self.invalidate_stats_cache();
        }
        Ok(json!({
            "scanned": scanned,
            "updated": changed,
            "version": TECH_TAGS_ALGO_VERSION,
        }))
    }

    /// Idempotent batched backfill of `tech_tags`, `signals`, `estimated_cost_usd`, and
    /// `cache_savings_usd`, protected by PG advisory lock `84302027`.
    pub async fn backfill_session_enrichment(&self, batch_size: usize) -> DbResult<usize> {
        let lock_client = self.pool.get().await?;
        let lock_row = lock_client
            .query_one(
                "SELECT pg_try_advisory_lock($1) AS ok",
                &[&BACKFILL_ADVISORY_LOCK_ID],
            )
            .await?;
        let got_lock: bool = lock_row.get("ok");
        if !got_lock {
            return Ok(0);
        }

        let res = self.run_backfill_locked(batch_size).await;
        let _ = lock_client
            .execute(
                "SELECT pg_advisory_unlock($1)",
                &[&BACKFILL_ADVISORY_LOCK_ID],
            )
            .await;
        res
    }

    async fn run_backfill_locked(&self, batch_size: usize) -> DbResult<usize> {
        let mut updated = 0usize;
        let needs_algo_upgrade = {
            let client = self.pool.get().await?;
            let ver_row = client
                .query_opt(
                    "SELECT value FROM worker_config WHERE key = 'tech_tags_algo_version'",
                    &[],
                )
                .await?;
            let stored_ver = ver_row
                .and_then(|r| r.try_get::<_, Option<Value>>("value").ok().flatten())
                .and_then(|v| v.get("version").and_then(Value::as_u64))
                .unwrap_or(0) as u32;
            stored_ver < TECH_TAGS_ALGO_VERSION
        };

        if needs_algo_upgrade {
            let res = self
                .recompute_all_tech_tags(batch_size.clamp(20, 80))
                .await?;
            updated += res.get("updated").and_then(Value::as_u64).unwrap_or(0) as usize;
        }

        let lim = (batch_size.max(1)) as i64;
        loop {
            let mut client = self.pool.get().await?;
            let tx = client.transaction().await?;
            let rows = tx
                .query(
                    "SELECT id, agent, project, title, cwd, primary_model, \
                            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, \
                            assistant_turn_count, COALESCE(judge->>'topic', '') AS topic, \
                            tech_tags, signals, estimated_cost_usd, cache_savings_usd, \
                            messages, metadata \
                     FROM sessions \
                     WHERE tech_tags IS NULL OR signals IS NULL \
                        OR estimated_cost_usd IS NULL OR cache_savings_usd IS NULL \
                     LIMIT $1",
                    &[&lim],
                )
                .await?;
            if rows.is_empty() {
                tx.commit().await?;
                break;
            }
            for r in rows {
                let id: String = r.get("id");
                let agent: String = r.get("agent");
                let project: String = r.get("project");
                let title: String = r.get("title");
                let cwd: String = r.get("cwd");
                let primary_model: String = r.get("primary_model");
                let input_tokens: i64 = r.get("input_tokens");
                let output_tokens: i64 = r.get("output_tokens");
                let cache_read_tokens: i64 = r.get("cache_read_tokens");
                let cache_write_tokens: i64 = r.get("cache_write_tokens");
                let asst_turns: i32 = r.get("assistant_turn_count");
                let topic: String = r.get("topic");
                let msgs = r
                    .try_get::<_, Option<Value>>("messages")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();
                let mut meta = r
                    .try_get::<_, Option<Value>>("metadata")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();

                let tags_json = match r.try_get::<_, Option<Value>>("tech_tags").ok().flatten() {
                    Some(v) => v,
                    None => {
                        let auto_tags = detect_tech_tags(&msgs, &project, &title, &cwd, &topic);
                        let merged = merge_pinned_and_hidden_tech_tags(
                            auto_tags.iter().map(String::as_str),
                            Some(&meta),
                        );
                        Value::Array(merged.into_iter().map(Value::String).collect())
                    }
                };

                let mut meta_changed = false;
                let sig_json = match r.try_get::<_, Option<Value>>("signals").ok().flatten() {
                    Some(v) => v,
                    None => {
                        let sig_info = detect_trajectory_signals(&msgs, None, None, None, None);
                        let flags = sig_info
                            .get("flags")
                            .cloned()
                            .unwrap_or_else(|| Value::Array(Vec::new()));
                        meta.insert("signals_detail".to_string(), sig_info);
                        meta_changed = true;
                        flags
                    }
                };

                let est_cost_opt: Option<f64> = r.get("estimated_cost_usd");
                let cache_sav_opt: Option<f64> = r.get("cache_savings_usd");
                let (est_cost, cache_sav) = match (est_cost_opt, cache_sav_opt) {
                    (Some(c), Some(s)) => (c, s),
                    _ => {
                        let ci = estimate_session_cost(&CostRequest {
                            model_name: &primary_model,
                            agent: &agent,
                            input_tokens,
                            output_tokens,
                            cache_read_tokens,
                            cache_write_tokens,
                            assistant_turn_count: i64::from(asst_turns.max(1)),
                            usage_breakdown: meta.get("usage_breakdown"),
                            overrides: None,
                        });
                        (ci.estimated_cost_usd, ci.cache_savings_usd)
                    }
                };

                if meta_changed {
                    let meta_json = Value::Object(meta);
                    tx.execute(
                        "UPDATE sessions \
                         SET tech_tags = $1, signals = $2, estimated_cost_usd = $3, \
                             cache_savings_usd = $4, metadata = $5 \
                         WHERE id = $6",
                        &[&tags_json, &sig_json, &est_cost, &cache_sav, &meta_json, &id],
                    )
                    .await?;
                } else {
                    tx.execute(
                        "UPDATE sessions \
                         SET tech_tags = $1, signals = $2, estimated_cost_usd = $3, \
                             cache_savings_usd = $4 \
                         WHERE id = $5",
                        &[&tags_json, &sig_json, &est_cost, &cache_sav, &id],
                    )
                    .await?;
                }
                updated += 1;
            }
            tx.commit().await?;
        }

        if updated > 0 {
            self.invalidate_stats_cache();
        }
        Ok(updated)
    }

    // =========================================================================
    // Web / Explorer / Export Query Methods
    // =========================================================================

    /// Build parameterized SQL `WHERE` clause matching `src/db.py::_build_session_where`.
    pub fn build_session_where(filters: &SessionFilters, pb: &mut ParamBuilder) -> String {
        let mut clauses: Vec<String> = vec!["1=1".to_string()];

        let mut agents: Vec<String> = filters
            .agents
            .iter()
            .filter(|a| !a.is_empty() && a.as_str() != "all")
            .cloned()
            .collect();
        if agents.is_empty() {
            if let Some(a) = filters.agent.as_deref() {
                if !a.is_empty() && a != "all" {
                    agents.push(a.to_string());
                }
            }
        }
        if !agents.is_empty() {
            let p = pb.push(agents);
            clauses.push(format!("agent = ANY({p})"));
        }

        let mut models: Vec<String> = filters
            .models
            .iter()
            .filter(|m| !m.is_empty() && m.as_str() != "all")
            .cloned()
            .collect();
        if models.is_empty() {
            if let Some(m) = filters.model.as_deref() {
                if !m.is_empty() && m != "all" {
                    models.push(m.to_string());
                }
            }
        }
        if !models.is_empty() {
            let p = pb.push(models);
            clauses.push(format!("primary_model = ANY({p})"));
        }

        if let Some(proj) = filters.project.as_deref() {
            let trimmed = proj.trim();
            if !trimmed.is_empty() && trimmed != "all" {
                let p = pb.push(trimmed.to_string());
                clauses.push(format!("project = {p}"));
            }
        }

        if let Some(raw_prefixes) = filters.model_prefix.as_deref() {
            let prefs: Vec<&str> = raw_prefixes
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !prefs.is_empty() {
                let mut or_parts = Vec::new();
                for pref in prefs {
                    let p1 = pb.push(format!("{pref}%"));
                    or_parts.push(format!("primary_model ILIKE {p1}"));
                    if !pref.contains('/') {
                        let p2 = pb.push(format!("%/{pref}%"));
                        or_parts.push(format!("primary_model ILIKE {p2}"));
                    }
                }
                clauses.push(format!("({})", or_parts.join(" OR ")));
            }
        }

        if filters.exclude_local_models {
            clauses.push("primary_model <> 'unknown'".to_string());
            for pat in LOCAL_STUDENT_MODEL_PATTERNS {
                let p = pb.push((*pat).to_string());
                clauses.push(format!("primary_model NOT ILIKE {p}"));
            }
        }

        let score_source = filters
            .score_source
            .as_deref()
            .unwrap_or("effective")
            .trim()
            .to_ascii_lowercase();
        let score_col = match score_source.as_str() {
            "heuristic" => "heuristic_score",
            "llm" | "llm_only" => {
                clauses.push("llm_score IS NOT NULL".to_string());
                "llm_score"
            }
            _ => "effective_score",
        };

        if let Some(min_s) = filters.min_score {
            let p = pb.push(min_s);
            clauses.push(format!("{score_col} >= {p}"));
        }
        if let Some(max_s) = filters.max_score {
            let p = pb.push(max_s);
            clauses.push(format!("{score_col} <= {p}"));
        }

        if let Some(outcome) = filters.outcome.as_deref() {
            let trimmed = outcome.trim();
            if !trimmed.is_empty() && trimmed != "all" {
                let p = pb.push(trimmed.to_string());
                clauses.push(format!("outcome = {p}"));
            }
        }

        if filters.exclude_failed_outcomes {
            clauses.push("COALESCE(outcome, '') <> 'failure'".to_string());
        }

        if filters.exclude_doom_loops {
            clauses.push(
                "NOT (COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash'])"
                    .to_string(),
            );
        }

        if let Some(sig) = filters.signal.as_deref() {
            let s = sig.trim();
            if s == "any_issue" {
                clauses.push("jsonb_array_length(COALESCE(signals, '[]'::jsonb)) > 0".to_string());
            } else if !s.is_empty() && s != "all" {
                let p = pb.push(s.to_string());
                clauses.push(format!("COALESCE(signals, '[]'::jsonb) ? {p}"));
            }
        }

        if filters.exclude_frustrated {
            clauses.push("COALESCE(judge->>'user_frustration', 'none') <> 'unresolved'".to_string());
        }

        if let Some(min_eff) = filters.min_tool_efficiency.as_deref() {
            match min_eff.trim().to_ascii_lowercase().as_str() {
                "high" => {
                    clauses.push("COALESCE(judge->>'tool_efficiency', 'high') = 'high'".to_string())
                }
                "medium" => clauses
                    .push("COALESCE(judge->>'tool_efficiency', 'medium') <> 'low'".to_string()),
                _ => {}
            }
        }

        let mut task_types_list: Vec<String> = filters
            .task_types
            .iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty() && t != "all")
            .collect();
        if task_types_list.is_empty() {
            if let Some(raw_tt) = filters.task_type.as_deref() {
                task_types_list = raw_tt
                    .split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty() && t != "all")
                    .collect();
            }
        }
        if task_types_list.len() > 1 {
            let p = pb.push(task_types_list);
            clauses.push(format!("task_type = ANY({p})"));
        } else if task_types_list.len() == 1 {
            let p = pb.push(task_types_list.remove(0));
            clauses.push(format!("task_type = {p}"));
        } else if filters.exclude_non_coding {
            clauses.push("COALESCE(task_type, '') <> 'non_coding'".to_string());
        }

        if !filters.include_subagents {
            clauses.push("is_subagent = FALSE".to_string());
        }

        if filters.only_rescued {
            clauses.push("source_deleted = TRUE".to_string());
        }

        if filters.only_quarantined {
            clauses.push("privacy_quarantine = TRUE AND privacy_approved = FALSE".to_string());
        } else if filters.exclude_quarantined {
            clauses.push("(privacy_quarantine = FALSE OR privacy_approved = TRUE)".to_string());
        }

        if let Some(pr) = filters.privacy_risk.as_deref() {
            let s = pr.trim();
            if !s.is_empty() && s != "all" {
                let p = pb.push(s.to_string());
                clauses.push(format!("privacy_risk = {p}"));
            }
        }

        if filters.has_thinking == Some(true) {
            clauses.push("has_thinking = TRUE".to_string());
        }

        if filters.has_verification == Some(true) {
            clauses.push("has_verification = TRUE".to_string());
        }

        if let Some(min_tools) = filters.min_tool_calls {
            let p = pb.push(min_tools);
            clauses.push(format!("tool_call_count >= {p}"));
        }

        if let Some(tool) = filters.tool.as_deref() {
            let s = tool.trim();
            if !s.is_empty() && s != "all" {
                let p = pb.push(json!([s]));
                clauses.push(format!("tools_used @> {p}"));
            }
        }

        let mut stack_tokens: Vec<String> = filters
            .tech_tags
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s != "all")
            .collect();
        if stack_tokens.is_empty() {
            if let Some(raw_st) = filters.tech_stack.as_deref() {
                stack_tokens = raw_st
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty() && s != "all")
                    .collect();
            }
        }
        if !stack_tokens.is_empty() {
            let mut gin_tokens: Vec<String> = Vec::new();
            let mut seen_gin: HashSet<String> = HashSet::new();
            let mut custom_fallback_tokens: Vec<String> = Vec::new();

            for raw_tok in &stack_tokens {
                let norm_tok = normalize_tech_tag(raw_tok).unwrap_or_else(|| raw_tok.clone());
                let mut candidates: Vec<String> = Vec::new();
                for cand in std::iter::once(raw_tok.as_str())
                    .chain(std::iter::once(norm_tok.as_str()))
                    .chain(filter_tech_tag_synonyms(&norm_tok).iter().copied())
                    .chain(filter_tech_tag_synonyms(raw_tok).iter().copied())
                {
                    if !cand.is_empty() {
                        if seen_gin.insert(cand.to_string()) {
                            gin_tokens.push(cand.to_string());
                        }
                        candidates.push(cand.to_string());
                    }
                }
                if !candidates
                    .iter()
                    .any(|c| KNOWN_AUTO_TECH_TAGS.contains(&c.as_str()))
                {
                    custom_fallback_tokens.push(raw_tok.clone());
                }
            }

            let gin_p = pb.push(gin_tokens);
            let mut or_stack_clauses = vec![format!("COALESCE(tech_tags, '[]'::jsonb) ?| {gin_p}")];
            for tok in custom_fallback_tokens {
                let esc_pg = PG_RE_ESCAPE_RE.replace_all(&tok, r"\$1");
                let starts_alnum = tok
                    .chars()
                    .next()
                    .map(|c| c.is_ascii_alphanumeric())
                    .unwrap_or(false);
                let ends_alnum = tok
                    .chars()
                    .next_back()
                    .map(|c| c.is_ascii_alphanumeric())
                    .unwrap_or(false);
                let pg_pat = format!(
                    "{}{}{}",
                    if starts_alnum { r"\m" } else { "" },
                    esc_pg,
                    if ends_alnum { r"\M" } else { "" }
                );
                let p1 = pb.push(pg_pat.clone());
                let p2 = pb.push(pg_pat.clone());
                let p3 = pb.push(pg_pat);
                or_stack_clauses.push(format!(
                    "(project ~* {p1} OR title ~* {p2} OR COALESCE(judge->>'topic', '') ~* {p3})"
                ));
            }
            clauses.push(format!("({})", or_stack_clauses.join(" OR ")));
        }

        if let Some(q_raw) = filters.q.as_deref() {
            let q = q_raw.trim();
            if !q.is_empty() {
                let like = format!("%{q}%");
                let pq = pb.push(q.to_string());
                let pl1 = pb.push(like.clone());
                let pl2 = pb.push(like.clone());
                let pl3 = pb.push(like.clone());
                let pl4 = pb.push(like);
                clauses.push(format!(
                    "(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(project, '')) @@ plainto_tsquery('english', {pq}) \
                     OR title ILIKE {pl1} OR project ILIKE {pl2} OR primary_model ILIKE {pl3} OR COALESCE(judge->>'topic', '') ILIKE {pl4})"
                ));
            }
        }

        clauses.join(" AND ")
    }

    /// List paginated sessions matching `src/db.py::list_sessions`.
    /// When `limit <= 0`, executes the fast `counts_only` path.
    pub async fn list_sessions(
        &self,
        filters: &SessionFilters,
        limit: i64,
        offset: i64,
    ) -> DbResult<Value> {
        let mut pb = ParamBuilder::new();
        let where_sql = Self::build_session_where(filters, &mut pb);
        let client = self.pool.get().await?;

        let tot_sql = format!(
            "SELECT \
                 COUNT(*) AS cnt, \
                 COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS sft_tokens, \
                 COALESCE(SUM(estimated_cost_usd), 0)::float8 AS total_cost_usd, \
                 COALESCE(SUM(cache_savings_usd), 0)::float8 AS total_cache_savings_usd \
             FROM sessions WHERE {where_sql}"
        );
        let tot_params = pb.as_params();
        let tot = client.query_one(&tot_sql, &tot_params).await?;
        let total: i64 = tot.get("cnt");
        let sft_tokens: i64 = tot.get("sft_tokens");
        let total_cost_usd: f64 = tot.get("total_cost_usd");
        let total_cache_savings_usd: f64 = tot.get("total_cache_savings_usd");

        if limit <= 0 {
            return Ok(json!({
                "total": total,
                "total_estimated_sft_tokens": sft_tokens,
                "total_cost_usd": total_cost_usd,
                "total_cache_savings_usd": total_cache_savings_usd,
                "worker_mode": "idle",
                "active_items": [],
                "sessions": [],
            }));
        }

        let lim_p = pb.push(limit);
        let off_p = pb.push(offset.max(0));
        let list_sql = format!(
            "SELECT \
                 id, agent, raw_session_id, parent_session_id, is_subagent, \
                 source_deleted, source_deleted_at, project, title, primary_model, models_used, \
                 started_at, updated_at, message_count, user_turn_count, assistant_turn_count, \
                 tool_call_count, tool_success_count, tool_error_count, \
                 has_thinking, has_verification, outcome, \
                 heuristic_score, llm_score, effective_score, \
                 judged_by_model, task_type, difficulty, llm_pii_clean, llm_pii_findings, \
                 privacy_quarantine, privacy_approved, privacy_risk, judge, \
                 input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, estimated_sft_tokens, \
                 COALESCE(estimated_cost_usd, 0)::float8 AS estimated_cost_usd, \
                 COALESCE(cache_savings_usd, 0)::float8 AS cache_savings_usd, \
                 tools_used, COALESCE(tech_tags, '[]'::jsonb) AS tech_tags, \
                 COALESCE(metadata->'pinned_tech_tags', '[]'::jsonb) AS pinned_tech_tags, \
                 COALESCE(signals, '[]'::jsonb) AS signals, \
                 metadata->'privacy' AS privacy_audit, \
                 COALESCE((metadata->>'judge_skipped')::boolean, FALSE) AS judge_skipped \
             FROM sessions \
             WHERE {where_sql} \
             ORDER BY COALESCE(updated_at, started_at, ingested_at) DESC, id DESC \
             LIMIT {lim_p} OFFSET {off_p}"
        );
        let list_params = pb.as_params();
        let rows = client.query(&list_sql, &list_params).await?;
        let sessions: Vec<Value> = rows.iter().map(row_to_json).collect();

        let hb = client
            .query_opt(
                "SELECT mode, current_agent, active_items FROM worker_heartbeats WHERE worker_id = 'primary'",
                &[],
            )
            .await?;
        let worker_mode = hb
            .as_ref()
            .and_then(|r| r.try_get::<_, Option<String>>("mode").ok().flatten())
            .unwrap_or_else(|| "idle".to_string());
        let active_items = hb
            .as_ref()
            .and_then(|r| r.try_get::<_, Option<Value>>("active_items").ok().flatten())
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();

        Ok(json!({
            "total": total,
            "total_estimated_sft_tokens": sft_tokens,
            "total_cost_usd": total_cost_usd,
            "total_cache_savings_usd": total_cache_savings_usd,
            "worker_mode": worker_mode,
            "active_items": active_items,
            "sessions": sessions,
        }))
    }

    pub async fn get_session(&self, session_id: &str) -> DbResult<Option<Value>> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt("SELECT * FROM sessions WHERE id = $1", &[&session_id])
            .await?;
        let out = row.map(|r| row_to_json(&r));
        if out
            .as_ref()
            .and_then(|v| v.get("message_count"))
            .and_then(Value::as_i64)
            .unwrap_or(0)
            >= 300
        {
            let _ = deadpool_postgres::Object::take(client);
        }
        Ok(out)
    }

    /// Fetch session metadata and (when oversized or explicitly requested) slice `messages`
    /// directly inside PostgreSQL in a single TOAST read with `SET LOCAL work_mem = '96MB'`
    /// so mega-sessions (7,500+ turns / 30+ MB JSONB) open in <50ms with zero temp-disk spills.
    pub async fn get_session_slice(
        &self,
        session_id: &str,
        turn_offset: i64,
        turn_limit: i64,
        auto_slice_over: i64,
    ) -> DbResult<Option<Value>> {
        let off = turn_offset.max(0);
        let lim = turn_limit.max(1);
        let mut client = self.pool.get().await?;

        let Some(meta_row) = client
            .query_opt(
                "SELECT id, agent, raw_session_id, parent_session_id, is_subagent, source_key, \
                        source_deleted, source_deleted_at, project, cwd, title, primary_model, models_used, \
                        started_at, updated_at, ingested_at, message_count, user_turn_count, assistant_turn_count, \
                        tool_call_count, tool_success_count, tool_error_count, has_thinking, has_verification, \
                        outcome, heuristic_score, llm_score, effective_score, judged_by_model, judged_at, \
                        task_type, difficulty, llm_pii_clean, llm_pii_findings, privacy_quarantine, \
                        privacy_approved, privacy_risk, judge, input_tokens, output_tokens, \
                        cache_read_tokens, cache_write_tokens, estimated_sft_tokens, \
                        COALESCE(estimated_cost_usd, 0)::float8 AS estimated_cost_usd, \
                        COALESCE(cache_savings_usd, 0)::float8 AS cache_savings_usd, \
                        tools_used, tool_definitions, COALESCE(tech_tags, '[]'::jsonb) AS tech_tags, \
                        COALESCE(signals, '[]'::jsonb) AS signals, metadata \
                 FROM sessions WHERE id = $1",
                &[&session_id],
            )
            .await?
        else {
            return Ok(None);
        };

        let mut obj = row_to_json_map(&meta_row);
        let est_msgs = obj
            .get("message_count")
            .and_then(Value::as_i64)
            .unwrap_or(0);

        if auto_slice_over > 0 && est_msgs <= auto_slice_over && off == 0 {
            let full_row = client
                .query_opt("SELECT messages FROM sessions WHERE id = $1", &[&session_id])
                .await?;
            let all_msgs = full_row
                .and_then(|r| r.try_get::<_, Option<Value>>("messages").ok().flatten())
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let total_msgs = all_msgs.len() as i64;
            if total_msgs <= auto_slice_over {
                obj.insert("messages".to_string(), Value::Array(all_msgs));
                obj.insert("messages_total".to_string(), json!(total_msgs));
                obj.insert("messages_sliced".to_string(), Value::Bool(false));
                return Ok(Some(Value::Object(obj)));
            }
            let sliced: Vec<Value> = all_msgs.into_iter().take(lim as usize).collect();
            let is_sliced = (sliced.len() as i64) < total_msgs;
            obj.insert("messages".to_string(), Value::Array(sliced));
            obj.insert("messages_total".to_string(), json!(total_msgs));
            obj.insert("messages_offset".to_string(), json!(0));
            obj.insert("messages_limit".to_string(), json!(lim));
            obj.insert("messages_sliced".to_string(), Value::Bool(is_sliced));
            return Ok(Some(Value::Object(obj)));
        }

        let tx = client
            .build_transaction()
            .read_only(true)
            .start()
            .await?;
        let _ = tx.execute("SET LOCAL work_mem = '96MB'", &[]).await;
        let upper = off + lim;
        let sl_row = tx
            .query_opt(
                r#"
                SELECT
                    jsonb_array_length(COALESCE(messages, '[]'::jsonb))::bigint AS total_msgs,
                    COALESCE(
                        (
                            SELECT jsonb_agg(elem ORDER BY ord)
                            FROM jsonb_array_elements(COALESCE(messages, '[]'::jsonb)) WITH ORDINALITY AS t(elem, ord)
                            WHERE ord > $1 AND ord <= $2
                        ),
                        '[]'::jsonb
                    ) AS sliced_messages
                FROM sessions
                WHERE id = $3
                "#,
                &[&off, &upper, &session_id],
            )
            .await?;
        tx.commit().await?;

        let total_msgs = sl_row
            .as_ref()
            .and_then(|r| r.try_get::<_, Option<i64>>("total_msgs").ok().flatten())
            .unwrap_or(est_msgs);
        let sliced_msgs = sl_row
            .as_ref()
            .and_then(|r| {
                r.try_get::<_, Option<Value>>("sliced_messages")
                    .ok()
                    .flatten()
            })
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        let is_sliced = off > 0 || (sliced_msgs.len() as i64) < total_msgs;

        obj.insert("messages".to_string(), Value::Array(sliced_msgs));
        obj.insert("messages_total".to_string(), json!(total_msgs));
        obj.insert("messages_offset".to_string(), json!(off));
        obj.insert("messages_limit".to_string(), json!(lim));
        obj.insert("messages_sliced".to_string(), Value::Bool(is_sliced));
        Ok(Some(Value::Object(obj)))
    }

    pub async fn get_session_family(
        &self,
        session_id: &str,
        parent_session_id: Option<&str>,
    ) -> DbResult<Value> {
        const SUMMARY_COLS: &str = "id, agent, title, project, primary_model, is_subagent, \
             started_at, message_count, tool_call_count, tool_error_count, \
             effective_score, outcome, COALESCE(estimated_cost_usd, 0)::float8 AS estimated_cost_usd";

        let client = self.pool.get().await?;
        let mut parent_val = Value::Null;
        let mut siblings_count: i64 = 0;

        if let Some(pid) = parent_session_id.filter(|s| !s.is_empty()) {
            let p_sql = format!("SELECT {SUMMARY_COLS} FROM sessions WHERE id = $1");
            if let Some(p_row) = client.query_opt(&p_sql, &[&pid]).await? {
                parent_val = row_to_json(&p_row);
            }
            let sib_row = client
                .query_one(
                    "SELECT COUNT(*) AS cnt FROM sessions WHERE parent_session_id = $1 AND id <> $2",
                    &[&pid, &session_id],
                )
                .await?;
            siblings_count = sib_row.get("cnt");
        }

        let c_sql = format!(
            "SELECT {SUMMARY_COLS} FROM sessions \
             WHERE parent_session_id = $1 \
             ORDER BY COALESCE(started_at, ingested_at) ASC \
             LIMIT 60"
        );
        let child_rows = client.query(&c_sql, &[&session_id]).await?;
        let children: Vec<Value> = child_rows.iter().map(row_to_json).collect();

        Ok(json!({
            "parent": parent_val,
            "children": children,
            "siblings_count": siblings_count,
        }))
    }

    /// High-level `/api/sessions/<id>` view fetcher combining `get_session_slice` / `get_session`
    /// and `get_session_family`.
    pub async fn get_session_view(
        &self,
        session_id: &str,
        view: &str,
        auto_slice_over: i64,
        turn_offset: i64,
        turn_limit: i64,
    ) -> DbResult<Option<Value>> {
        let view_low = view.trim().to_ascii_lowercase();
        let row = if view_low == "archive" && (turn_limit > 0 || auto_slice_over > 0) {
            self.get_session_slice(
                session_id,
                turn_offset,
                if turn_limit > 0 { turn_limit } else { 240 },
                auto_slice_over,
            )
            .await?
        } else {
            self.get_session(session_id).await?
        };
        let Some(sess) = row else {
            return Ok(None);
        };

        let parent_id = sess
            .get("parent_session_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let family = self
            .get_session_family(session_id, parent_id.as_deref())
            .await?;

        let messages_sliced = sess
            .get("messages_sliced")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let messages_total = sess
            .get("messages_total")
            .and_then(Value::as_i64)
            .unwrap_or_else(|| {
                sess.get("messages")
                    .and_then(Value::as_array)
                    .map(|a| a.len() as i64)
                    .unwrap_or(0)
            });
        let messages_offset = sess
            .get("messages_offset")
            .and_then(Value::as_i64)
            .unwrap_or(0);

        Ok(Some(json!({
            "session": sess,
            "family": family,
            "sft_preview": Value::Null,
            "sft_validation_errors": [],
            "messages_sliced": messages_sliced,
            "messages_total": messages_total,
            "messages_offset": messages_offset,
        })))
    }

    /// Dashboard stats matching `src/db.py::get_dashboard_stats()` 100%.
    pub async fn get_dashboard_stats(&self) -> DbResult<Value> {
        self.get_stats(false, true).await
    }

    /// Watermark-cached corpus stats rollups with optional `exclude_local_models` and
    /// `include_subagents` filtering. Calling `get_stats(false, true)` produces the exact
    /// JSON contract of `src/db.py::get_dashboard_stats()`.
    pub async fn get_stats(
        &self,
        exclude_local_models: bool,
        include_subagents: bool,
    ) -> DbResult<Value> {
        let cache_ttl_sec: f64 = env::var("STATS_CACHE_TTL_SEC")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(300.0)
            .max(10.0);

        let client = self.pool.get().await?;
        let wm_row = client
            .query_one(
                r#"
                SELECT
                    COUNT(*) AS wm_cnt,
                    MAX(ingested_at) AS wm_ing,
                    MAX(updated_at) AS wm_upd,
                    MAX(judged_at) AS wm_jud,
                    COUNT(*) FILTER (WHERE llm_score IS NOT NULL) AS wm_llm,
                    COUNT(*) FILTER (WHERE privacy_approved) AS wm_app,
                    COUNT(*) FILTER (WHERE privacy_quarantine) AS wm_quar,
                    COUNT(*) FILTER (WHERE source_deleted) AS wm_del,
                    COALESCE(SUM(effective_score), 0)::bigint AS wm_sc,
                    COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS wm_tok,
                    COALESCE(SUM(jsonb_array_length(COALESCE(tech_tags, '[]'::jsonb))), 0)::bigint AS wm_tags
                FROM sessions
                "#,
                &[],
            )
            .await?;

        let wm_sig = StatsWatermark {
            cnt: wm_row.get("wm_cnt"),
            ing: wm_row.get("wm_ing"),
            upd: wm_row.get("wm_upd"),
            jud: wm_row.get("wm_jud"),
            llm: wm_row.get("wm_llm"),
            app: wm_row.get("wm_app"),
            quar: wm_row.get("wm_quar"),
            del: wm_row.get("wm_del"),
            sc: wm_row.get("wm_sc"),
            tok: wm_row.get("wm_tok"),
            tags: wm_row.get("wm_tags"),
            exclude_local_models,
            include_subagents,
        };

        let cached_rollups: Option<Map<String, Value>> = {
            if let Ok(guard) = self.stats_cache.read() {
                if guard.sig.as_ref() == Some(&wm_sig) {
                    if let (Some(ts), Some(rollups)) = (guard.fetched_at, guard.rollups.as_ref()) {
                        if ts.elapsed().as_secs_f64() < cache_ttl_sec {
                            Some(rollups.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        let rollups = match cached_rollups {
            Some(r) => r,
            None => {
                let mut pb = ParamBuilder::new();
                let mut w_clauses: Vec<String> = vec!["1=1".to_string()];
                if !include_subagents {
                    w_clauses.push("is_subagent = FALSE".to_string());
                }
                if exclude_local_models {
                    w_clauses.push("primary_model <> 'unknown'".to_string());
                    for pat in LOCAL_STUDENT_MODEL_PATTERNS {
                        let p = pb.push((*pat).to_string());
                        w_clauses.push(format!("primary_model NOT ILIKE {p}"));
                    }
                }
                let where_sql = w_clauses.join(" AND ");
                let params = pb.as_params();

                let totals_sql = format!(
                    r#"
                    SELECT
                        COUNT(*) AS total_sessions,
                        COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level_sessions,
                        COUNT(*) FILTER (WHERE is_subagent) AS subagent_sessions,
                        COUNT(*) FILTER (WHERE effective_score >= 4 AND NOT is_subagent AND (NOT privacy_quarantine OR privacy_approved)) AS sft_ready_sessions,
                        COUNT(*) FILTER (WHERE source_deleted) AS rescued_sessions,
                        COUNT(*) FILTER (WHERE privacy_quarantine AND NOT privacy_approved) AS quarantined_sessions,
                        COUNT(*) FILTER (WHERE privacy_risk = 'scrubbed') AS scrubbed_sessions,
                        COUNT(*) FILTER (WHERE has_thinking) AS thinking_sessions,
                        COUNT(*) FILTER (WHERE has_verification) AS verified_sessions,
                        COUNT(*) FILTER (WHERE llm_score IS NOT NULL) AS llm_judged_sessions,
                        COUNT(*) FILTER (WHERE llm_pii_clean = FALSE) AS llm_pii_flagged_sessions,
                        COUNT(*) FILTER (WHERE COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash']) AS doom_loop_sessions,
                        COALESCE(SUM(tool_call_count), 0)::bigint AS total_tool_calls,
                        COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS total_sft_tokens,
                        COALESCE(SUM(input_tokens + output_tokens), 0)::bigint AS total_api_tokens,
                        COALESCE(SUM(cache_read_tokens), 0)::bigint AS total_cache_read_tokens,
                        COALESCE(SUM(cache_write_tokens), 0)::bigint AS total_cache_write_tokens,
                        COALESCE(SUM(estimated_cost_usd), 0)::float8 AS total_cost_usd,
                        COALESCE(SUM(cache_savings_usd), 0)::float8 AS total_cache_savings_usd
                    FROM sessions
                    WHERE {where_sql}
                    "#
                );
                let totals = row_to_json(&client.query_one(&totals_sql, &params).await?);

                let by_agent_sql = format!(
                    r#"
                    SELECT
                        agent,
                        COUNT(*) AS sessions,
                        COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                        COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                        COUNT(*) FILTER (WHERE source_deleted) AS rescued,
                        COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS sft_tokens,
                        COALESCE(SUM(tool_call_count), 0)::bigint AS tool_calls,
                        COALESCE(SUM(estimated_cost_usd), 0)::float8 AS cost_usd,
                        COALESCE(SUM(cache_savings_usd), 0)::float8 AS cache_savings_usd
                    FROM sessions
                    WHERE {where_sql}
                    GROUP BY agent
                    ORDER BY sessions DESC
                    "#
                );
                let by_agent: Vec<Value> = client
                    .query(&by_agent_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let by_model_sql = format!(
                    r#"
                    SELECT
                        primary_model AS model,
                        agent,
                        COUNT(*) AS sessions,
                        COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                        COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                        ROUND(AVG(effective_score), 2)::float8 AS avg_score,
                        COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS sft_tokens,
                        COALESCE(SUM(estimated_cost_usd), 0)::float8 AS cost_usd,
                        COALESCE(SUM(cache_savings_usd), 0)::float8 AS cache_savings_usd
                    FROM sessions
                    WHERE {where_sql}
                    GROUP BY primary_model, agent
                    ORDER BY sessions DESC
                    LIMIT 30
                    "#
                );
                let by_model: Vec<Value> = client
                    .query(&by_model_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let by_signal_sql = format!(
                    r#"
                    SELECT sig AS signal, COUNT(*) AS count
                    FROM sessions, jsonb_array_elements_text(COALESCE(signals, '[]'::jsonb)) AS sig
                    WHERE {where_sql}
                    GROUP BY sig
                    ORDER BY count DESC
                    "#
                );
                let by_signal: Vec<Value> = client
                    .query(&by_signal_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let by_tech_sql = format!(
                    r#"
                    SELECT
                        tag,
                        tag AS tech,
                        COUNT(*) AS sessions,
                        COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                        COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                        COALESCE(SUM(estimated_sft_tokens), 0)::bigint AS sft_tokens,
                        COALESCE(SUM(estimated_cost_usd), 0)::float8 AS cost_usd
                    FROM sessions, jsonb_array_elements_text(COALESCE(tech_tags, '[]'::jsonb)) AS tag
                    WHERE {where_sql}
                    GROUP BY tag
                    ORDER BY sessions DESC, sft_tokens DESC
                    LIMIT 32
                    "#
                );
                let by_tech_raw: Vec<Value> = client
                    .query(&by_tech_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();
                let by_tech: Vec<Value> = by_tech_raw.iter().take(30).cloned().collect();
                let top_tech_tags: Vec<Value> = by_tech_raw
                    .iter()
                    .map(|r| {
                        json!({
                            "tag": r["tag"],
                            "session_count": r["sessions"],
                            "clean_high_score": r["high_quality"],
                        })
                    })
                    .collect();

                let by_score_sql = format!(
                    r#"
                    SELECT effective_score AS score, COUNT(*) AS count
                    FROM sessions
                    WHERE NOT is_subagent AND {where_sql}
                    GROUP BY effective_score
                    ORDER BY effective_score DESC
                    "#
                );
                let by_score: Vec<Value> = client
                    .query(&by_score_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let top_tools_sql = format!(
                    r#"
                    SELECT tool_name, COUNT(*) AS session_count
                    FROM sessions, jsonb_array_elements_text(tools_used) AS tool_name
                    WHERE {where_sql}
                    GROUP BY tool_name
                    ORDER BY session_count DESC
                    LIMIT 20
                    "#
                );
                let top_tools: Vec<Value> = client
                    .query(&top_tools_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let by_task_sql = format!(
                    r#"
                    SELECT task_type, COUNT(*) AS count
                    FROM sessions
                    WHERE task_type IS NOT NULL AND task_type <> '' AND {where_sql}
                    GROUP BY task_type
                    ORDER BY count DESC
                    "#
                );
                let by_task: Vec<Value> = client
                    .query(&by_task_sql, &params)
                    .await?
                    .iter()
                    .map(row_to_json)
                    .collect();

                let mut map = Map::new();
                map.insert("totals".to_string(), totals);
                map.insert("by_agent".to_string(), Value::Array(by_agent));
                map.insert("by_model".to_string(), Value::Array(by_model));
                map.insert("by_score".to_string(), Value::Array(by_score));
                map.insert("by_signal".to_string(), Value::Array(by_signal));
                map.insert("by_tech".to_string(), Value::Array(by_tech));
                map.insert("by_task_type".to_string(), Value::Array(by_task));
                map.insert("top_tools".to_string(), Value::Array(top_tools));
                map.insert("top_tech_tags".to_string(), Value::Array(top_tech_tags));

                if let Ok(mut guard) = self.stats_cache.write() {
                    guard.sig = Some(wm_sig);
                    guard.fetched_at = Some(Instant::now());
                    guard.rollups = Some(map.clone());
                }
                map
            }
        };

        let worker_row = client
            .query_opt(
                "SELECT * FROM worker_heartbeats WHERE worker_id = 'primary'",
                &[],
            )
            .await?;
        let worker_val = worker_row
            .as_ref()
            .map(row_to_json)
            .unwrap_or(Value::Null);

        let exports: Vec<Value> = client
            .query(
                "SELECT id, name, created_at, filters, options, train_records, valid_records, \
                        rejected_records, output_dir, (report - 'rejected_details') AS report \
                 FROM export_runs \
                 ORDER BY created_at DESC LIMIT 15",
                &[],
            )
            .await?
            .iter()
            .map(row_to_json)
            .collect();

        let scan_interval = self.get_scan_interval_on_client(&client, 3600).await?;
        let llm_cfg = self.get_llm_config_on_client(&client, true).await?;

        let active_items: Vec<Value> = worker_val
            .get("active_items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let active_ids: HashSet<String> = active_items
            .iter()
            .filter_map(|it| it.get("id").and_then(Value::as_str).map(str::to_string))
            .collect();

        let mut q_clauses: Vec<String> = vec![
            "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))".to_string(),
        ];
        let mut q_pb = ParamBuilder::new();
        if !json_as_bool(llm_cfg.get("include_subagents"), false) {
            q_clauses.push(
                "(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')".to_string(),
            );
        }
        let target_m = llm_cfg
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if json_as_bool(llm_cfg.get("rejudge_outdated_models"), false) && !target_m.is_empty() {
            let p = q_pb.push(target_m);
            q_clauses.push(format!(
                "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM {p})"
            ));
        } else if json_as_bool(llm_cfg.get("enabled"), true) {
            q_clauses.push("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))".to_string());
        } else {
            q_clauses.push(
                "judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan')"
                    .to_string(),
            );
        }

        let q_where = q_clauses.join(" AND ");
        let q_params = q_pb.as_params();
        let q_tot_sql = format!("SELECT COUNT(*) AS c FROM sessions WHERE {q_where}");
        let pending_total: i64 = client.query_one(&q_tot_sql, &q_params).await?.get("c");

        let q_next_sql = format!(
            "SELECT id, agent, project, title, primary_model, privacy_quarantine, is_subagent, \
                    message_count, estimated_sft_tokens \
             FROM sessions \
             WHERE {q_where} \
             ORDER BY (COALESCE(judged_by_model, '') = 'pending_single_rejudge') DESC, \
                      (privacy_quarantine = FALSE) DESC, \
                      (COALESCE(estimated_sft_tokens, 0) <= 65536) DESC, \
                      (is_subagent = FALSE) DESC, \
                      (COALESCE(judged_by_model, '') = 'pending_privacy_rescan') DESC, \
                      COALESCE(estimated_sft_tokens, 0) ASC, \
                      COALESCE(started_at, ingested_at) DESC \
             LIMIT 14"
        );
        let next_up: Vec<Value> = client
            .query(&q_next_sql, &q_params)
            .await?
            .iter()
            .map(row_to_json)
            .filter(|r| {
                r.get("id")
                    .and_then(Value::as_str)
                    .map(|id| !active_ids.contains(id))
                    .unwrap_or(true)
            })
            .take(10)
            .collect();

        let mut out = rollups;
        out.insert("worker".to_string(), worker_val);
        out.insert(
            "worker_queue".to_string(),
            json!({
                "pending_total": pending_total,
                "active_items": active_items,
                "next_up": next_up,
            }),
        );
        out.insert("scan_interval_sec".to_string(), json!(scan_interval));
        out.insert("llm_config".to_string(), Value::Object(llm_cfg));
        out.insert("recent_exports".to_string(), Value::Array(exports));

        Ok(Value::Object(out))
    }

    /// Run a single fast SQL diagnostic pass over `sessions` + `worker_heartbeats`
    /// matching `src/db.py::get_corpus_health_checks()`.
    pub async fn get_corpus_health_checks(&self) -> DbResult<Value> {
        let client = self.pool.get().await?;
        let r = client
            .query_one(
                r#"
                SELECT
                    COUNT(*) AS total_sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level_sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent AND primary_model = 'unknown') AS unknown_model_count,
                    COUNT(*) FILTER (
                        WHERE message_count >= 4
                          AND input_tokens = 0
                          AND output_tokens = 0
                          AND cache_read_tokens = 0
                    ) AS zero_token_count,
                    COUNT(*) FILTER (
                        WHERE is_subagent = TRUE
                          AND parent_session_id IS NOT NULL
                          AND NOT EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id)
                    ) AS orphaned_subagent_count,
                    COUNT(*) FILTER (
                        WHERE COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash']
                    ) AS doom_loop_count,
                    COUNT(*) FILTER (
                        WHERE NOT is_subagent
                          AND llm_score IS NULL
                          AND (NOT privacy_quarantine OR privacy_approved)
                          AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                          AND COALESCE(judged_by_model, '') <> 'skipped_by_user'
                    ) AS unjudged_backlog_count,
                    COUNT(*) FILTER (
                        WHERE llm_score IS NOT NULL
                          AND COALESCE((metadata->'privacy'->>'pii_full_coverage')::boolean, TRUE) = FALSE
                          AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                          AND COALESCE(judged_by_model, '') NOT IN ('skipped_by_user', 'pending_single_rejudge', 'pending_privacy_rescan')
                    ) AS partial_pii_cov_count,
                    (SELECT COUNT(*) FROM worker_heartbeats WHERE worker_id = 'primary') AS has_worker_hb,
                    (SELECT (last_heartbeat_at > NOW() - INTERVAL '3 minutes') FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_fresh,
                    (SELECT EXTRACT(EPOCH FROM (NOW() - last_heartbeat_at))::int FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_age_sec,
                    (SELECT mode FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_mode
                FROM sessions
                "#,
                &[],
            )
            .await?;
        let llm_cfg = self.get_llm_config_on_client(&client, true).await?;

        let total_n: i64 = r.get("total_sessions");
        let top_n: i64 = r.get("top_level_sessions");
        let pct = |cnt: i64, denom: i64| -> f64 {
            if denom > 0 {
                ((cnt as f64 / denom as f64) * 1000.0).round() / 10.0
            } else {
                0.0
            }
        };

        let mut checks: Vec<Value> = Vec::new();

        let unk_cnt: i64 = r.get("unknown_model_count");
        let unk_pct = pct(unk_cnt, top_n);
        let unk_status = if unk_cnt == 0 {
            "ok"
        } else if unk_pct >= 25.0 {
            "warn"
        } else {
            "info"
        };
        checks.push(json!({
            "id": "unknown_model",
            "label": "Unknown Model Attribution",
            "status": unk_status,
            "count": unk_cnt,
            "pct": unk_pct,
            "message": if unk_cnt > 0 {
                format!("{unk_cnt} top-level session(s) ({unk_pct}%) have primary_model='unknown'")
            } else {
                "All top-level sessions have attributed models".to_string()
            },
        }));

        let zt_cnt: i64 = r.get("zero_token_count");
        let zt_pct = pct(zt_cnt, total_n);
        let zt_status = if zt_cnt == 0 {
            "ok"
        } else if total_n >= 10 && zt_pct > 80.0 {
            "warn"
        } else {
            "info"
        };
        checks.push(json!({
            "id": "zero_token_usage",
            "label": "Zero Token Usage",
            "status": zt_status,
            "count": zt_cnt,
            "pct": zt_pct,
            "message": if zt_cnt > 0 {
                format!("{zt_cnt} session(s) ({zt_pct}%) have >=4 turns with zero token counters (advisory for harnesses without token telemetry)")
            } else {
                "All multi-turn sessions report token telemetry".to_string()
            },
        }));

        let orph_cnt: i64 = r.get("orphaned_subagent_count");
        let orph_status = if orph_cnt == 0 {
            "ok"
        } else if orph_cnt >= 25 {
            "warn"
        } else {
            "info"
        };
        checks.push(json!({
            "id": "orphaned_subagents",
            "label": "Orphaned Subagents",
            "status": orph_status,
            "count": orph_cnt,
            "pct": pct(orph_cnt, total_n),
            "message": if orph_cnt > 0 {
                format!("{orph_cnt} subagent session(s) reference a missing parent_session_id")
            } else {
                "All subagent sessions link cleanly to a parent session".to_string()
            },
        }));

        let dl_cnt: i64 = r.get("doom_loop_count");
        let dl_pct = pct(dl_cnt, total_n);
        let dl_status = if dl_cnt == 0 {
            "ok"
        } else if dl_pct >= 15.0 {
            "warn"
        } else {
            "info"
        };
        checks.push(json!({
            "id": "doom_loops",
            "label": "Doom Loops & Tool Thrashing",
            "status": dl_status,
            "count": dl_cnt,
            "pct": dl_pct,
            "message": if dl_cnt > 0 {
                format!("{dl_cnt} session(s) ({dl_pct}%) flagged with doom_loop or tool_thrash signals")
            } else {
                "No doom_loop or tool_thrash trajectories detected".to_string()
            },
        }));

        let llm_enabled = json_as_bool(llm_cfg.get("enabled"), true);
        let unj_cnt: i64 = r.get("unjudged_backlog_count");
        let unj_pct = pct(unj_cnt, top_n);
        if !llm_enabled {
            checks.push(json!({
                "id": "unjudged_backlog",
                "label": "Heuristic Scoring Mode",
                "status": "ok",
                "count": 0,
                "pct": 0.0,
                "message": "Heuristic-only mode active (LLM Judge disabled) — trajectories scored deterministically",
            }));
        } else {
            let unj_status = if unj_cnt == 0 {
                "ok"
            } else if unj_cnt >= 50 {
                "warn"
            } else {
                "info"
            };
            checks.push(json!({
                "id": "unjudged_backlog",
                "label": "Unjudged Clean Backlog",
                "status": unj_status,
                "count": unj_cnt,
                "pct": unj_pct,
                "message": if unj_cnt > 0 {
                    format!("{unj_cnt} clean top-level session(s) awaiting LLM Judge scoring")
                } else {
                    "All clean top-level sessions have been scored".to_string()
                },
            }));
        }

        let part_cnt: i64 = r.get("partial_pii_cov_count");
        if llm_enabled && part_cnt > 0 {
            let part_pct = pct(part_cnt, total_n);
            checks.push(json!({
                "id": "partial_pii_coverage",
                "label": "Partial PII Coverage",
                "status": "info",
                "count": part_cnt,
                "pct": part_pct,
                "message": format!("{part_cnt} large session(s) ({part_pct}%) have partial chunk PII coverage — click Re-scan Partial to complete full sweep"),
            }));
        }

        let has_hb: i64 = r.get("has_worker_hb");
        let worker_fresh: Option<bool> = r.get("worker_fresh");
        let worker_age: Option<i32> = r.get("worker_age_sec");
        let worker_mode: String = r
            .try_get::<_, Option<String>>("worker_mode")
            .ok()
            .flatten()
            .unwrap_or_else(|| "unknown".to_string());
        let (w_status, w_count, w_msg) = if has_hb == 0 {
            (
                "info",
                0,
                "No worker heartbeat recorded yet (advisory)".to_string(),
            )
        } else if worker_fresh == Some(true) {
            (
                "ok",
                0,
                format!(
                    "Worker alive (mode={worker_mode}, heartbeat {}s ago)",
                    worker_age.unwrap_or(0)
                ),
            )
        } else {
            (
                "warn",
                1,
                format!(
                    "Worker heartbeat stale ({}s ago, mode={worker_mode})",
                    worker_age.unwrap_or(0)
                ),
            )
        };
        checks.push(json!({
            "id": "worker_alive",
            "label": "Worker Heartbeat",
            "status": w_status,
            "count": w_count,
            "pct": 0.0,
            "message": w_msg,
        }));

        let overall_status = if checks.iter().any(|c| c["status"] == "error") {
            "error"
        } else if checks.iter().any(|c| c["status"] == "warn") {
            "warn"
        } else {
            "healthy"
        };

        Ok(json!({
            "status": overall_status,
            "checked_sessions": total_n,
            "checks": checks,
        }))
    }

    /// Stream export sessions via a PostgreSQL server-side cursor (`DECLARE export_stream_cursor`)
    /// so multi-GB exports never materialize all JSONB `messages` payloads in RAM simultaneously.
    pub async fn stream_sessions_for_export<F>(
        &self,
        filters: &SessionFilters,
        limit: i64,
        batch_size: i64,
        mut on_row: F,
    ) -> DbResult<usize>
    where
        F: FnMut(Value) -> DbResult<()>,
    {
        let mut eff_filters = filters.clone();
        if !eff_filters.only_quarantined {
            eff_filters.exclude_quarantined = true;
        }
        if eff_filters.task_type.is_none() && eff_filters.task_types.is_empty() {
            eff_filters.exclude_non_coding = true;
        }

        let mut pb = ParamBuilder::new();
        let where_sql = Self::build_session_where(&eff_filters, &mut pb);
        let lim_p = pb.push(limit.max(1));
        let fetch_sz = batch_size.max(20);

        let declare_sql = format!(
            "DECLARE export_stream_cursor CURSOR FOR \
             SELECT \
                 id, agent, raw_session_id, is_subagent, cwd, project, primary_model, \
                 has_verification, outcome, heuristic_score, llm_score, effective_score, \
                 task_type, difficulty, judge, \
                 privacy_quarantine, privacy_approved, \
                 COALESCE(tech_tags, '[]'::jsonb) AS tech_tags, \
                 COALESCE(signals, '[]'::jsonb) AS signals, \
                 tool_definitions, messages, metadata \
             FROM sessions \
             WHERE {where_sql} \
             ORDER BY COALESCE(started_at, ingested_at) ASC \
             LIMIT {lim_p}"
        );

        let mut client = self.pool.get().await?;
        let tx = client
            .build_transaction()
            .read_only(true)
            .start()
            .await?;
        let params = pb.as_params();
        tx.execute(&declare_sql, &params).await?;

        let fetch_sql = format!("FETCH FORWARD {fetch_sz} FROM export_stream_cursor");
        let mut count = 0usize;
        loop {
            let rows = tx.query(&fetch_sql, &[]).await?;
            if rows.is_empty() {
                break;
            }
            for r in rows {
                on_row(row_to_json(&r))?;
                count += 1;
            }
        }
        tx.execute("CLOSE export_stream_cursor", &[]).await?;
        tx.commit().await?;
        let _ = deadpool_postgres::Object::take(client);
        Ok(count)
    }

    /// Cursor-batched fetch of sessions for export (defaults to `limit = 50000`, `batch_size = 200`).
    pub async fn fetch_sessions_for_export(
        &self,
        filters: &SessionFilters,
        limit: i64,
    ) -> DbResult<Vec<Value>> {
        let mut out = Vec::new();
        self.stream_sessions_for_export(filters, limit, 200, |row| {
            out.push(row);
            Ok(())
        })
        .await?;
        Ok(out)
    }

    // =========================================================================
    // Export Runs (`export_runs`)
    // =========================================================================

    pub async fn record_export_run(
        &self,
        name: &str,
        filters: &Value,
        options: &Value,
        report: &Value,
        output_dir: &str,
    ) -> DbResult<Value> {
        let train_records = report
            .get("train_records")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let valid_records = report
            .get("valid_records")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let rejected_records = report
            .get("rejected_records")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;

        let client = self.pool.get().await?;
        let row = client
            .query_one(
                "INSERT INTO export_runs ( \
                     name, filters, options, train_records, valid_records, rejected_records, output_dir, report \
                 ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8) \
                 RETURNING *",
                &[
                    &name,
                    filters,
                    options,
                    &train_records,
                    &valid_records,
                    &rejected_records,
                    &output_dir,
                    report,
                ],
            )
            .await?;
        Ok(row_to_json(&row))
    }

    pub async fn list_export_runs(&self, limit: i64) -> DbResult<Vec<Value>> {
        let client = self.pool.get().await?;
        let lim = limit.max(1);
        let rows = client
            .query(
                "SELECT id, name, created_at, filters, options, train_records, valid_records, \
                        rejected_records, output_dir, (report - 'rejected_details') AS report \
                 FROM export_runs \
                 ORDER BY created_at DESC \
                 LIMIT $1",
                &[&lim],
            )
            .await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    pub async fn get_export_run(&self, run_id: i64) -> DbResult<Option<Value>> {
        let client = self.pool.get().await?;
        let row = client
            .query_opt("SELECT * FROM export_runs WHERE id = $1", &[&run_id])
            .await?;
        Ok(row.map(|r| row_to_json(&r)))
    }

    pub async fn delete_export_run(&self, run_id: i64) -> DbResult<Option<Value>> {
        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let Some(row) = tx
            .query_opt(
                "DELETE FROM export_runs WHERE id = $1 RETURNING *",
                &[&run_id],
            )
            .await?
        else {
            tx.rollback().await?;
            return Ok(None);
        };
        let mut obj = row_to_json_map(&row);
        if let Some(out_dir) = obj.get("output_dir").and_then(Value::as_str).map(str::to_string) {
            if !out_dir.is_empty() {
                let rem = tx
                    .query_one(
                        "SELECT COUNT(*) AS cnt FROM export_runs WHERE output_dir = $1",
                        &[&out_dir],
                    )
                    .await?;
                let cnt: i64 = rem.get("cnt");
                obj.insert("shared_dir_remaining".to_string(), json!(cnt));
            }
        }
        tx.commit().await?;
        Ok(Some(Value::Object(obj)))
    }

    // =========================================================================
    // Corpus Verification Ground-Truth Sync & Backups
    // =========================================================================

    /// Link deterministic build/test verification flags from `corpus-results.jsonl` onto
    /// matching `<agent>:<session_id>` rows in PostgreSQL.
    pub async fn sync_corpus_results(&self, results_path: &Path) -> DbResult<usize> {
        if !results_path.is_file() {
            return Ok(0);
        }
        let file = match File::open(results_path) {
            Ok(f) => f,
            Err(_) => return Ok(0),
        };
        let mut latest_by_sid: HashMap<String, Value> = HashMap::new();
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<Value>(trimmed) {
                if let Some(sid) = rec
                    .get("session_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    latest_by_sid.insert(sid.to_string(), rec);
                }
            }
        }
        if latest_by_sid.is_empty() {
            return Ok(0);
        }

        let mut client = self.pool.get().await?;
        let tx = client.transaction().await?;
        let mut updated = 0usize;

        for (sid, rec) in latest_by_sid {
            let passed = rec
                .get("passed_verification")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let payload = json!({
                "passed": passed,
                "checks": rec.get("checks").cloned().unwrap_or_else(|| json!({})),
                "category": rec.get("category").and_then(Value::as_str).unwrap_or(""),
                "project_id": rec.get("id").and_then(Value::as_str).unwrap_or(""),
            });
            let agent = rec
                .get("agent")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("claude-code");
            let mut candidate_set = HashSet::new();
            candidate_set.insert(format!("{agent}:{sid}"));
            candidate_set.insert(format!("claude-code:{sid}"));
            candidate_set.insert(format!("codex:{sid}"));
            let candidate_ids: Vec<String> = candidate_set.into_iter().collect();

            let n = tx
                .execute(
                    r#"
                    UPDATE sessions
                    SET metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object('corpus_verification', $1::jsonb),
                        has_verification = CASE WHEN $2 THEN TRUE ELSE has_verification END,
                        outcome = CASE WHEN $2 THEN 'success' ELSE outcome END,
                        heuristic_score = CASE WHEN $2 THEN GREATEST(heuristic_score, 5) ELSE heuristic_score END
                    WHERE id = ANY($3)
                    "#,
                    &[&payload, &passed, &candidate_ids],
                )
                .await?;
            updated += n as usize;
        }
        tx.commit().await?;
        if updated > 0 {
            self.invalidate_stats_cache();
        }
        Ok(updated)
    }

    /// Stream all archived sessions to a gzipped `.jsonl.gz` snapshot with daily hard-link rotation.
    pub async fn export_backup_snapshot(
        &self,
        out_path: &Path,
        keep_daily: Option<usize>,
    ) -> DbResult<usize> {
        backup::export_backup_snapshot(self, out_path, keep_daily).await
    }

    /// Non-destructively restore/merge archived sessions from a `.jsonl.gz` or `.jsonl` snapshot.
    pub async fn restore_backup_snapshot(&self, backup_path: &Path) -> DbResult<usize> {
        backup::restore_backup_snapshot(self, backup_path).await
    }
}

fn json_as_bool(v: Option<&Value>, default: bool) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        _ => default,
    }
}

fn json_as_i64(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}
