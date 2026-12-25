//! Async PostgreSQL 16 JSONB storage layer for Agent Trace Collector.
//!
//! 100% schema & behavioral parity with `src/db.py` using `deadpool-postgres` + `tokio-postgres`.
//!
//! Modules:
//! - [`schema`]: PostgreSQL 16 schema (5 local tables + 2 strictly isolated external dataset tables), advisory-locked `init_schema()`, LLM config defaults/masking, and tech-tag normalization
//! - [`queries`]: Pooled [`PostgresTraceStore`] with watermark-cached stats rollups, monotonic anti-truncation upserts, Postgres-side `work_mem='96MB'` turn slicing, and cursor-batched exports
//! - [`external`]: Strictly isolated `external_datasets` & `external_records` types, filter builder, batched upserts, and explorer/export queries
//! - [`backup`]: Streaming `.jsonl.gz` snapshot export & non-destructive restore with daily hard-link rotation
//! - [`pii_scrub`]: Deterministic HMAC-SHA256 synthetic entity vault & LLM semantic PII replacement scrubber
//! - [`types`]: [`SessionFilters`], [`IngestSourceInfo`], [`SessionWatermark`], [`HeartbeatUpdate`], and row-to-JSON helpers
//! - [`error`]: [`DbError`] and [`DbResult`]

pub mod backup;
pub mod error;
pub mod external;
pub mod pii_scrub;
pub mod queries;
pub mod schema;
pub mod types;

pub use backup::{export_backup_snapshot, restore_backup_snapshot};
pub use error::{DbError, DbResult};
pub use external::{
    build_external_where, ExternalDatasetManifest, ExternalRecordFilters, ExternalRecordInput,
    EXTERNAL_BATCH_CHUNK_SIZE,
};
pub use pii_scrub::{apply_llm_pii_replacements, scrub_strings_with_replacements, SyntheticEntityVault};
pub use queries::PostgresTraceStore;
pub use schema::{
    default_llm_config, init_schema, is_local_student_model, mask_llm_config,
    merge_pinned_and_hidden_tech_tags, normalize_llm_tech_list, normalize_llm_tech_tag,
    normalize_tech_tag, BACKFILL_ADVISORY_LOCK_ID, JUDGE_SYSTEM, LOCAL_STUDENT_MODEL_PATTERNS,
    SCHEMA_INIT_LOCK_ID, SCHEMA_SQL, TECH_TAGS_ALGO_VERSION, TECH_VERIFY_VERSION,
};
pub use types::{
    parse_opt_timestamptz, HeartbeatUpdate, IngestSourceInfo, ParamBuilder, SessionFilters,
    SessionWatermark,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::time::Instant;

    #[test]
    fn schema_sql_contains_all_tables_and_indexes() {
        for needle in [
            "CREATE TABLE IF NOT EXISTS worker_config",
            "CREATE TABLE IF NOT EXISTS worker_heartbeats",
            "CREATE TABLE IF NOT EXISTS ingest_sources",
            "CREATE TABLE IF NOT EXISTS sessions",
            "CREATE TABLE IF NOT EXISTS export_runs",
            "CREATE TABLE IF NOT EXISTS external_datasets",
            "CREATE TABLE IF NOT EXISTS external_records",
            "idx_sessions_activity",
            "idx_sessions_timeline",
            "idx_sessions_unjudged_queue",
            "idx_sessions_tech_tags_gin",
            "idx_sessions_signals_gin",
            "idx_sessions_parent",
            "idx_sessions_fts",
            "idx_ext_records_dataset_filter",
            "idx_ext_records_group",
            "idx_ext_records_tech_tags_gin",
            "idx_ext_records_fts",
            "effective_score SMALLINT GENERATED ALWAYS AS",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS tech_tags JSONB",
            "ALTER TABLE worker_heartbeats ADD COLUMN IF NOT EXISTS active_items JSONB",
        ] {
            assert!(
                SCHEMA_SQL.contains(needle),
                "SCHEMA_SQL missing expected DDL fragment: {needle}"
            );
        }
    }

    #[test]
    fn tech_tag_normalization_and_pin_merging_match_python() {
        assert_eq!(normalize_tech_tag("C#").as_deref(), Some("dotnet"));
        assert_eq!(normalize_tech_tag(".NET").as_deref(), Some("dotnet"));
        assert_eq!(normalize_tech_tag("C++").as_deref(), Some("cpp"));
        assert_eq!(normalize_tech_tag("Next.js").as_deref(), Some("nextjs"));
        assert_eq!(normalize_tech_tag("  ").as_deref(), None);

        assert_eq!(normalize_llm_tech_tag("C#").as_deref(), Some("dotnet"));
        assert_eq!(normalize_llm_tech_tag("bash").as_deref(), None);
        assert_eq!(normalize_llm_tech_tag("Postgres").as_deref(), Some("sql-db"));
        assert_eq!(normalize_llm_tech_tag("swiftui").as_deref(), Some("swift"));

        let meta = json!({
            "pinned_tech_tags": ["rust", "swift"],
            "hidden_tech_tags": ["javascript"]
        });
        let merged = merge_pinned_and_hidden_tech_tags(
            ["python", "javascript"],
            meta.as_object(),
        );
        assert_eq!(merged, vec!["python", "rust", "swift"]);
    }

    #[test]
    fn mask_llm_config_redacts_key_and_upgrades_legacy_prompt() {
        let mut cfg = default_llm_config();
        cfg.insert(
            "api_key".to_string(),
            Value::String("sk-live-secret-1234567890".to_string()),
        );
        cfg.insert(
            "system_prompt".to_string(),
            Value::String(schema::LEGACY_JUDGE_SYSTEM_V1.to_string()),
        );

        let masked = mask_llm_config(&cfg);
        assert_eq!(masked["api_key"], "");
        assert_eq!(masked["has_api_key"], true);
        assert_eq!(masked["api_key_preview"], "sk-li...7890");
        assert_eq!(masked["system_prompt"], JUDGE_SYSTEM);
        assert_eq!(masked["is_custom_prompt"], false);
    }

    #[test]
    fn build_session_where_handles_complex_filters() {
        let filters = SessionFilters::from_json(&json!({
            "agent": "claude-code",
            "model_prefix": "claude-opus,anthropic/claude-sonnet",
            "exclude_local_models": true,
            "score_source": "llm",
            "min_score": 4,
            "exclude_doom_loops": true,
            "tech_stack": "C#,blazor",
            "has_verification": true,
            "q": "postgres migration",
        }));

        let mut pb = ParamBuilder::new();
        let where_sql = PostgresTraceStore::build_session_where(&filters, &mut pb);

        assert!(where_sql.contains("agent = ANY($1)"));
        assert!(where_sql.contains("primary_model ILIKE"));
        assert!(where_sql.contains("primary_model <> 'unknown'"));
        assert!(where_sql.contains("llm_score IS NOT NULL"));
        assert!(where_sql.contains("llm_score >= "));
        assert!(where_sql.contains("doom_loop"));
        assert!(where_sql.contains("COALESCE(tech_tags, '[]'::jsonb) ?|"));
        assert!(where_sql.contains("project ~*"));
        assert!(where_sql.contains("has_verification = TRUE"));
        assert!(where_sql.contains("plainto_tsquery('english'"));
        assert!(where_sql.contains("is_subagent = FALSE"));
        assert!(!pb.as_params().is_empty());
    }

    #[test]
    fn external_schema_sql_contains_isolated_tables_columns_and_indexes() {
        for needle in [
            "CREATE TABLE IF NOT EXISTS external_datasets",
            "CREATE TABLE IF NOT EXISTS external_records",
            "REFERENCES external_datasets(id) ON DELETE CASCADE",
            "sft_count INTEGER NOT NULL DEFAULT 0",
            "dpo_count INTEGER NOT NULL DEFAULT 0",
            "grpo_count INTEGER NOT NULL DEFAULT 0",
            "full_cot_count INTEGER NOT NULL DEFAULT 0",
            "summarized_cot_count INTEGER NOT NULL DEFAULT 0",
            "subsets_json JSONB NOT NULL DEFAULT '[]'::jsonb",
            "audit_report_json JSONB NOT NULL DEFAULT '{}'::jsonb",
            "rejected_model TEXT NOT NULL DEFAULT ''",
            "reasoning_fidelity TEXT NOT NULL DEFAULT 'none'",
            "infra_error_kind TEXT NOT NULL DEFAULT ''",
            "group_id TEXT NOT NULL DEFAULT ''",
            "passed BOOLEAN",
            "reward DOUBLE PRECISION",
            "advantage DOUBLE PRECISION",
            "privacy_status TEXT NOT NULL DEFAULT 'clean'",
            "has_repetition_loop BOOLEAN NOT NULL DEFAULT FALSE",
            "search_text TEXT NOT NULL DEFAULT ''",
            "CREATE INDEX IF NOT EXISTS idx_ext_records_dataset_filter",
            "CREATE INDEX IF NOT EXISTS idx_ext_records_group",
            "CREATE INDEX IF NOT EXISTS idx_ext_records_tech_tags_gin",
            "CREATE INDEX IF NOT EXISTS idx_ext_records_fts",
        ] {
            assert!(
                SCHEMA_SQL.contains(needle),
                "SCHEMA_SQL missing expected external DDL fragment: {needle}"
            );
        }
    }

    #[test]
    fn build_external_where_handles_all_filters_and_edge_cases() {
        // 1. Minimal filters: only dataset_id scope, ignoring "all"/"any" sentinel values
        let empty_filters = ExternalRecordFilters::from_json(&json!({
            "subset": "all",
            "record_kind": "mixed",
            "domain": "ALL",
            "model": "",
            "tech_tag": "all",
            "privacy_status": "all",
            "reasoning_fidelity": "any",
            "search": "   "
        }));
        let mut pb0 = ParamBuilder::new();
        let w0 = build_external_where("hf:aimar00/OpenFrontier-10K", &empty_filters, &mut pb0);
        assert_eq!(w0, "dataset_id = $1");
        assert_eq!(pb0.as_params().len(), 1);

        // 2. Full filter set: subset, record_kind, domain, model, tech_tag, privacy_status,
        //    reasoning_fidelity, exclude_loops, exclude_infra_errors, exclude_quarantined,
        //    verified_only, group_id, and search
        let full_filters = ExternalRecordFilters::from_json(&json!({
            "subset": "preferences",
            "record_kind": "DPO",
            "domain": "kernel",
            "model": "gemini-4-neon",
            "tech_tag": "cpp,shaders-gpu",
            "privacy_status": "scrubbed",
            "exclude_quarantined": true,
            "verified_only": true,
            "reasoning_fidelity": "full_cot_only",
            "exclude_loops": true,
            "exclude_infra_errors": true,
            "group_id": "grp-42",
            "search": "triton matmul"
        }));

        let mut pb = ParamBuilder::new();
        let where_sql = PostgresTraceStore::build_external_where(
            "hf:aimar00/OpenFrontier-10K",
            &full_filters,
            &mut pb,
        );

        assert!(where_sql.contains("dataset_id = $1"));
        assert!(where_sql.contains("subset = $2"));
        assert!(where_sql.contains("record_kind = $3"));
        assert!(where_sql.contains("domain = $4"));
        assert!(where_sql.contains("model = $5"));
        assert!(where_sql.contains("tech_tags ?| $6"));
        assert!(where_sql.contains("privacy_status = $7"));
        assert!(where_sql.contains("privacy_quarantine = FALSE AND privacy_status <> 'quarantined'"));
        assert!(where_sql.contains("verified = TRUE"));
        assert!(where_sql.contains("reasoning_fidelity = $8"));
        assert!(where_sql.contains("has_repetition_loop = FALSE"));
        assert!(where_sql.contains("is_infra_error = FALSE"));
        assert!(where_sql.contains("group_id = $9"));
        assert!(where_sql.contains("plainto_tsquery('english', $10)"));
        assert!(where_sql.contains("title ILIKE $11"));
        assert!(where_sql.contains("external_id ILIKE $12"));
        assert!(where_sql.contains("domain ILIKE $13"));
        assert!(where_sql.contains("model ILIKE $14"));
        assert_eq!(pb.as_params().len(), 14);

        // 3. Only-loops / only-infra-errors toggles & `q` alias for search
        let health_filters = ExternalRecordFilters::from_json(&json!({
            "only_loops": true,
            "only_infra_errors": true,
            "q": "ModuleNotFoundError",
            "limit": 25,
            "offset": 50
        }));
        assert_eq!(health_filters.limit, Some(25));
        assert_eq!(health_filters.offset, Some(50));
        let mut pb2 = ParamBuilder::new();
        let w2 = build_external_where("local:demo", &health_filters, &mut pb2);
        assert!(w2.contains("has_repetition_loop = TRUE"));
        assert!(w2.contains("is_infra_error = TRUE"));
        assert!(w2.contains("plainto_tsquery('english'"));
    }

    #[test]
    fn external_types_roundtrip_serde_with_defaults() {
        let manifest: ExternalDatasetManifest = serde_json::from_value(json!({
            "id": "hf:aimar00/OpenFrontier-10K",
            "slug": "openfrontier-10k",
            "display_name": "OpenFrontier-10K",
            "source_uri": "hf://aimar00/OpenFrontier-10K"
        }))
        .expect("deserialize manifest");
        assert_eq!(manifest.record_kind, "mixed");
        assert_eq!(manifest.license, "");
        assert!(manifest.subsets.is_empty());

        let rec: ExternalRecordInput = serde_json::from_value(json!({
            "id": "hf:aimar00/OpenFrontier-10K::default::of10k_000001",
            "dataset_id": "hf:aimar00/OpenFrontier-10K",
            "external_id": "of10k_000001"
        }))
        .expect("deserialize record");
        assert_eq!(rec.subset, "default");
        assert_eq!(rec.record_kind, "sft");
        assert_eq!(rec.reasoning_fidelity, "none");
        assert_eq!(rec.privacy_status, "clean");
        assert!(rec.messages.is_array());
        assert!(rec.chosen.is_array());
        assert!(rec.rejected.is_array());
    }

    #[test]
    fn llm_pii_replacement_scrubber_is_deterministic_and_protects_identifiers() {
        let msgs = vec![json!({
            "role": "user",
            "content": "Client Acme Corp Ltd asked Alice Mercer to fix MercerHelper and dev1@example.com."
        })];
        let repls = vec![
            json!({"find": "Acme Corp Ltd", "replace": "redacted", "category": "org_name"}),
            json!({"find": "Mercer", "replace": "redacted", "category": "person_name"}),
            json!({"find": "dev1@example.com", "replace": "other", "category": "email"}),
        ];

        let (s1, t1, _, a1) = apply_llm_pii_replacements(
            &msgs,
            "Invoice for Acme Corp Ltd",
            "proj",
            &repls,
            Some("sess-42"),
            Some("test-salt"),
        );
        let (s2, t2, _, a2) = apply_llm_pii_replacements(
            &msgs,
            "Invoice for Acme Corp Ltd",
            "proj",
            &repls,
            Some("sess-42"),
            Some("test-salt"),
        );

        assert_eq!(s1, s2);
        assert_eq!(t1, t2);
        assert_eq!(a1, a2);
        let content = s1[0]["content"].as_str().unwrap();
        assert!(!content.contains("Acme Corp Ltd"));
        assert!(content.contains("MercerHelper"), "must preserve code identifiers");
        assert!(content.contains("dev1@example.com"), "must preserve already-safe surrogates");
        assert!(!t1.contains("Acme Corp Ltd"));
        assert!(!a1.is_empty());

        let diag = scrub_strings_with_replacements(
            &["Leaked Acme Corp Ltd in header".to_string()],
            &repls,
            Some("sess-42"),
            Some("test-salt"),
        );
        assert!(!diag[0].contains("Acme Corp Ltd"));
    }

    #[test]
    fn parse_timestamptz_variants() {
        assert!(parse_opt_timestamptz(Some("2026-04-01T12:34:56Z")).is_some());
        assert!(parse_opt_timestamptz(Some("2026-04-01T12:34:56.789+00:00")).is_some());
        assert!(parse_opt_timestamptz(Some("2026-04-01 12:34:56")).is_some());
        assert!(parse_opt_timestamptz(Some("")).is_none());
        assert!(parse_opt_timestamptz(None).is_none());
    }

    /// Strictly READ-ONLY smoke test against the live PostgreSQL 16 database.
    /// Guarded by `ATC_LIVE_DB_TEST=1` (never writes, never runs DDL/UPDATE/DELETE).
    #[tokio::test]
    async fn live_readonly_db_smoke_test() {
        if std::env::var("ATC_LIVE_DB_TEST").as_deref() != Ok("1") {
            return;
        }
        let db_url = std::env::var("DATABASE_URL")
            .unwrap_or_else(|_| "postgresql://traces:traces_local_pw@127.0.0.1:5433/agent_traces".to_string());
        let store = PostgresTraceStore::new(&db_url).expect("construct store");

        // 1. Watermark-cached stats (uncached + cached second pass)
        let t0 = Instant::now();
        let stats1 = store.get_dashboard_stats().await.expect("get_dashboard_stats");
        let stats_ms = t0.elapsed().as_millis();
        let total_sessions = stats1["totals"]["total_sessions"].as_i64().unwrap_or(0);
        assert!(total_sessions > 0, "expected live DB to contain sessions");
        assert!(stats1["by_agent"].as_array().map(|a| !a.is_empty()).unwrap_or(false));
        assert!(stats1["by_model"].as_array().map(|a| !a.is_empty()).unwrap_or(false));
        assert!(stats1["llm_config"].is_object());

        let t1 = Instant::now();
        let stats2 = store.get_stats(false, true).await.expect("get_stats cached");
        let cached_ms = t1.elapsed().as_millis();
        assert_eq!(stats1["totals"], stats2["totals"]);

        // 2. list_sessions + counts_only
        let listed = store
            .list_sessions(&SessionFilters::default(), 10, 0)
            .await
            .expect("list_sessions");
        let total_listed = listed["total"].as_i64().unwrap_or(0);
        assert!(total_listed > 0, "expected list_sessions total > 0");
        let sessions = listed["sessions"].as_array().expect("sessions array");
        assert!(!sessions.is_empty());

        let counts_only = store
            .list_sessions(&SessionFilters::default(), 0, 0)
            .await
            .expect("counts_only");
        assert_eq!(counts_only["total"].as_i64(), Some(total_listed));
        assert!(counts_only["sessions"].as_array().unwrap().is_empty());

        // 3. Health checks, config, ingest sources, and worker/export SELECT queries (strictly READ-ONLY)
        let health = store.get_corpus_health_checks().await.expect("health checks");
        assert!(health["checked_sessions"].as_i64().unwrap_or(0) > 0);
        let cfg = store.get_worker_config().await.expect("worker config");
        assert!(cfg["scan_interval_sec"].as_i64().unwrap_or(0) >= 60);
        let sources = store
            .get_active_ingest_sources(None)
            .await
            .expect("ingest sources");
        assert!(!sources.is_empty());

        let _watermarks = store
            .load_session_watermarks("claude-code")
            .await
            .expect("load_session_watermarks");
        let _unjudged = store
            .fetch_unjudged_sessions(5, "", false, true, 0, false)
            .await
            .expect("fetch_unjudged_sessions");
        let _unjudged_cnt = store
            .count_unjudged_sessions("", false, true, 0)
            .await
            .expect("count_unjudged_sessions");
        let _quarantined = store
            .fetch_quarantined_sessions(5, false)
            .await
            .expect("fetch_quarantined_sessions");
        let _tv = store
            .fetch_sessions_needing_tech_verify(5, true, false)
            .await
            .expect("fetch_sessions_needing_tech_verify");
        let _tv_cnt = store
            .count_unverified_tech_tag_sessions(true)
            .await
            .expect("count_unverified_tech_tag_sessions");
        let _exports = store.list_export_runs(5).await.expect("list_export_runs");
        let _hb = store
            .get_worker_heartbeat("primary")
            .await
            .expect("get_worker_heartbeat");
        let _healthy = store
            .check_worker_healthy(3600)
            .await
            .expect("check_worker_healthy");
        let _seen = store.get_seen_version().await.expect("get_seen_version");
        let _ssl = store
            .get_ssl_prompt_state()
            .await
            .expect("get_ssl_prompt_state");

        let mut streamed_n = 0usize;
        let stream_total = store
            .stream_sessions_for_export(&SessionFilters::default(), 5, 2, |row| {
                assert!(row.get("id").and_then(Value::as_str).is_some());
                streamed_n += 1;
                Ok(())
            })
            .await
            .expect("stream_sessions_for_export");
        assert_eq!(stream_total, streamed_n);
        assert!(stream_total > 0);

        let top_ids: Vec<&str> = sessions
            .iter()
            .take(3)
            .filter_map(|s| s.get("id").and_then(Value::as_str))
            .collect();
        if let Some(first_id) = top_ids.first() {
            let _msgs_only = store
                .fetch_session_messages_only(first_id)
                .await
                .expect("fetch_session_messages_only");
        }

        // 4. Mega-session Postgres-side slicing (`auto_slice_over=1200`, `SET LOCAL work_mem='96MB'`)
        let client = store.pool().get().await.expect("pool conn");
        let mega = client
            .query_one(
                "SELECT id, message_count FROM sessions ORDER BY message_count DESC LIMIT 1",
                &[],
            )
            .await
            .expect("find largest session");
        let mega_id: String = mega.get("id");
        let mega_count: i32 = mega.get("message_count");

        let t2 = Instant::now();
        let view = store
            .get_session_view(&mega_id, "archive", 1200, 0, 240)
            .await
            .expect("get_session_view")
            .expect("mega session exists");
        let slice_ms = t2.elapsed().as_millis();

        let msgs = view["session"]["messages"].as_array().expect("messages array");
        let msgs_total = view["messages_total"].as_i64().unwrap_or(0);
        if mega_count > 1200 {
            assert_eq!(view["messages_sliced"].as_bool(), Some(true));
            assert_eq!(msgs.len(), 240);
            assert!(msgs_total > 1200);
        }

        eprintln!(
            "LIVE READ-ONLY SMOKE OK: total_sessions={total_sessions}, top_level_listed={total_listed}, \
             sft_tokens={}, cost_usd={:.4}, cache_savings_usd={:.4}, top_ids={top_ids:?}, \
             stats_ms={stats_ms}, cached_stats_ms={cached_ms}, sources={}, streamed_export={stream_total}, \
             mega_id={mega_id}, mega_turns={msgs_total}, sliced_len={}, slice_ms={slice_ms}",
            listed["total_estimated_sft_tokens"],
            listed["total_cost_usd"].as_f64().unwrap_or(0.0),
            listed["total_cache_savings_usd"].as_f64().unwrap_or(0.0),
            sources.len(),
            msgs.len(),
        );
    }
}
