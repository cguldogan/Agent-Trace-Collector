//! Strictly isolated PostgreSQL storage for external datasets (`external_datasets` & `external_records`).
//!
//! **CRITICAL INVARIANT:** Nothing in this module ever reads, writes, or joins against
//! `sessions`, `ingest_sources`, `worker_heartbeats`, `worker_config`, or `export_runs`.

use crate::error::{DbError, DbResult};
use crate::queries::PostgresTraceStore;
use crate::schema::{filter_tech_tag_synonyms, normalize_tech_tag};
use crate::types::{row_to_json, row_to_json_map, ParamBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

/// Number of rows inserted per multi-row `INSERT ... ON CONFLICT DO UPDATE` statement.
/// 200 rows × 32 bound parameters = 6,400 params (safely below PostgreSQL's 32,767 wire limit).
pub const EXTERNAL_BATCH_CHUNK_SIZE: usize = 200;

fn default_mixed_kind() -> String {
    "mixed".to_string()
}

fn default_subset() -> String {
    "default".to_string()
}

fn default_sft_kind() -> String {
    "sft".to_string()
}

fn default_reasoning_fidelity() -> String {
    "none".to_string()
}

fn default_privacy_status() -> String {
    "clean".to_string()
}

fn default_json_array() -> Value {
    Value::Array(Vec::new())
}

fn default_json_object() -> Value {
    Value::Object(Map::new())
}

fn ensure_json_array(v: &Value) -> Value {
    if v.is_array() {
        v.clone()
    } else {
        Value::Array(Vec::new())
    }
}

fn ensure_json_object(v: &Value) -> Value {
    if v.is_object() {
        v.clone()
    } else {
        Value::Object(Map::new())
    }
}

/// Dataset-level manifest written to `external_datasets`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalDatasetManifest {
    pub id: String,
    pub slug: String,
    pub display_name: String,
    pub source_uri: String,
    #[serde(default)]
    pub license: String,
    #[serde(default = "default_mixed_kind")]
    pub record_kind: String,
    #[serde(default)]
    pub subsets: Vec<String>,
    #[serde(default = "default_json_object")]
    pub audit_report: Value,
}

impl Default for ExternalDatasetManifest {
    fn default() -> Self {
        Self {
            id: String::new(),
            slug: String::new(),
            display_name: String::new(),
            source_uri: String::new(),
            license: String::new(),
            record_kind: default_mixed_kind(),
            subsets: Vec::new(),
            audit_report: default_json_object(),
        }
    }
}

/// Normalized row payload written to `external_records`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalRecordInput {
    pub id: String,
    pub dataset_id: String,
    pub external_id: String,
    #[serde(default = "default_subset")]
    pub subset: String,
    #[serde(default = "default_sft_kind")]
    pub record_kind: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub rejected_model: String,
    #[serde(default)]
    pub difficulty: String,
    #[serde(default)]
    pub verified: bool,
    #[serde(default = "default_reasoning_fidelity")]
    pub reasoning_fidelity: String,
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_json_array")]
    pub messages: Value,
    #[serde(default = "default_json_array")]
    pub chosen: Value,
    #[serde(default = "default_json_array")]
    pub rejected: Value,
    #[serde(default)]
    pub rejected_reason: String,
    #[serde(default)]
    pub is_infra_error: bool,
    #[serde(default)]
    pub infra_error_kind: String,
    #[serde(default)]
    pub group_id: String,
    #[serde(default)]
    pub passed: Option<bool>,
    #[serde(default)]
    pub reward: Option<f64>,
    #[serde(default)]
    pub advantage: Option<f64>,
    #[serde(default)]
    pub output_tokens: i32,
    #[serde(default = "default_privacy_status")]
    pub privacy_status: String,
    #[serde(default)]
    pub privacy_quarantine: bool,
    #[serde(default = "default_json_object")]
    pub privacy_audit: Value,
    #[serde(default)]
    pub has_repetition_loop: bool,
    #[serde(default)]
    pub tech_tags: Vec<String>,
    #[serde(default = "default_json_object")]
    pub signals: Value,
    #[serde(default = "default_json_object")]
    pub metadata: Value,
    #[serde(default)]
    pub search_text: String,
}

impl Default for ExternalRecordInput {
    fn default() -> Self {
        Self {
            id: String::new(),
            dataset_id: String::new(),
            external_id: String::new(),
            subset: default_subset(),
            record_kind: default_sft_kind(),
            domain: String::new(),
            source: String::new(),
            model: String::new(),
            rejected_model: String::new(),
            difficulty: String::new(),
            verified: false,
            reasoning_fidelity: default_reasoning_fidelity(),
            title: String::new(),
            messages: default_json_array(),
            chosen: default_json_array(),
            rejected: default_json_array(),
            rejected_reason: String::new(),
            is_infra_error: false,
            infra_error_kind: String::new(),
            group_id: String::new(),
            passed: None,
            reward: None,
            advantage: None,
            output_tokens: 0,
            privacy_status: default_privacy_status(),
            privacy_quarantine: false,
            privacy_audit: default_json_object(),
            has_repetition_loop: false,
            tech_tags: Vec::new(),
            signals: default_json_object(),
            metadata: default_json_object(),
            search_text: String::new(),
        }
    }
}

/// Filter & pagination parameters for querying `external_records`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalRecordFilters {
    #[serde(default)]
    pub subset: Option<String>,
    #[serde(default)]
    pub record_kind: Option<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub tech_tag: Option<String>,
    #[serde(default)]
    pub tech_tags: Vec<String>,
    #[serde(default)]
    pub privacy_status: Option<String>,
    #[serde(default)]
    pub exclude_quarantined: bool,
    #[serde(default)]
    pub verified_only: bool,
    #[serde(default)]
    pub reasoning_fidelity: Option<String>,
    #[serde(default)]
    pub exclude_loops: bool,
    #[serde(default)]
    pub only_loops: bool,
    #[serde(default)]
    pub exclude_infra_errors: bool,
    #[serde(default)]
    pub only_infra_errors: bool,
    #[serde(default)]
    pub group_id: Option<String>,
    #[serde(default, alias = "q")]
    pub search: Option<String>,
    #[serde(default)]
    pub limit: Option<i64>,
    #[serde(default)]
    pub offset: Option<i64>,
}

impl ExternalRecordFilters {
    /// Parse a JSON object (e.g. from query params or export payloads) into `ExternalRecordFilters`.
    pub fn from_json(v: &Value) -> Self {
        let Some(obj) = v.as_object() else {
            return Self::default();
        };
        let get_str = |k: &str| -> Option<String> {
            obj.get(k).and_then(|val| match val {
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
        };
        let get_bool = |k: &str| -> bool {
            match obj.get(k) {
                Some(Value::Bool(b)) => *b,
                Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
                Some(Value::String(s)) => matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                ),
                _ => false,
            }
        };
        let get_str_vec = |k: &str| -> Vec<String> {
            match obj.get(k) {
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
        };
        let get_i64 = |k: &str| -> Option<i64> {
            obj.get(k).and_then(|val| match val {
                Value::Number(n) => n.as_i64(),
                Value::String(s) => s.trim().parse::<i64>().ok(),
                _ => None,
            })
        };

        Self {
            subset: get_str("subset"),
            record_kind: get_str("record_kind"),
            domain: get_str("domain"),
            model: get_str("model"),
            tech_tag: get_str("tech_tag"),
            tech_tags: get_str_vec("tech_tags"),
            privacy_status: get_str("privacy_status"),
            exclude_quarantined: get_bool("exclude_quarantined"),
            verified_only: get_bool("verified_only"),
            reasoning_fidelity: get_str("reasoning_fidelity"),
            exclude_loops: get_bool("exclude_loops"),
            only_loops: get_bool("only_loops"),
            exclude_infra_errors: get_bool("exclude_infra_errors"),
            only_infra_errors: get_bool("only_infra_errors"),
            group_id: get_str("group_id"),
            search: get_str("search").or_else(|| get_str("q")),
            limit: get_i64("limit"),
            offset: get_i64("offset"),
        }
    }
}

/// Build a parameterized PostgreSQL `WHERE` clause for `external_records`.
///
/// Always scopes to `dataset_id = $1` and preserves index usage across
/// `idx_ext_records_dataset_filter`, `idx_ext_records_group`,
/// `idx_ext_records_tech_tags_gin`, and `idx_ext_records_fts`.
pub fn build_external_where(
    dataset_id: &str,
    filters: &ExternalRecordFilters,
    pb: &mut ParamBuilder,
) -> String {
    let p_ds = pb.push(dataset_id.to_string());
    let mut clauses: Vec<String> = vec![format!("dataset_id = {p_ds}")];

    if let Some(raw) = filters.subset.as_deref() {
        let s = raw.trim();
        if !s.is_empty() && !s.eq_ignore_ascii_case("all") {
            let p = pb.push(s.to_string());
            clauses.push(format!("subset = {p}"));
        }
    }

    if let Some(raw) = filters.record_kind.as_deref() {
        let s = raw.trim().to_ascii_lowercase();
        if !s.is_empty() && s != "all" && s != "mixed" {
            let p = pb.push(s);
            clauses.push(format!("record_kind = {p}"));
        }
    }

    if let Some(raw) = filters.domain.as_deref() {
        let s = raw.trim();
        if !s.is_empty() && !s.eq_ignore_ascii_case("all") {
            let p = pb.push(s.to_string());
            clauses.push(format!("domain = {p}"));
        }
    }

    if let Some(raw) = filters.model.as_deref() {
        let s = raw.trim();
        if !s.is_empty() && !s.eq_ignore_ascii_case("all") {
            let p = pb.push(s.to_string());
            clauses.push(format!("model = {p}"));
        }
    }

    let mut raw_tags: Vec<String> = filters
        .tech_tags
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "all")
        .collect();
    if let Some(raw_tag) = filters.tech_tag.as_deref() {
        for part in raw_tag.split(',') {
            let tok = part.trim().to_ascii_lowercase();
            if !tok.is_empty() && tok != "all" {
                raw_tags.push(tok);
            }
        }
    }
    if !raw_tags.is_empty() {
        let mut gin_tokens: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for raw_tok in &raw_tags {
            let norm_tok = normalize_tech_tag(raw_tok).unwrap_or_else(|| raw_tok.clone());
            for cand in std::iter::once(raw_tok.as_str())
                .chain(std::iter::once(norm_tok.as_str()))
                .chain(filter_tech_tag_synonyms(&norm_tok).iter().copied())
                .chain(filter_tech_tag_synonyms(raw_tok).iter().copied())
            {
                if !cand.is_empty() && seen.insert(cand.to_string()) {
                    gin_tokens.push(cand.to_string());
                }
            }
        }
        if !gin_tokens.is_empty() {
            let p = pb.push(gin_tokens);
            clauses.push(format!("tech_tags ?| {p}"));
        }
    }

    if let Some(raw) = filters.privacy_status.as_deref() {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "all" => {}
            "clean_or_scrubbed" | "non_quarantined" => {
                clauses.push(
                    "(privacy_quarantine = FALSE AND privacy_status IN ('clean', 'scrubbed'))"
                        .to_string(),
                );
            }
            "clean_only" | "clean" => {
                clauses.push("privacy_status = 'clean'".to_string());
            }
            _ => {
                let p = pb.push(s);
                clauses.push(format!("privacy_status = {p}"));
            }
        }
    }

    if filters.exclude_quarantined {
        clauses.push("(privacy_quarantine = FALSE AND privacy_status <> 'quarantined')".to_string());
    }

    if filters.verified_only {
        clauses.push("verified = TRUE".to_string());
    }

    if let Some(raw) = filters.reasoning_fidelity.as_deref() {
        let s = raw.trim().to_ascii_lowercase();
        if !s.is_empty() && s != "all" && s != "any" {
            let mapped = if s == "full_cot_only" {
                "full_cot".to_string()
            } else {
                s
            };
            let p = pb.push(mapped);
            clauses.push(format!("reasoning_fidelity = {p}"));
        }
    }

    if filters.exclude_loops {
        clauses.push("has_repetition_loop = FALSE".to_string());
    } else if filters.only_loops {
        clauses.push("has_repetition_loop = TRUE".to_string());
    }

    if filters.exclude_infra_errors {
        clauses.push("is_infra_error = FALSE".to_string());
    } else if filters.only_infra_errors {
        clauses.push("is_infra_error = TRUE".to_string());
    }

    if let Some(raw) = filters.group_id.as_deref() {
        let s = raw.trim();
        if !s.is_empty() {
            let p = pb.push(s.to_string());
            clauses.push(format!("group_id = {p}"));
        }
    }

    if let Some(raw) = filters.search.as_deref() {
        let q = raw.trim();
        if !q.is_empty() {
            let like = format!("%{q}%");
            let pq = pb.push(q.to_string());
            let pl1 = pb.push(like.clone());
            let pl2 = pb.push(like.clone());
            let pl3 = pb.push(like.clone());
            let pl4 = pb.push(like);
            clauses.push(format!(
                "(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(domain, '') || ' ' || coalesce(source, '') || ' ' || coalesce(model, '') || ' ' || left(coalesce(search_text, ''), 4000)) @@ plainto_tsquery('english', {pq}) \
                 OR title ILIKE {pl1} OR external_id ILIKE {pl2} OR domain ILIKE {pl3} OR model ILIKE {pl4})"
            ));
        }
    }

    clauses.join(" AND ")
}

impl PostgresTraceStore {
    /// Convenience wrapper around [`build_external_where`].
    pub fn build_external_where(
        dataset_id: &str,
        filters: &ExternalRecordFilters,
        pb: &mut ParamBuilder,
    ) -> String {
        build_external_where(dataset_id, filters, pb)
    }

    /// Insert or update an external dataset manifest in `external_datasets`.
    pub async fn upsert_external_dataset_manifest(
        &self,
        manifest: &ExternalDatasetManifest,
    ) -> DbResult<()> {
        let client = self.pool().get().await?;
        let subsets_json = Value::Array(
            manifest
                .subsets
                .iter()
                .map(|s| Value::String(s.clone()))
                .collect(),
        );
        let audit_report_json = ensure_json_object(&manifest.audit_report);
        let record_kind = if manifest.record_kind.trim().is_empty() {
            "mixed"
        } else {
            manifest.record_kind.trim()
        };

        client
            .execute(
                "INSERT INTO external_datasets (
                    id, slug, display_name, source_uri, license, record_kind,
                    subsets_json, audit_report_json, imported_at, updated_at
                 ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW(), NOW())
                 ON CONFLICT (id) DO UPDATE SET
                    slug = EXCLUDED.slug,
                    display_name = EXCLUDED.display_name,
                    source_uri = EXCLUDED.source_uri,
                    license = EXCLUDED.license,
                    record_kind = EXCLUDED.record_kind,
                    subsets_json = CASE
                        WHEN jsonb_array_length(EXCLUDED.subsets_json) > 0 THEN EXCLUDED.subsets_json
                        ELSE external_datasets.subsets_json
                    END,
                    audit_report_json = CASE
                        WHEN EXCLUDED.audit_report_json <> '{}'::jsonb THEN EXCLUDED.audit_report_json
                        ELSE external_datasets.audit_report_json
                    END,
                    updated_at = NOW()",
                &[
                    &manifest.id,
                    &manifest.slug,
                    &manifest.display_name,
                    &manifest.source_uri,
                    &manifest.license,
                    &record_kind,
                    &subsets_json,
                    &audit_report_json,
                ],
            )
            .await?;
        Ok(())
    }

    /// Upsert a batch of `ExternalRecordInput` rows into `external_records` inside a single
    /// transaction, chunked into multi-row `INSERT ... ON CONFLICT (id) DO UPDATE` statements
    /// of [`EXTERNAL_BATCH_CHUNK_SIZE`] (200) rows for high throughput.
    pub async fn upsert_external_records_batch(
        &self,
        records: &[ExternalRecordInput],
    ) -> DbResult<usize> {
        if records.is_empty() {
            return Ok(0);
        }

        let mut client = self.pool().get().await?;
        let tx = client.transaction().await?;
        let mut total_upserted = 0usize;

        for chunk in records.chunks(EXTERNAL_BATCH_CHUNK_SIZE) {
            // Deduplicate by `id` within the chunk (keeping the last occurrence) so PostgreSQL
            // never errors with "ON CONFLICT DO UPDATE command cannot affect row a second time".
            let mut last_idx_by_id: HashMap<&str, usize> = HashMap::with_capacity(chunk.len());
            for (idx, rec) in chunk.iter().enumerate() {
                last_idx_by_id.insert(rec.id.as_str(), idx);
            }

            let mut pb = ParamBuilder::new();
            let mut row_placeholders: Vec<String> = Vec::with_capacity(last_idx_by_id.len());

            for (idx, rec) in chunk.iter().enumerate() {
                if last_idx_by_id.get(rec.id.as_str()).copied() != Some(idx) {
                    continue;
                }
                let p_id = pb.push(rec.id.clone());
                let p_dataset_id = pb.push(rec.dataset_id.clone());
                let p_external_id = pb.push(rec.external_id.clone());
                let p_subset = pb.push(if rec.subset.is_empty() {
                    "default".to_string()
                } else {
                    rec.subset.clone()
                });
                let p_record_kind = pb.push(if rec.record_kind.is_empty() {
                    "sft".to_string()
                } else {
                    rec.record_kind.clone()
                });
                let p_domain = pb.push(rec.domain.clone());
                let p_source = pb.push(rec.source.clone());
                let p_model = pb.push(rec.model.clone());
                let p_rejected_model = pb.push(rec.rejected_model.clone());
                let p_difficulty = pb.push(rec.difficulty.clone());
                let p_verified = pb.push(rec.verified);
                let p_reasoning_fidelity = pb.push(if rec.reasoning_fidelity.is_empty() {
                    "none".to_string()
                } else {
                    rec.reasoning_fidelity.clone()
                });
                let p_title = pb.push(rec.title.clone());
                let p_messages = pb.push(ensure_json_array(&rec.messages));
                let p_chosen = pb.push(ensure_json_array(&rec.chosen));
                let p_rejected = pb.push(ensure_json_array(&rec.rejected));
                let p_rejected_reason = pb.push(rec.rejected_reason.clone());
                let p_is_infra_error = pb.push(rec.is_infra_error);
                let p_infra_error_kind = pb.push(rec.infra_error_kind.clone());
                let p_group_id = pb.push(rec.group_id.clone());
                let p_passed = pb.push(rec.passed);
                let p_reward = pb.push(rec.reward);
                let p_advantage = pb.push(rec.advantage);
                let p_output_tokens = pb.push(rec.output_tokens);
                let p_privacy_status = pb.push(if rec.privacy_status.is_empty() {
                    "clean".to_string()
                } else {
                    rec.privacy_status.clone()
                });
                let p_privacy_quarantine = pb.push(rec.privacy_quarantine);
                let p_privacy_audit = pb.push(ensure_json_object(&rec.privacy_audit));
                let p_has_repetition_loop = pb.push(rec.has_repetition_loop);
                let p_tech_tags = pb.push(Value::Array(
                    rec.tech_tags
                        .iter()
                        .map(|t| Value::String(t.clone()))
                        .collect(),
                ));
                let p_signals = pb.push(ensure_json_object(&rec.signals));
                let p_metadata = pb.push(ensure_json_object(&rec.metadata));
                let p_search_text = pb.push(rec.search_text.clone());

                row_placeholders.push(format!(
                    "({p_id}, {p_dataset_id}, {p_external_id}, {p_subset}, {p_record_kind}, \
                     {p_domain}, {p_source}, {p_model}, {p_rejected_model}, {p_difficulty}, \
                     {p_verified}, {p_reasoning_fidelity}, {p_title}, {p_messages}, {p_chosen}, \
                     {p_rejected}, {p_rejected_reason}, {p_is_infra_error}, {p_infra_error_kind}, \
                     {p_group_id}, {p_passed}, {p_reward}, {p_advantage}, {p_output_tokens}, \
                     {p_privacy_status}, {p_privacy_quarantine}, {p_privacy_audit}, \
                     {p_has_repetition_loop}, {p_tech_tags}, {p_signals}, {p_metadata}, \
                     {p_search_text}, NOW())"
                ));
            }

            if row_placeholders.is_empty() {
                continue;
            }

            let sql = format!(
                "INSERT INTO external_records (
                    id, dataset_id, external_id, subset, record_kind,
                    domain, source, model, rejected_model, difficulty,
                    verified, reasoning_fidelity, title, messages, chosen,
                    rejected, rejected_reason, is_infra_error, infra_error_kind,
                    group_id, passed, reward, advantage, output_tokens,
                    privacy_status, privacy_quarantine, privacy_audit,
                    has_repetition_loop, tech_tags, signals, metadata,
                    search_text, imported_at
                 ) VALUES {}
                 ON CONFLICT (id) DO UPDATE SET
                    dataset_id = EXCLUDED.dataset_id,
                    external_id = EXCLUDED.external_id,
                    subset = EXCLUDED.subset,
                    record_kind = EXCLUDED.record_kind,
                    domain = EXCLUDED.domain,
                    source = EXCLUDED.source,
                    model = EXCLUDED.model,
                    rejected_model = EXCLUDED.rejected_model,
                    difficulty = EXCLUDED.difficulty,
                    verified = EXCLUDED.verified,
                    reasoning_fidelity = EXCLUDED.reasoning_fidelity,
                    title = EXCLUDED.title,
                    messages = EXCLUDED.messages,
                    chosen = EXCLUDED.chosen,
                    rejected = EXCLUDED.rejected,
                    rejected_reason = EXCLUDED.rejected_reason,
                    is_infra_error = EXCLUDED.is_infra_error,
                    infra_error_kind = EXCLUDED.infra_error_kind,
                    group_id = EXCLUDED.group_id,
                    passed = EXCLUDED.passed,
                    reward = EXCLUDED.reward,
                    advantage = EXCLUDED.advantage,
                    output_tokens = EXCLUDED.output_tokens,
                    privacy_status = EXCLUDED.privacy_status,
                    privacy_quarantine = EXCLUDED.privacy_quarantine,
                    privacy_audit = EXCLUDED.privacy_audit,
                    has_repetition_loop = EXCLUDED.has_repetition_loop,
                    tech_tags = EXCLUDED.tech_tags,
                    signals = EXCLUDED.signals,
                    metadata = EXCLUDED.metadata,
                    search_text = EXCLUDED.search_text,
                    imported_at = NOW()",
                row_placeholders.join(", ")
            );

            let params = pb.as_params();
            let affected = tx.execute(&sql, &params).await?;
            total_upserted += affected as usize;
        }

        tx.commit().await?;
        Ok(total_upserted)
    }

    /// Recompute exact row/kind/health/privacy/CoT/token/facet aggregates in SQL from
    /// `external_records`, update the `external_datasets` manifest row, and return it.
    pub async fn recompute_external_dataset_stats(&self, dataset_id: &str) -> DbResult<Value> {
        let client = self.pool().get().await?;
        let row = client
            .query_opt(
                "WITH agg AS (
                    SELECT
                        COUNT(*)::INT AS row_count,
                        COUNT(*) FILTER (WHERE record_kind = 'sft')::INT AS sft_count,
                        COUNT(*) FILTER (WHERE record_kind = 'dpo')::INT AS dpo_count,
                        COUNT(*) FILTER (WHERE record_kind = 'grpo')::INT AS grpo_count,
                        COUNT(*) FILTER (WHERE verified = TRUE)::INT AS verified_count,
                        COUNT(*) FILTER (WHERE privacy_status = 'scrubbed')::INT AS scrubbed_count,
                        COUNT(*) FILTER (WHERE privacy_quarantine = TRUE OR privacy_status = 'quarantined')::INT AS quarantined_count,
                        COUNT(*) FILTER (WHERE has_repetition_loop = TRUE)::INT AS loop_count,
                        COUNT(*) FILTER (WHERE is_infra_error = TRUE)::INT AS infra_error_count,
                        COUNT(*) FILTER (WHERE reasoning_fidelity = 'full_cot')::INT AS full_cot_count,
                        COUNT(*) FILTER (WHERE reasoning_fidelity = 'summarized')::INT AS summarized_cot_count,
                        COALESCE(SUM(output_tokens::BIGINT), 0)::BIGINT AS total_tokens
                    FROM external_records
                    WHERE dataset_id = $1
                ),
                subsets AS (
                    SELECT COALESCE(jsonb_agg(subset ORDER BY subset), '[]'::jsonb) AS val
                    FROM (
                        SELECT DISTINCT subset
                        FROM external_records
                        WHERE dataset_id = $1 AND subset <> ''
                    ) s
                ),
                domains AS (
                    SELECT COALESCE(jsonb_object_agg(domain, cnt), '{}'::jsonb) AS val
                    FROM (
                        SELECT domain, COUNT(*)::BIGINT AS cnt
                        FROM external_records
                        WHERE dataset_id = $1 AND domain <> ''
                        GROUP BY domain
                    ) s
                ),
                models AS (
                    SELECT COALESCE(jsonb_object_agg(model, cnt), '{}'::jsonb) AS val
                    FROM (
                        SELECT model, COUNT(*)::BIGINT AS cnt
                        FROM external_records
                        WHERE dataset_id = $1 AND model <> ''
                        GROUP BY model
                    ) s
                ),
                tags AS (
                    SELECT COALESCE(jsonb_object_agg(tag, cnt), '{}'::jsonb) AS val
                    FROM (
                        SELECT elem AS tag, COUNT(*)::BIGINT AS cnt
                        FROM external_records,
                             LATERAL jsonb_array_elements_text(tech_tags) AS elem
                        WHERE dataset_id = $1 AND elem <> ''
                        GROUP BY elem
                    ) s
                )
                UPDATE external_datasets d
                SET
                    record_kind = CASE
                        WHEN agg.row_count = 0 THEN d.record_kind
                        WHEN agg.sft_count > 0 AND agg.dpo_count = 0 AND agg.grpo_count = 0 THEN 'sft'
                        WHEN agg.dpo_count > 0 AND agg.sft_count = 0 AND agg.grpo_count = 0 THEN 'dpo'
                        WHEN agg.grpo_count > 0 AND agg.sft_count = 0 AND agg.dpo_count = 0 THEN 'grpo'
                        ELSE 'mixed'
                    END,
                    row_count = agg.row_count,
                    sft_count = agg.sft_count,
                    dpo_count = agg.dpo_count,
                    grpo_count = agg.grpo_count,
                    verified_count = agg.verified_count,
                    scrubbed_count = agg.scrubbed_count,
                    quarantined_count = agg.quarantined_count,
                    loop_count = agg.loop_count,
                    infra_error_count = agg.infra_error_count,
                    full_cot_count = agg.full_cot_count,
                    summarized_cot_count = agg.summarized_cot_count,
                    total_tokens = agg.total_tokens,
                    subsets_json = subsets.val,
                    domains_json = domains.val,
                    models_json = models.val,
                    tech_tags_json = tags.val,
                    updated_at = NOW()
                FROM agg, subsets, domains, models, tags
                WHERE d.id = $1
                RETURNING d.*",
                &[&dataset_id],
            )
            .await?;

        match row {
            Some(r) => Ok(row_to_json(&r)),
            None => Err(DbError::NotFound(format!(
                "external dataset not found: {dataset_id}"
            ))),
        }
    }

    /// List all imported external datasets ordered by most recently imported.
    pub async fn list_external_datasets(&self) -> DbResult<Vec<Value>> {
        let client = self.pool().get().await?;
        let rows = client
            .query(
                "SELECT * FROM external_datasets ORDER BY imported_at DESC, id ASC",
                &[],
            )
            .await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    /// Fetch a single external dataset manifest by ID.
    pub async fn get_external_dataset(&self, dataset_id: &str) -> DbResult<Option<Value>> {
        let client = self.pool().get().await?;
        let row = client
            .query_opt("SELECT * FROM external_datasets WHERE id = $1", &[&dataset_id])
            .await?;
        Ok(row.map(|r| row_to_json(&r)))
    }

    /// List paginated external records (metadata-only, omitting heavy `messages`/`chosen`/`rejected`
    /// and `search_text` payloads) along with `{ total, records, facets }`.
    pub async fn list_external_records(
        &self,
        dataset_id: &str,
        filters: &ExternalRecordFilters,
    ) -> DbResult<Value> {
        let client = self.pool().get().await?;
        let mut pb = ParamBuilder::new();
        let where_sql = build_external_where(dataset_id, filters, &mut pb);

        let count_sql = format!("SELECT COUNT(*)::BIGINT AS total FROM external_records WHERE {where_sql}");
        let total: i64 = {
            let params = pb.as_params();
            client.query_one(&count_sql, &params).await?.get("total")
        };

        let limit = filters.limit.unwrap_or(50).clamp(0, 500);
        let offset = filters.offset.unwrap_or(0).max(0);

        let records: Vec<Value> = if limit > 0 {
            let p_lim = pb.push(limit);
            let p_off = pb.push(offset);
            let list_sql = format!(
                "SELECT
                    id, dataset_id, external_id, subset, record_kind,
                    domain, source, model, rejected_model, difficulty,
                    verified, reasoning_fidelity, title, rejected_reason,
                    is_infra_error, infra_error_kind, group_id, passed,
                    reward, advantage, output_tokens, privacy_status,
                    privacy_quarantine, privacy_audit, has_repetition_loop,
                    tech_tags, signals, metadata, imported_at
                 FROM external_records
                 WHERE {where_sql}
                 ORDER BY imported_at DESC, id ASC
                 LIMIT {p_lim} OFFSET {p_off}"
            );
            let params = pb.as_params();
            let rows = client.query(&list_sql, &params).await?;
            rows.iter().map(row_to_json).collect()
        } else {
            Vec::new()
        };

        // Fast PK lookup on `external_datasets` for precomputed facets (<0.2ms),
        // with a live SQL fallback if stats haven't been recomputed yet.
        let ds_row = client
            .query_opt(
                "SELECT
                    row_count, sft_count, dpo_count, grpo_count,
                    scrubbed_count, quarantined_count, loop_count, infra_error_count,
                    full_cot_count, summarized_cot_count,
                    subsets_json, domains_json, models_json, tech_tags_json
                 FROM external_datasets
                 WHERE id = $1",
                &[&dataset_id],
            )
            .await?;

        let facets = if let Some(ds) = ds_row {
            let row_count: i32 = ds.get("row_count");
            if row_count > 0 || total == 0 {
                let sft_count: i32 = ds.get("sft_count");
                let dpo_count: i32 = ds.get("dpo_count");
                let grpo_count: i32 = ds.get("grpo_count");
                let scrubbed_count: i32 = ds.get("scrubbed_count");
                let quarantined_count: i32 = ds.get("quarantined_count");
                let loop_count: i32 = ds.get("loop_count");
                let infra_error_count: i32 = ds.get("infra_error_count");
                let full_cot_count: i32 = ds.get("full_cot_count");
                let summarized_cot_count: i32 = ds.get("summarized_cot_count");
                let clean_count = (row_count - scrubbed_count - quarantined_count).max(0);
                let none_cot_count = (row_count - full_cot_count - summarized_cot_count).max(0);

                let subsets: Value = ds.get("subsets_json");
                let domains: Value = ds.get("domains_json");
                let models: Value = ds.get("models_json");
                let tech_tags: Value = ds.get("tech_tags_json");

                json!({
                    "subsets": subsets,
                    "record_kinds": {
                        "sft": sft_count,
                        "dpo": dpo_count,
                        "grpo": grpo_count
                    },
                    "domains": domains,
                    "models": models,
                    "tech_tags": tech_tags,
                    "privacy_statuses": {
                        "clean": clean_count,
                        "scrubbed": scrubbed_count,
                        "quarantined": quarantined_count
                    },
                    "reasoning_fidelities": {
                        "full_cot": full_cot_count,
                        "summarized": summarized_cot_count,
                        "none": none_cot_count
                    },
                    "health": {
                        "loops": loop_count,
                        "infra_errors": infra_error_count
                    }
                })
            } else {
                Self::query_live_external_facets(&client, dataset_id).await?
            }
        } else {
            Self::query_live_external_facets(&client, dataset_id).await?
        };

        Ok(json!({
            "total": total,
            "records": records,
            "facets": facets
        }))
    }

    async fn query_live_external_facets(
        client: &deadpool_postgres::Client,
        dataset_id: &str,
    ) -> DbResult<Value> {
        let row = client
            .query_one(
                "WITH agg AS (
                    SELECT
                        COUNT(*) FILTER (WHERE record_kind = 'sft')::INT AS sft_count,
                        COUNT(*) FILTER (WHERE record_kind = 'dpo')::INT AS dpo_count,
                        COUNT(*) FILTER (WHERE record_kind = 'grpo')::INT AS grpo_count,
                        COUNT(*) FILTER (WHERE privacy_status = 'clean' AND privacy_quarantine = FALSE)::INT AS clean_count,
                        COUNT(*) FILTER (WHERE privacy_status = 'scrubbed')::INT AS scrubbed_count,
                        COUNT(*) FILTER (WHERE privacy_quarantine = TRUE OR privacy_status = 'quarantined')::INT AS quarantined_count,
                        COUNT(*) FILTER (WHERE reasoning_fidelity = 'full_cot')::INT AS full_cot_count,
                        COUNT(*) FILTER (WHERE reasoning_fidelity = 'summarized')::INT AS summarized_cot_count,
                        COUNT(*) FILTER (WHERE reasoning_fidelity = 'none')::INT AS none_cot_count,
                        COUNT(*) FILTER (WHERE has_repetition_loop = TRUE)::INT AS loop_count,
                        COUNT(*) FILTER (WHERE is_infra_error = TRUE)::INT AS infra_error_count
                    FROM external_records
                    WHERE dataset_id = $1
                ),
                subsets AS (
                    SELECT COALESCE(jsonb_agg(subset ORDER BY subset), '[]'::jsonb) AS val
                    FROM (SELECT DISTINCT subset FROM external_records WHERE dataset_id = $1 AND subset <> '') s
                ),
                domains AS (
                    SELECT COALESCE(jsonb_object_agg(domain, cnt), '{}'::jsonb) AS val
                    FROM (SELECT domain, COUNT(*)::BIGINT AS cnt FROM external_records WHERE dataset_id = $1 AND domain <> '' GROUP BY domain) s
                ),
                models AS (
                    SELECT COALESCE(jsonb_object_agg(model, cnt), '{}'::jsonb) AS val
                    FROM (SELECT model, COUNT(*)::BIGINT AS cnt FROM external_records WHERE dataset_id = $1 AND model <> '' GROUP BY model) s
                ),
                tags AS (
                    SELECT COALESCE(jsonb_object_agg(tag, cnt), '{}'::jsonb) AS val
                    FROM (
                        SELECT elem AS tag, COUNT(*)::BIGINT AS cnt
                        FROM external_records, LATERAL jsonb_array_elements_text(tech_tags) AS elem
                        WHERE dataset_id = $1 AND elem <> ''
                        GROUP BY elem
                    ) s
                )
                SELECT
                    agg.sft_count, agg.dpo_count, agg.grpo_count,
                    agg.clean_count, agg.scrubbed_count, agg.quarantined_count,
                    agg.full_cot_count, agg.summarized_cot_count, agg.none_cot_count,
                    agg.loop_count, agg.infra_error_count,
                    subsets.val AS subsets,
                    domains.val AS domains,
                    models.val AS models,
                    tags.val AS tech_tags
                FROM agg, subsets, domains, models, tags",
                &[&dataset_id],
            )
            .await?;

        Ok(json!({
            "subsets": row.get::<_, Value>("subsets"),
            "record_kinds": {
                "sft": row.get::<_, i32>("sft_count"),
                "dpo": row.get::<_, i32>("dpo_count"),
                "grpo": row.get::<_, i32>("grpo_count")
            },
            "domains": row.get::<_, Value>("domains"),
            "models": row.get::<_, Value>("models"),
            "tech_tags": row.get::<_, Value>("tech_tags"),
            "privacy_statuses": {
                "clean": row.get::<_, i32>("clean_count"),
                "scrubbed": row.get::<_, i32>("scrubbed_count"),
                "quarantined": row.get::<_, i32>("quarantined_count")
            },
            "reasoning_fidelities": {
                "full_cot": row.get::<_, i32>("full_cot_count"),
                "summarized": row.get::<_, i32>("summarized_cot_count"),
                "none": row.get::<_, i32>("none_cot_count")
            },
            "health": {
                "loops": row.get::<_, i32>("loop_count"),
                "infra_errors": row.get::<_, i32>("infra_error_count")
            }
        }))
    }

    /// Fetch a full external record including `messages`, `chosen`, and `rejected`.
    ///
    /// When `record_kind == "grpo"` and `group_id` is non-empty, also attaches
    /// `group_rollouts: [...]` containing all sibling completions sharing `(dataset_id, group_id)`
    /// ordered by `reward DESC NULLS LAST, id ASC`.
    pub async fn get_external_record(&self, record_id: &str) -> DbResult<Option<Value>> {
        let client = self.pool().get().await?;
        let Some(row) = client
            .query_opt("SELECT * FROM external_records WHERE id = $1", &[&record_id])
            .await?
        else {
            return Ok(None);
        };

        let mut map = row_to_json_map(&row);
        let record_kind = map
            .get("record_kind")
            .and_then(Value::as_str)
            .unwrap_or("");
        let group_id = map
            .get("group_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let dataset_id = map
            .get("dataset_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        if record_kind == "grpo" && !group_id.is_empty() && !dataset_id.is_empty() {
            let siblings = client
                .query(
                    "SELECT * FROM external_records
                     WHERE dataset_id = $1 AND group_id = $2
                     ORDER BY reward DESC NULLS LAST, id ASC",
                    &[&dataset_id, &group_id],
                )
                .await?;
            let rollouts: Vec<Value> = siblings.iter().map(row_to_json).collect();
            map.insert("group_rollouts".to_string(), Value::Array(rollouts));
        }

        Ok(Some(Value::Object(map)))
    }

    /// Fetch full `external_records` rows matching `filters` for standalone export or opt-in
    /// corpus blending, optionally capped by `max_rows`.
    pub async fn fetch_external_records_for_export(
        &self,
        dataset_id: &str,
        filters: &ExternalRecordFilters,
        max_rows: Option<usize>,
    ) -> DbResult<Vec<Value>> {
        if max_rows == Some(0) {
            return Ok(Vec::new());
        }

        let client = self.pool().get().await?;
        let mut pb = ParamBuilder::new();
        let where_sql = build_external_where(dataset_id, filters, &mut pb);

        let limit_clause = if let Some(max) = max_rows {
            let lim = i64::try_from(max).unwrap_or(i64::MAX);
            let p_lim = pb.push(lim);
            format!(" LIMIT {p_lim}")
        } else {
            String::new()
        };

        let sql = format!(
            "SELECT * FROM external_records WHERE {where_sql} ORDER BY id ASC{limit_clause}"
        );
        let params = pb.as_params();
        let rows = client.query(&sql, &params).await?;
        Ok(rows.iter().map(row_to_json).collect())
    }

    /// Cascade-delete an external dataset and all of its `external_records` (never touches `sessions`).
    pub async fn delete_external_dataset(&self, dataset_id: &str) -> DbResult<bool> {
        let client = self.pool().get().await?;
        let affected = client
            .execute("DELETE FROM external_datasets WHERE id = $1", &[&dataset_id])
            .await?;
        Ok(affected > 0)
    }
}
