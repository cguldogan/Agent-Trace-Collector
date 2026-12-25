//! Streaming PostgreSQL `.jsonl.gz` backup & non-destructive restore with daily hard-link rotation.
//!
//! 100% behavioral parity with `export_backup_snapshot` and `restore_backup_snapshot` in `src/db.py`.

use crate::error::{DbError, DbResult};
use crate::queries::PostgresTraceStore;
use crate::types::parse_opt_timestamptz;
use chrono::Utc;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Atomically stream all archived sessions (including rescued `source_deleted = TRUE` rows
/// and LLM curation judgments) to a gzipped JSONL snapshot on disk.
///
/// - Refuses to overwrite an existing non-empty snapshot (> 64 bytes) if the database is empty.
/// - Streams via a PostgreSQL server-side cursor (`BACKUP_CURSOR_ITERSIZE`, default 8) inside a
///   read-only transaction so memory stays O(batch_size) even on multi-GB corpora.
/// - Uses `BACKUP_GZIP_LEVEL` (default 3, clamped 1..=9).
/// - Maintains immutable daily hard-link snapshots (`sessions-YYYY-MM-DD.jsonl.gz`) bounded by
///   `keep_daily` (or `BACKUP_KEEP_DAILY`, default 3), never touching unrelated files.
pub async fn export_backup_snapshot(
    store: &PostgresTraceStore,
    out_path: &Path,
    keep_daily: Option<usize>,
) -> DbResult<usize> {
    let abs_out: PathBuf = if out_path.is_absolute() {
        out_path.to_path_buf()
    } else {
        env::current_dir()?.join(out_path)
    };
    let bdir = abs_out
        .parent()
        .ok_or_else(|| DbError::InvalidConfig(format!("Invalid backup path: {}", abs_out.display())))?;
    fs::create_dir_all(bdir)?;

    let eff_keep_daily: usize = match keep_daily {
        Some(k) => k,
        None => env::var("BACKUP_KEEP_DAILY")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(3),
    };
    let comp_level: u32 = env::var("BACKUP_GZIP_LEVEL")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(3)
        .clamp(1, 9);
    let cursor_itersize: i64 = env::var("BACKUP_CURSOR_ITERSIZE")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(2)
        .max(1);

    let mut client = store.pool().get().await?;
    let total_row = client
        .query_one("SELECT COUNT(*) AS c FROM sessions", &[])
        .await?;
    let total_count: i64 = total_row.get("c");
    if total_count == 0 {
        if let Ok(meta) = fs::metadata(&abs_out) {
            if meta.is_file() && meta.len() > 64 {
                return Ok(0);
            }
        }
    }

    let tmp_path = PathBuf::from(format!("{}.tmp.{}", abs_out.display(), std::process::id()));
    let write_res: DbResult<usize> = async {
        let tx = client
            .build_transaction()
            .read_only(true)
            .start()
            .await?;

        tx.execute(
            "DECLARE backup_stream_cursor CURSOR FOR \
             SELECT (to_jsonb(s) - 'effective_score')::text AS line \
             FROM sessions s ORDER BY s.id",
            &[],
        )
        .await?;

        let file = File::create(&tmp_path)?;
        let buf_writer = BufWriter::with_capacity(64 * 1024, file);
        let mut gz = GzEncoder::new(buf_writer, Compression::new(comp_level));
        let fetch_sql = format!("FETCH FORWARD {cursor_itersize} FROM backup_stream_cursor");

        let mut written: usize = 0;
        loop {
            let rows = tx.query(&fetch_sql, &[]).await?;
            if rows.is_empty() {
                break;
            }
            for row in rows {
                let line: String = row.get("line");
                gz.write_all(line.as_bytes())?;
                gz.write_all(b"\n")?;
                written += 1;
            }
        }

        let mut inner_writer = gz.finish()?;
        inner_writer.flush()?;
        drop(inner_writer);

        tx.execute("CLOSE backup_stream_cursor", &[]).await?;
        tx.commit().await?;

        fs::rename(&tmp_path, &abs_out)?;
        Ok(written)
    }
    .await;

    // Discard this pooled connection so tokio-postgres does not retain its expanded
    // multi-MB BytesMut wire buffer from streaming mega-sessions in the idle pool.
    let _ = deadpool_postgres::Object::take(client);

    let written = match write_res {
        Ok(n) => n,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
    };

    if written > 0 && eff_keep_daily > 0 {
        let day_tag = Utc::now().format("%Y-%m-%d").to_string();
        let daily_path = bdir.join(format!("sessions-{day_tag}.jsonl.gz"));
        if !daily_path.is_file() && fs::hard_link(&abs_out, &daily_path).is_err() {
            let _ = fs::copy(&abs_out, &daily_path);
        }

        if let Ok(read_dir) = fs::read_dir(bdir) {
            let mut dailies: Vec<PathBuf> = read_dir
                .filter_map(|e| e.ok())
                .filter_map(|entry| {
                    let fname = entry.file_name().to_string_lossy().to_string();
                    if fname.starts_with("sessions-20") && fname.ends_with(".jsonl.gz") {
                        Some(entry.path())
                    } else {
                        None
                    }
                })
                .collect();
            dailies.sort();
            if dailies.len() > eff_keep_daily {
                let remove_count = dailies.len() - eff_keep_daily;
                for old_p in &dailies[..remove_count] {
                    let _ = fs::remove_file(old_p);
                }
            }
        }
    }

    Ok(written)
}

/// Non-destructively restore/merge archived sessions from a `.jsonl.gz` (or `.jsonl`) snapshot.
/// Never overwrites richer stored trajectories (`EXCLUDED.message_count > sessions.message_count`).
pub async fn restore_backup_snapshot(
    store: &PostgresTraceStore,
    backup_path: &Path,
) -> DbResult<usize> {
    if !backup_path.is_file() {
        return Err(DbError::NotFound(format!(
            "Backup snapshot not found: {}",
            backup_path.display()
        )));
    }

    let is_gz = backup_path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".gz");
    let file = File::open(backup_path)?;
    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut client = store.pool().get().await?;
    let tx = client.transaction().await?;
    let mut restored: usize = 0;

    let stmt = tx
        .prepare(
            r#"
            INSERT INTO sessions (
                id, agent, raw_session_id, parent_session_id, is_subagent,
                source_key, source_deleted, source_deleted_at,
                project, cwd, title, primary_model, models_used,
                started_at, updated_at, ingested_at,
                message_count, user_turn_count, assistant_turn_count,
                tool_call_count, tool_success_count, tool_error_count,
                has_thinking, has_verification, outcome, heuristic_score, llm_score,
                privacy_quarantine, privacy_approved, privacy_risk,
                judged_by_model, judged_at, task_type, difficulty,
                llm_pii_clean, llm_pii_findings, judge,
                input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                estimated_sft_tokens, tools_used, tool_definitions, messages, metadata
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8,
                $9, $10, $11, $12, $13,
                $14, $15, COALESCE($16, NOW()),
                $17, $18, $19,
                $20, $21, $22,
                $23, $24, $25, $26, $27,
                $28, $29, $30,
                $31, $32, $33, $34,
                $35, $36, $37,
                $38, $39, $40, $41,
                $42, $43, $44, $45, $46
            )
            ON CONFLICT (id) DO UPDATE SET
                messages = CASE WHEN EXCLUDED.message_count > sessions.message_count THEN EXCLUDED.messages ELSE sessions.messages END,
                message_count = GREATEST(sessions.message_count, EXCLUDED.message_count),
                estimated_sft_tokens = GREATEST(sessions.estimated_sft_tokens, EXCLUDED.estimated_sft_tokens),
                llm_score = COALESCE(sessions.llm_score, EXCLUDED.llm_score),
                judged_by_model = COALESCE(sessions.judged_by_model, EXCLUDED.judged_by_model),
                judged_at = COALESCE(sessions.judged_at, EXCLUDED.judged_at),
                task_type = COALESCE(sessions.task_type, EXCLUDED.task_type),
                difficulty = COALESCE(sessions.difficulty, EXCLUDED.difficulty),
                llm_pii_clean = COALESCE(sessions.llm_pii_clean, EXCLUDED.llm_pii_clean),
                judge = CASE WHEN sessions.judge = '{}'::jsonb THEN EXCLUDED.judge ELSE sessions.judge END,
                privacy_approved = sessions.privacy_approved OR EXCLUDED.privacy_approved
            "#,
        )
        .await?;

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Some(obj) = rec.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            continue;
        };

        let sp_name = format!("sp_rest_{idx}");
        tx.execute(&format!("SAVEPOINT {sp_name}"), &[]).await?;

        let agent = obj.get("agent").and_then(Value::as_str).unwrap_or("unknown");
        let raw_session_id = obj
            .get("raw_session_id")
            .and_then(Value::as_str)
            .unwrap_or(id);
        let parent_session_id = obj.get("parent_session_id").and_then(Value::as_str);
        let is_subagent = obj
            .get("is_subagent")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let source_key = obj.get("source_key").and_then(Value::as_str);
        let source_deleted = obj
            .get("source_deleted")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let source_deleted_at =
            parse_opt_timestamptz(obj.get("source_deleted_at").and_then(Value::as_str));
        let project = obj.get("project").and_then(Value::as_str).unwrap_or("");
        let cwd = obj.get("cwd").and_then(Value::as_str).unwrap_or("");
        let title = obj.get("title").and_then(Value::as_str).unwrap_or("");
        let primary_model = obj
            .get("primary_model")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let models_used = obj.get("models_used").cloned().unwrap_or_else(|| json!([]));
        let started_at = parse_opt_timestamptz(obj.get("started_at").and_then(Value::as_str));
        let updated_at = parse_opt_timestamptz(obj.get("updated_at").and_then(Value::as_str));
        let ingested_at = parse_opt_timestamptz(obj.get("ingested_at").and_then(Value::as_str));
        let message_count = obj.get("message_count").and_then(Value::as_i64).unwrap_or(0) as i32;
        let user_turn_count = obj
            .get("user_turn_count")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let assistant_turn_count = obj
            .get("assistant_turn_count")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let tool_call_count = obj
            .get("tool_call_count")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let tool_success_count = obj
            .get("tool_success_count")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let tool_error_count = obj
            .get("tool_error_count")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let has_thinking = obj
            .get("has_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_verification = obj
            .get("has_verification")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let outcome = obj
            .get("outcome")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let heuristic_score = obj
            .get("heuristic_score")
            .and_then(Value::as_i64)
            .unwrap_or(3) as i16;
        let llm_score: Option<i16> = obj
            .get("llm_score")
            .and_then(Value::as_i64)
            .map(|v| v as i16);
        let privacy_quarantine = obj
            .get("privacy_quarantine")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let privacy_approved = obj
            .get("privacy_approved")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let privacy_risk = obj
            .get("privacy_risk")
            .and_then(Value::as_str)
            .unwrap_or("clean");
        let judged_by_model = obj.get("judged_by_model").and_then(Value::as_str);
        let judged_at = parse_opt_timestamptz(obj.get("judged_at").and_then(Value::as_str));
        let task_type = obj.get("task_type").and_then(Value::as_str);
        let difficulty = obj.get("difficulty").and_then(Value::as_str);
        let llm_pii_clean = obj.get("llm_pii_clean").and_then(Value::as_bool);
        let llm_pii_findings = obj
            .get("llm_pii_findings")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let judge = obj.get("judge").cloned().unwrap_or_else(|| json!({}));
        let input_tokens = obj.get("input_tokens").and_then(Value::as_i64).unwrap_or(0);
        let output_tokens = obj.get("output_tokens").and_then(Value::as_i64).unwrap_or(0);
        let cache_read_tokens = obj
            .get("cache_read_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let cache_write_tokens = obj
            .get("cache_write_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let estimated_sft_tokens = obj
            .get("estimated_sft_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let tools_used = obj.get("tools_used").cloned().unwrap_or_else(|| json!([]));
        let tool_definitions = obj
            .get("tool_definitions")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let messages = obj.get("messages").cloned().unwrap_or_else(|| json!([]));
        let metadata = obj.get("metadata").cloned().unwrap_or_else(|| json!({}));

        let res = tx
            .execute(
                &stmt,
                &[
                    &id,
                    &agent,
                    &raw_session_id,
                    &parent_session_id,
                    &is_subagent,
                    &source_key,
                    &source_deleted,
                    &source_deleted_at,
                    &project,
                    &cwd,
                    &title,
                    &primary_model,
                    &models_used,
                    &started_at,
                    &updated_at,
                    &ingested_at,
                    &message_count,
                    &user_turn_count,
                    &assistant_turn_count,
                    &tool_call_count,
                    &tool_success_count,
                    &tool_error_count,
                    &has_thinking,
                    &has_verification,
                    &outcome,
                    &heuristic_score,
                    &llm_score,
                    &privacy_quarantine,
                    &privacy_approved,
                    &privacy_risk,
                    &judged_by_model,
                    &judged_at,
                    &task_type,
                    &difficulty,
                    &llm_pii_clean,
                    &llm_pii_findings,
                    &judge,
                    &input_tokens,
                    &output_tokens,
                    &cache_read_tokens,
                    &cache_write_tokens,
                    &estimated_sft_tokens,
                    &tools_used,
                    &tool_definitions,
                    &messages,
                    &metadata,
                ],
            )
            .await;

        match res {
            Ok(_) => {
                tx.execute(&format!("RELEASE SAVEPOINT {sp_name}"), &[])
                    .await?;
                restored += 1;
            }
            Err(_) => {
                tx.execute(&format!("ROLLBACK TO SAVEPOINT {sp_name}"), &[])
                    .await?;
                tx.execute(&format!("RELEASE SAVEPOINT {sp_name}"), &[])
                    .await?;
            }
        }
    }

    tx.commit().await?;
    if restored > 0 {
        store.invalidate_stats_cache();
    }
    Ok(restored)
}
