//! Shared data types, filter builders, and PostgreSQL row-to-JSON helpers.

use chrono::{DateTime, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_postgres::types::ToSql;
use tokio_postgres::Row;

/// Active ingest source tracking row (`ingest_sources`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IngestSourceInfo {
    pub source_key: String,
    pub mtime_ns: i64,
    pub size_bytes: i64,
    pub status: String,
}

/// Lightweight per-session watermark (`updated_at`, `message_count`) for incremental SQLite scanning.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionWatermark {
    pub updated_at: Option<String>,
    pub message_count: i32,
}

/// Structured session query filters matching `src/db.py::_build_session_where`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionFilters {
    pub agent: Option<String>,
    pub agents: Vec<String>,
    pub model: Option<String>,
    pub models: Vec<String>,
    pub model_prefix: Option<String>,
    pub project: Option<String>,
    pub exclude_local_models: bool,
    pub score_source: Option<String>,
    pub min_score: Option<i16>,
    pub max_score: Option<i16>,
    pub outcome: Option<String>,
    pub exclude_failed_outcomes: bool,
    pub exclude_doom_loops: bool,
    pub signal: Option<String>,
    pub exclude_frustrated: bool,
    pub min_tool_efficiency: Option<String>,
    pub task_type: Option<String>,
    pub task_types: Vec<String>,
    pub exclude_non_coding: bool,
    pub include_subagents: bool,
    pub only_rescued: bool,
    pub only_quarantined: bool,
    pub exclude_quarantined: bool,
    pub privacy_risk: Option<String>,
    pub has_thinking: Option<bool>,
    pub has_verification: Option<bool>,
    pub min_tool_calls: Option<i32>,
    pub tool: Option<String>,
    pub tech_stack: Option<String>,
    pub tech_tags: Vec<String>,
    pub q: Option<String>,
}

impl SessionFilters {
    /// Parse a JSON object (e.g. from `/api/sessions` query params or `/api/export` body) into `SessionFilters`.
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
        let get_opt_bool = |k: &str| -> Option<bool> {
            obj.get(k).and_then(|val| match val {
                Value::Bool(b) => Some(*b),
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" => Some(true),
                    "0" | "false" | "no" | "off" => Some(false),
                    _ => None,
                },
                _ => None,
            })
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
        let get_i16 = |k: &str| -> Option<i16> {
            obj.get(k).and_then(|val| match val {
                Value::Number(n) => n.as_i64().and_then(|v| i16::try_from(v).ok()),
                Value::String(s) => s.trim().parse::<i16>().ok(),
                _ => None,
            })
        };
        let get_i32 = |k: &str| -> Option<i32> {
            obj.get(k).and_then(|val| match val {
                Value::Number(n) => n.as_i64().and_then(|v| i32::try_from(v).ok()),
                Value::String(s) => s.trim().parse::<i32>().ok(),
                _ => None,
            })
        };

        Self {
            agent: get_str("agent"),
            agents: get_str_vec("agents"),
            model: get_str("model"),
            models: get_str_vec("models"),
            model_prefix: get_str("model_prefix"),
            project: get_str("project"),
            exclude_local_models: get_bool("exclude_local_models"),
            score_source: get_str("score_source"),
            min_score: get_i16("min_score"),
            max_score: get_i16("max_score"),
            outcome: get_str("outcome"),
            exclude_failed_outcomes: get_bool("exclude_failed_outcomes"),
            exclude_doom_loops: get_bool("exclude_doom_loops"),
            signal: get_str("signal"),
            exclude_frustrated: get_bool("exclude_frustrated"),
            min_tool_efficiency: get_str("min_tool_efficiency"),
            task_type: get_str("task_type"),
            task_types: get_str_vec("task_types"),
            exclude_non_coding: get_bool("exclude_non_coding"),
            include_subagents: get_bool("include_subagents"),
            only_rescued: get_bool("only_rescued"),
            only_quarantined: get_bool("only_quarantined"),
            exclude_quarantined: get_bool("exclude_quarantined"),
            privacy_risk: get_str("privacy_risk"),
            has_thinking: get_opt_bool("has_thinking"),
            has_verification: get_opt_bool("has_verification"),
            min_tool_calls: get_i32("min_tool_calls"),
            tool: get_str("tool"),
            tech_stack: get_str("tech_stack"),
            tech_tags: get_str_vec("tech_tags"),
            q: get_str("q"),
        }
    }
}

/// Parameters for `PostgresTraceStore::upsert_worker_heartbeat`.
#[derive(Debug, Clone)]
pub struct HeartbeatUpdate {
    pub worker_id: String,
    pub scan_interval_sec: i32,
    pub next_scan_at: Option<DateTime<Utc>>,
    pub mode: String,
    pub current_agent: Option<String>,
    pub active_items: Option<Vec<Value>>,
    pub cycles_delta: i64,
    pub files_ingested_delta: i64,
    pub sessions_upserted_delta: i64,
    pub files_rescued_delta: i64,
    pub last_cycle_ms: Option<i32>,
    pub last_error: Option<String>,
}

impl Default for HeartbeatUpdate {
    fn default() -> Self {
        Self {
            worker_id: "primary".to_string(),
            scan_interval_sec: 3600,
            next_scan_at: None,
            mode: "idle".to_string(),
            current_agent: None,
            active_items: None,
            cycles_delta: 0,
            files_ingested_delta: 0,
            sessions_upserted_delta: 0,
            files_rescued_delta: 0,
            last_cycle_ms: None,
            last_error: None,
        }
    }
}

/// Dynamic positional `$1..$N` query parameter builder for `tokio-postgres`.
#[derive(Default)]
pub struct ParamBuilder {
    values: Vec<Box<dyn ToSql + Sync + Send>>,
}

impl ParamBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push<T: ToSql + Sync + Send + 'static>(&mut self, val: T) -> String {
        self.values.push(Box::new(val));
        format!("${}", self.values.len())
    }

    pub fn as_params(&self) -> Vec<&(dyn ToSql + Sync)> {
        self.values
            .iter()
            .map(|b| b.as_ref() as &(dyn ToSql + Sync))
            .collect()
    }
}

/// Parse an optional RFC3339 or ISO-8601 timestamp string into `Option<DateTime<Utc>>`.
pub fn parse_opt_timestamptz(raw: Option<&str>) -> Option<DateTime<Utc>> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&Utc));
    }
    // Handle space separator or naive ISO timestamps
    let normalized = s.replace(' ', "T");
    if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(s, fmt) {
            return Some(DateTime::from_naive_utc_and_offset(naive, Utc));
        }
    }
    None
}

/// Format an `Option<DateTime<Utc>>` to ISO-8601 / RFC3339 JSON value (`Value::Null` when `None`).
pub fn opt_dt_to_json(dt: Option<DateTime<Utc>>) -> Value {
    match dt {
        Some(t) => Value::String(t.to_rfc3339()),
        None => Value::Null,
    }
}

/// Convert any `tokio_postgres::Row` into a JSON object (`Map<String, Value>`) matching Python `psycopg` `dict_row`.
pub fn row_to_json_map(row: &Row) -> Map<String, Value> {
    let mut map = Map::with_capacity(row.len());
    for (idx, col) in row.columns().iter().enumerate() {
        let name = col.name().to_string();
        let val = pg_cell_to_json(row, idx, col.type_());
        map.insert(name, val);
    }
    map
}

pub fn row_to_json(row: &Row) -> Value {
    Value::Object(row_to_json_map(row))
}

fn pg_cell_to_json(row: &Row, idx: usize, ty: &tokio_postgres::types::Type) -> Value {
    use tokio_postgres::types::Type;

    match *ty {
        Type::BOOL => row
            .try_get::<_, Option<bool>>(idx)
            .ok()
            .flatten()
            .map(Value::Bool)
            .unwrap_or(Value::Null),
        Type::INT2 => row
            .try_get::<_, Option<i16>>(idx)
            .ok()
            .flatten()
            .map(Value::from)
            .unwrap_or(Value::Null),
        Type::INT4 => row
            .try_get::<_, Option<i32>>(idx)
            .ok()
            .flatten()
            .map(Value::from)
            .unwrap_or(Value::Null),
        Type::INT8 => row
            .try_get::<_, Option<i64>>(idx)
            .ok()
            .flatten()
            .map(Value::from)
            .unwrap_or(Value::Null),
        Type::FLOAT4 => row
            .try_get::<_, Option<f32>>(idx)
            .ok()
            .flatten()
            .and_then(|v| serde_json::Number::from_f64(f64::from(v)).map(Value::Number))
            .unwrap_or(Value::Null),
        Type::FLOAT8 => row
            .try_get::<_, Option<f64>>(idx)
            .ok()
            .flatten()
            .and_then(|v| serde_json::Number::from_f64(v).map(Value::Number))
            .unwrap_or(Value::Null),
        Type::JSONB | Type::JSON => row
            .try_get::<_, Option<Value>>(idx)
            .ok()
            .flatten()
            .unwrap_or(Value::Null),
        Type::TIMESTAMPTZ => opt_dt_to_json(row.try_get::<_, Option<DateTime<Utc>>>(idx).ok().flatten()),
        Type::TIMESTAMP => row
            .try_get::<_, Option<NaiveDateTime>>(idx)
            .ok()
            .flatten()
            .map(|n| Value::String(DateTime::<Utc>::from_naive_utc_and_offset(n, Utc).to_rfc3339()))
            .unwrap_or(Value::Null),
        Type::TEXT_ARRAY | Type::VARCHAR_ARRAY => row
            .try_get::<_, Option<Vec<String>>>(idx)
            .ok()
            .flatten()
            .map(|v| Value::Array(v.into_iter().map(Value::String).collect()))
            .unwrap_or(Value::Null),
        _ => row
            .try_get::<_, Option<String>>(idx)
            .ok()
            .flatten()
            .map(Value::String)
            .unwrap_or(Value::Null),
    }
}
