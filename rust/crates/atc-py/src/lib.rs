//! PyO3 bridge (`_atc_rust`) exposing `atc-core` to Python with GIL-released execution.

use atc_core::curation as core_curation;
use atc_core::media as core_media;
use atc_core::parsers::opencode::SqliteIncrementalFilter;
use atc_core::parsers::{self as core_parsers, ParseConfig};
use atc_core::pricing::{self as core_pricing, CostRequest};
use atc_core::privacy::{self as core_privacy, SessionPrivacyFirewall};
use atc_core::tech_tags as core_tech_tags;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

#[pyclass]
struct RustPrivacyFirewall {
    inner: SessionPrivacyFirewall,
}

#[pymethods]
impl RustPrivacyFirewall {
    #[new]
    #[pyo3(signature = (session_id, cwd=None, extra_roots=None, host_home=None, host_user=None, salt=None))]
    fn new(
        session_id: &str,
        cwd: Option<&str>,
        extra_roots: Option<Vec<String>>,
        host_home: Option<&str>,
        host_user: Option<&str>,
        salt: Option<&str>,
    ) -> Self {
        let roots = extra_roots.unwrap_or_default();
        Self {
            inner: SessionPrivacyFirewall::new(session_id, cwd, &roots, host_home, host_user, salt),
        }
    }

    #[pyo3(signature = (text, is_assistant_target=false))]
    fn scrub_text(&mut self, py: Python<'_>, text: &str, is_assistant_target: bool) -> String {
        py.allow_threads(|| self.inner.scrub_text(text, is_assistant_target))
    }

    fn scrub_messages_json(
        &mut self,
        py: Python<'_>,
        messages_json: &str,
    ) -> PyResult<(String, String)> {
        let res = py.allow_threads(|| -> Result<(String, String), String> {
            let mut msgs: Vec<Value> =
                serde_json::from_str(messages_json).map_err(|e| format!("invalid json: {e}"))?;
            self.inner.scrub_messages_in_place(&mut msgs);
            let cleaned_json =
                serde_json::to_string(&msgs).map_err(|e| format!("serialize error: {e}"))?;
            let audit_json = serde_json::to_string(&self.inner.audit.to_json())
                .map_err(|e| format!("audit serialize error: {e}"))?;
            Ok((cleaned_json, audit_json))
        });
        res.map_err(PyValueError::new_err)
    }

    fn audit_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.audit.to_json())
            .map_err(|e| PyValueError::new_err(format!("audit serialize error: {e}")))
    }
}

#[pyfunction]
#[pyo3(signature = (serialized_json, host_user=None))]
fn verify_zero_leaks(
    py: Python<'_>,
    serialized_json: &str,
    host_user: Option<&str>,
) -> Vec<String> {
    py.allow_threads(|| core_privacy::verify_zero_leaks(serialized_json, host_user))
}

#[pyfunction]
fn is_valid_luhn(raw: &str) -> bool {
    core_privacy::is_valid_luhn(raw)
}

#[pyfunction]
fn is_valid_iban_mod97(raw: &str) -> bool {
    core_privacy::is_valid_iban_mod97(raw)
}

#[pyfunction]
fn is_valid_uk_nhs_mod11(raw: &str) -> bool {
    core_privacy::is_valid_uk_nhs_mod11(raw)
}

#[pyfunction]
#[pyo3(signature = (messages_json, project="", title="", cwd="", topic=""))]
fn detect_tech_tags_json(
    py: Python<'_>,
    messages_json: &str,
    project: &str,
    title: &str,
    cwd: &str,
    topic: &str,
) -> PyResult<Vec<String>> {
    let res = py.allow_threads(|| -> Result<Vec<String>, String> {
        let msgs: Vec<Value> =
            serde_json::from_str(messages_json).map_err(|e| format!("invalid json: {e}"))?;
        Ok(core_tech_tags::detect_tech_tags(
            &msgs, project, title, cwd, topic,
        ))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (
    model_name,
    agent="",
    input_tokens=0,
    output_tokens=0,
    cache_read_tokens=0,
    cache_write_tokens=0,
    assistant_turn_count=1,
    usage_breakdown_json=None,
    overrides_json=None
))]
#[allow(clippy::too_many_arguments)]
fn estimate_session_cost_json(
    py: Python<'_>,
    model_name: &str,
    agent: &str,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    assistant_turn_count: i64,
    usage_breakdown_json: Option<&str>,
    overrides_json: Option<&str>,
) -> PyResult<String> {
    let res = py.allow_threads(|| -> Result<String, String> {
        let ub: Option<Value> = match usage_breakdown_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad usage_breakdown: {e}"))?)
            }
            _ => None,
        };
        let ov: Option<Value> = match overrides_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad overrides: {e}"))?)
            }
            _ => None,
        };
        let est = core_pricing::estimate_session_cost(&CostRequest {
            model_name,
            agent,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            assistant_turn_count,
            usage_breakdown: ub.as_ref(),
            overrides: ov.as_ref(),
        });
        serde_json::to_string(&est).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
fn detect_image_mime(raw: &[u8]) -> Option<String> {
    core_media::detect_image_mime(raw).map(|s| s.to_string())
}

#[pyfunction]
fn strip_image_metadata<'py>(py: Python<'py>, raw: &[u8], mime: &str) -> Bound<'py, PyBytes> {
    let cleaned = py.allow_threads(|| core_media::strip_image_metadata(raw, mime));
    PyBytes::new(py, &cleaned)
}

fn build_parse_config(
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> ParseConfig {
    ParseConfig {
        host_home: host_home.map(|s| s.to_string()),
        host_user: host_user.map(|s| s.to_string()),
        salt: salt.map(|s| s.to_string()),
        ignore_projects: ignore_projects.map(|s| s.to_string()),
        media_enabled,
        media_root: media_root.map(PathBuf::from),
    }
}

type KnownSessionsMap = HashMap<String, (Option<String>, i64)>;

fn parse_known_sessions(
    known_sessions_json: Option<&str>,
) -> Result<Option<KnownSessionsMap>, String> {
    let Some(s) = known_sessions_json.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let val: Value =
        serde_json::from_str(s).map_err(|e| format!("bad known_sessions_json: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Ok(None);
    };
    let mut map: HashMap<String, (Option<String>, i64)> = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if let Some(arr) = v.as_array() {
            let upd = arr.first().and_then(|x| x.as_str()).map(|s| s.to_string());
            let cnt = arr.get(1).and_then(|x| x.as_i64()).unwrap_or(0);
            map.insert(k.clone(), (upd, cnt));
        }
    }
    Ok(Some(map))
}

#[pyfunction]
#[pyo3(signature = (path, host_home=None, host_user=None, salt=None, media_enabled=false, media_root=None, ignore_projects=None))]
#[allow(clippy::too_many_arguments)]
fn parse_claude_file_json(
    py: Python<'_>,
    path: &str,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| {
        let sessions = core_parsers::claude_code::parse_claude_file(path, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (path, host_home=None, host_user=None, salt=None, media_enabled=false, media_root=None, ignore_projects=None))]
#[allow(clippy::too_many_arguments)]
fn parse_codex_file_json(
    py: Python<'_>,
    path: &str,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| {
        let sessions = core_parsers::codex::parse_codex_file(path, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (
    db_path,
    db_filename="opencode.db",
    agent="opencode",
    known_sessions_json=None,
    changed_session_ids=None,
    since_ms=None,
    host_home=None,
    host_user=None,
    salt=None,
    media_enabled=false,
    media_root=None,
    ignore_projects=None
))]
#[allow(clippy::too_many_arguments)]
fn parse_opencode_db_json(
    py: Python<'_>,
    db_path: &str,
    db_filename: &str,
    agent: &str,
    known_sessions_json: Option<&str>,
    changed_session_ids: Option<Vec<String>>,
    since_ms: Option<i64>,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| -> Result<String, String> {
        let filter = SqliteIncrementalFilter {
            known_sessions: parse_known_sessions(known_sessions_json)?,
            changed_session_ids: changed_session_ids.map(|v| v.into_iter().collect::<HashSet<_>>()),
            since_ms,
        };
        let sessions =
            core_parsers::opencode::parse_opencode_db(db_path, db_filename, agent, &filter, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (
    db_path,
    known_sessions_json=None,
    changed_session_ids=None,
    since_ms=None,
    host_home=None,
    host_user=None,
    salt=None,
    media_enabled=false,
    media_root=None,
    ignore_projects=None
))]
#[allow(clippy::too_many_arguments)]
fn parse_kilo_db_json(
    py: Python<'_>,
    db_path: &str,
    known_sessions_json: Option<&str>,
    changed_session_ids: Option<Vec<String>>,
    since_ms: Option<i64>,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| -> Result<String, String> {
        let filter = SqliteIncrementalFilter {
            known_sessions: parse_known_sessions(known_sessions_json)?,
            changed_session_ids: changed_session_ids.map(|v| v.into_iter().collect::<HashSet<_>>()),
            since_ms,
        };
        let sessions = core_parsers::kilo::parse_kilo_db(db_path, &filter, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (path, host_home=None, host_user=None, salt=None, media_enabled=false, media_root=None, ignore_projects=None))]
#[allow(clippy::too_many_arguments)]
fn parse_antigravity_file_json(
    py: Python<'_>,
    path: &str,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| {
        let sessions = core_parsers::antigravity::parse_antigravity_file(path, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (path, host_home=None, host_user=None, salt=None, media_enabled=false, media_root=None, ignore_projects=None))]
#[allow(clippy::too_many_arguments)]
fn parse_omp_file_json(
    py: Python<'_>,
    path: &str,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| {
        let sessions = core_parsers::omp::parse_omp_file(path, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (path, host_home=None, host_user=None, salt=None, media_enabled=false, media_root=None, ignore_projects=None))]
#[allow(clippy::too_many_arguments)]
fn parse_copilot_file_json(
    py: Python<'_>,
    path: &str,
    host_home: Option<&str>,
    host_user: Option<&str>,
    salt: Option<&str>,
    media_enabled: bool,
    media_root: Option<&str>,
    ignore_projects: Option<&str>,
) -> PyResult<String> {
    let cfg = build_parse_config(
        host_home,
        host_user,
        salt,
        media_enabled,
        media_root,
        ignore_projects,
    );
    let res = py.allow_threads(|| {
        let sessions = core_parsers::copilot::parse_copilot_file(path, &cfg);
        serde_json::to_string(&sessions).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (messages_json, tool_outcomes_json=None, verification_info_json=None, tool_definitions_json=None, turn_metrics_json=None))]
fn detect_trajectory_signals_json(
    py: Python<'_>,
    messages_json: &str,
    tool_outcomes_json: Option<&str>,
    verification_info_json: Option<&str>,
    tool_definitions_json: Option<&str>,
    turn_metrics_json: Option<&str>,
) -> PyResult<String> {
    let res = py.allow_threads(|| -> Result<String, String> {
        let msgs: Vec<Value> =
            serde_json::from_str(messages_json).map_err(|e| format!("bad messages: {e}"))?;
        let outcomes: Option<HashMap<String, String>> = match tool_outcomes_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad tool_outcomes: {e}"))?)
            }
            _ => None,
        };
        let verif: Option<Value> = match verification_info_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad verification_info: {e}"))?)
            }
            _ => None,
        };
        let tdefs: Option<Vec<Value>> = match tool_definitions_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad tool_definitions: {e}"))?)
            }
            _ => None,
        };
        let tmetrics: Option<Vec<Value>> = match turn_metrics_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad turn_metrics: {e}"))?)
            }
            _ => None,
        };
        let out = core_curation::detect_trajectory_signals(
            &msgs,
            outcomes.as_ref(),
            verif.as_ref(),
            tdefs.as_deref(),
            tmetrics.as_deref(),
        );
        serde_json::to_string(&out).map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (messages_json, tool_outcomes_json=None, tool_definitions_json=None, turn_metrics_json=None))]
fn derive_outcome_and_verdict_json(
    py: Python<'_>,
    messages_json: &str,
    tool_outcomes_json: Option<&str>,
    tool_definitions_json: Option<&str>,
    turn_metrics_json: Option<&str>,
) -> PyResult<String> {
    let res = py.allow_threads(|| -> Result<String, String> {
        let msgs: Vec<Value> =
            serde_json::from_str(messages_json).map_err(|e| format!("bad messages: {e}"))?;
        let outcomes: HashMap<String, String> = match tool_outcomes_json {
            Some(s) if !s.is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("bad tool_outcomes: {e}"))?
            }
            _ => HashMap::new(),
        };
        let tdefs: Option<Vec<Value>> = match tool_definitions_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad tool_definitions: {e}"))?)
            }
            _ => None,
        };
        let tmetrics: Option<Vec<Value>> = match turn_metrics_json {
            Some(s) if !s.is_empty() => {
                Some(serde_json::from_str(s).map_err(|e| format!("bad turn_metrics: {e}"))?)
            }
            _ => None,
        };
        let (outcome, verif, verdict) = core_curation::derive_outcome_and_verdict(
            &msgs,
            &outcomes,
            tdefs.as_deref(),
            tmetrics.as_deref(),
        );
        serde_json::to_string(&json!({
            "outcome": outcome,
            "verification": verif,
            "verdict": verdict,
        }))
        .map_err(|e| format!("serialize error: {e}"))
    });
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
fn rust_core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _atc_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustPrivacyFirewall>()?;
    m.add_function(wrap_pyfunction!(verify_zero_leaks, m)?)?;
    m.add_function(wrap_pyfunction!(is_valid_luhn, m)?)?;
    m.add_function(wrap_pyfunction!(is_valid_iban_mod97, m)?)?;
    m.add_function(wrap_pyfunction!(is_valid_uk_nhs_mod11, m)?)?;
    m.add_function(wrap_pyfunction!(detect_tech_tags_json, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_session_cost_json, m)?)?;
    m.add_function(wrap_pyfunction!(detect_image_mime, m)?)?;
    m.add_function(wrap_pyfunction!(strip_image_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(parse_claude_file_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_codex_file_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_opencode_db_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_kilo_db_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_antigravity_file_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_omp_file_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_copilot_file_json, m)?)?;
    m.add_function(wrap_pyfunction!(detect_trajectory_signals_json, m)?)?;
    m.add_function(wrap_pyfunction!(derive_outcome_and_verdict_json, m)?)?;
    m.add_function(wrap_pyfunction!(rust_core_version, m)?)?;
    Ok(())
}
