//! SFT Dataset Preparation, Smart Output Budgeting, Tool-Schema Synthesis, Validation,
//! and Full 17-Format Export Pipeline (`atc_core::exporters::sft_pipeline`).
//!
//! Faithful high-performance Rust port of `src/sft_pipeline.py`.

use crate::curation::{
    classify_infra_error, detect_reasoning_fidelity, detect_text_repetition_loop,
    detect_text_repetition_loop_for_reasoning, detect_user_corrections, split_inline_think,
};
use crate::exporters::decontam::{NgramDecontaminator, DEFAULT_DECONTAM_NGRAM};
use crate::exporters::nemo::{
    build_atif_v1_7_record, build_nemo_energon_record, build_polar_trace_records,
    extract_nemo_gym_pivot_records, extract_nemo_gym_turn_sim_records,
    extract_nemo_rl_preference_records, extract_tool_eval_samples, pack_records_for_megatron_sft,
    write_nemo_config_sidecars,
};
use crate::exporters::parquet::{write_records_to_parquet, DEFAULT_PARQUET_ROW_GROUP_SIZE};
use crate::parsers::to_py_json_string;
use crate::privacy::{verify_zero_leaks, SessionPrivacyFirewall};

fn take_chars(s: &str, max_chars: usize) -> String {
    crate::parsers::take_chars(s, max_chars).to_string()
}
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

pub const PORTABLE_SCHEMA_VERSION: &str = "opencode-sft/v2";
pub const PORTABLE_SYSTEM_MESSAGE: &str = "You are an expert software engineering agent. Explore the repository, use tools carefully, verify your changes with tests or builds when possible, and respond concisely.";

pub const SUPPORTED_DATASET_FORMATS: &[&str] = &[
    "sft",
    "preference",
    "grpo",
    "online_rl",
    "kto",
    "verl",
    "llama_factory",
    "prm",
    "nemo_steerlm",
    "nemo_rl_preference",
    "nemo_gym_pivot",
    "nemo_gym_turn_sim",
    "atif",
    "megatron_packed",
    "tool_eval",
    "polar_trace",
    "nemo_energon",
];

static HTML_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(?:!DOCTYPE|html|head|body|script|style|svg)\b.*?>").expect("html tag re")
});
static WS_COLLAPSE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").expect("ws re"));
static DATA_URI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]{120,}").expect("data uri re")
});
static SVG_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<svg\b.*?</svg>").expect("svg block re"));
static BINARY_NOISE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\x00-\x08\x0e-\x1f]{8,}").expect("binary noise re"));
static IMPORTANT_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(?:\berror\b|\bfail(?:ed|ure)?\b|\bexception\b|\btraceback\b|\bwarning\b|\bFile "|exit code)"#,
    )
    .expect("important line re")
});
static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("think block re"));
static THINK_CONTENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>(.*?)</think>").expect("think content re"));
static SYSTEM_REMINDER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<system-reminder>.*?</system-reminder>\s*").expect("sys reminder re")
});
static TOOLS_USED_SUMMARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<tools-used-before-summary>.*?</tools-used-before-summary>\s*")
        .expect("tools used summary re")
});
static PERSISTED_OUTPUT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)<persisted-output>\s*Output too large \([^)]+\)\.\s*Full output saved to:[^\n]+\s*(?:Preview \([^)]+\):\r?\n)?(.*?)</persisted-output>",
    )
    .expect("persisted output re")
});
static CODEX_TOOLS_CALL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\btools\.([A-Za-z0-9_]+)\s*\(").expect("codex tools re"));
static CODEX_SCRIPT_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^Script completed\r?\nWall time\s+[^\r\n]+\r?\nOutput:\r?\n?")
        .expect("codex script header re")
});
static READ_TOOL_FAILURE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:error\b|enoent\b|eacces\b|file does not exist|path does not exist|no such file or directory|permission denied|failed to (?:read|open|fetch)|invalid regular expression)",
    )
    .expect("read tool fail re")
});
static EXIT_CODE_ZERO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:\bexit[_\s-]*code["\s:=]+0\b|\bexited\s+with\s+code\s+0\b)"#)
        .expect("exit code zero re")
});
static EXIT_ZERO_TEST_FAILURE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?im)(?:Traceback \(most recent call last\):|\b[1-9]\d*\s+failed\b|^FAIL\b|\bAssertionError:|\bBuild FAILED\b)",
    )
    .expect("exit zero fail re")
});
static NONZERO_EXIT_CODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(?:\bexit[_\s-]*code["\s:=]+[1-9]\d*\b|\bexit\s+status\s+[1-9]\d*\b|\bexited\s+with\s+code\s+[1-9]\d*\b)"#,
    )
    .expect("nonzero exit re")
});
static TOOL_EXEC_FAILURE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?im)(?:Traceback \(most recent call last\):|^\s*(?:ERROR:|FAIL:|FAILED\b|error\[E\d+\])|",
        r"\b[1-9]\d*\s+failed\b|",
        r"\b(?:SyntaxError|TypeError|ValueError|AttributeError|ImportError|ModuleNotFoundError|",
        r"NameError|KeyError|IndexError|RuntimeError|AssertionError|CompilationError):|",
        r"\bCompilation failed\b|\bBuild FAILED\b|\bcommand not found\b|",
        r"\bNo such file or directory\b|\bPermission denied\b|\bold_string not found\b|\bTarget not found\b)"
    ))
    .expect("tool exec fail re")
});
static ABSENT_INPUT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:\[DATA_URI_OMITTED\]|\[SVG_OMITTED\]|\[BASE64_BLOB_OMITTED\]|\[Screenshot omitted\]|\[Image\s*#\d+\]|\[Pasted text\s*#\d+[^\]]*\])",
    )
    .expect("absent input re")
});
static LAST_USER_PLACEHOLDER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:\[REDACTED\]|\[SENSITIVE_FILE_CONTENT_REDACTED[^\]]*\]|EXAMPLE_REDACTED|0000_example_doc_id)",
    )
    .expect("last user placeholder re")
});
static FLATTENED_TOOL_HISTORY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|\n)\s*(?:\[Tool result:|\[Called tools:)").expect("flattened tool re")
});
static VERIFICATION_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:pytest|python3?\s+-m\s+unittest|playwright\s+test|dotnet\s+(?:test|build)|",
        r"cargo\s+(?:test|check|clippy)|",
        r"(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|check|typecheck|lint)|",
        r"vitest|jest|go\s+test|ruff\s+check|mypy|tsc\b|swift\s+test|xcodebuild\b.*\btest|",
        r"make\s+test|\./gradlew\s+test|mvn\s+test)\b"
    ))
    .expect("verification cmd re")
});

static JS_PROP_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[\{\s,])(?:"|')?(?:cmd|command)(?:"|')?\s*:\s*"#).expect("js cmd re")
});
static JS_PROP_WORKDIR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[\{\s,])(?:"|')?(?:workdir|cwd)(?:"|')?\s*:\s*"#).expect("js workdir re")
});

// ---------------------------------------------------------------------------
// Public Config & Report Types
// ---------------------------------------------------------------------------

fn default_reasoning_mode() -> String {
    "drop".to_string()
}
fn default_student_context() -> usize {
    32768
}
fn default_valid_ratio() -> f64 {
    0.05
}
fn default_seed() -> u64 {
    42
}
fn default_tool_mode() -> String {
    "native".to_string()
}
fn default_split_strategy() -> String {
    "repo_grouped".to_string()
}
fn default_true() -> bool {
    true
}
fn default_dataset_format() -> String {
    "sft".to_string()
}
fn default_reasoning_history_mode() -> String {
    "all".to_string()
}
fn default_tool_args_format() -> String {
    "json_string".to_string()
}
fn default_system_prompt_mode() -> String {
    "portable".to_string()
}
fn default_reasoning_fidelity_filter() -> String {
    "any".to_string()
}
fn default_parquet_row_group_size() -> usize {
    DEFAULT_PARQUET_ROW_GROUP_SIZE
}

/// Complete export configuration matching Python `export_sft_dataset()` and HTTP API payloads.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportConfig {
    #[serde(default = "default_reasoning_mode")]
    pub reasoning_mode: String,
    #[serde(default = "default_student_context")]
    pub student_context: usize,
    #[serde(default = "default_valid_ratio")]
    pub valid_ratio: f64,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub system_prompt: Option<String>,
    #[serde(default = "default_tool_mode")]
    pub tool_mode: String,
    #[serde(default = "default_split_strategy")]
    pub split_strategy: String,
    #[serde(default = "default_true")]
    pub deduplicate_prefixes: bool,
    #[serde(default = "default_dataset_format")]
    pub dataset_format: String,
    pub test_ratio: f64,
    #[serde(default = "default_true")]
    pub split_long_sessions: bool,
    pub trust_pre_scrubbed: bool,
    pub strip_harness_scaffolding: bool,
    pub write_parquet: Option<bool>,
    #[serde(default = "default_reasoning_history_mode")]
    pub reasoning_history_mode: String,
    #[serde(default = "default_tool_args_format")]
    pub tool_args_format: String,
    #[serde(default = "default_system_prompt_mode")]
    pub system_prompt_mode: String,
    pub emit_loss_mask: bool,
    #[serde(default = "default_true")]
    pub mask_errored_turns: bool,
    pub drop_absent_inputs: bool,
    pub drop_last_user_placeholders: bool,
    pub drop_flattened_tool_history: bool,
    pub deduplicate_near_duplicates: bool,
    pub max_rows_per_session: usize,
    pub include_media: bool,
    pub media_root: Option<PathBuf>,
    pub fast_preview: bool,
    pub host_user: Option<String>,
    pub host_home: Option<String>,
    pub salt: Option<String>,
    #[serde(default = "default_true")]
    pub exclude_infra_errors: bool,
    #[serde(default)]
    pub exclude_repetition_loops: bool,
    #[serde(default = "default_reasoning_fidelity_filter")]
    pub reasoning_fidelity_filter: String,
    #[serde(default)]
    pub decontam_lockbox_paths: Vec<String>,
    #[serde(default = "default_parquet_row_group_size")]
    pub parquet_row_group_size: usize,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            reasoning_mode: default_reasoning_mode(),
            student_context: default_student_context(),
            valid_ratio: default_valid_ratio(),
            seed: default_seed(),
            system_prompt: None,
            tool_mode: default_tool_mode(),
            split_strategy: default_split_strategy(),
            deduplicate_prefixes: true,
            dataset_format: default_dataset_format(),
            test_ratio: 0.0,
            split_long_sessions: true,
            trust_pre_scrubbed: false,
            strip_harness_scaffolding: false,
            write_parquet: None,
            reasoning_history_mode: default_reasoning_history_mode(),
            tool_args_format: default_tool_args_format(),
            system_prompt_mode: default_system_prompt_mode(),
            emit_loss_mask: false,
            mask_errored_turns: true,
            drop_absent_inputs: false,
            drop_last_user_placeholders: false,
            drop_flattened_tool_history: false,
            deduplicate_near_duplicates: false,
            max_rows_per_session: 0,
            include_media: false,
            media_root: None,
            fast_preview: false,
            host_user: None,
            host_home: None,
            salt: None,
            exclude_infra_errors: true,
            exclude_repetition_loops: false,
            reasoning_fidelity_filter: default_reasoning_fidelity_filter(),
            decontam_lockbox_paths: Vec::new(),
            parquet_row_group_size: default_parquet_row_group_size(),
        }
    }
}

impl ExportConfig {
    fn resolved_host_user(&self) -> Option<String> {
        self.host_user
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("HOST_USER").ok().filter(|s| !s.is_empty()))
            .or_else(|| std::env::var("USER").ok().filter(|s| !s.is_empty()))
    }

    fn resolved_host_home(&self) -> Option<String> {
        self.host_home
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("HOST_HOME").ok().filter(|s| !s.is_empty()))
            .or_else(|| std::env::var("HOME").ok().filter(|s| !s.is_empty()))
    }

    fn resolved_salt(&self) -> Option<String> {
        self.salt
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("PRIVACY_SALT").ok().filter(|s| !s.is_empty()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldoutLeakCheck {
    pub zero_conversation_overlap: bool,
    pub zero_repo_overlap: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenStats {
    pub total: usize,
    pub median: usize,
    pub p95: usize,
    pub max: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub errors: usize,
    pub zero_leak_verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportReport {
    pub schema_version: String,
    pub dataset_format: String,
    pub generated_at: String,
    pub reasoning_mode: String,
    pub reasoning_history_mode: String,
    pub tool_mode: String,
    pub tool_args_format: String,
    pub system_prompt_mode: String,
    pub emit_loss_mask: bool,
    pub mask_errored_turns: bool,
    pub drop_absent_inputs: bool,
    pub drop_last_user_placeholders: bool,
    pub drop_flattened_tool_history: bool,
    pub deduplicate_near_duplicates: bool,
    pub max_rows_per_session: usize,
    pub validation_hygiene_flags: BTreeMap<String, usize>,
    pub split_strategy: String,
    pub effective_split_strategy: String,
    pub holdout_leak_check: HoldoutLeakCheck,
    pub deduplicate_prefixes: bool,
    pub prefix_duplicates_dropped: usize,
    pub decontaminated_dropped: usize,
    pub split_long_sessions: bool,
    pub strip_harness_scaffolding: bool,
    pub parquet_exported: bool,
    pub oversized_sessions_split: usize,
    pub student_context: usize,
    pub split_seed: u64,
    pub input_sessions: usize,
    pub emitted_total: usize,
    pub train_records: usize,
    pub valid_records: usize,
    pub test_records: usize,
    pub rejected_records: usize,
    pub rejected_details: Vec<Value>,
    pub by_agent: BTreeMap<String, usize>,
    pub by_model: BTreeMap<String, usize>,
    pub by_outcome: BTreeMap<String, usize>,
    pub estimated_tokens: TokenStats,
    pub transform_counts: BTreeMap<String, usize>,
    pub validation: ValidationSummary,
    pub files: BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------
// Deterministic Seeded PRNG (SplitMix64) & UTF-8 Char Helpers
// ---------------------------------------------------------------------------
struct SeededRng {
    state: u64,
}

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn slice_prefix_chars(s: &str, max_chars: usize) -> &str {
    let end = char_to_byte_idx(s, max_chars);
    &s[..end]
}

fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn inc_stat(stats: &mut Option<&mut BTreeMap<String, usize>>, key: &str, delta: usize) {
    if delta == 0 {
        return;
    }
    if let Some(map) = stats.as_deref_mut() {
        *map.entry(key.to_string()).or_insert(0) += delta;
    }
}

fn is_harness_meta_tool(tname: &str) -> bool {
    matches!(tname, "toolsearch" | "exitplanmode" | "enterplanmode")
}

fn is_read_search_tool(tname: &str) -> bool {
    matches!(
        tname,
        "read"
            | "read_file"
            | "view"
            | "view_file"
            | "cat"
            | "grep"
            | "rg"
            | "grep_search"
            | "ripgrep"
            | "search_files"
            | "glob"
            | "find_by_name"
            | "list_files"
            | "ls"
            | "websearch"
            | "web_search"
            | "search_web"
            | "webfetch"
            | "web_fetch"
            | "fetch_url"
            | "read_url_content"
    )
}

// ---------------------------------------------------------------------------
// BPE Token Estimation & Tool Failure Classification
// ---------------------------------------------------------------------------

/// Fast O(N) Qwen3/BPE-calibrated token estimator matching Python `estimate_text_bpe_tokens`.
pub fn estimate_text_bpe_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let raw_len = bytes.len();
    let mut n_chars: usize = 0;
    let mut punct: usize = 0;
    let mut digits: usize = 0;
    for &b in bytes {
        if (b & 0xC0) != 0x80 {
            n_chars += 1;
        }
        match b {
            b'0'..=b'9' => digits += 1,
            b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'"' | b'\'' | b':' | b';' | b',' | b'.'
            | b'/' | b'\\' | b'=' | b'-' | b'+' | b'<' | b'>' | b'|' | b'\n' | b'\t' | b'_'
            | b'*' | b'#' | b'@' | b'$' => punct += 1,
            _ => {}
        }
    }
    let utf8_extra = raw_len.saturating_sub(n_chars);
    let est = (n_chars as f64) / 4.0
        + (punct as f64) * 0.44
        + (digits as f64) * 0.78
        + (utf8_extra as f64) * 0.55;
    (est as usize) + 1
}

pub fn estimate_msg_bpe_tokens(m: &Value) -> usize {
    let mut total: usize = 14;
    if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
        if !c.is_empty() {
            total += estimate_text_bpe_tokens(c);
        }
    }
    if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
        if !rc.is_empty() {
            total += 8 + estimate_text_bpe_tokens(rc);
        }
    }
    if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
        total += 10;
    }
    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            let fn_obj = tc.get("function");
            let fn_name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let fn_args_owned: String;
            let fn_args: &str = match fn_obj.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => s.as_str(),
                Some(other) if !other.is_null() => {
                    fn_args_owned = to_py_json_string(other);
                    fn_args_owned.as_str()
                }
                _ => "",
            };
            total += 18 + estimate_text_bpe_tokens(fn_name) + estimate_text_bpe_tokens(fn_args);
        }
    }
    total
}

pub fn estimate_messages_bpe_tokens(messages: &[Value], tools: &[Value]) -> usize {
    let mut total = if !tools.is_empty() {
        220 + estimate_text_bpe_tokens(&to_py_json_string(&Value::Array(tools.to_vec())))
    } else {
        16
    };
    for m in messages {
        total += estimate_msg_bpe_tokens(m);
    }
    total
}

pub fn is_tool_call_failed(
    tool_name: &str,
    call_id: &str,
    outcomes: &HashMap<String, String>,
    tool_output: &str,
) -> bool {
    if outcomes.get(call_id).map(String::as_str) == Some("error") {
        return true;
    }
    let head = slice_prefix_chars(tool_output, 1600);
    if head.trim().is_empty() {
        return false;
    }
    let tname = tool_name.trim().to_lowercase();
    if is_read_search_tool(&tname) {
        return READ_TOOL_FAILURE_RE.is_match(head);
    }
    if EXIT_CODE_ZERO_RE.is_match(head) {
        return EXIT_ZERO_TEST_FAILURE_RE.is_match(head);
    }
    NONZERO_EXIT_CODE_RE.is_match(head) || TOOL_EXEC_FAILURE_RE.is_match(head)
}

fn fast_msg_chars(m: &Value) -> usize {
    let mut total = 36 + m
        .get("role")
        .and_then(|v| v.as_str())
        .map(char_len)
        .unwrap_or(0);
    if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
        total += char_len(c);
    }
    if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
        total += char_len(rc);
    }
    if let Some(tcid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
        total += char_len(tcid) + 18;
    }
    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
        if !tcs.is_empty() {
            total += 20;
            for tc in tcs {
                let fn_obj = tc.get("function");
                total += 48
                    + tc.get("id")
                        .and_then(|v| v.as_str())
                        .map(char_len)
                        .unwrap_or(0)
                    + fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .map(char_len)
                        .unwrap_or(0);
                if let Some(args) = fn_obj
                    .and_then(|f| f.get("arguments"))
                    .and_then(|v| v.as_str())
                {
                    total += char_len(args);
                }
            }
        }
    }
    total
}

fn fast_msgs_chars(ms: &[Value]) -> usize {
    ms.iter().map(fast_msg_chars).sum()
}

// ---------------------------------------------------------------------------
// Smart Truncation & Sanitization
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Copy)]
pub struct ExportLimits {
    pub student_context: usize,
}

impl ExportLimits {
    pub fn scale(&self) -> f64 {
        (self.student_context as f64 / 32768.0).max(0.5)
    }

    pub fn standard_output_chars(&self) -> usize {
        (8000.0 * self.scale()) as usize
    }

    pub fn error_output_chars(&self) -> usize {
        (16000.0 * self.scale()) as usize
    }

    pub fn html_output_chars(&self) -> usize {
        (2000.0 * self.scale()) as usize
    }
}

pub fn smart_truncate(
    text: &str,
    budget: usize,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> String {
    let orig_len = char_len(text);
    if orig_len <= budget {
        return text.to_string();
    }
    inc_stat(&mut stats, "outputs_truncated", 1);

    let head_len = (budget as f64 * 0.35) as usize;
    let tail_len = (budget as f64 * 0.25) as usize;
    let mid_budget = budget.saturating_sub(head_len + tail_len + 120);

    let head_end_byte = char_to_byte_idx(text, head_len);
    let tail_start_byte = char_to_byte_idx(text, orig_len.saturating_sub(tail_len));
    let head = &text[..head_end_byte];
    let tail = if tail_len > 0 {
        &text[tail_start_byte..]
    } else {
        ""
    };
    let middle = if tail_start_byte > head_end_byte {
        &text[head_end_byte..tail_start_byte]
    } else {
        ""
    };

    let mut picked: Vec<String> = Vec::new();
    let mut used = 0usize;
    if mid_budget > 0 && !middle.is_empty() {
        let mut seen_line_starts: HashSet<usize> = HashSet::new();
        for m in IMPORTANT_LINE_RE.find_iter(middle) {
            let ls = middle[..m.start()].rfind('\n').map(|p| p + 1).unwrap_or(0);
            if !seen_line_starts.insert(ls) {
                continue;
            }
            let le = middle[m.end()..]
                .find('\n')
                .map(|off| m.end() + off)
                .unwrap_or(middle.len());
            let mut line = &middle[ls..le];
            if let Some(stripped) = line.strip_suffix('\r') {
                line = stripped;
            }
            let s = take_chars(line, 240);
            let s_len = char_len(&s);
            if used + s_len + 1 > mid_budget {
                break;
            }
            picked.push(s);
            used += s_len + 1;
        }
    }

    let mid_section = if picked.is_empty() {
        "\n".to_string()
    } else {
        format!("\n{}\n", picked.join("\n"))
    };
    let marker = format!("\n[Truncated from {orig_len} to ~{budget} chars]\n");
    let result = format!("{head}{marker}{mid_section}{tail}");
    take_chars(&result, budget + 80)
}

fn strict_smart_truncate(
    text: &str,
    budget: usize,
    stats: Option<&mut BTreeMap<String, usize>>,
) -> String {
    if char_len(text) <= budget {
        return text.to_string();
    }
    let res = smart_truncate(text, budget.saturating_sub(80).max(120), stats);
    if char_len(&res) > budget {
        take_chars(&res, budget)
    } else {
        res
    }
}

/// Fast O(N) orphan base64 blob scrubber equivalent to Python's `ORPHAN_BASE64_RE`.
fn scrub_orphan_base64(input: &str, stats: &mut Option<&mut BTreeMap<String, usize>>) -> String {
    if input.len() < 320 {
        return input.to_string();
    }
    let bytes = input.as_bytes();
    let n = bytes.len();
    let is_b64_char = |b: u8| -> bool {
        b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'='
    };

    let mut out: Option<String> = None;
    let mut last_copy = 0usize;
    let mut i = 0usize;

    while i < n {
        if !is_b64_char(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_b64_char(bytes[i]) {
            i += 1;
        }
        let end = i;
        let run = &bytes[start..end];
        if run.len() < 320 {
            continue;
        }
        // Check pattern `[A-Za-z0-9+/]{320,}={0,2}` across the entire run
        let mut eq_tail = 0usize;
        while eq_tail < run.len() && run[run.len() - 1 - eq_tail] == b'=' {
            eq_tail += 1;
        }
        if eq_tail > 2 {
            continue;
        }
        let body = &run[..run.len() - eq_tail];
        if body.len() < 320 || body.contains(&b'=') {
            continue;
        }
        let slash_count = run.iter().filter(|&&b| b == b'/').count();
        if slash_count > run.len() / 8 {
            continue;
        }
        let head = &run[..160.min(run.len())];
        let has_upper = head.iter().any(|b| b.is_ascii_uppercase());
        let has_lower = head.iter().any(|b| b.is_ascii_lowercase());
        let has_digit = head.iter().any(|b| b.is_ascii_digit());
        if has_upper && has_lower && has_digit {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            buf.push_str(&input[last_copy..start]);
            buf.push_str("[BASE64_BLOB_OMITTED]");
            last_copy = end;
            inc_stat(stats, "data_uris_suppressed", 1);
        }
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_copy..]);
            buf
        }
        None => input.to_string(),
    }
}

pub fn sanitize_and_cap_messages(
    messages: &mut [Value],
    limits: ExportLimits,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> usize {
    let mut total_tool_tokens = 0usize;
    for msg in messages.iter_mut() {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        let is_tool = obj.get("role").and_then(|v| v.as_str()) == Some("tool");
        let Some(mut content) = obj
            .get("content")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
        else {
            continue;
        };

        if content.contains("data:") {
            let count = DATA_URI_RE.find_iter(&content).count();
            if count > 0 {
                content = DATA_URI_RE
                    .replace_all(&content, "[DATA_URI_OMITTED]")
                    .into_owned();
                inc_stat(&mut stats, "data_uris_suppressed", count);
            }
        }
        if content.len() >= 320 {
            content = scrub_orphan_base64(&content, &mut stats);
        }
        if content.to_ascii_lowercase().contains("<svg") {
            let count = SVG_BLOCK_RE.find_iter(&content).count();
            if count > 0 {
                content = SVG_BLOCK_RE
                    .replace_all(&content, "[SVG_OMITTED]")
                    .into_owned();
                inc_stat(&mut stats, "svg_blocks_removed", count);
            }
        }
        if BINARY_NOISE_RE.is_match(&content) {
            content = BINARY_NOISE_RE
                .replace_all(&content, "[BINARY_BYTES_OMITTED]")
                .into_owned();
            inc_stat(&mut stats, "binary_outputs_suppressed", 1);
        }

        if is_tool {
            let head4k = slice_prefix_chars(&content, 4000);
            let cap = if head4k.contains('<') && HTML_TAG_RE.is_match(head4k) {
                limits.html_output_chars()
            } else if IMPORTANT_LINE_RE.is_match(head4k) {
                limits.error_output_chars()
            } else {
                limits.standard_output_chars()
            };
            content = smart_truncate(&content, cap, stats.as_deref_mut());
            total_tool_tokens += estimate_text_bpe_tokens(&content);
        }

        obj.insert("content".to_string(), Value::String(content));
    }
    total_tool_tokens
}

// ---------------------------------------------------------------------------
// Harness Scaffolding & Codex Exec Unwrapping
// ---------------------------------------------------------------------------
fn extract_js_string_prop(text: &str, pat: &Regex) -> Option<String> {
    let m = pat.find(text)?;
    let bytes = text.as_bytes();
    let pos = m.end();
    let n = bytes.len();
    if pos >= n {
        return None;
    }
    let ch = bytes[pos];
    if ch == b'"' || ch == b'\'' || ch == b'`' {
        let quote = ch;
        let mut i = pos + 1;
        while i < n {
            let c = bytes[i];
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == quote {
                let raw_inner = &text[pos + 1..i];
                if quote == b'"' {
                    if let Ok(Value::String(s)) = serde_json::from_str::<Value>(&text[pos..=i]) {
                        return Some(s);
                    }
                } else if quote == b'`' {
                    if raw_inner.contains("${") {
                        return None;
                    }
                    return Some(raw_inner.replace("\\`", "`").replace("\\\\", "\\"));
                }
                // Single-quoted JS string (or double-quote fallback)
                let chars: Vec<char> = raw_inner.chars().collect();
                let mut out = String::with_capacity(raw_inner.len());
                let mut j = 0;
                while j < chars.len() {
                    if chars[j] == '\\' && j + 1 < chars.len() {
                        let nxt = chars[j + 1];
                        if nxt == 'u' && j + 5 < chars.len() {
                            let hex_s: String = chars[j + 2..j + 6].iter().collect();
                            if let Ok(code) = u32::from_str_radix(&hex_s, 16) {
                                if let Some(ch_u) = char::from_u32(code) {
                                    out.push(ch_u);
                                    j += 6;
                                    continue;
                                }
                            }
                        }
                        let mapped = match nxt {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            '\\' => '\\',
                            '\'' => '\'',
                            '"' => '"',
                            '/' => '/',
                            other => other,
                        };
                        out.push(mapped);
                        j += 2;
                    } else {
                        out.push(chars[j]);
                        j += 1;
                    }
                }
                return Some(out);
            }
            i += 1;
        }
        return None;
    }
    if ch == b'[' {
        let mut depth = 0i32;
        let mut in_q: Option<u8> = None;
        let mut i = pos;
        while i < n {
            let c = bytes[i];
            if let Some(q) = in_q {
                if c == b'\\' {
                    i += 2;
                    continue;
                }
                if c == q {
                    in_q = None;
                }
            } else if c == b'"' || c == b'\'' {
                in_q = Some(c);
            } else if c == b'[' {
                depth += 1;
            } else if c == b']' {
                depth -= 1;
                if depth == 0 {
                    if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&text[pos..=i]) {
                        if arr.iter().all(|x| x.is_string()) {
                            let joined: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
                            return Some(joined.join(" "));
                        }
                    }
                    return None;
                }
            }
            i += 1;
        }
    }
    None
}

fn unwrap_codex_exec_input(raw_input: &str) -> (&'static str, Option<String>, Option<String>) {
    let tool_matches: Vec<String> = CODEX_TOOLS_CALL_RE
        .captures_iter(raw_input)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .collect();
    if tool_matches.is_empty() {
        return ("bash", Some(raw_input.to_string()), None);
    }
    let all_shell = tool_matches
        .iter()
        .all(|t| matches!(t.to_lowercase().as_str(), "exec_command" | "shell" | "shell_command"));
    if !all_shell || tool_matches.len() > 1 {
        return ("keep_exec", None, None);
    }
    let call_body = CODEX_TOOLS_CALL_RE
        .find(raw_input)
        .map(|m| &raw_input[m.end()..])
        .unwrap_or(raw_input);
    let Some(cmd_str) = extract_js_string_prop(call_body, &JS_PROP_CMD_RE) else {
        return ("keep_exec", None, None);
    };
    let workdir_str = extract_js_string_prop(call_body, &JS_PROP_WORKDIR_RE);
    ("bash", Some(cmd_str), workdir_str)
}

pub fn strip_harness_scaffolding_from_messages(
    messages: &[Value],
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value> {
    let mut dropped_call_ids: HashSet<String> = HashSet::new();
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());

    for raw in messages {
        let Some(raw_obj) = raw.as_object() else {
            continue;
        };
        let mut m = raw_obj.clone();
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "assistant"
            && m.get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty())
        {
            let tcs = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let mut kept_tcs: Vec<Value> = Vec::new();
            for tc in tcs {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_lowercase();
                if is_harness_meta_tool(&tname) {
                    if let Some(cid) = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        dropped_call_ids.insert(cid.to_string());
                    }
                    inc_stat(&mut stats, "harness_meta_tools_dropped", 1);
                    continue;
                }
                kept_tcs.push(tc);
            }
            if !kept_tcs.is_empty() {
                m.insert("tool_calls".to_string(), Value::Array(kept_tcs));
            } else {
                m.remove("tool_calls");
                let has_c = m
                    .get("content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
                let has_rc = m
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
                if !has_c && !has_rc {
                    continue;
                }
            }
            out.push(Value::Object(m));
        } else if role == "user" || role == "tool" {
            if let Some(mut content) = m
                .get("content")
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
            {
                let mut changed = false;
                let low = content.to_ascii_lowercase();
                if low.contains("<system-reminder") {
                    let n1 = SYSTEM_REMINDER_RE.find_iter(&content).count();
                    if n1 > 0 {
                        content = SYSTEM_REMINDER_RE.replace_all(&content, "").into_owned();
                        changed = true;
                        inc_stat(&mut stats, "harness_reminders_stripped", n1);
                    }
                }
                if low.contains("<tools-used-before-summary") {
                    let n2 = TOOLS_USED_SUMMARY_RE.find_iter(&content).count();
                    if n2 > 0 {
                        content = TOOLS_USED_SUMMARY_RE.replace_all(&content, "").into_owned();
                        changed = true;
                        inc_stat(&mut stats, "harness_reminders_stripped", n2);
                    }
                }
                if low.contains("<persisted-output") {
                    let n3 = PERSISTED_OUTPUT_RE.find_iter(&content).count();
                    if n3 > 0 {
                        content = PERSISTED_OUTPUT_RE
                            .replace_all(&content, "[Large output preview]\n$1")
                            .into_owned();
                        changed = true;
                        inc_stat(&mut stats, "persisted_outputs_cleaned", n3);
                    }
                }
                if changed {
                    m.insert("content".to_string(), Value::String(content.trim().to_string()));
                }
            }
            out.push(Value::Object(m));
        } else {
            out.push(Value::Object(m));
        }
    }

    if !dropped_call_ids.is_empty() {
        out.retain(|m| {
            !(m.get("role").and_then(|v| v.as_str()) == Some("tool")
                && m.get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|cid| dropped_call_ids.contains(cid)))
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Canonical Tool Schemas & Vocabulary Unification
// ---------------------------------------------------------------------------
fn infer_json_type(val: &Value) -> Value {
    match val {
        Value::Bool(_) => json!({"type": "boolean"}),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({"type": "integer"}),
        Value::Number(_) => json!({"type": "number"}),
        Value::Array(_) => json!({"type": "array"}),
        Value::Object(_) => json!({"type": "object"}),
        _ => json!({"type": "string"}),
    }
}

fn canonical_tool_schemas() -> BTreeMap<&'static str, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "bash",
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command in the workspace and return stdout/stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command line to execute."},
                        "workdir": {"type": "string", "description": "Optional working directory."},
                    },
                    "required": ["command"],
                },
            },
        }),
    );
    m.insert(
        "read_file",
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read the contents of a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path to read."},
                        "offset": {"type": "integer", "description": "Optional 1-based start line."},
                        "limit": {"type": "integer", "description": "Optional maximum lines to read."},
                    },
                    "required": ["path"],
                },
            },
        }),
    );
    m.insert(
        "write_file",
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file with the given contents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path."},
                        "content": {"type": "string", "description": "Full text contents to write."},
                    },
                    "required": ["path", "content"],
                },
            },
        }),
    );
    m.insert(
        "edit_file",
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit an existing file by replacing an exact target block or applying a patch.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path to modify."},
                        "old_string": {"type": "string", "description": "Exact existing text to replace."},
                        "new_string": {"type": "string", "description": "Replacement text."},
                        "edits": {
                            "type": "array",
                            "description": "List of exact search/replace edits to apply.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "old_string": {"type": "string"},
                                    "new_string": {"type": "string"},
                                },
                            },
                        },
                        "patch": {"type": "string", "description": "Unified diff / patch string when patching directly."},
                    },
                },
            },
        }),
    );
    m.insert(
        "grep",
        json!({
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search file contents using a regular expression or literal pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                        "path": {"type": "string", "description": "Optional directory or file path to search."},
                        "include": {"type": "string", "description": "Optional file glob filter."},
                    },
                    "required": ["pattern"],
                },
            },
        }),
    );
    m.insert(
        "glob",
        json!({
            "type": "function",
            "function": {
                "name": "glob",
                "description": "Find files by glob pattern in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "File glob or name pattern."},
                        "path": {"type": "string", "description": "Optional base directory."},
                    },
                    "required": ["pattern"],
                },
            },
        }),
    );
    m.insert(
        "web_search",
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for documentation or references.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query string."},
                    },
                    "required": ["query"],
                },
            },
        }),
    );
    m.insert(
        "web_fetch",
        json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch content from an HTTP/HTTPS URL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Target URL."},
                    },
                    "required": ["url"],
                },
            },
        }),
    );
    m
}

fn unified_name_map(orig_low: &str) -> Option<&'static str> {
    match orig_low {
        "bash" | "exec" | "exec_command" | "shell" | "shell_command" | "local_shell"
        | "run_command" | "execute_command" | "terminal" => Some("bash"),
        "read" | "read_file" | "view" | "view_file" | "cat" => Some("read_file"),
        "write" | "write_file" | "create" | "create_file" => Some("write_file"),
        "edit" | "edit_file" | "multiedit" | "str_replace" | "str_replace_editor"
        | "replace_string" | "apply_patch" | "patch" => Some("edit_file"),
        "grep" | "rg" | "grep_search" | "ripgrep" | "search_files" => Some("grep"),
        "glob" | "find_by_name" | "list_files" => Some("glob"),
        "websearch" | "web_search" | "search_web" => Some("web_search"),
        "webfetch" | "web_fetch" | "fetch_url" | "read_url_content" => Some("web_fetch"),
        _ => None,
    }
}

fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn remap_unified_args(canonical_name: &str, raw_args: &Map<String, Value>) -> Map<String, Value> {
    let mut args = raw_args.clone();
    let mut out = Map::new();

    match canonical_name {
        "bash" => {
            for k in &["command", "cmd", "CommandLine", "script", "input"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    if *k == "input" {
                        if let Some(s) = val.as_str() {
                            let (kind, unwrapped_cmd, unwrapped_wd) = unwrap_codex_exec_input(s);
                            if kind == "bash" {
                                if let Some(cmd) = unwrapped_cmd {
                                    out.insert("command".to_string(), Value::String(cmd));
                                    if let Some(wd) = unwrapped_wd {
                                        if !out.contains_key("workdir") {
                                            out.insert("workdir".to_string(), Value::String(wd));
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    let cmd_s = match &val {
                        Value::Array(arr) => arr
                            .iter()
                            .map(value_to_string)
                            .collect::<Vec<_>>()
                            .join(" "),
                        other => value_to_string(other),
                    };
                    out.insert("command".to_string(), Value::String(cmd_s));
                    break;
                }
            }
            for k in &["workdir", "cwd", "Cwd", "directory", "working_directory"] {
                if let Some(val) = args
                    .get(*k)
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .cloned()
                {
                    args.remove(*k);
                    out.insert("workdir".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for drop_k in &[
                "BypassSandbox",
                "WaitMsBeforeAsync",
                "NotificationTimeoutSeconds",
                "toolSummary",
                "IsDaemon",
                "description",
            ] {
                args.remove(*drop_k);
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "read_file" => {
            for k in &["path", "file_path", "filePath", "Path", "file", "AbsolutePath"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("path".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            let start_line = args
                .remove("StartLine")
                .or_else(|| args.remove("start_line"))
                .or_else(|| args.remove("offset"))
                .and_then(|v| v.as_i64());
            let end_line = args
                .remove("EndLine")
                .or_else(|| args.remove("end_line"))
                .and_then(|v| v.as_i64());
            let limit = args.remove("limit").and_then(|v| v.as_i64());
            if let Some(sl) = start_line {
                out.insert("offset".to_string(), json!(sl));
            }
            if let Some(lim) = limit {
                out.insert("limit".to_string(), json!(lim));
            } else if let (Some(sl), Some(el)) = (start_line, end_line) {
                if el >= sl {
                    out.insert("limit".to_string(), json!(el - sl + 1));
                }
            }
            args.remove("ByteOffset");
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "write_file" => {
            for k in &["path", "file_path", "filePath", "Path", "file"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("path".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for k in &["content", "Content", "text", "file_text"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("content".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for drop_k in &["Overwrite", "Append", "ArtifactMetadata"] {
                args.remove(*drop_k);
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "edit_file" => {
            for k in &["path", "file_path", "filePath", "Path", "file", "TargetFile"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("path".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for k in &["old_string", "old_str", "oldString", "Target"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert(
                        "old_string".to_string(),
                        Value::String(value_to_string(&val)),
                    );
                    break;
                }
            }
            for k in &["new_string", "new_str", "newString", "Replacement"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert(
                        "new_string".to_string(),
                        Value::String(value_to_string(&val)),
                    );
                    break;
                }
            }
            let raw_edits = args
                .remove("edits")
                .or_else(|| args.remove("Edits"))
                .and_then(|v| match v {
                    Value::Array(a) => Some(a),
                    _ => None,
                });
            if let Some(edits_arr) = raw_edits {
                let mut norm_edits: Vec<Map<String, Value>> = Vec::new();
                for item in edits_arr {
                    let Some(obj) = item.as_object() else {
                        continue;
                    };
                    let e_old = ["old_string", "old_str", "oldString", "Target"]
                        .iter()
                        .find_map(|ok| obj.get(*ok).filter(|v| !v.is_null()).map(value_to_string));
                    let e_new = ["new_string", "new_str", "newString", "Replacement"]
                        .iter()
                        .find_map(|nk| obj.get(*nk).filter(|v| !v.is_null()).map(value_to_string));
                    if e_old.is_some() || e_new.is_some() {
                        let mut ni = Map::new();
                        if let Some(o) = e_old {
                            ni.insert("old_string".to_string(), Value::String(o));
                        }
                        if let Some(n) = e_new {
                            ni.insert("new_string".to_string(), Value::String(n));
                        }
                        norm_edits.push(ni);
                    }
                }
                if norm_edits.len() == 1 && !out.contains_key("old_string") {
                    let first = &norm_edits[0];
                    if let Some(o) = first.get("old_string") {
                        out.insert("old_string".to_string(), o.clone());
                    }
                    if let Some(n) = first.get("new_string") {
                        out.insert("new_string".to_string(), n.clone());
                    }
                } else if !norm_edits.is_empty() {
                    out.insert(
                        "edits".to_string(),
                        Value::Array(norm_edits.into_iter().map(Value::Object).collect()),
                    );
                }
            }
            let mut patch_from_input = false;
            if !out.contains_key("old_string") && !out.contains_key("edits") {
                for k in &["patch", "patchText", "diff", "input", "raw"] {
                    if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                        args.remove(*k);
                        out.insert("patch".to_string(), Value::String(value_to_string(&val)));
                        if *k == "input" {
                            patch_from_input = true;
                        }
                        break;
                    }
                }
            }
            if patch_from_input {
                if let Some(i_val) = args.get("i") {
                    let drop_i = i_val.is_i64()
                        || i_val.is_boolean()
                        || i_val.is_null()
                        || i_val.as_str() == Some("")
                        || out.get("patch").is_some_and(|p| p == i_val);
                    if drop_i {
                        args.remove("i");
                    }
                }
            }
            for drop_k in &["ArtifactMetadata", "replace_all", "replace_full"] {
                args.remove(*drop_k);
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "grep" => {
            for k in &["pattern", "query", "Query", "regex"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("pattern".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for k in &["path", "SearchPath", "directory", "dir"] {
                if let Some(val) = args
                    .get(*k)
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .cloned()
                {
                    args.remove(*k);
                    out.insert("path".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for k in &["include", "glob"] {
                if let Some(val) = args
                    .get(*k)
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .cloned()
                {
                    args.remove(*k);
                    out.insert("include".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "glob" => {
            for k in &["pattern", "Pattern", "query"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("pattern".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for k in &["path", "SearchDirectory", "directory", "dir"] {
                if let Some(val) = args
                    .get(*k)
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    .cloned()
                {
                    args.remove(*k);
                    out.insert("path".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "web_search" => {
            for k in &["query", "q", "pattern"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("query".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        "web_fetch" => {
            for k in &["url", "Url", "uri"] {
                if let Some(val) = args.get(*k).filter(|v| !v.is_null()).cloned() {
                    args.remove(*k);
                    out.insert("url".to_string(), Value::String(value_to_string(&val)));
                    break;
                }
            }
            for (k, v) in args {
                out.insert(k, v);
            }
            out
        }
        _ => args,
    }
}

pub fn unify_tool_vocabulary(
    messages: &mut [Value],
    mut stats: Option<&mut BTreeMap<String, usize>>,
) {
    let mut unwrap_output_ids: HashSet<String> = HashSet::new();
    let mut codex_exec_ids: HashSet<String> = HashSet::new();

    for msg in messages.iter_mut() {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for tc in tcs.iter_mut() {
            let cid = tc
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let Some(fn_obj) = tc.get_mut("function").and_then(|v| v.as_object_mut()) else {
                continue;
            };
            let orig_name = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let orig_low = orig_name.to_lowercase();
            let Some(canonical) = unified_name_map(&orig_low) else {
                continue;
            };
            let parsed_args: Map<String, Value> = match fn_obj.get("arguments") {
                Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                    Ok(Value::Object(m)) => m,
                    Ok(other) => {
                        let mut m = Map::new();
                        m.insert("value".to_string(), other);
                        m
                    }
                    Err(_) => Map::new(),
                },
                Some(Value::Object(m)) => m.clone(),
                _ => Map::new(),
            };
            if orig_low == "exec" {
                if let Some(inp) = parsed_args.get("input").and_then(|v| v.as_str()) {
                    if !cid.is_empty() {
                        codex_exec_ids.insert(cid.clone());
                        unwrap_output_ids.insert(cid.clone());
                    }
                    let (kind, unwrapped_cmd, _) = unwrap_codex_exec_input(inp);
                    if kind == "keep_exec" {
                        continue;
                    }
                    if let Some(uc) = unwrapped_cmd {
                        if uc != inp {
                            inc_stat(&mut stats, "codex_exec_unwrapped", 1);
                        }
                    }
                } else if !cid.is_empty() {
                    codex_exec_ids.insert(cid.clone());
                    unwrap_output_ids.insert(cid.clone());
                }
            }
            let remapped = remap_unified_args(canonical, &parsed_args);
            if orig_name != canonical {
                inc_stat(&mut stats, "tool_calls_unified", 1);
            }
            fn_obj.insert("name".to_string(), Value::String(canonical.to_string()));
            fn_obj.insert(
                "arguments".to_string(),
                Value::String(to_py_json_string(&Value::Object(remapped))),
            );
            if !cid.is_empty() {
                unwrap_output_ids.insert(cid);
            }
        }
    }

    if !unwrap_output_ids.is_empty() {
        for msg in messages.iter_mut() {
            if msg.get("role").and_then(|v| v.as_str()) != Some("tool") {
                continue;
            }
            let cid = msg
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !unwrap_output_ids.contains(cid) {
                continue;
            }
            let Some(content) = msg
                .get("content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let stripped = content.trim();
            let mut unwrapped: Option<String> = None;
            if stripped.starts_with('[') && stripped.ends_with(']') {
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(stripped) {
                    if !arr.is_empty()
                        && arr.iter().all(|it| {
                            it.as_object().is_some_and(|o| {
                                matches!(
                                    o.get("type").and_then(|v| v.as_str()),
                                    Some("input_text" | "output_text" | "text")
                                ) && o.get("text").and_then(|v| v.as_str()).is_some()
                            })
                        })
                    {
                        let joined = arr
                            .iter()
                            .filter_map(|it| it.get("text").and_then(|v| v.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n");
                        unwrapped = Some(
                            CODEX_SCRIPT_HEADER_RE
                                .replace(&joined, "")
                                .into_owned(),
                        );
                    }
                }
            } else if codex_exec_ids.contains(cid) && CODEX_SCRIPT_HEADER_RE.is_match(content) {
                unwrapped = Some(
                    CODEX_SCRIPT_HEADER_RE
                        .replace(content, "")
                        .into_owned(),
                );
            }
            if let Some(u) = unwrapped {
                if let Some(obj) = msg.as_object_mut() {
                    obj.insert("content".to_string(), Value::String(u));
                }
                inc_stat(&mut stats, "codex_outputs_unwrapped", 1);
            }
        }
    }
}

pub fn synthesize_tool_schemas(
    messages: &[Value],
    existing_definitions: &[Value],
    tool_mode: &str,
) -> Vec<Value> {
    let mut catalog: HashMap<String, Value> = HashMap::new();
    if tool_mode == "unified" {
        for (cname, cschema) in canonical_tool_schemas() {
            catalog.insert(cname.to_string(), cschema);
        }
    }
    for item in existing_definitions {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let fn_obj = if obj.get("type").and_then(|v| v.as_str()) == Some("function") {
            obj.get("function").and_then(|v| v.as_object())
        } else {
            Some(obj)
        };
        let Some(fn_map) = fn_obj else {
            continue;
        };
        let Some(name) = fn_map
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if catalog.contains_key(name) {
            continue;
        }
        let params = match fn_map.get("parameters") {
            Some(Value::Object(p)) if p.get("type").and_then(|v| v.as_str()) == Some("object") => {
                Value::Object(p.clone())
            }
            _ => json!({"type": "object", "properties": {}}),
        };
        let desc = fn_map
            .get("description")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Execute {name} tool."));
        catalog.insert(
            name.to_string(),
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                },
            }),
        );
    }

    let mut used_order: Vec<String> = Vec::new();
    let mut used_set: HashSet<String> = HashSet::new();
    let mut observed_props: HashMap<String, Map<String, Value>> = HashMap::new();

    for msg in messages {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let fn_obj = tc.get("function");
            let Some(name) = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if used_set.insert(name.to_string()) {
                used_order.push(name.to_string());
            }
            let args_map: Option<Map<String, Value>> = match fn_obj.and_then(|f| f.get("arguments"))
            {
                Some(Value::Object(m)) => Some(m.clone()),
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .ok()
                    .and_then(|v| v.as_object().cloned()),
                _ => None,
            };
            if let Some(am) = args_map {
                let props = observed_props.entry(name.to_string()).or_default();
                for (k, v) in am {
                    props.entry(k).or_insert_with(|| infer_json_type(&v));
                }
            }
        }
    }

    used_order
        .into_iter()
        .map(|name| {
            if let Some(def) = catalog.get(&name) {
                def.clone()
            } else {
                let props = observed_props.remove(&name).unwrap_or_default();
                json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": format!("Invoke {name}."),
                        "parameters": {
                            "type": "object",
                            "properties": Value::Object(props),
                        },
                    },
                })
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Reasoning Mode, Hygiene, Loss Masking, Tool Args Format & Pairing
// ---------------------------------------------------------------------------
pub fn apply_reasoning_mode(
    messages: &[Value],
    reasoning_mode: &str,
    reasoning_history_mode: &str,
) -> Vec<Value> {
    let last_asst_idx: Option<usize> = messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, m)| (m.get("role").and_then(|v| v.as_str()) == Some("assistant")).then_some(i));

    let mut resolved: Vec<Value> = Vec::with_capacity(messages.len());
    for (idx, raw) in messages.iter().enumerate() {
        let Some(mut m) = raw.as_object().cloned() else {
            continue;
        };
        m.remove("is_error");
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            resolved.push(Value::Object(m));
            continue;
        }

        let mut rc_parts: Vec<String> = Vec::new();
        let rc_field = m
            .remove("reasoning_content")
            .and_then(|v| v.as_str().map(ToString::to_string))
            .unwrap_or_default();
        if !rc_field.trim().is_empty() {
            rc_parts.push(rc_field.trim().to_string());
        }

        let raw_content = m
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let clean_content = if raw_content.contains("<think>") {
            for cap in THINK_CONTENT_RE.captures_iter(&raw_content) {
                let extracted = cap.get(1).map(|g| g.as_str()).unwrap_or("").trim();
                if !extracted.is_empty() && !rc_parts.iter().any(|p| p == extracted) {
                    rc_parts.push(extracted.to_string());
                }
            }
            THINK_BLOCK_RE
                .replace_all(&raw_content, "")
                .trim()
                .to_string()
        } else {
            raw_content
        };

        let mut rc = rc_parts.join("\n\n").trim().to_string();
        if reasoning_history_mode == "last_turn_only" && Some(idx) != last_asst_idx {
            rc.clear();
        }

        let content = match reasoning_mode {
            "drop" => clean_content,
            "inline" => {
                if !rc.is_empty() {
                    if !clean_content.is_empty() {
                        format!("<think>\n{rc}\n</think>\n{clean_content}")
                    } else {
                        format!("<think>\n{rc}\n</think>")
                    }
                } else {
                    clean_content
                }
            }
            "field" => {
                if !rc.is_empty() {
                    m.insert("reasoning_content".to_string(), Value::String(rc));
                }
                clean_content
            }
            _ => clean_content,
        };

        let has_tcs = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        let has_rc = m
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty());
        let has_content = !content.trim().is_empty();
        m.insert("content".to_string(), Value::String(content));
        if has_content || has_tcs || has_rc {
            resolved.push(Value::Object(m));
        }
    }
    resolved
}

pub fn detect_hygiene_issues(
    messages: &[Value],
    check_absent_inputs: bool,
    check_last_user_placeholder: bool,
    check_flattened_tool_history: bool,
) -> Vec<String> {
    let mut issues: Vec<String> = Vec::new();
    let mut last_user_content = String::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" {
            if !content.trim().is_empty() {
                last_user_content = content.to_string();
            }
            if check_absent_inputs
                && !issues.iter().any(|s| s == "absent_input")
                && ABSENT_INPUT_RE.is_match(content)
            {
                issues.push("absent_input".to_string());
            }
        } else if role == "assistant"
            && check_flattened_tool_history
            && !issues.iter().any(|s| s == "flattened_tool_history")
            && FLATTENED_TOOL_HISTORY_RE.is_match(content)
        {
            issues.push("flattened_tool_history".to_string());
        }
    }
    if check_last_user_placeholder
        && !last_user_content.is_empty()
        && LAST_USER_PLACEHOLDER_RE.is_match(&last_user_content)
    {
        issues.push("last_user_placeholder".to_string());
    }
    issues
}

pub fn build_message_loss_mask(
    messages: &[Value],
    outcomes: &HashMap<String, String>,
    mask_errored_turns: bool,
    masked_turn_indices: Option<&[usize]>,
) -> Option<Vec<u8>> {
    let mut tool_content_by_id: HashMap<String, String> = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                let c = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                tool_content_by_id.insert(cid.to_string(), c.to_string());
            }
        }
    }
    let bad_idx_set: HashSet<usize> = masked_turn_indices
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();

    let mut mask: Vec<u8> = Vec::with_capacity(messages.len());
    let mut last_asst_idx: Option<usize> = None;
    let mut last_asst_errored = false;

    for (idx, m) in messages.iter().enumerate() {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            mask.push(0);
            continue;
        }
        last_asst_idx = Some(idx);
        let tcs = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty());
        let mut errored = false;
        if mask_errored_turns {
            if bad_idx_set.contains(&idx) {
                errored = true;
            } else if let Some(tcs_arr) = tcs {
                errored = tcs_arr.iter().any(|tc| {
                    let tname = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let out_s = tool_content_by_id
                        .get(cid)
                        .map(String::as_str)
                        .unwrap_or("");
                    is_tool_call_failed(tname, cid, outcomes, out_s)
                });
            }
        }
        last_asst_errored = errored;
        mask.push(u8::from(!errored));
    }

    if mask.iter().all(|&v| v == 0) {
        if let Some(last_i) = last_asst_idx {
            if !last_asst_errored {
                mask[last_i] = 1;
                return Some(mask);
            }
        }
        return None;
    }
    Some(mask)
}

pub fn convert_tool_args_format(messages: &mut [Value], tool_args_format: &str) {
    if !matches!(tool_args_format, "json_string" | "object") {
        return;
    }
    for m in messages.iter_mut() {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for tc in tcs.iter_mut() {
            let Some(fn_obj) = tc.get_mut("function").and_then(|v| v.as_object_mut()) else {
                continue;
            };
            let Some(raw_args) = fn_obj.get("arguments").cloned() else {
                continue;
            };
            if tool_args_format == "object" {
                let new_val = match raw_args {
                    Value::String(s) => match serde_json::from_str::<Value>(&s) {
                        Ok(Value::Object(m)) => Value::Object(m),
                        Ok(other) => json!({"value": other}),
                        Err(_) => json!({"__unparseable_arguments__": s}),
                    },
                    Value::Object(m) => Value::Object(m),
                    _ => json!({}),
                };
                fn_obj.insert("arguments".to_string(), new_val);
            } else {
                let new_val = match raw_args {
                    Value::Object(m) => Value::String(to_py_json_string(&Value::Object(m))),
                    Value::String(s) => Value::String(s),
                    _ => Value::String("{}".to_string()),
                };
                fn_obj.insert("arguments".to_string(), new_val);
            }
        }
    }
}

pub fn normalize_call_result_pairing(messages: &[Value]) -> (Vec<Value>, HashMap<String, String>) {
    let mut cleaned: Vec<Value> = Vec::new();
    let mut outcomes: HashMap<String, String> = HashMap::new();

    let mut tool_by_id: HashMap<String, &Value> = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                tool_by_id.entry(cid.to_string()).or_insert(m);
            }
        }
    }

    let mut emitted_results: HashSet<String> = HashSet::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" {
            continue;
        }
        if role == "assistant"
            && m.get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty())
        {
            let mut valid_calls: Vec<Value> = Vec::new();
            let mut paired_tools: Vec<Value> = Vec::new();
            let tcs = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for (idx, tc) in tcs.iter().enumerate() {
                let fn_obj = tc.get("function");
                let name = fn_obj
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if name.is_empty() {
                    continue;
                }
                let orig_cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let mut cid = if orig_cid.is_empty() {
                    format!("call_{}_{idx}", outcomes.len())
                } else {
                    orig_cid.to_string()
                };
                if emitted_results.contains(&cid) {
                    cid = format!("{cid}_{idx}");
                }

                let args_str = match fn_obj.and_then(|f| f.get("arguments")) {
                    Some(Value::Object(obj)) => to_py_json_string(&Value::Object(obj.clone())),
                    Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                        Ok(Value::Object(obj)) => to_py_json_string(&Value::Object(obj)),
                        Ok(other) => to_py_json_string(&json!({"value": other})),
                        Err(_) => to_py_json_string(&json!({"__unparseable_arguments__": s})),
                    },
                    _ => "{}".to_string(),
                };

                let Some(tmsg) = tool_by_id.get(orig_cid) else {
                    continue;
                };

                valid_calls.push(json!({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }));
                let is_err = tmsg
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                outcomes.insert(
                    cid.clone(),
                    if is_err { "error" } else { "completed" }.to_string(),
                );
                let t_content = tmsg
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                paired_tools.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": t_content,
                }));
                emitted_results.insert(cid);
            }

            let mut am = m.as_object().cloned().unwrap_or_default();
            if !valid_calls.is_empty() {
                am.insert("tool_calls".to_string(), Value::Array(valid_calls));
                cleaned.push(Value::Object(am));
                cleaned.extend(paired_tools);
            } else {
                am.remove("tool_calls");
                let has_c = am
                    .get("content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
                let has_rc = am
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
                if has_c || has_rc {
                    cleaned.push(Value::Object(am));
                }
            }
        } else if matches!(role, "system" | "user" | "assistant") {
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let has_rc = role == "assistant"
                && m.get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
            if !content.trim().is_empty() || has_rc {
                let mut mc = m.as_object().cloned().unwrap_or_default();
                mc.insert("content".to_string(), Value::String(content.to_string()));
                cleaned.push(Value::Object(mc));
            }
        }
    }

    (cleaned, outcomes)
}

// ---------------------------------------------------------------------------
// Record Preparation & Validation
// ---------------------------------------------------------------------------
pub fn prepare_portable_record(
    session_row: &Value,
    config: &ExportConfig,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> (Option<Value>, Vec<String>) {
    let limits = ExportLimits {
        student_context: config.student_context,
    };
    let skip_scrub = config.fast_preview || config.trust_pre_scrubbed;
    let host_user = config.resolved_host_user();
    let host_home = config.resolved_host_home();
    let salt = config.resolved_salt();

    let mut fw = if skip_scrub {
        None
    } else {
        Some(SessionPrivacyFirewall::new(
            session_row
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or(""),
            session_row.get("cwd").and_then(|v| v.as_str()),
            &[],
            host_home.as_deref(),
            host_user.as_deref(),
            salt.as_deref(),
        ))
    };

    let mut raw_messages: Vec<Value> = session_row
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    if config.strip_harness_scaffolding {
        raw_messages =
            strip_harness_scaffolding_from_messages(&raw_messages, stats.as_deref_mut());
    }

    let (mut messages, mut outcomes) = normalize_call_result_pairing(&raw_messages);
    if config.tool_mode == "unified" {
        unify_tool_vocabulary(&mut messages, stats.as_deref_mut());
    }
    if let Some(ref mut firewall) = fw {
        firewall.scrub_messages_in_place(&mut messages);
    }

    // Assess repetition-loop and reasoning-fidelity metadata BEFORE `apply_reasoning_mode`
    // strips or rewrites `<think>` / `reasoning_content` blocks.
    let pre_model_str = session_row
        .get("primary_model")
        .and_then(|v| v.as_str())
        .or_else(|| session_row.get("model").and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");

    let mut has_repetition_loop = session_row
        .get("has_repetition_loop")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || session_row
            .get("judge")
            .and_then(|j| j.get("signals"))
            .and_then(|v| v.as_array())
            .is_some_and(|arr| arr.iter().any(|s| s.as_str() == Some("repetition_loop")))
        || session_row
            .get("signals")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| arr.iter().any(|s| s.as_str() == Some("repetition_loop")));

    let pre_set_fidelity = session_row
        .get("reasoning_fidelity")
        .and_then(|v| v.as_str())
        .filter(|s| matches!(*s, "full_cot" | "summarized" | "none"));

    let mut saw_full_cot = false;
    let mut saw_summarized = false;
    for m in &messages {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let content_s = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let rc_s = m
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !has_repetition_loop
            && (detect_text_repetition_loop(content_s).detected
                || detect_text_repetition_loop_for_reasoning(rc_s).detected)
        {
            has_repetition_loop = true;
        }
        if pre_set_fidelity.is_none() {
            if !rc_s.trim().is_empty() {
                match detect_reasoning_fidelity(pre_model_str, rc_s) {
                    "summarized" => saw_summarized = true,
                    "full_cot" => saw_full_cot = true,
                    _ => {}
                }
            }
            if let (Some(inline_r), _) = split_inline_think(content_s) {
                match detect_reasoning_fidelity(pre_model_str, &inline_r) {
                    "summarized" => saw_summarized = true,
                    "full_cot" => saw_full_cot = true,
                    _ => {}
                }
            }
        }
    }
    let reasoning_fidelity: &'static str = if let Some(preset) = pre_set_fidelity {
        match preset {
            "full_cot" => "full_cot",
            "summarized" => "summarized",
            _ => "none",
        }
    } else if saw_summarized {
        "summarized"
    } else if saw_full_cot {
        "full_cot"
    } else {
        "none"
    };

    if config.exclude_repetition_loops && has_repetition_loop {
        inc_stat(&mut stats, "repetition_loops_dropped", 1);
        return (None, vec!["repetition_loop".to_string()]);
    }
    if config.reasoning_fidelity_filter == "full_cot_only" && reasoning_fidelity != "full_cot" {
        inc_stat(&mut stats, "reasoning_fidelity_filtered", 1);
        return (None, vec![format!("reasoning_fidelity:{reasoning_fidelity}")]);
    }

    messages = apply_reasoning_mode(
        &messages,
        &config.reasoning_mode,
        &config.reasoning_history_mode,
    );

    let mut native_sys_parts: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"))
        .filter_map(|m| {
            m.get("content")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        })
        .collect();
    if native_sys_parts.is_empty() {
        if let Some(stored_sys) = session_row
            .get("metadata")
            .and_then(|m| m.get("native_system_prompt"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            native_sys_parts.push(stored_sys.to_string());
        }
    }

    let sys_text = if config.system_prompt_mode == "preserve" && !native_sys_parts.is_empty() {
        native_sys_parts.join("\n\n")
    } else {
        config
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(PORTABLE_SYSTEM_MESSAGE)
            .trim()
            .to_string()
    };

    messages.retain(|m| m.get("role").and_then(|v| v.as_str()) != Some("system"));
    while messages.len() > 1
        && matches!(
            messages
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str()),
            Some("user" | "tool")
        )
    {
        messages.pop();
    }
    let has_user = messages
        .iter()
        .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
    let has_asst = messages
        .iter()
        .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"));
    if !has_user || !has_asst {
        return (None, vec!["missing_user_or_assistant_turns".to_string()]);
    }

    let remaining_call_ids: HashSet<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        .flat_map(|m| {
            m.get("tool_calls")
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
        })
        .filter_map(|tc| {
            tc.get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        })
        .collect();
    outcomes.retain(|cid, _| remaining_call_ids.contains(cid));

    messages.insert(0, json!({"role": "system", "content": sys_text}));

    let total_tool_tokens =
        sanitize_and_cap_messages(&mut messages, limits, stats.as_deref_mut());

    let hygiene_issues = detect_hygiene_issues(&messages, true, true, true);
    let mut blocking_hygiene: Vec<String> = Vec::new();
    if config.drop_absent_inputs && hygiene_issues.iter().any(|s| s == "absent_input") {
        blocking_hygiene.push("hygiene:absent_input".to_string());
        inc_stat(&mut stats, "hygiene_absent_input_dropped", 1);
    }
    if config.drop_last_user_placeholders
        && hygiene_issues.iter().any(|s| s == "last_user_placeholder")
    {
        blocking_hygiene.push("hygiene:last_user_placeholder".to_string());
        inc_stat(&mut stats, "hygiene_last_user_placeholder_dropped", 1);
    }
    if config.drop_flattened_tool_history
        && hygiene_issues
            .iter()
            .any(|s| s == "flattened_tool_history")
    {
        blocking_hygiene.push("hygiene:flattened_tool_history".to_string());
        inc_stat(&mut stats, "hygiene_flattened_tool_history_dropped", 1);
    }
    if !blocking_hygiene.is_empty() {
        return (None, blocking_hygiene);
    }

    let tool_defs = session_row
        .get("tool_definitions")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let tools = synthesize_tool_schemas(&messages, tool_defs, &config.tool_mode);

    let agent_for_hash = session_row
        .get("agent")
        .and_then(|v| v.as_str())
        .unwrap_or("None");
    let raw_sid = session_row
        .get("raw_session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("None");
    let conv_hash = sha256_hex(&format!("{agent_for_hash}:{raw_sid}"));

    let raw_project = session_row
        .get("project")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let safe_project = if let Some(ref mut firewall) = fw {
        take_chars(&firewall.scrub_text(raw_project, false), 80)
    } else {
        take_chars(raw_project, 80)
    };
    let payload_tokens = estimate_messages_bpe_tokens(&messages, &tools);

    let loss_mask = if config.emit_loss_mask {
        match build_message_loss_mask(&messages, &outcomes, config.mask_errored_turns, None) {
            Some(mask) => {
                let masked_asst = messages
                    .iter()
                    .zip(mask.iter())
                    .filter(|(m, &mv)| {
                        m.get("role").and_then(|v| v.as_str()) == Some("assistant") && mv == 0
                    })
                    .count();
                inc_stat(&mut stats, "errored_assistant_turns_masked", masked_asst);
                Some(mask)
            }
            None => {
                inc_stat(&mut stats, "all_turns_masked_dropped", 1);
                return (None, vec!["all_assistant_turns_masked".to_string()]);
            }
        }
    } else {
        None
    };

    if config.tool_args_format == "object" {
        convert_tool_args_format(&mut messages, "object");
    }

    let agent_str = session_row
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let source_agent = session_row
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("agent");
    let model_str = session_row
        .get("primary_model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let outcome_str = session_row
        .get("outcome")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let quality_score = session_row
        .get("effective_score")
        .and_then(|v| v.as_i64())
        .or_else(|| session_row.get("heuristic_score").and_then(|v| v.as_i64()))
        .unwrap_or(3);

    let tool_success_count = outcomes.values().filter(|v| v.as_str() == "completed").count();
    let tool_error_count = outcomes.values().filter(|v| v.as_str() == "error").count();
    let outcomes_val: Map<String, Value> = outcomes
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();

    let mut record = Map::new();
    record.insert(
        "schema_version".to_string(),
        Value::String(PORTABLE_SCHEMA_VERSION.to_string()),
    );
    record.insert("messages".to_string(), Value::Array(messages.clone()));
    record.insert("tools".to_string(), Value::Array(tools));
    record.insert(
        "metadata".to_string(),
        json!({
            "conversation_id": conv_hash,
            "source_kind": format!("{source_agent}-sft"),
            "agent": agent_str,
            "project": safe_project,
            "model": model_str,
            "tool_mode": config.tool_mode,
            "tool_args_format": config.tool_args_format,
            "reasoning_history_mode": config.reasoning_history_mode,
            "system_prompt_mode": config.system_prompt_mode,
            "is_subagent": session_row.get("is_subagent").and_then(|v| v.as_bool()).unwrap_or(false),
            "message_count": messages.len(),
            "tool_call_count": outcomes_val.len(),
            "tool_success_count": tool_success_count,
            "tool_error_count": tool_error_count,
            "tool_outcomes": Value::Object(outcomes_val),
            "has_verification": session_row.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
            "reasoning_fidelity": reasoning_fidelity,
            "has_repetition_loop": has_repetition_loop,
            "hygiene_flags": hygiene_issues,
            "total_tool_tokens": total_tool_tokens,
            "token_estimate": {
                "method": "bpe_calibrated_v2",
                "payload_tokens": payload_tokens,
                "tool_tokens": total_tool_tokens,
            },
            "labels": {
                "outcome": outcome_str,
                "quality_score": quality_score,
            },
        }),
    );
    if let Some(mask) = loss_mask {
        record.insert("message_loss_mask".to_string(), json!(mask));
    }

    let rec_val = Value::Object(record);
    let mut errors = validate_record(&rec_val);
    if !skip_scrub {
        let serialized = to_py_json_string(&rec_val);
        let leaks = verify_zero_leaks(&serialized, host_user.as_deref());
        for lk in leaks {
            errors.push(format!("privacy_leak:{lk}"));
        }
    }

    if !errors.is_empty() {
        return (None, errors);
    }
    (Some(rec_val), Vec::new())
}

pub fn validate_record(record: &Value) -> Vec<String> {
    let mut errors: Vec<String> = Vec::new();
    if record.get("schema_version").and_then(|v| v.as_str()) != Some(PORTABLE_SCHEMA_VERSION) {
        errors.push("bad_schema_version".to_string());
    }
    let Some(messages) = record.get("messages").and_then(|v| v.as_array()) else {
        return vec!["too_few_messages".to_string()];
    };
    if messages.len() < 3 {
        return vec!["too_few_messages".to_string()];
    }
    if messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        != Some("assistant")
    {
        errors.push("must_end_on_assistant".to_string());
    }

    let defined_tools: HashSet<String> = record
        .get("tools")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter(|t| t.get("type").and_then(|v| v.as_str()) == Some("function"))
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
        })
        .collect();

    let last_idx = messages.len() - 1;
    let mut pending: Vec<String> = Vec::new();
    let mut final_call_ids: HashSet<String> = HashSet::new();
    let mut seen_calls: HashSet<String> = HashSet::new();

    for (idx, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role != "tool" && !pending.is_empty() {
            errors.push(format!("unclosed_tool_calls_before_msg_{idx}"));
            pending.clear();
        }
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let fn_obj = tc.get("function");
                    let name = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let args = fn_obj.and_then(|f| f.get("arguments"));
                    if cid.is_empty() || seen_calls.contains(cid) {
                        errors.push(format!("bad_or_dup_call_id:{cid}"));
                    }
                    seen_calls.insert(cid.to_string());
                    pending.push(cid.to_string());
                    if idx == last_idx {
                        final_call_ids.insert(cid.to_string());
                    }
                    if !defined_tools.contains(name) {
                        errors.push(format!("missing_tool_schema:{name}"));
                    }
                    match args {
                        Some(Value::Object(_)) => {}
                        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                            Ok(Value::Object(_)) => {}
                            Ok(_) => errors.push(format!("non_object_tool_args:{cid}")),
                            Err(_) => errors.push(format!("invalid_json_tool_args:{cid}")),
                        },
                        _ => errors.push(format!("invalid_json_tool_args:{cid}")),
                    }
                }
            }
        } else if role == "tool" {
            let cid = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if pending.first().map(String::as_str) != Some(cid) {
                errors.push(format!("out_of_order_or_orphan_tool_result:{cid}"));
            } else {
                pending.remove(0);
            }
        }
    }

    if !pending.is_empty() {
        let all_final = messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            == Some("assistant")
            && pending.iter().all(|cid| final_call_ids.contains(cid));
        if !all_final {
            errors.push("dangling_tool_calls_at_end".to_string());
        }
    }

    if let Some(mlm_val) = record.get("message_loss_mask") {
        let Some(mlm) = mlm_val.as_array() else {
            errors.push("message_loss_mask_length_mismatch".to_string());
            return errors;
        };
        if mlm.len() != messages.len() {
            errors.push("message_loss_mask_length_mismatch".to_string());
        } else {
            let mut ones = 0usize;
            for (m_idx, (msg, mv)) in messages.iter().zip(mlm.iter()).enumerate() {
                if mv.is_boolean() {
                    errors.push(format!("bad_loss_mask_value:{m_idx}"));
                    break;
                }
                let Some(iv) = mv.as_i64() else {
                    errors.push(format!("bad_loss_mask_value:{m_idx}"));
                    break;
                };
                if iv != 0 && iv != 1 {
                    errors.push(format!("bad_loss_mask_value:{m_idx}"));
                    break;
                }
                if iv == 1 {
                    if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
                        errors.push(format!("loss_mask_non_assistant:{m_idx}"));
                        break;
                    }
                    ones += 1;
                }
            }
            if ones == 0 {
                errors.push("loss_mask_all_zeros".to_string());
            }
        }
    }

    errors
}

// ---------------------------------------------------------------------------
// Context-Budget Window Splitting & Tightening
// ---------------------------------------------------------------------------
fn extract_touched_files_from_step(step_msgs: &[Value]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for m in step_msgs {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let fn_obj = tc.get("function");
            let tname = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase();
            if !matches!(
                tname.as_str(),
                "write"
                    | "edit"
                    | "multiedit"
                    | "write_file"
                    | "edit_file"
                    | "create"
                    | "create_file"
                    | "str_replace"
                    | "str_replace_editor"
                    | "replace_string"
                    | "apply_patch"
                    | "patch"
            ) {
                continue;
            }
            let args_map: Option<Map<String, Value>> = match fn_obj.and_then(|f| f.get("arguments"))
            {
                Some(Value::Object(m)) => Some(m.clone()),
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .ok()
                    .and_then(|v| v.as_object().cloned()),
                _ => None,
            };
            if let Some(args) = args_map {
                for k in &["path", "file_path", "filePath", "Path", "file", "TargetFile"] {
                    if let Some(val) = args
                        .get(*k)
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let clean_p = val
                            .strip_prefix("/workspace/project/")
                            .unwrap_or(val)
                            .strip_prefix("./")
                            .unwrap_or(val);
                        if !clean_p.is_empty() && !found.iter().any(|x| x == clean_p) {
                            found.push(clean_p.to_string());
                        }
                        break;
                    }
                }
            }
        }
    }
    found
}

fn strip_think_for_summary(text: &str) -> String {
    let cleaned = THINK_BLOCK_RE.replace_all(text, "");
    let collapsed = WS_COLLAPSE_RE.replace_all(cleaned.trim(), " ");
    take_chars(&collapsed, 340)
}

fn truncate_assistant_text(
    text: &str,
    budget: usize,
    stats: Option<&mut BTreeMap<String, usize>>,
) -> String {
    if char_len(text) <= budget {
        return text.to_string();
    }
    let mut res = strict_smart_truncate(text, budget, stats);
    if res.contains("<think>") && !res.contains("</think>") {
        res = format!("{}\n</think>", take_chars(&res, budget.saturating_sub(9)));
    }
    res
}

fn summarize_tool_observations(tool_msgs: &[Value], max_chars: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    for tm in tool_msgs {
        let raw = tm.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let txt = WS_COLLAPSE_RE.replace_all(raw, " ").trim().to_string();
        if !txt.is_empty() {
            parts.push(txt);
        }
    }
    if parts.is_empty() {
        return String::new();
    }
    let joined = parts.join(" | ");
    if char_len(&joined) > max_chars {
        format!(
            "{}...",
            take_chars(&joined, max_chars.saturating_sub(3)).trim_end()
        )
    } else {
        joined
    }
}

fn tighten_window_messages_to_budget(
    full_msgs: &[Value],
    w_tools: &[Value],
    student_context: usize,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> (Vec<Value>, usize) {
    let mut msgs = full_msgs.to_vec();
    let mut cur_tokens = estimate_messages_bpe_tokens(&msgs, w_tools);
    if cur_tokens <= student_context {
        return (msgs, cur_tokens);
    }

    let tighten_field =
        |msgs: &mut Vec<Value>,
         cur_tokens: &mut usize,
         target_role: &str,
         field: &str,
         floor_chars: usize,
         skip_final: bool,
         stats_ref: &mut Option<&mut BTreeMap<String, usize>>| {
            if *cur_tokens <= student_context {
                return;
            }
            let last_idx = msgs.len().saturating_sub(1);
            for pass in 0..2 {
                if *cur_tokens <= student_context {
                    return;
                }
                let idxs: Vec<usize> = msgs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| {
                        let role_ok = m.get("role").and_then(|v| v.as_str()) == Some(target_role);
                        let not_final = !skip_final || i < last_idx;
                        let len_ok = m
                            .get(field)
                            .and_then(|v| v.as_str())
                            .map(char_len)
                            .unwrap_or(0)
                            > floor_chars;
                        (role_ok && not_final && len_ok).then_some(i)
                    })
                    .collect();
                if idxs.is_empty() {
                    return;
                }
                let reducible: usize = idxs
                    .iter()
                    .map(|&i| {
                        let l = msgs[i]
                            .get(field)
                            .and_then(|v| v.as_str())
                            .map(char_len)
                            .unwrap_or(0);
                        l.saturating_sub(floor_chars)
                    })
                    .sum();
                if reducible == 0 {
                    return;
                }
                let excess_tokens = cur_tokens.saturating_sub(student_context);
                let excess_chars = ((excess_tokens + 64) as f64 * 3.3) as usize;
                let is_asst_content = target_role == "assistant" && field == "content";

                if excess_chars >= reducible || pass == 1 {
                    for &i in &idxs {
                        let c = msgs[i]
                            .get(field)
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if char_len(&c) > floor_chars {
                            let new_c = if is_asst_content {
                                truncate_assistant_text(&c, floor_chars, stats_ref.as_deref_mut())
                            } else {
                                strict_smart_truncate(&c, floor_chars, stats_ref.as_deref_mut())
                            };
                            if let Some(obj) = msgs[i].as_object_mut() {
                                obj.insert(field.to_string(), Value::String(new_c));
                            }
                        }
                    }
                } else {
                    let cut_ratio = excess_chars as f64 / reducible as f64;
                    for &i in &idxs {
                        let c = msgs[i]
                            .get(field)
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let clen = char_len(&c);
                        let extra = clen.saturating_sub(floor_chars);
                        let cut = ((extra as f64 * cut_ratio) as usize).max(1);
                        let new_budget = clen.saturating_sub(cut).max(floor_chars);
                        if new_budget < clen {
                            let new_c = if is_asst_content {
                                truncate_assistant_text(&c, new_budget, stats_ref.as_deref_mut())
                            } else {
                                strict_smart_truncate(&c, new_budget, stats_ref.as_deref_mut())
                            };
                            if let Some(obj) = msgs[i].as_object_mut() {
                                obj.insert(field.to_string(), Value::String(new_c));
                            }
                        }
                    }
                }
                *cur_tokens = estimate_messages_bpe_tokens(msgs, w_tools);
            }
        };

    tighten_field(&mut msgs, &mut cur_tokens, "tool", "content", 240, false, &mut stats);
    if cur_tokens > student_context {
        tighten_field(&mut msgs, &mut cur_tokens, "user", "content", 240, false, &mut stats);
    }
    if cur_tokens > student_context {
        tighten_field(
            &mut msgs,
            &mut cur_tokens,
            "assistant",
            "reasoning_content",
            240,
            true,
            &mut stats,
        );
    }
    if cur_tokens > student_context {
        tighten_field(&mut msgs, &mut cur_tokens, "assistant", "content", 240, true, &mut stats);
    }
    (msgs, cur_tokens)
}

fn extract_outcomes_from_meta(meta: &Value) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Some(obj) = meta.get("tool_outcomes").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    out
}

fn enforce_unsplit_context_budget(
    record: &Value,
    session_row: &Value,
    student_context: usize,
    tool_mode: &str,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Option<Value> {
    let mut msgs = record
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let tools = record
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let meta = record.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let mut cur_tokens = estimate_messages_bpe_tokens(&msgs, &tools);
    if cur_tokens <= student_context {
        let mut updated = record.clone();
        if let Some(te) = updated
            .get_mut("metadata")
            .and_then(|m| m.get_mut("token_estimate"))
            .and_then(|v| v.as_object_mut())
        {
            te.insert(
                "method".to_string(),
                Value::String("bpe_calibrated_v2".to_string()),
            );
            te.insert("payload_tokens".to_string(), json!(cur_tokens));
        }
        return Some(updated);
    }

    if msgs.len() < 3 || msgs[0].get("role").and_then(|v| v.as_str()) != Some("system") {
        return None;
    }

    let tool_defs = session_row
        .get("tool_definitions")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    (msgs, cur_tokens) =
        tighten_window_messages_to_budget(&msgs, &tools, student_context, stats.as_deref_mut());
    let mut w_tools = tools;

    if cur_tokens > student_context && msgs.len() > 3 {
        let first_user_idx = (1..msgs.len())
            .find(|&i| msgs[i].get("role").and_then(|v| v.as_str()) == Some("user"));
        if let Some(fu_idx) = first_user_idx {
            let head_msgs = msgs[..=fu_idx].to_vec();
            let mut tail_units: Vec<Vec<Value>> = Vec::new();
            let mut i = fu_idx + 1;
            let n = msgs.len();
            while i < n {
                if msgs[i].get("role").and_then(|v| v.as_str()) == Some("assistant") {
                    let mut st = vec![msgs[i].clone()];
                    i += 1;
                    while i < n && msgs[i].get("role").and_then(|v| v.as_str()) == Some("tool") {
                        st.push(msgs[i].clone());
                        i += 1;
                    }
                    tail_units.push(st);
                } else {
                    tail_units.push(vec![msgs[i].clone()]);
                    i += 1;
                }
            }

            while tail_units.len() > 1 && cur_tokens > student_context {
                tail_units.remove(0);
                let mut cand_msgs = head_msgs.clone();
                for u in &tail_units {
                    cand_msgs.extend(u.iter().cloned());
                }
                w_tools = synthesize_tool_schemas(&cand_msgs, tool_defs, tool_mode);
                cur_tokens = estimate_messages_bpe_tokens(&cand_msgs, &w_tools);
                if cur_tokens > student_context
                    && cur_tokens <= (student_context as f64 * 1.35) as usize
                {
                    (cand_msgs, cur_tokens) = tighten_window_messages_to_budget(
                        &cand_msgs,
                        &w_tools,
                        student_context,
                        stats.as_deref_mut(),
                    );
                }
                msgs = cand_msgs;
            }
            if cur_tokens > student_context {
                (msgs, _) = tighten_window_messages_to_budget(
                    &msgs,
                    &w_tools,
                    student_context,
                    stats.as_deref_mut(),
                );
            }
        }
    }

    while msgs.len() > 2
        && matches!(
            msgs.last().and_then(|m| m.get("role")).and_then(|v| v.as_str()),
            Some("user" | "tool")
        )
    {
        msgs.pop();
    }
    if msgs.len() < 3
        || msgs
            .last()
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            != Some("assistant")
    {
        return None;
    }

    w_tools = synthesize_tool_schemas(&msgs, tool_defs, tool_mode);
    cur_tokens = estimate_messages_bpe_tokens(&msgs, &w_tools);
    if cur_tokens > student_context {
        (msgs, cur_tokens) =
            tighten_window_messages_to_budget(&msgs, &w_tools, student_context, stats);
    }
    if cur_tokens > student_context {
        return None;
    }

    let all_outcomes = extract_outcomes_from_meta(&meta);
    let mut w_outcomes: HashMap<String, String> = HashMap::new();
    let mut w_tool_tokens = 0usize;
    for m in &msgs[1..] {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(cid) = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        w_outcomes.insert(
                            cid.to_string(),
                            all_outcomes
                                .get(cid)
                                .cloned()
                                .unwrap_or_else(|| "completed".to_string()),
                        );
                    }
                }
            }
        } else if role == "tool" {
            w_tool_tokens += estimate_text_bpe_tokens(
                m.get("content").and_then(|v| v.as_str()).unwrap_or(""),
            );
        }
    }

    let mut new_meta = meta.as_object().cloned().unwrap_or_default();
    let ok_cnt = w_outcomes.values().filter(|v| v.as_str() == "completed").count();
    let err_cnt = w_outcomes.values().filter(|v| v.as_str() == "error").count();
    let w_outcomes_val: Map<String, Value> = w_outcomes
        .iter()
        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
        .collect();
    new_meta.insert("message_count".to_string(), json!(msgs.len()));
    new_meta.insert("tool_call_count".to_string(), json!(w_outcomes.len()));
    new_meta.insert("tool_success_count".to_string(), json!(ok_cnt));
    new_meta.insert("tool_error_count".to_string(), json!(err_cnt));
    new_meta.insert("tool_outcomes".to_string(), Value::Object(w_outcomes_val));
    new_meta.insert("total_tool_tokens".to_string(), json!(w_tool_tokens));
    new_meta.insert(
        "token_estimate".to_string(),
        json!({
            "method": "bpe_calibrated_v2",
            "payload_tokens": cur_tokens,
            "tool_tokens": w_tool_tokens,
        }),
    );

    let mut new_rec = Map::new();
    new_rec.insert(
        "schema_version".to_string(),
        Value::String(PORTABLE_SCHEMA_VERSION.to_string()),
    );
    new_rec.insert("messages".to_string(), Value::Array(msgs.clone()));
    new_rec.insert("tools".to_string(), Value::Array(w_tools));
    new_rec.insert("metadata".to_string(), Value::Object(new_meta));
    if record.get("message_loss_mask").is_some() {
        let recomputed_mask = build_message_loss_mask(&msgs, &w_outcomes, true, None)?;
        new_rec.insert("message_loss_mask".to_string(), json!(recomputed_mask));
    }

    let val = Value::Object(new_rec);
    if !validate_record(&val).is_empty() {
        return None;
    }
    Some(val)
}

pub fn split_record_into_context_windows(
    record: &Value,
    session_row: &Value,
    student_context: usize,
    tool_mode: &str,
    mut stats: Option<&mut BTreeMap<String, usize>>,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> Vec<Value> {
    let meta = record.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let tok_meta = meta.get("token_estimate").cloned().unwrap_or_else(|| json!({}));
    let payload_tokens = tok_meta
        .get("payload_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let messages = record
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let base_tools = record
        .get("tools")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if tok_meta.get("method").and_then(|v| v.as_str()) == Some("bpe_calibrated_v2")
        && payload_tokens > 0
        && payload_tokens <= (student_context as f64 * 0.85) as usize
    {
        return vec![record.clone()];
    }

    let exact_payload_tokens = estimate_messages_bpe_tokens(messages, base_tools);
    if exact_payload_tokens <= student_context {
        let mut updated = record.clone();
        if let Some(te) = updated
            .get_mut("metadata")
            .and_then(|m| m.get_mut("token_estimate"))
            .and_then(|v| v.as_object_mut())
        {
            te.insert(
                "method".to_string(),
                Value::String("bpe_calibrated_v2".to_string()),
            );
            te.insert("payload_tokens".to_string(), json!(exact_payload_tokens));
        }
        return vec![updated];
    }

    if messages.len() < 3 || messages[0].get("role").and_then(|v| v.as_str()) != Some("system") {
        inc_stat(&mut stats, "oversized_indivisible_windows_dropped", 1);
        return Vec::new();
    }

    let sys_msg = &messages[0];
    let sys_and_tools_tokens =
        estimate_messages_bpe_tokens(std::slice::from_ref(sys_msg), base_tools);
    let avail_tokens = student_context.saturating_sub(sys_and_tools_tokens).max(512);
    let min_floor_budget = ((avail_tokens as f64 * 2.2) as usize).clamp(1200, 8000);
    let window_char_budget = ((avail_tokens as f64 * 2.80) as usize).max(min_floor_budget);
    let win_tok_budget = ((avail_tokens as f64 * 0.90) as usize).max(512);
    let user_char_cap = ((window_char_budget as f64 * 0.50) as usize).max(800);
    let step_char_budget = ((window_char_budget as f64 * 0.84) as usize).max(1200);
    let step_tok_budget = ((avail_tokens as f64 * 0.84) as usize).max(512);
    let max_turn_body_chars = ((avail_tokens as f64 * 2.95) as usize).max(1200);

    // 1. Group messages[1..] into atomic units
    let mut units: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut idx = 1usize;
    let n = messages.len();
    while idx < n {
        let role = messages[idx].get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" {
            units.push(("user", vec![messages[idx].clone()]));
            idx += 1;
        } else if role == "assistant" {
            let mut step = vec![messages[idx].clone()];
            idx += 1;
            while idx < n && messages[idx].get("role").and_then(|v| v.as_str()) == Some("tool") {
                step.push(messages[idx].clone());
                idx += 1;
            }
            units.push(("step", step));
        } else {
            idx += 1;
        }
    }

    // 2. Group atomic units into user-turn episodes
    let mut raw_episodes: Vec<(Value, Vec<Vec<Value>>)> = Vec::new();
    let mut cur_user: Option<Value> = None;
    let mut cur_steps: Vec<Vec<Value>> = Vec::new();
    for (kind, u_msgs) in units {
        if kind == "user" {
            if let Some(u) = cur_user.take() {
                if !cur_steps.is_empty() {
                    raw_episodes.push((u, std::mem::take(&mut cur_steps)));
                    cur_user = Some(u_msgs[0].clone());
                } else {
                    let prev_txt = u.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
                    let next_txt = u_msgs[0]
                        .get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let merged = format!("{prev_txt}\n\n{next_txt}").trim().to_string();
                    cur_user = Some(json!({"role": "user", "content": merged}));
                }
            } else {
                cur_user = Some(u_msgs[0].clone());
            }
        } else if kind == "step" {
            if cur_user.is_none() {
                cur_user = Some(json!({"role": "user", "content": "Continue the task."}));
            }
            cur_steps.push(u_msgs);
        }
    }
    if let Some(u) = cur_user {
        if !cur_steps.is_empty() {
            raw_episodes.push((u, cur_steps));
        }
    }

    if raw_episodes.is_empty() {
        inc_stat(&mut stats, "oversized_indivisible_windows_dropped", 1);
        return Vec::new();
    }

    // 2b. Pre-normalize oversized user prompts and parallel/single tool steps
    let mut episodes: Vec<(Value, Vec<Vec<Value>>)> = Vec::with_capacity(raw_episodes.len());
    for (mut u_msg, ep_steps) in raw_episodes {
        let u_content = u_msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if char_len(&u_content) > user_char_cap {
            let trunc = strict_smart_truncate(&u_content, user_char_cap, stats.as_deref_mut());
            if let Some(obj) = u_msg.as_object_mut() {
                obj.insert("content".to_string(), Value::String(trunc));
            }
        }
        let u_chars_est = fast_msg_chars(&u_msg);

        let mut norm_steps: Vec<Vec<Value>> = Vec::new();
        for st in ep_steps {
            let asst_msg = st[0].clone();
            let mut tool_msgs = st[1..].to_vec();
            let tcs = asst_msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let mut st_cur: Vec<Value> = std::iter::once(asst_msg.clone())
                .chain(tool_msgs.iter().cloned())
                .collect();
            let mut st_chars = fast_msgs_chars(&st_cur);
            let mut st_toks: usize = st_cur.iter().map(estimate_msg_bpe_tokens).sum();

            // (a) Parallel tool calls exceeding step budget: proportionally tighten tool outputs
            if (st_chars > step_char_budget || st_toks > step_tok_budget)
                && tool_msgs.len() >= 2
                && tcs.len() >= 2
            {
                let asst_c = fast_msg_chars(&asst_msg);
                let t_overhead: usize = tool_msgs
                    .iter()
                    .map(|tm| {
                        let mut empty_tm = tm.clone();
                        if let Some(o) = empty_tm.as_object_mut() {
                            o.insert("content".to_string(), Value::String(String::new()));
                        }
                        fast_msg_chars(&empty_tm)
                    })
                    .sum();
                let avail_t = step_char_budget.saturating_sub(asst_c + t_overhead);
                let cur_t: usize = tool_msgs
                    .iter()
                    .map(|tm| {
                        char_len(tm.get("content").and_then(|v| v.as_str()).unwrap_or(""))
                    })
                    .sum();
                if cur_t > 0 && avail_t < cur_t {
                    let ratio = avail_t as f64 / cur_t as f64;
                    for tm in &mut tool_msgs {
                        let tc_txt = tm
                            .get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let tlen = char_len(&tc_txt);
                        let tgt = ((tlen as f64 * ratio) as usize).max(600);
                        if tlen > tgt {
                            let trunc =
                                strict_smart_truncate(&tc_txt, tgt, stats.as_deref_mut());
                            if let Some(o) = tm.as_object_mut() {
                                o.insert("content".to_string(), Value::String(trunc));
                            }
                        }
                    }
                    st_cur = std::iter::once(asst_msg.clone())
                        .chain(tool_msgs.iter().cloned())
                        .collect();
                    st_chars = fast_msgs_chars(&st_cur);
                    st_toks = st_cur.iter().map(estimate_msg_bpe_tokens).sum();
                }
            }

            // (b) Split parallel tool calls into sequential paired sub-steps if still oversized
            let sub_steps: Vec<Vec<Value>> =
                if (st_chars > step_char_budget || st_toks > step_tok_budget) && tcs.len() >= 2 {
                    let tool_by_id: HashMap<String, Value> = tool_msgs
                        .iter()
                        .filter_map(|tm| {
                            tm.get("tool_call_id")
                                .and_then(|v| v.as_str())
                                .map(|s| (s.to_string(), tm.clone()))
                        })
                        .collect();
                    let paired_items: Vec<(Value, Value)> = tcs
                        .iter()
                        .filter_map(|tc| {
                            let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            tool_by_id.get(cid).map(|tm| (tc.clone(), tm.clone()))
                        })
                        .collect();
                    if paired_items.len() >= 2 {
                        let mut asst_head_only = asst_msg.clone();
                        if let Some(o) = asst_head_only.as_object_mut() {
                            o.remove("tool_calls");
                        }
                        let first_base_c = fast_msg_chars(&asst_head_only) + 20;
                        let cont_base_c =
                            fast_msg_chars(&json!({"role": "assistant", "content": ""})) + 20;
                        let first_base_t = estimate_msg_bpe_tokens(&asst_head_only);
                        let cont_base_t = 14usize;

                        let mut batches: Vec<Vec<(Value, Value)>> = Vec::new();
                        let mut cur_batch: Vec<(Value, Value)> = Vec::new();
                        let mut cur_b_chars = first_base_c;
                        let mut cur_b_toks = first_base_t;

                        for (tc, tm) in paired_items {
                            let fn_obj = tc.get("function");
                            let fn_name = fn_obj
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let fn_args = fn_obj
                                .and_then(|f| f.get("arguments"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let pair_c = 48
                                + tc.get("id")
                                    .and_then(|v| v.as_str())
                                    .map(char_len)
                                    .unwrap_or(0)
                                + char_len(fn_name)
                                + char_len(fn_args)
                                + fast_msg_chars(&tm);
                            let pair_t = 18
                                + estimate_text_bpe_tokens(fn_name)
                                + estimate_text_bpe_tokens(fn_args)
                                + estimate_msg_bpe_tokens(&tm);
                            if !cur_batch.is_empty()
                                && (cur_b_chars + pair_c > step_char_budget
                                    || cur_b_toks + pair_t > step_tok_budget)
                            {
                                batches.push(std::mem::take(&mut cur_batch));
                                cur_batch.push((tc, tm));
                                cur_b_chars = cont_base_c + pair_c;
                                cur_b_toks = cont_base_t + pair_t;
                            } else {
                                cur_batch.push((tc, tm));
                                cur_b_chars += pair_c;
                                cur_b_toks += pair_t;
                            }
                        }
                        if !cur_batch.is_empty() {
                            batches.push(cur_batch);
                        }

                        let mut built: Vec<Vec<Value>> = Vec::with_capacity(batches.len());
                        for (b_idx, batch) in batches.into_iter().enumerate() {
                            let (b_tcs, b_tools): (Vec<Value>, Vec<Value>) =
                                batch.into_iter().unzip();
                            let sub_asst = if b_idx == 0 {
                                let mut sa = asst_msg.clone();
                                if let Some(o) = sa.as_object_mut() {
                                    o.insert("tool_calls".to_string(), Value::Array(b_tcs));
                                }
                                sa
                            } else {
                                json!({"role": "assistant", "content": "", "tool_calls": b_tcs})
                            };
                            let mut step_vec = Vec::with_capacity(1 + b_tools.len());
                            step_vec.push(sub_asst);
                            step_vec.extend(b_tools);
                            built.push(step_vec);
                        }
                        if built.len() > 1 {
                            inc_stat(&mut stats, "parallel_steps_split", 1);
                        }
                        built
                    } else {
                        vec![st_cur]
                    }
                } else {
                    vec![st_cur]
                };

            // (c) Single-call step tightening
            for mut sub_st in sub_steps {
                if sub_st.len() == 2
                    && sub_st[1].get("role").and_then(|v| v.as_str()) == Some("tool")
                {
                    let sub_c = fast_msgs_chars(&sub_st);
                    let sub_t: usize = sub_st.iter().map(estimate_msg_bpe_tokens).sum();
                    if u_chars_est + sub_c > max_turn_body_chars
                        || sub_c > step_char_budget
                        || sub_t > step_tok_budget
                    {
                        let allowed_step = step_char_budget
                            .min(max_turn_body_chars.saturating_sub(u_chars_est).max(1200));
                        let asst_c = fast_msg_chars(&sub_st[0]);
                        let mut empty_tm = sub_st[1].clone();
                        if let Some(o) = empty_tm.as_object_mut() {
                            o.insert("content".to_string(), Value::String(String::new()));
                        }
                        let tm_over = fast_msg_chars(&empty_tm);
                        let avail_c = allowed_step.saturating_sub(asst_c + tm_over).max(400);
                        let tc_txt = sub_st[1]
                            .get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if char_len(&tc_txt) > avail_c {
                            let trunc =
                                strict_smart_truncate(&tc_txt, avail_c, stats.as_deref_mut());
                            if let Some(o) = sub_st[1].as_object_mut() {
                                o.insert("content".to_string(), Value::String(trunc));
                            }
                        }
                    }
                }
                norm_steps.push(sub_st);
            }
        }
        episodes.push((u_msg, norm_steps));
    }

    let build_handoff_prefix = |prior_goals: &[String],
                                touched_files: &[String],
                                last_summary: &str,
                                is_intra_turn: bool,
                                last_tool_result: &str|
     -> String {
        let header = if is_intra_turn {
            "[Continuation Context]"
        } else {
            "[Prior Session Context]"
        };
        let mut lines = vec![header.to_string()];
        if !prior_goals.is_empty() && !is_intra_turn {
            let start = prior_goals.len().saturating_sub(3);
            lines.push(format!(
                "- Completed earlier turn(s): {}",
                prior_goals[start..].join(" -> ")
            ));
        }
        if !touched_files.is_empty() {
            let start = touched_files.len().saturating_sub(24);
            lines.push(format!(
                "- Workspace files created/updated so far: {}",
                touched_files[start..].join(", ")
            ));
        }
        if !last_summary.is_empty() {
            lines.push(format!("- Latest status: {last_summary}"));
        }
        if !last_tool_result.is_empty() {
            lines.push(format!("- Latest tool result: {last_tool_result}"));
        }
        lines.join("\n")
    };

    let trim_window_tail = |win_msgs: &[Value]| -> (Vec<Value>, String) {
        let mut trimmed = win_msgs.to_vec();
        let mut popped_tools: Vec<Value> = Vec::new();
        while trimmed.len() > 1
            && matches!(
                trimmed
                    .last()
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str()),
                Some("user" | "tool")
            )
        {
            if let Some(m_pop) = trimmed.pop() {
                if m_pop.get("role").and_then(|v| v.as_str()) == Some("tool") {
                    popped_tools.push(m_pop);
                }
            }
        }
        popped_tools.reverse();
        let summary = summarize_tool_observations(&popped_tools, 600);
        (trimmed, summary)
    };

    let mut raw_windows: Vec<Vec<Value>> = Vec::new();
    let mut cur_win: Vec<Value> = Vec::new();
    let mut cur_chars = 0usize;
    let mut cur_toks = 0usize;

    let mut prior_goals: Vec<String> = Vec::new();
    let mut touched_files: Vec<String> = Vec::new();
    let mut last_summary = String::new();
    let mut last_popped_tool_result = String::new();

    let record_step_history =
        |step_msgs: &[Value], touched: &mut Vec<String>, last_sum: &mut String| {
            for fp in extract_touched_files_from_step(step_msgs) {
                if !touched.iter().any(|x| x == &fp) {
                    touched.push(fp);
                }
            }
            if let Some(first) = step_msgs.first() {
                let asst_txt = strip_think_for_summary(
                    first.get("content").and_then(|v| v.as_str()).unwrap_or(""),
                );
                if !asst_txt.is_empty() {
                    *last_sum = asst_txt;
                }
            }
        };

    for (ep_idx, (u_msg, ep_steps)) in episodes.into_iter().enumerate() {
        let orig_u_text = u_msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let goal_one_line = take_chars(&WS_COLLAPSE_RE.replace_all(&orig_u_text, " "), 130);
        let mut ep_flat: Vec<Value> = vec![u_msg.clone()];
        for st in &ep_steps {
            ep_flat.extend(st.iter().cloned());
        }
        let ep_chars = fast_msgs_chars(&ep_flat);
        let ep_toks: usize = ep_flat.iter().map(estimate_msg_bpe_tokens).sum();

        if !cur_win.is_empty()
            && cur_chars + ep_chars <= window_char_budget
            && cur_toks + ep_toks <= win_tok_budget
        {
            cur_win.extend(ep_flat);
            cur_chars += ep_chars;
            cur_toks += ep_toks;
            for st in &ep_steps {
                record_step_history(st, &mut touched_files, &mut last_summary);
            }
            prior_goals.push(goal_one_line);
            continue;
        }

        if !cur_win.is_empty() {
            let (trimmed_win, popped_summary) = trim_window_tail(&cur_win);
            raw_windows.push(trimmed_win);
            last_popped_tool_result = popped_summary;
            cur_win.clear();
            cur_chars = 0;
            cur_toks = 0;
        }

        let ep_user_for_win = if ep_idx > 0
            && (!prior_goals.is_empty()
                || !touched_files.is_empty()
                || !last_summary.is_empty()
                || !last_popped_tool_result.is_empty())
        {
            let handoff = build_handoff_prefix(
                &prior_goals,
                &touched_files,
                &last_summary,
                false,
                &last_popped_tool_result,
            );
            last_popped_tool_result.clear();
            json!({"role": "user", "content": format!("{handoff}\n\n{orig_u_text}")})
        } else {
            u_msg
        };

        let u_chars = fast_msg_chars(&ep_user_for_win);
        let u_toks = estimate_msg_bpe_tokens(&ep_user_for_win);
        let steps_chars: usize = ep_steps.iter().map(|st| fast_msgs_chars(st)).sum();
        let steps_toks: usize = ep_steps
            .iter()
            .flat_map(|st| st.iter())
            .map(estimate_msg_bpe_tokens)
            .sum();

        if u_chars + steps_chars <= window_char_budget && u_toks + steps_toks <= win_tok_budget {
            cur_win = std::iter::once(ep_user_for_win)
                .chain(ep_steps.iter().flat_map(|st| st.iter().cloned()))
                .collect();
            cur_chars = u_chars + steps_chars;
            cur_toks = u_toks + steps_toks;
            for st in &ep_steps {
                record_step_history(st, &mut touched_files, &mut last_summary);
            }
            prior_goals.push(goal_one_line);
            continue;
        }

        if ep_steps.len() <= 1 {
            let full: Vec<Value> = std::iter::once(ep_user_for_win)
                .chain(ep_steps.iter().flat_map(|st| st.iter().cloned()))
                .collect();
            let (trimmed_win, popped_summary) = trim_window_tail(&full);
            raw_windows.push(trimmed_win);
            last_popped_tool_result = popped_summary;
            for st in &ep_steps {
                record_step_history(st, &mut touched_files, &mut last_summary);
            }
            prior_goals.push(goal_one_line);
            continue;
        }

        // Split mammoth episode across step checkpoints
        let mut step_chunks: Vec<Vec<Vec<Value>>> = Vec::new();
        let mut active_chunk: Vec<Vec<Value>> = Vec::new();
        let mut active_c_chars = u_chars;
        let mut active_c_toks = u_toks;
        let cont_overhead = 1800usize;
        let cont_tok_overhead = 650usize;

        for st in ep_steps {
            let st_c = fast_msgs_chars(&st);
            let st_t: usize = st.iter().map(estimate_msg_bpe_tokens).sum();
            if !active_chunk.is_empty()
                && (active_c_chars + st_c > window_char_budget
                    || active_c_toks + st_t > win_tok_budget)
            {
                step_chunks.push(std::mem::take(&mut active_chunk));
                active_chunk.push(st);
                active_c_chars = cont_overhead + st_c;
                active_c_toks = cont_tok_overhead + st_t;
            } else {
                active_chunk.push(st);
                active_c_chars += st_c;
                active_c_toks += st_t;
            }
        }
        if !active_chunk.is_empty() {
            step_chunks.push(active_chunk);
        }

        if step_chunks.len() >= 2 {
            let last_i = step_chunks.len() - 1;
            if step_chunks[last_i].len() == 1 && step_chunks[last_i - 1].len() >= 4 {
                let cand_moved = step_chunks[last_i - 1].last().expect("len >= 4");
                let cand_chars = cont_overhead
                    + fast_msgs_chars(cand_moved)
                    + fast_msgs_chars(&step_chunks[last_i][0]);
                let cand_toks = cont_tok_overhead
                    + cand_moved.iter().map(estimate_msg_bpe_tokens).sum::<usize>()
                    + step_chunks[last_i][0]
                        .iter()
                        .map(estimate_msg_bpe_tokens)
                        .sum::<usize>();
                if cand_chars <= window_char_budget && cand_toks <= win_tok_budget {
                    let moved = step_chunks[last_i - 1].pop().expect("len >= 4");
                    step_chunks[last_i].insert(0, moved);
                }
            }
        }

        let capped_goal = if char_len(&orig_u_text) <= 1800 {
            orig_u_text.clone()
        } else {
            format!("{}\n...[truncated]...", take_chars(&orig_u_text, 1800))
        };
        for (c_idx, chunk) in step_chunks.into_iter().enumerate() {
            let c_user = if c_idx == 0 {
                ep_user_for_win.clone()
            } else {
                let handoff = build_handoff_prefix(
                    &prior_goals,
                    &touched_files,
                    &last_summary,
                    true,
                    &last_popped_tool_result,
                );
                last_popped_tool_result.clear();
                json!({
                    "role": "user",
                    "content": format!(
                        "{handoff}\n\nContinue completing the active task from the current workspace state:\n{capped_goal}"
                    )
                })
            };
            let win_msgs: Vec<Value> = std::iter::once(c_user)
                .chain(chunk.iter().flat_map(|st| st.iter().cloned()))
                .collect();
            let (trimmed_win, popped_summary) = trim_window_tail(&win_msgs);
            raw_windows.push(trimmed_win);
            last_popped_tool_result = popped_summary;
            for st in &chunk {
                record_step_history(st, &mut touched_files, &mut last_summary);
            }
        }
        prior_goals.push(goal_one_line);
    }

    if !cur_win.is_empty() {
        let (trimmed_win, _) = trim_window_tail(&cur_win);
        raw_windows.push(trimmed_win);
    }

    if raw_windows.is_empty() {
        inc_stat(&mut stats, "oversized_indivisible_windows_dropped", 1);
        return Vec::new();
    }

    // 3. Materialize, strictly budget-enforce, & validate each sub-trajectory window
    let base_conv_id = meta
        .get("conversation_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let all_outcomes = extract_outcomes_from_meta(&meta);
    let tool_defs = session_row
        .get("tool_definitions")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let was_multi_window = raw_windows.len() > 1;
    let raw_win_count = raw_windows.len();
    let mut built_windows: Vec<Value> = Vec::new();

    for (w_idx, body_msgs) in raw_windows.into_iter().enumerate() {
        let mut full_msgs = Vec::with_capacity(1 + body_msgs.len());
        full_msgs.push(sys_msg.clone());
        full_msgs.extend(body_msgs);
        while full_msgs.len() > 2
            && matches!(
                full_msgs
                    .last()
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str()),
                Some("user" | "tool")
            )
        {
            full_msgs.pop();
        }
        if full_msgs.len() < 3
            || full_msgs
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str())
                != Some("assistant")
        {
            continue;
        }
        let w_tools = synthesize_tool_schemas(&full_msgs, tool_defs, tool_mode);
        let (tight_msgs, w_payload_tokens) = tighten_window_messages_to_budget(
            &full_msgs,
            &w_tools,
            student_context,
            stats.as_deref_mut(),
        );
        if w_payload_tokens > student_context {
            inc_stat(&mut stats, "oversized_indivisible_windows_dropped", 1);
            continue;
        }

        let mut w_outcomes: HashMap<String, String> = HashMap::new();
        let mut w_tool_tokens = 0usize;
        for m in &tight_msgs[1..] {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "assistant" {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if let Some(cid) = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            w_outcomes.insert(
                                cid.to_string(),
                                all_outcomes
                                    .get(cid)
                                    .cloned()
                                    .unwrap_or_else(|| "completed".to_string()),
                            );
                        }
                    }
                }
            } else if role == "tool" {
                w_tool_tokens += estimate_text_bpe_tokens(
                    m.get("content").and_then(|v| v.as_str()).unwrap_or(""),
                );
            }
        }

        let mut w_meta = meta.as_object().cloned().unwrap_or_default();
        if was_multi_window {
            w_meta.insert(
                "parent_conversation_id".to_string(),
                Value::String(base_conv_id.clone()),
            );
            w_meta.insert(
                "conversation_id".to_string(),
                Value::String(format!("{base_conv_id}:w{}", w_idx + 1)),
            );
            w_meta.insert("window_index".to_string(), json!(w_idx + 1));
            w_meta.insert("window_count".to_string(), json!(raw_win_count));
        }
        let ok_cnt = w_outcomes.values().filter(|v| v.as_str() == "completed").count();
        let err_cnt = w_outcomes.values().filter(|v| v.as_str() == "error").count();
        let w_outcomes_val: Map<String, Value> = w_outcomes
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        w_meta.insert("message_count".to_string(), json!(tight_msgs.len()));
        w_meta.insert("tool_call_count".to_string(), json!(w_outcomes.len()));
        w_meta.insert("tool_success_count".to_string(), json!(ok_cnt));
        w_meta.insert("tool_error_count".to_string(), json!(err_cnt));
        w_meta.insert("tool_outcomes".to_string(), Value::Object(w_outcomes_val));
        w_meta.insert("total_tool_tokens".to_string(), json!(w_tool_tokens));
        w_meta.insert(
            "token_estimate".to_string(),
            json!({
                "method": "bpe_calibrated_v2",
                "payload_tokens": w_payload_tokens,
                "tool_tokens": w_tool_tokens,
            }),
        );

        let mut w_rec = Map::new();
        w_rec.insert(
            "schema_version".to_string(),
            Value::String(PORTABLE_SCHEMA_VERSION.to_string()),
        );
        w_rec.insert("messages".to_string(), Value::Array(tight_msgs.clone()));
        w_rec.insert("tools".to_string(), Value::Array(w_tools));
        w_rec.insert("metadata".to_string(), Value::Object(w_meta));
        if record.get("message_loss_mask").is_some() {
            let Some(w_mask) = build_message_loss_mask(&tight_msgs, &w_outcomes, true, None) else {
                continue;
            };
            w_rec.insert("message_loss_mask".to_string(), json!(w_mask));
        }
        let w_val = Value::Object(w_rec);
        if validate_record(&w_val).is_empty()
            && (skip_leak_check || verify_zero_leaks(&to_py_json_string(&w_val), host_user).is_empty())
        {
            built_windows.push(w_val);
        }
    }

    if built_windows.is_empty() {
        return Vec::new();
    }

    if was_multi_window {
        let total_w = built_windows.len();
        for (idx_w, wr) in built_windows.iter_mut().enumerate() {
            if let Some(wm) = wr.get_mut("metadata").and_then(|v| v.as_object_mut()) {
                wm.insert(
                    "parent_conversation_id".to_string(),
                    Value::String(base_conv_id.clone()),
                );
                wm.insert(
                    "conversation_id".to_string(),
                    Value::String(format!("{base_conv_id}:w{}", idx_w + 1)),
                );
                wm.insert("window_index".to_string(), json!(idx_w + 1));
                wm.insert("window_count".to_string(), json!(total_w));
            }
        }
        if total_w > 1 {
            inc_stat(&mut stats, "oversized_sessions_split", 1);
            inc_stat(&mut stats, "context_windows_emitted", total_w);
        }
    }

    built_windows
}

// ---------------------------------------------------------------------------
// Core Format Builders (GRPO, Online RL, Preference, KTO, veRL, LLaMA-Factory, PRM, SteerLM)
// ---------------------------------------------------------------------------
fn extract_verification_commands(
    messages: &[Value],
    outcomes: &HashMap<String, String>,
) -> Vec<String> {
    let mut cmds: Vec<String> = Vec::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if outcomes.get(cid).map(String::as_str) == Some("error") {
                continue;
            }
            let fn_obj = tc.get("function");
            let tname = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase();
            if !matches!(
                tname.as_str(),
                "bash"
                    | "exec_command"
                    | "exec"
                    | "shell"
                    | "shell_command"
                    | "run_command"
                    | "execute_command"
                    | "terminal"
            ) {
                continue;
            }
            let args_map: Option<Map<String, Value>> = match fn_obj.and_then(|f| f.get("arguments"))
            {
                Some(Value::Object(m)) => Some(m.clone()),
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .ok()
                    .and_then(|v| v.as_object().cloned()),
                _ => None,
            };
            let Some(args) = args_map else {
                continue;
            };
            let raw_cmd = args
                .get("command")
                .or_else(|| args.get("cmd"))
                .or_else(|| args.get("CommandLine"))
                .or_else(|| args.get("input"));
            let cmd_str = match raw_cmd {
                Some(Value::Array(arr)) => arr
                    .iter()
                    .map(value_to_string)
                    .collect::<Vec<_>>()
                    .join(" "),
                Some(v) if !v.is_null() => value_to_string(v),
                _ => String::new(),
            };
            let trimmed = cmd_str.trim();
            if !trimmed.is_empty() && VERIFICATION_CMD_RE.is_match(trimmed) {
                let capped = take_chars(trimmed, 240);
                if !cmds.iter().any(|c| c == &capped) {
                    cmds.push(capped);
                }
            }
            if cmds.len() >= 8 {
                return cmds;
            }
        }
    }
    cmds
}

fn render_assistant_step(msg: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    let rc = msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !rc.is_empty() {
        parts.push(format!("<think>\n{rc}\n</think>"));
    }
    let content = msg
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !content.is_empty() {
        parts.push(content.to_string());
    }
    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            let fn_obj = tc.get("function");
            let name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_val: Value = match fn_obj.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => {
                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                }
                Some(other) => other.clone(),
                None => json!({}),
            };
            let call_json = to_py_json_string(&json!({"name": name, "arguments": args_val}));
            parts.push(format!("<tool_call>\n{call_json}\n</tool_call>"));
        }
    }
    parts.join("\n").trim().to_string()
}

fn extract_primary_user_prompt(messages: &[Value], max_chars: usize) -> String {
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("user") {
            let txt = m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
            if char_len(txt) >= 8 {
                return take_chars(txt, max_chars);
            }
        }
    }
    String::new()
}

fn extract_final_reference_answer(messages: &[Value], max_chars: usize) -> String {
    for m in messages.iter().rev() {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let raw = m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
        let cleaned = THINK_BLOCK_RE.replace_all(raw, "").trim().to_string();
        if !cleaned.is_empty() {
            return take_chars(&cleaned, max_chars);
        }
        let rendered = THINK_BLOCK_RE
            .replace_all(&render_assistant_step(m), "")
            .trim()
            .to_string();
        if !rendered.is_empty() {
            return take_chars(&rendered, max_chars);
        }
    }
    String::new()
}

fn system_text_from_msgs(msgs: &[Value]) -> String {
    msgs.first()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"))
        .and_then(|m| m.get("content").and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or(PORTABLE_SYSTEM_MESSAGE)
        .to_string()
}

pub fn build_grpo_record(
    sft_rec: &Value,
    session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let sys_str = system_text_from_msgs(msgs);
    let prompt_str = extract_primary_user_prompt(msgs, 12000);
    let answer_str = extract_final_reference_answer(msgs, 12000);
    if char_len(&prompt_str) < 10 || char_len(&answer_str) < 4 {
        return (None, vec!["missing_prompt_or_reference_answer".to_string()]);
    }
    let task_type = session_row
        .get("task_type")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            session_row
                .get("judge")
                .and_then(|j| j.get("task_type"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("coding");
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let payload_tokens = 16
        + 42
        + estimate_text_bpe_tokens(&sys_str)
        + estimate_text_bpe_tokens(&prompt_str)
        + estimate_text_bpe_tokens(&answer_str);
    meta.insert("dataset_format".to_string(), Value::String("grpo".to_string()));
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}),
    );
    let agent = meta
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("agent")
        .to_string();

    // Group ID: preserve explicit group_id or derive deterministically from normalized prompt
    let norm_prompt = WS_COLLAPSE_RE
        .replace_all(&prompt_str.to_lowercase(), " ")
        .trim()
        .to_string();
    let group_id = session_row
        .get("group_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("grp_{}", &sha256_hex(&norm_prompt)[..12]));

    // 3-valued RLVR/GRPO reward: -0.5 (loop/error), 0.0 (fail), 1.0 (pass)
    let reward: f64 = if let Some(explicit_r) = session_row.get("reward").and_then(|v| v.as_f64()) {
        explicit_r
    } else {
        let has_loop = session_row
            .get("has_repetition_loop")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || meta
                .get("has_repetition_loop")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        let outcome = meta
            .get("labels")
            .and_then(|l| l.get("outcome"))
            .and_then(|v| v.as_str())
            .or_else(|| session_row.get("outcome").and_then(|v| v.as_str()))
            .unwrap_or("unknown");
        let q_score = meta
            .get("labels")
            .and_then(|l| l.get("quality_score"))
            .and_then(|v| v.as_i64())
            .unwrap_or(3);
        let has_verif = meta
            .get("has_verification")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || session_row
                .get("verified")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        let tool_errs = meta
            .get("tool_error_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let tool_ok = meta
            .get("tool_success_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        if has_loop
            || outcome == "error"
            || (q_score <= 1 && !has_verif)
            || (tool_errs > tool_ok && !matches!(outcome, "success" | "completed"))
        {
            -0.5
        } else if has_verif || (matches!(outcome, "success" | "completed") && q_score >= 3) {
            1.0
        } else {
            0.0
        }
    };

    let explicit_advantage = session_row.get("advantage").and_then(|v| v.as_f64());
    let advantage = explicit_advantage.unwrap_or(0.0);
    if explicit_advantage.is_some() {
        meta.insert("advantage_source".to_string(), Value::String("explicit".to_string()));
    }

    let out = json!({
        "group_id": group_id,
        "system": sys_str,
        "prompt": prompt_str,
        "answer": answer_str,
        "reward": reward,
        "advantage": advantage,
        "type": task_type,
        "datasource": format!("agent_trace_collector/{agent}"),
        "tools": sft_rec.get("tools").cloned().unwrap_or_else(|| json!([])),
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

/// Computes within-group standardized GRPO advantages `advantage_i = (r_i - mean) / std`
/// across all records sharing the same `group_id`. Groups of size 1 or zero variance
/// receive `0.0`. Records with an explicit `metadata.advantage_source == "explicit"`
/// preserve their provided advantage.
pub fn compute_grpo_group_advantages(records: &mut [Value]) {
    let mut by_group: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, rec) in records.iter().enumerate() {
        if let Some(gid) = rec
            .get("group_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            by_group.entry(gid.to_string()).or_default().push(idx);
        }
    }
    for indices in by_group.values() {
        if indices.len() <= 1 {
            continue;
        }
        let rewards: Vec<f64> = indices
            .iter()
            .map(|&i| {
                records[i]
                    .get("reward")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0)
            })
            .collect();
        let n = rewards.len() as f64;
        let mean = rewards.iter().sum::<f64>() / n;
        let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
        let std = var.sqrt();
        for (&idx, &r) in indices.iter().zip(rewards.iter()) {
            let is_explicit = records[idx]
                .get("metadata")
                .and_then(|m| m.get("advantage_source"))
                .and_then(|v| v.as_str())
                == Some("explicit");
            if is_explicit {
                continue;
            }
            let adv = if std > 1e-9 {
                (((r - mean) / std) * 10_000.0).round() / 10_000.0
            } else {
                0.0
            };
            if let Some(obj) = records[idx].as_object_mut() {
                obj.insert("advantage".to_string(), json!(adv));
            }
        }
    }
}

pub fn build_online_rl_record(
    sft_rec: &Value,
    session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let sys_str = system_text_from_msgs(msgs);
    let prompt_str = extract_primary_user_prompt(msgs, 12000);
    if char_len(&prompt_str) < 10 {
        return (None, vec!["missing_online_rl_prompt".to_string()]);
    }
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let payload_tokens =
        16 + 28 + estimate_text_bpe_tokens(&sys_str) + estimate_text_bpe_tokens(&prompt_str);
    meta.insert(
        "dataset_format".to_string(),
        Value::String("online_rl".to_string()),
    );
    meta.insert(
        "task_type".to_string(),
        Value::String(
            session_row
                .get("task_type")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("coding")
                .to_string(),
        ),
    );
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}),
    );
    let agent = meta
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("agent")
        .to_string();

    let out = json!({
        "prompt": [
            {"role": "system", "content": sys_str},
            {"role": "user", "content": prompt_str},
        ],
        "datasource": format!("agent_trace_collector/{agent}"),
        "tools": sft_rec.get("tools").cloned().unwrap_or_else(|| json!([])),
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

pub fn extract_preference_pairs(
    sft_records_with_rows: &[(Value, Value)],
    negative_rows: &[Value],
    config: &ExportConfig,
    mut stats: Option<&mut BTreeMap<String, usize>>,
    skip_leak_check: bool,
) -> (Vec<Value>, Vec<Value>) {
    let mut pairs: Vec<Value> = Vec::new();
    let mut rejected_log: Vec<Value> = Vec::new();
    let mut seen_pair_hashes: HashSet<String> = HashSet::new();
    let context_char_cap = ((config.student_context as f64 * 0.5) as usize).clamp(4000, 24000);
    let host_user = config.resolved_host_user();

    // 1. In-trajectory error_recovery + user_correction
    for (sft_rec, row) in sft_records_with_rows {
        let msgs = sft_rec
            .get("messages")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
        let outcomes = extract_outcomes_from_meta(&meta_base);
        let sys_str = system_text_from_msgs(msgs);
        let row_id = row.get("id").cloned().unwrap_or(Value::Null);

        let mut tool_content_by_id: HashMap<String, String> = HashMap::new();
        for m in msgs {
            if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
                if let Some(cid) = m
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    tool_content_by_id.insert(
                        cid.to_string(),
                        m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    );
                }
            }
        }

        let assistant_indices: Vec<usize> = msgs
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                (m.get("role").and_then(|v| v.as_str()) == Some("assistant")).then_some(i)
            })
            .collect();

        // 1a. error_recovery
        for (pos, &a_idx) in assistant_indices.iter().enumerate() {
            let bad_msg = &msgs[a_idx];
            let Some(tcs) = bad_msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
            else {
                continue;
            };
            let step_failed = tcs.iter().any(|tc| {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let out_s = tool_content_by_id
                    .get(cid)
                    .map(String::as_str)
                    .unwrap_or("");
                is_tool_call_failed(tname, cid, &outcomes, out_s)
            });
            if !step_failed {
                continue;
            }
            if config.exclude_infra_errors {
                let row_reason = row.get("rejected_reason").and_then(|v| v.as_str());
                let is_infra = row
                    .get("is_infra_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    || tcs.iter().any(|tc| {
                        let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_s = tool_content_by_id
                            .get(cid)
                            .map(String::as_str)
                            .unwrap_or("");
                        classify_infra_error(out_s, row_reason).is_some()
                    });
                if is_infra {
                    inc_stat(&mut stats, "preference_infra_errors_skipped", 1);
                    continue;
                }
            }

            let mut good_msg: Option<&Value> = None;
            let search_end = (pos + 5).min(assistant_indices.len());
            for &next_a_idx in &assistant_indices[pos + 1..search_end] {
                if msgs[a_idx + 1..next_a_idx]
                    .iter()
                    .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
                {
                    break;
                }
                let cand = &msgs[next_a_idx];
                if let Some(ctcs) = cand
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                {
                    let cand_failed = ctcs.iter().any(|tc| {
                        let tname = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_s = tool_content_by_id
                            .get(cid)
                            .map(String::as_str)
                            .unwrap_or("");
                        is_tool_call_failed(tname, cid, &outcomes, out_s)
                    });
                    if !cand_failed {
                        good_msg = Some(cand);
                        break;
                    }
                } else if char_len(
                    cand.get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim(),
                ) >= 40
                {
                    good_msg = Some(cand);
                    break;
                }
            }
            let Some(gm) = good_msg else {
                continue;
            };
            let rejected_str = render_assistant_step(bad_msg);
            let chosen_str = render_assistant_step(gm);
            if rejected_str.is_empty() || chosen_str.is_empty() || rejected_str == chosen_str {
                continue;
            }
            let first_user = extract_primary_user_prompt(&msgs[..a_idx], context_char_cap / 2);
            if first_user.is_empty() {
                continue;
            }
            let mut ctx_chunks = vec![first_user.clone()];
            let mut recent_obs: Vec<String> = Vec::new();
            let lo = a_idx.saturating_sub(4).max(1);
            for prev_m in &msgs[lo..a_idx] {
                let r_role = prev_m.get("role").and_then(|v| v.as_str()).unwrap_or("");
                let c = prev_m
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if r_role == "tool" && !c.is_empty() {
                    recent_obs.push(format!("[Observation]\n{}", take_chars(c, 1200)));
                } else if r_role == "user" && c != first_user && !c.is_empty() {
                    recent_obs.push(take_chars(c, 1200));
                }
            }
            if !recent_obs.is_empty() {
                ctx_chunks.push(recent_obs.join("\n\n"));
            }
            let prompt_str = take_chars(&ctx_chunks.join("\n\n"), context_char_cap);
            let sig = sha256_hex(&format!(
                "{}|{}|{}",
                take_chars(&prompt_str, 400),
                take_chars(&chosen_str, 300),
                take_chars(&rejected_str, 300)
            ));
            if !seen_pair_hashes.insert(sig) {
                continue;
            }
            let q_score = meta_base
                .get("labels")
                .and_then(|l| l.get("quality_score"))
                .and_then(|v| v.as_i64())
                .unwrap_or(4);
            let has_verif = meta_base
                .get("has_verification")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let pref_score = if has_verif {
                0.95
            } else {
                (((0.55 + 0.08 * q_score as f64).min(0.9)) * 100.0).round() / 100.0
            };
            let payload_tokens = 16
                + 56
                + estimate_text_bpe_tokens(&sys_str)
                + estimate_text_bpe_tokens(&prompt_str)
                + estimate_text_bpe_tokens(&chosen_str)
                + estimate_text_bpe_tokens(&rejected_str);

            let pair_rec = json!({
                "system": sys_str,
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "preference_score": pref_score,
                "metadata": {
                    "conversation_id": meta_base.get("conversation_id").cloned().unwrap_or(Value::Null),
                    "dataset_format": "preference",
                    "pair_source": "error_recovery",
                    "agent": meta_base.get("agent").cloned().unwrap_or(Value::Null),
                    "project": meta_base.get("project").cloned().unwrap_or(Value::Null),
                    "model": meta_base.get("model").cloned().unwrap_or(Value::Null),
                    "has_verification": meta_base.get("has_verification").cloned().unwrap_or(Value::Null),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
                }
            });
            if !skip_leak_check {
                let leaks = verify_zero_leaks(&to_py_json_string(&pair_rec), host_user.as_deref());
                if !leaks.is_empty() {
                    let errs: Vec<Value> = leaks
                        .into_iter()
                        .map(|lk| Value::String(format!("privacy_leak:{lk}")))
                        .collect();
                    rejected_log.push(json!({"id": row_id, "errors": errs}));
                    continue;
                }
            }
            inc_stat(&mut stats, "preference_error_recovery_pairs", 1);
            pairs.push(pair_rec);
        }

        // 1b. user_correction
        if config.exclude_infra_errors
            && (row
                .get("is_infra_error")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || classify_infra_error("", row.get("rejected_reason").and_then(|v| v.as_str()))
                    .is_some())
        {
            inc_stat(&mut stats, "preference_infra_errors_skipped", 1);
            continue;
        }
        let mut corr_turns: Vec<Value> = row
            .get("judge")
            .and_then(|j| j.get("_signals_detail"))
            .and_then(|sd| sd.get("corrected_turns"))
            .and_then(|v| v.as_array())
            .cloned()
            .or_else(|| {
                row.get("metadata")
                    .and_then(|m| m.get("corrected_turns"))
                    .and_then(|v| v.as_array())
                    .cloned()
            })
            .unwrap_or_default();
        if corr_turns.is_empty() {
            corr_turns = detect_user_corrections(msgs);
        }
        for ct in &corr_turns {
            let Some(rej_i) = ct.get("rejected_assistant_idx").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(rec_i) = ct.get("recovery_assistant_idx").and_then(|v| v.as_u64()) else {
                continue;
            };
            let rej_i = rej_i as usize;
            let rec_i = rec_i as usize;
            if rej_i == 0
                || rej_i >= msgs.len()
                || rec_i == 0
                || rec_i >= msgs.len()
                || msgs[rej_i].get("role").and_then(|v| v.as_str()) != Some("assistant")
                || msgs[rec_i].get("role").and_then(|v| v.as_str()) != Some("assistant")
            {
                continue;
            }
            let rejected_str = render_assistant_step(&msgs[rej_i]);
            let chosen_str = render_assistant_step(&msgs[rec_i]);
            if rejected_str.is_empty() || chosen_str.is_empty() || rejected_str == chosen_str {
                continue;
            }
            let first_user = extract_primary_user_prompt(&msgs[..rej_i], context_char_cap / 2);
            if first_user.is_empty() {
                continue;
            }
            let prompt_str = take_chars(&first_user, context_char_cap);
            let sig = sha256_hex(&format!(
                "uc|{}|{}|{}",
                take_chars(&prompt_str, 400),
                take_chars(&chosen_str, 300),
                take_chars(&rejected_str, 300)
            ));
            if !seen_pair_hashes.insert(sig) {
                continue;
            }
            let payload_tokens = 16
                + 56
                + estimate_text_bpe_tokens(&sys_str)
                + estimate_text_bpe_tokens(&prompt_str)
                + estimate_text_bpe_tokens(&chosen_str)
                + estimate_text_bpe_tokens(&rejected_str);
            let uc_pair = json!({
                "system": sys_str,
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "preference_score": 0.92,
                "metadata": {
                    "conversation_id": meta_base.get("conversation_id").cloned().unwrap_or(Value::Null),
                    "dataset_format": "preference",
                    "pair_source": "user_correction",
                    "agent": meta_base.get("agent").cloned().unwrap_or(Value::Null),
                    "project": meta_base.get("project").cloned().unwrap_or(Value::Null),
                    "model": meta_base.get("model").cloned().unwrap_or(Value::Null),
                    "has_verification": meta_base.get("has_verification").cloned().unwrap_or(Value::Null),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
                }
            });
            if !skip_leak_check {
                let leaks = verify_zero_leaks(&to_py_json_string(&uc_pair), host_user.as_deref());
                if !leaks.is_empty() {
                    let errs: Vec<Value> = leaks
                        .into_iter()
                        .map(|lk| Value::String(format!("privacy_leak:{lk}")))
                        .collect();
                    rejected_log.push(json!({"id": row_id, "errors": errs}));
                    continue;
                }
            }
            inc_stat(&mut stats, "preference_user_correction_pairs", 1);
            pairs.push(uc_pair);
        }
    }

    // 2. Cross-session retried_prompt_contrast
    if !negative_rows.is_empty() {
        let mut high_by_prompt: HashMap<String, (&Value, String, String, i64)> = HashMap::new();
        for (sft_rec, _row) in sft_records_with_rows {
            let msgs = sft_rec
                .get("messages")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let q_score = sft_rec
                .get("metadata")
                .and_then(|m| m.get("labels"))
                .and_then(|l| l.get("quality_score"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            if q_score < 4 {
                continue;
            }
            let uprompt = extract_primary_user_prompt(msgs, 12000).to_lowercase();
            let norm_key = take_chars(WS_COLLAPSE_RE.replace_all(&uprompt, " ").trim(), 240);
            if char_len(&norm_key) < 20 {
                continue;
            }
            let Some(first_asst) = msgs
                .iter()
                .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
            else {
                continue;
            };
            let c_str = render_assistant_step(first_asst);
            let sys_s = system_text_from_msgs(msgs);
            let replace = !c_str.is_empty()
                && high_by_prompt
                    .get(&norm_key)
                    .map(|p| q_score > p.3)
                    .unwrap_or(true);
            if replace {
                high_by_prompt.insert(norm_key, (sft_rec, sys_s, c_str, q_score));
            }
        }

        let mut neg_cfg = config.clone();
        neg_cfg.emit_loss_mask = false;
        neg_cfg.tool_args_format = "json_string".to_string();

        for neg_row in negative_rows {
            if config.exclude_infra_errors
                && (neg_row
                    .get("is_infra_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    || classify_infra_error(
                        "",
                        neg_row.get("rejected_reason").and_then(|v| v.as_str()),
                    )
                    .is_some())
            {
                inc_stat(&mut stats, "preference_infra_errors_skipped", 1);
                continue;
            }
            let neg_score = neg_row
                .get("effective_score")
                .and_then(|v| v.as_i64())
                .or_else(|| neg_row.get("heuristic_score").and_then(|v| v.as_i64()))
                .unwrap_or(3);
            if neg_score > 2 {
                continue;
            }
            let (Some(neg_sft), _) = prepare_portable_record(neg_row, &neg_cfg, None) else {
                continue;
            };
            let n_msgs = neg_sft
                .get("messages")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if config.exclude_infra_errors {
                let neg_has_infra_tool_err = n_msgs.iter().any(|m| {
                    m.get("role").and_then(|v| v.as_str()) == Some("tool")
                        && classify_infra_error(
                            m.get("content").and_then(|v| v.as_str()).unwrap_or(""),
                            None,
                        )
                        .is_some()
                });
                if neg_has_infra_tool_err {
                    inc_stat(&mut stats, "preference_infra_errors_skipped", 1);
                    continue;
                }
            }
            let n_prompt = extract_primary_user_prompt(n_msgs, 12000);
            let norm_key = take_chars(
                WS_COLLAPSE_RE.replace_all(&n_prompt.to_lowercase(), " ").trim(),
                240,
            );
            let Some((pos_rec, sys_s, chosen_s, pos_score)) = high_by_prompt.get(&norm_key) else {
                continue;
            };
            let Some(neg_asst) = n_msgs
                .iter()
                .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
            else {
                continue;
            };
            let rej_s = render_assistant_step(neg_asst);
            if rej_s.is_empty() || rej_s == *chosen_s {
                continue;
            }
            let sig = sha256_hex(&format!(
                "{norm_key}|{}|{}",
                take_chars(chosen_s, 300),
                take_chars(&rej_s, 300)
            ));
            if !seen_pair_hashes.insert(sig) {
                continue;
            }
            let p_meta = pos_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
            let pref_score =
                ((((pos_score - neg_score) as f64 / 4.0).clamp(0.5, 1.0)) * 100.0).round() / 100.0;
            let payload_tokens = 16
                + 56
                + estimate_text_bpe_tokens(sys_s)
                + estimate_text_bpe_tokens(&n_prompt)
                + estimate_text_bpe_tokens(chosen_s)
                + estimate_text_bpe_tokens(&rej_s);
            let pair_rec = json!({
                "system": sys_s,
                "prompt": n_prompt,
                "chosen": chosen_s,
                "rejected": rej_s,
                "preference_score": pref_score,
                "metadata": {
                    "conversation_id": p_meta.get("conversation_id").cloned().unwrap_or(Value::Null),
                    "dataset_format": "preference",
                    "pair_source": "retried_prompt_contrast",
                    "agent": p_meta.get("agent").cloned().unwrap_or(Value::Null),
                    "project": p_meta.get("project").cloned().unwrap_or(Value::Null),
                    "model": p_meta.get("model").cloned().unwrap_or(Value::Null),
                    "has_verification": p_meta.get("has_verification").cloned().unwrap_or(Value::Null),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": p_meta.get("labels").cloned().unwrap_or_else(|| json!({})),
                }
            });
            if skip_leak_check
                || verify_zero_leaks(&to_py_json_string(&pair_rec), host_user.as_deref()).is_empty()
            {
                inc_stat(&mut stats, "preference_retried_prompt_pairs", 1);
                pairs.push(pair_rec);
            }
        }
    }

    (pairs, rejected_log)
}

pub fn extract_kto_records(
    sft_records_with_rows: &[(Value, Value)],
    negative_rows: &[Value],
    config: &ExportConfig,
    mut stats: Option<&mut BTreeMap<String, usize>>,
    skip_leak_check: bool,
) -> (Vec<Value>, Vec<Value>) {
    let mut out: Vec<Value> = Vec::new();
    let mut rejected_log: Vec<Value> = Vec::new();
    let mut seen_sigs: HashSet<String> = HashSet::new();
    let context_char_cap = ((config.student_context as f64 * 0.5) as usize).clamp(4000, 24000);
    let host_user = config.resolved_host_user();

    #[allow(clippy::too_many_arguments)]
    let mut emit = |sys_s: &str,
                    user_s: &str,
                    comp_s: &str,
                    label: bool,
                    meta_base: &Value,
                    source_tag: &str,
                    row_id: &Value,
                    stats_ref: &mut Option<&mut BTreeMap<String, usize>>| {
        if char_len(user_s) < 8 || char_len(comp_s) < 4 {
            return;
        }
        let sig = sha256_hex(&format!(
            "{label}|{}|{}",
            take_chars(user_s, 300),
            take_chars(comp_s, 300)
        ));
        if !seen_sigs.insert(sig) {
            return;
        }
        let u_cap = take_chars(user_s, context_char_cap);
        let c_cap = take_chars(comp_s, context_char_cap);
        let ptoks = 16
            + 42
            + estimate_text_bpe_tokens(sys_s)
            + estimate_text_bpe_tokens(&u_cap)
            + estimate_text_bpe_tokens(&c_cap);
        let rec = json!({
            "prompt": [
                {"role": "system", "content": sys_s},
                {"role": "user", "content": u_cap},
            ],
            "completion": [
                {"role": "assistant", "content": c_cap},
            ],
            "label": label,
            "metadata": {
                "conversation_id": meta_base.get("conversation_id").cloned().unwrap_or(Value::Null),
                "dataset_format": "kto",
                "kto_source": source_tag,
                "agent": meta_base.get("agent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "project": meta_base.get("project").and_then(|v| v.as_str()).unwrap_or(""),
                "model": meta_base.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("unknown"),
                "has_verification": meta_base.get("has_verification").and_then(|v| v.as_bool()).unwrap_or(false),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels").cloned().unwrap_or_else(|| json!({})),
            }
        });
        if !skip_leak_check {
            let leaks = verify_zero_leaks(&to_py_json_string(&rec), host_user.as_deref());
            if !leaks.is_empty() {
                let errs: Vec<Value> = leaks
                    .into_iter()
                    .map(|lk| Value::String(format!("privacy_leak:{lk}")))
                    .collect();
                rejected_log.push(json!({"id": row_id, "errors": errs}));
                return;
            }
        }
        inc_stat(stats_ref, if label { "kto_positive" } else { "kto_negative" }, 1);
        out.push(rec);
    };

    for (sft_rec, row) in sft_records_with_rows {
        let msgs = sft_rec
            .get("messages")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let meta_base = sft_rec.get("metadata").cloned().unwrap_or_else(|| json!({}));
        let outcomes = extract_outcomes_from_meta(&meta_base);
        let q_score = meta_base
            .get("labels")
            .and_then(|l| l.get("quality_score"))
            .and_then(|v| v.as_i64())
            .unwrap_or(4);
        let sys_s = system_text_from_msgs(msgs);
        let user_s = extract_primary_user_prompt(msgs, context_char_cap);
        let row_id = row.get("id").cloned().unwrap_or(Value::Null);

        if let Some(final_asst) = msgs
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        {
            if q_score >= 3 {
                emit(
                    &sys_s,
                    &user_s,
                    &render_assistant_step(final_asst),
                    true,
                    &meta_base,
                    "positive_session",
                    &row_id,
                    &mut stats,
                );
            }
        }

        let mut tool_content_by_id: HashMap<String, String> = HashMap::new();
        for m in msgs {
            if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
                if let Some(cid) = m
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    tool_content_by_id.insert(
                        cid.to_string(),
                        m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    );
                }
            }
        }
        for (idx, m) in msgs.iter().enumerate() {
            if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
                continue;
            }
            let Some(tcs) = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
            else {
                continue;
            };
            let failed = tcs.iter().any(|tc| {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let out_s = tool_content_by_id
                    .get(cid)
                    .map(String::as_str)
                    .unwrap_or("");
                is_tool_call_failed(tname, cid, &outcomes, out_s)
            });
            if failed {
                let mut obs_ctx: Vec<String> = Vec::new();
                if !user_s.is_empty() {
                    obs_ctx.push(user_s.clone());
                }
                let lo = idx.saturating_sub(3).max(1);
                for pm in &msgs[lo..idx] {
                    if pm.get("role").and_then(|v| v.as_str()) == Some("tool") {
                        let c = pm.get("content").and_then(|v| v.as_str()).unwrap_or("");
                        obs_ctx.push(format!("[Observation]\n{}", take_chars(c, 1000)));
                    }
                }
                let joined_ctx = obs_ctx.join("\n\n");
                emit(
                    &sys_s,
                    &joined_ctx,
                    &render_assistant_step(m),
                    false,
                    &meta_base,
                    "failed_step",
                    &row_id,
                    &mut stats,
                );
            }
        }
    }

    let mut neg_cfg = config.clone();
    neg_cfg.emit_loss_mask = false;
    neg_cfg.tool_args_format = "json_string".to_string();

    for neg_row in negative_rows {
        let neg_score = neg_row
            .get("effective_score")
            .and_then(|v| v.as_i64())
            .or_else(|| neg_row.get("heuristic_score").and_then(|v| v.as_i64()))
            .unwrap_or(3);
        if neg_score > 2 {
            continue;
        }
        let (Some(neg_sft), _) = prepare_portable_record(neg_row, &neg_cfg, None) else {
            continue;
        };
        let n_msgs = neg_sft
            .get("messages")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let n_meta = neg_sft.get("metadata").cloned().unwrap_or_else(|| json!({}));
        let sys_s = system_text_from_msgs(n_msgs);
        let user_s = extract_primary_user_prompt(n_msgs, context_char_cap);
        let neg_id = neg_row.get("id").cloned().unwrap_or(Value::Null);
        if let Some(neg_asst) = n_msgs
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        {
            emit(
                &sys_s,
                &user_s,
                &render_assistant_step(neg_asst),
                false,
                &n_meta,
                "negative_session",
                &neg_id,
                &mut stats,
            );
        }
    }

    (out, rejected_log)
}

pub fn build_verl_record(
    sft_rec: &Value,
    session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let outcomes = extract_outcomes_from_meta(&Value::Object(meta.clone()));
    let sys_str = system_text_from_msgs(msgs);
    let prompt_str = extract_primary_user_prompt(msgs, 12000);
    let answer_str = extract_final_reference_answer(msgs, 12000);
    if char_len(&prompt_str) < 10 || char_len(&answer_str) < 4 {
        return (None, vec!["missing_verl_prompt_or_ground_truth".to_string()]);
    }
    let verif_cmds = extract_verification_commands(msgs, &outcomes);
    let task_type = session_row
        .get("task_type")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            session_row
                .get("judge")
                .and_then(|j| j.get("task_type"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("coding");
    let agent = meta
        .get("agent")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("agent")
        .to_string();
    let project = meta
        .get("project")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let has_verif = meta
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let payload_tokens = 16
        + 42
        + estimate_text_bpe_tokens(&sys_str)
        + estimate_text_bpe_tokens(&prompt_str)
        + estimate_text_bpe_tokens(&answer_str);
    meta.insert(
        "dataset_format".to_string(),
        Value::String("verl".to_string()),
    );
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}),
    );

    let out = json!({
        "data_source": format!("agent_trace_collector/{agent}"),
        "prompt": [
            {"role": "system", "content": sys_str},
            {"role": "user", "content": prompt_str},
        ],
        "tools": sft_rec.get("tools").cloned().unwrap_or_else(|| json!([])),
        "ability": "code",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer_str,
        },
        "extra_info": {
            "split": "train",
            "index": 0,
            "project": project,
            "task_type": task_type,
            "has_verification": has_verif,
            "verification_commands": verif_cmds,
        },
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

pub fn build_llama_factory_record(
    sft_rec: &Value,
    _session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let sys_str = system_text_from_msgs(msgs);
    let mut tool_map: HashMap<String, String> = HashMap::new();
    for m in msgs {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                tool_map.insert(
                    cid.to_string(),
                    m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                );
            }
        }
    }

    let mut conversations: Vec<(String, String)> = Vec::new();
    let is_even = |r: &str| matches!(r, "human" | "observation");
    let is_odd = |r: &str| matches!(r, "gpt" | "function_call");
    let last_msg_idx = msgs.len().saturating_sub(1);

    for (msg_idx, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" || role == "tool" {
            continue;
        }
        if role == "user" {
            let txt = m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
            if txt.is_empty() {
                continue;
            }
            if conversations.is_empty() || is_odd(&conversations.last().unwrap().0) {
                conversations.push(("human".to_string(), txt.to_string()));
            } else if let Some(last) = conversations.last_mut() {
                last.1 = format!("{}\n\n{txt}", last.1);
            }
        } else if role == "assistant" {
            let mut txt = m
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let rc = m
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if !rc.is_empty() && !txt.starts_with("<think>") {
                txt = format!("<think>\n{rc}\n</think>\n{txt}").trim().to_string();
            }
            let tcs = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty());
            if conversations.is_empty() {
                continue;
            }

            if let Some(tcs_arr) = tcs {
                if !txt.is_empty() {
                    let prev_role = conversations.last().unwrap().0.as_str();
                    if is_even(prev_role) {
                        conversations.push(("gpt".to_string(), txt));
                    } else if prev_role == "gpt" {
                        let last = conversations.last_mut().unwrap();
                        last.1 = format!("{}\n\n{txt}", last.1);
                    } else {
                        conversations.push((
                            "observation".to_string(),
                            "[Proceeding to response]".to_string(),
                        ));
                        conversations.push(("gpt".to_string(), txt));
                    }
                }
                let is_last_msg = msg_idx == last_msg_idx;
                for tc in tcs_arr {
                    let fn_obj = tc.get("function");
                    let name = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    if name.is_empty() || (!tool_map.contains_key(cid) && !is_last_msg) {
                        continue;
                    }
                    let args_obj: Value = match fn_obj.and_then(|f| f.get("arguments")) {
                        Some(Value::Object(o)) => Value::Object(o.clone()),
                        Some(Value::String(s)) => {
                            serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                        }
                        _ => json!({}),
                    };
                    let fc_json =
                        to_py_json_string(&json!({"name": name, "arguments": args_obj}));
                    if is_odd(&conversations.last().unwrap().0) {
                        conversations.push((
                            "observation".to_string(),
                            "[Proceeding to tool execution]".to_string(),
                        ));
                    }
                    conversations.push(("function_call".to_string(), fc_json));
                    if let Some(obs) = tool_map.get(cid) {
                        conversations.push(("observation".to_string(), obs.clone()));
                    }
                }
            } else if !txt.is_empty() {
                let prev_role = conversations.last().unwrap().0.as_str();
                if is_even(prev_role) {
                    conversations.push(("gpt".to_string(), txt));
                } else if prev_role == "gpt" {
                    let last = conversations.last_mut().unwrap();
                    last.1 = format!("{}\n\n{txt}", last.1);
                }
            }
        }
    }

    while conversations.last().is_some_and(|(r, _)| is_even(r)) {
        conversations.pop();
    }
    if conversations.len() < 2 || conversations[0].0 != "human" {
        return (None, vec!["insufficient_llama_factory_turns".to_string()]);
    }

    let lf_tools: Vec<Value> = sft_rec
        .get("tools")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("function").filter(|f| f.is_object()).cloned())
        .collect();
    let tools_str = to_py_json_string(&Value::Array(lf_tools.clone()));

    let mut lf_payload_tokens = if !lf_tools.is_empty() {
        220 + estimate_text_bpe_tokens(&tools_str)
    } else {
        16
    };
    lf_payload_tokens += 14 + estimate_text_bpe_tokens(&sys_str);
    let conv_json: Vec<Value> = conversations
        .into_iter()
        .map(|(from, value)| {
            lf_payload_tokens += 14 + estimate_text_bpe_tokens(&value);
            json!({"from": from, "value": value})
        })
        .collect();

    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    meta.insert(
        "dataset_format".to_string(),
        Value::String("llama_factory".to_string()),
    );
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": lf_payload_tokens, "tool_tokens": 0}),
    );

    let out = json!({
        "system": sys_str,
        "tools": tools_str,
        "conversations": conv_json,
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

pub fn build_prm_record(
    sft_rec: &Value,
    _session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let outcomes = extract_outcomes_from_meta(&Value::Object(meta.clone()));
    let q_score = meta
        .get("labels")
        .and_then(|l| l.get("quality_score"))
        .and_then(|v| v.as_i64())
        .unwrap_or(3);
    let has_verif = meta
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let sys_str = system_text_from_msgs(msgs);
    let user_str = extract_primary_user_prompt(msgs, 12000);
    if char_len(&user_str) < 10 {
        return (None, vec!["missing_prm_prompt".to_string()]);
    }

    let mut tool_content_by_id: HashMap<String, String> = HashMap::new();
    for m in msgs {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            if let Some(cid) = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                tool_content_by_id.insert(
                    cid.to_string(),
                    m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                );
            }
        }
    }

    let mut completions: Vec<String> = Vec::new();
    let mut labels: Vec<bool> = Vec::new();
    for m in msgs {
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let step_txt = take_chars(&render_assistant_step(m), 4000);
        if step_txt.is_empty() {
            continue;
        }
        let step_ok = if let Some(tcs) = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
        {
            let step_errored = tcs.iter().any(|tc| {
                let tname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let out_s = tool_content_by_id
                    .get(cid)
                    .map(String::as_str)
                    .unwrap_or("");
                is_tool_call_failed(tname, cid, &outcomes, out_s)
            });
            !step_errored && (q_score >= 3 || has_verif)
        } else {
            q_score >= 4 || (q_score == 3 && has_verif)
        };
        completions.push(step_txt);
        labels.push(step_ok);
    }

    if completions.is_empty() {
        return (None, vec!["no_assistant_steps_for_prm".to_string()]);
    }

    let prompt_full = format!("{sys_str}\n\n{user_str}");
    let ptoks = 16
        + 14 * (1 + completions.len())
        + estimate_text_bpe_tokens(&prompt_full)
        + completions
            .iter()
            .map(|c| estimate_text_bpe_tokens(c))
            .sum::<usize>();
    let pos_steps = labels.iter().filter(|&&b| b).count();
    let neg_steps = labels.len() - pos_steps;
    meta.insert(
        "dataset_format".to_string(),
        Value::String("prm".to_string()),
    );
    meta.insert("step_count".to_string(), json!(completions.len()));
    meta.insert("positive_steps".to_string(), json!(pos_steps));
    meta.insert("negative_steps".to_string(), json!(neg_steps));
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0}),
    );

    let out = json!({
        "prompt": prompt_full,
        "completions": completions,
        "labels": labels,
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

pub fn build_nemo_steerlm_record(
    sft_rec: &Value,
    session_row: &Value,
    skip_leak_check: bool,
    host_user: Option<&str>,
) -> (Option<Value>, Vec<String>) {
    let msgs = sft_rec
        .get("messages")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut meta = sft_rec
        .get("metadata")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let q_score = meta
        .get("labels")
        .and_then(|l| l.get("quality_score"))
        .and_then(|v| v.as_i64())
        .unwrap_or(3)
        .clamp(1, 5);
    let has_verif = meta
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let err_cnt = meta
        .get("tool_error_count")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let judge_obj = session_row.get("judge").and_then(|v| v.as_object());
    let diff_raw = session_row
        .get("difficulty")
        .and_then(|v| v.as_str())
        .or_else(|| judge_obj.and_then(|j| j.get("difficulty")).and_then(|v| v.as_str()))
        .unwrap_or("medium")
        .to_lowercase();
    let complexity = match diff_raw.as_str() {
        "easy" => 2,
        "hard" => 4,
        _ => 3,
    };
    let correctness = if has_verif {
        5
    } else if q_score >= 4 {
        4
    } else {
        (q_score - 1).max(1)
    };
    let mut cleanliness = (5 - err_cnt.min(5)).max(0);
    let mut helpfulness = q_score;

    let tool_eff = judge_obj
        .and_then(|j| j.get("tool_efficiency"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if tool_eff == "low" {
        cleanliness = cleanliness.min(2);
    } else if tool_eff == "medium" {
        cleanliness = cleanliness.min(4);
    }

    let user_frust = judge_obj
        .and_then(|j| j.get("user_frustration"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if user_frust == "unresolved" {
        helpfulness = (helpfulness - 2).clamp(1, 2);
    } else if user_frust == "resolved" {
        helpfulness = (helpfulness - 1).max(1);
    }

    let attr_label = format!(
        "quality:{q_score},helpfulness:{helpfulness},correctness:{correctness},complexity:{complexity},tool_cleanliness:{cleanliness}"
    );
    let sys_str = system_text_from_msgs(msgs);
    let mut conversations: Vec<Map<String, Value>> = Vec::new();

    for m in msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "system" => continue,
            "user" => {
                let txt = m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
                if txt.is_empty() {
                    continue;
                }
                if conversations
                    .last()
                    .and_then(|c| c.get("from"))
                    .and_then(|v| v.as_str())
                    == Some("User")
                {
                    let last = conversations.last_mut().unwrap();
                    let prev = last.get("value").and_then(|v| v.as_str()).unwrap_or("");
                    last.insert("value".to_string(), Value::String(format!("{prev}\n\n{txt}")));
                } else {
                    let mut entry = Map::new();
                    entry.insert("from".to_string(), Value::String("User".to_string()));
                    entry.insert("value".to_string(), Value::String(txt.to_string()));
                    conversations.push(entry);
                }
            }
            "tool" => {
                let obs = format!(
                    "[Tool Result]\n{}",
                    m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim()
                );
                if conversations
                    .last()
                    .and_then(|c| c.get("from"))
                    .and_then(|v| v.as_str())
                    == Some("User")
                {
                    let last = conversations.last_mut().unwrap();
                    let prev = last.get("value").and_then(|v| v.as_str()).unwrap_or("");
                    last.insert("value".to_string(), Value::String(format!("{prev}\n\n{obs}")));
                } else {
                    let mut entry = Map::new();
                    entry.insert("from".to_string(), Value::String("User".to_string()));
                    entry.insert("value".to_string(), Value::String(obs));
                    conversations.push(entry);
                }
            }
            "assistant" => {
                let step_txt = render_assistant_step(m);
                if step_txt.is_empty() || conversations.is_empty() {
                    continue;
                }
                if conversations
                    .last()
                    .and_then(|c| c.get("from"))
                    .and_then(|v| v.as_str())
                    == Some("Assistant")
                {
                    let last = conversations.last_mut().unwrap();
                    let prev = last.get("value").and_then(|v| v.as_str()).unwrap_or("");
                    last.insert(
                        "value".to_string(),
                        Value::String(format!("{prev}\n\n{step_txt}")),
                    );
                } else {
                    let mut entry = Map::new();
                    entry.insert("from".to_string(), Value::String("Assistant".to_string()));
                    entry.insert("value".to_string(), Value::String(step_txt));
                    entry.insert("label".to_string(), Value::String(attr_label.clone()));
                    conversations.push(entry);
                }
            }
            _ => {}
        }
    }

    while conversations
        .last()
        .and_then(|c| c.get("from"))
        .and_then(|v| v.as_str())
        != Some("Assistant")
    {
        if conversations.pop().is_none() {
            break;
        }
    }
    if conversations.len() < 2 {
        return (None, vec!["insufficient_nemo_turns".to_string()]);
    }

    let nm_tokens = 16
        + 14
        + estimate_text_bpe_tokens(&sys_str)
        + conversations
            .iter()
            .map(|t| {
                14 + estimate_text_bpe_tokens(
                    t.get("value").and_then(|v| v.as_str()).unwrap_or(""),
                )
            })
            .sum::<usize>();
    meta.insert(
        "dataset_format".to_string(),
        Value::String("nemo_steerlm".to_string()),
    );
    meta.insert(
        "steerlm_attributes".to_string(),
        Value::String(attr_label),
    );
    meta.insert(
        "token_estimate".to_string(),
        json!({"method": "bpe_calibrated_v2", "payload_tokens": nm_tokens, "tool_tokens": 0}),
    );

    let out = json!({
        "system": sys_str,
        "mask": "User",
        "type": "VALUE_TO_TEXT",
        "conversations": conversations.into_iter().map(Value::Object).collect::<Vec<_>>(),
        "metadata": Value::Object(meta),
    });
    if !skip_leak_check {
        let leaks = verify_zero_leaks(&to_py_json_string(&out), host_user);
        if !leaks.is_empty() {
            return (
                None,
                leaks.into_iter().map(|lk| format!("privacy_leak:{lk}")).collect(),
            );
        }
    }
    (Some(out), Vec::new())
}

// ---------------------------------------------------------------------------
// Deduplication, Session Capping & Train/Valid/Test Splits
// ---------------------------------------------------------------------------
fn turn_fingerprint_seq(record: &Value) -> Vec<String> {
    let mut digests: Vec<String> = Vec::new();
    let Some(msgs) = record.get("messages").and_then(|v| v.as_array()) else {
        return digests;
    };
    for m in msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" {
            continue;
        }
        let tcs: Vec<String> = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .map(|tc| {
                let fn_obj = tc.get("function");
                let name = fn_obj
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let args = match fn_obj.and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) => take_chars(s, 160),
                    Some(other) => take_chars(&to_py_json_string(other), 160),
                    None => String::new(),
                };
                format!("{name}:{args}")
            })
            .collect();
        let content_prefix = take_chars(
            m.get("content").and_then(|v| v.as_str()).unwrap_or("").trim(),
            300,
        );
        let raw_sig = format!("{role}|{content_prefix}|{}", tcs.join(","));
        digests.push(take_chars(&sha256_hex(&raw_sig), 16));
    }
    digests
}

pub fn deduplicate_prefix_records(
    records: &[Value],
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<usize> {
    if records.len() <= 1 {
        return (0..records.len()).collect();
    }
    let mut indexed: Vec<(usize, i64, Vec<String>)> = records
        .iter()
        .enumerate()
        .map(|(idx, rec)| {
            let q = rec
                .get("metadata")
                .and_then(|m| m.get("labels"))
                .and_then(|l| l.get("quality_score"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            (idx, q, turn_fingerprint_seq(rec))
        })
        .collect();

    indexed.sort_by(|a, b| {
        b.2.len()
            .cmp(&a.2.len())
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut seen_prefixes: HashSet<Vec<String>> = HashSet::new();
    let mut kept_indices: Vec<usize> = Vec::new();
    for (orig_idx, _q, seq) in indexed {
        if seq.len() >= 2 && seen_prefixes.contains(&seq) {
            inc_stat(&mut stats, "prefix_duplicates_dropped", 1);
            continue;
        }
        kept_indices.push(orig_idx);
        for k in 2..=seq.len() {
            seen_prefixes.insert(seq[..k].to_vec());
        }
    }
    kept_indices.sort_unstable();
    kept_indices
}

fn record_prompt_text_for_dedup(rec: &Value) -> String {
    if let Some(msgs) = rec
        .get("messages")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
    {
        return extract_primary_user_prompt(msgs, 500);
    }
    if let Some(p) = rec.get("prompt") {
        if let Some(s) = p.as_str() {
            return take_chars(s, 500);
        }
        if let Some(arr) = p.as_array() {
            for m in arr.iter().rev() {
                if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                    return take_chars(m.get("content").and_then(|v| v.as_str()).unwrap_or(""), 500);
                }
            }
        }
    }
    if let Some(inp) = rec
        .get("responses_create_params")
        .and_then(|r| r.get("input"))
        .and_then(|v| v.as_array())
    {
        for item in inp.iter().rev() {
            if item.get("role").and_then(|v| v.as_str()) == Some("user") {
                return take_chars(
                    item.get("content").and_then(|v| v.as_str()).unwrap_or(""),
                    500,
                );
            }
        }
    }
    String::new()
}

fn char_5grams(norm: &str) -> HashSet<String> {
    let chars: Vec<char> = norm.chars().collect();
    let mut out = HashSet::new();
    if chars.len() < 5 {
        if !chars.is_empty() {
            out.insert(norm.to_string());
        }
        return out;
    }
    for w in chars.windows(5) {
        out.insert(w.iter().collect());
    }
    out
}

pub fn deduplicate_near_duplicate_records(
    records: &[Value],
    threshold: f64,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<usize> {
    if records.len() <= 1 {
        return (0..records.len()).collect();
    }
    let mut ranked: Vec<(usize, i64, usize)> = records
        .iter()
        .enumerate()
        .map(|(idx, rec)| {
            let q = rec
                .get("metadata")
                .and_then(|m| m.get("labels"))
                .and_then(|l| l.get("quality_score"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let mc = rec
                .get("metadata")
                .and_then(|m| m.get("message_count"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            (idx, q, mc)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut kept_indices: Vec<usize> = Vec::new();
    let mut buckets: HashMap<usize, Vec<(String, HashSet<String>)>> = HashMap::new();

    for (orig_idx, _q, _mc) in ranked {
        let txt = record_prompt_text_for_dedup(&records[orig_idx]);
        let norm = take_chars(
            WS_COLLAPSE_RE.replace_all(&txt.to_lowercase(), " ").trim(),
            400,
        );
        if char_len(&norm) < 30 {
            kept_indices.push(orig_idx);
            continue;
        }
        let grams = char_5grams(&norm);
        let g_len = grams.len();
        if g_len == 0 {
            kept_indices.push(orig_idx);
            continue;
        }
        let band = g_len / 16;
        let mut is_dup = false;
        let lo_band = band.saturating_sub(1);
        for b in lo_band..=(band + 1) {
            if let Some(entries) = buckets.get(&b) {
                for (prev_norm, prev_grams) in entries {
                    if &norm == prev_norm {
                        is_dup = true;
                        break;
                    }
                    let p_len = prev_grams.len();
                    let min_l = g_len.min(p_len) as f64;
                    let max_l = g_len.max(p_len) as f64;
                    if max_l == 0.0 || (min_l / max_l) < threshold {
                        continue;
                    }
                    let inter = grams.intersection(prev_grams).count();
                    let union = g_len + p_len - inter;
                    if union > 0 && (inter as f64 / union as f64) >= threshold {
                        is_dup = true;
                        break;
                    }
                }
            }
            if is_dup {
                break;
            }
        }
        if is_dup {
            inc_stat(&mut stats, "near_duplicates_dropped", 1);
            continue;
        }
        kept_indices.push(orig_idx);
        buckets.entry(band).or_default().push((norm, grams));
    }

    kept_indices.sort_unstable();
    kept_indices
}

fn rec_meta(rec: &Value) -> Option<&Map<String, Value>> {
    rec.get("metadata")
        .and_then(|v| v.as_object())
        .or_else(|| rec.get("extra").and_then(|v| v.as_object()))
}

pub fn cap_rows_per_session(
    records: Vec<Value>,
    max_rows_per_session: usize,
    mut stats: Option<&mut BTreeMap<String, usize>>,
) -> Vec<Value> {
    if max_rows_per_session == 0 || records.len() <= max_rows_per_session {
        return records;
    }
    let mut by_session: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, rec) in records.iter().enumerate() {
        let meta = rec_meta(rec);
        let vm = rec.get("verifier_metadata").and_then(|v| v.as_object());
        let sid = meta
            .and_then(|m| m.get("parent_conversation_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                meta.and_then(|m| m.get("conversation_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                vm.and_then(|v| v.get("session_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                rec.get("session_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("idx_{idx}"));
        by_session.entry(sid).or_default().push(idx);
    }

    let mut keep_indices: HashSet<usize> = HashSet::new();
    for idxs in by_session.values() {
        if idxs.len() <= max_rows_per_session {
            keep_indices.extend(idxs.iter().copied());
        } else if max_rows_per_session == 1 {
            keep_indices.insert(idxs[idxs.len() / 2]);
            inc_stat(&mut stats, "session_cap_rows_dropped", idxs.len() - 1);
        } else {
            let step = (idxs.len() - 1) as f64 / (max_rows_per_session - 1) as f64;
            let mut picked: HashSet<usize> = HashSet::new();
            for i in 0..max_rows_per_session {
                let pos = ((i as f64 * step).round() as usize).min(idxs.len() - 1);
                picked.insert(idxs[pos]);
            }
            let dropped = idxs.len().saturating_sub(picked.len());
            keep_indices.extend(picked);
            inc_stat(&mut stats, "session_cap_rows_dropped", dropped);
        }
    }

    records
        .into_iter()
        .enumerate()
        .filter_map(|(idx, rec)| keep_indices.contains(&idx).then_some(rec))
        .collect()
}

fn is_generic_project_label(proj: &str) -> bool {
    matches!(proj, "" | "unknown" | "workspace" | "home" | "src")
}

fn record_conv_id(rec: &Value, fallback_idx: usize) -> String {
    let meta = rec_meta(rec);
    meta.and_then(|m| m.get("parent_conversation_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            meta.and_then(|m| m.get("conversation_id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            rec.get("session_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("idx_{fallback_idx}"))
}

fn record_project_lower(rec: &Value) -> String {
    rec_meta(rec)
        .and_then(|m| m.get("project"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_lowercase()
}

fn deterministic_hash_split(
    records: &[Value],
    valid_ratio: f64,
    test_ratio: f64,
    seed: u64,
) -> (Vec<Value>, Vec<Value>, Vec<Value>, String) {
    let mut train_out: Vec<Value> = Vec::new();
    let mut valid_out: Vec<Value> = Vec::new();
    let mut test_out: Vec<Value> = Vec::new();

    for (idx, rec) in records.iter().enumerate() {
        let proj = record_project_lower(rec);
        let cid = record_conv_id(rec, idx);
        let bucket_key = if is_generic_project_label(&proj) {
            format!("conv:{cid}")
        } else {
            format!("proj:{proj}")
        };
        let digest = Sha256::digest(format!("{seed}:{bucket_key}").as_bytes());
        let h_int: u64 = ((digest[0] as u64) << 40)
            | ((digest[1] as u64) << 32)
            | ((digest[2] as u64) << 24)
            | ((digest[3] as u64) << 16)
            | ((digest[4] as u64) << 8)
            | (digest[5] as u64);
        let u = (h_int as f64) / ((1u64 << 48) as f64);
        if valid_ratio > 0.0 && u < valid_ratio {
            valid_out.push(rec.clone());
        } else if test_ratio > 0.0 && u < (valid_ratio + test_ratio) {
            test_out.push(rec.clone());
        } else {
            train_out.push(rec.clone());
        }
    }

    if train_out.is_empty() && (!valid_out.is_empty() || !test_out.is_empty()) {
        return (records.to_vec(), Vec::new(), Vec::new(), "none".to_string());
    }
    (
        train_out,
        valid_out,
        test_out,
        "deterministic_hash".to_string(),
    )
}

pub fn split_train_valid(
    records: &[Value],
    valid_ratio: f64,
    seed: u64,
    split_strategy: &str,
) -> (Vec<Value>, Vec<Value>, String) {
    let total = records.len();
    if total <= 1 || valid_ratio <= 0.0 {
        return (records.to_vec(), Vec::new(), "none".to_string());
    }
    let mut rng = SeededRng::new(seed);
    let target_valid = ((total as f64 * valid_ratio).round() as usize)
        .min(total - 1)
        .max(1);

    if split_strategy == "repo_grouped" {
        let mut bucket_order: Vec<String> = Vec::new();
        let mut buckets: HashMap<String, Vec<Value>> = HashMap::new();
        for (idx, rec) in records.iter().enumerate() {
            let proj = record_project_lower(rec);
            let parent_cid = record_conv_id(rec, idx);
            let key = if is_generic_project_label(&proj) {
                format!("__conv_{parent_cid}")
            } else {
                format!("proj:{proj}")
            };
            if !buckets.contains_key(&key) {
                bucket_order.push(key.clone());
            }
            buckets.entry(key).or_default().push(rec.clone());
        }

        let named_project_count = bucket_order
            .iter()
            .filter(|k| k.starts_with("proj:"))
            .count();
        if bucket_order.len() >= 2 && named_project_count >= 2 {
            let mut keys = bucket_order;
            rng.shuffle(&mut keys);
            let max_valid = (target_valid + 1)
                .max(((total as f64) * (valid_ratio * 2.2).max(0.25)).round() as usize)
                .min(total - 1)
                .max(1);
            let mut valid_keys: HashSet<String> = HashSet::new();
            let mut valid_count = 0usize;
            let ordered_keys: Vec<String> = keys
                .iter()
                .filter(|k| k.starts_with("proj:"))
                .chain(keys.iter().filter(|k| !k.starts_with("proj:")))
                .cloned()
                .collect();
            for k in &ordered_keys {
                let b_len = buckets[k].len();
                if valid_count + b_len <= max_valid && valid_count < target_valid {
                    valid_keys.insert(k.clone());
                    valid_count += b_len;
                }
                if valid_count >= target_valid {
                    break;
                }
            }
            if valid_count > 0 && valid_count < total {
                let mut valid_records: Vec<Value> = Vec::new();
                let mut train_records: Vec<Value> = Vec::new();
                for k in &keys {
                    if valid_keys.contains(k) {
                        valid_records.extend(buckets.remove(k).unwrap_or_default());
                    } else {
                        train_records.extend(buckets.remove(k).unwrap_or_default());
                    }
                }
                return (train_records, valid_records, "repo_grouped".to_string());
            }
        }
    }

    let mut c_keys: Vec<String> = Vec::new();
    let mut conv_buckets: HashMap<String, Vec<Value>> = HashMap::new();
    for (idx, rec) in records.iter().enumerate() {
        let cid = record_conv_id(rec, idx);
        if !conv_buckets.contains_key(&cid) {
            c_keys.push(cid.clone());
        }
        conv_buckets.entry(cid).or_default().push(rec.clone());
    }
    if c_keys.len() >= 2 {
        rng.shuffle(&mut c_keys);
        let mut valid_out: Vec<Value> = Vec::new();
        let mut train_out: Vec<Value> = Vec::new();
        for ck in &c_keys {
            let b = conv_buckets.remove(ck).unwrap_or_default();
            if valid_out.len() < target_valid && (valid_out.len() + b.len() < total) {
                valid_out.extend(b);
            } else {
                train_out.extend(b);
            }
        }
        if !valid_out.is_empty() && !train_out.is_empty() {
            return (train_out, valid_out, "random".to_string());
        }
    }

    let mut shuffled = records.to_vec();
    rng.shuffle(&mut shuffled);
    let valid_part = shuffled[..target_valid].to_vec();
    let train_part = shuffled[target_valid..].to_vec();
    (train_part, valid_part, "random".to_string())
}

fn assign_three_way_buckets(
    mut keys: Vec<String>,
    mut buckets: HashMap<String, Vec<Value>>,
    valid_ratio: f64,
    test_ratio: f64,
    rng: &mut SeededRng,
    prefer_named_projects: bool,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    rng.shuffle(&mut keys);
    let total: usize = buckets.values().map(Vec::len).sum();
    if keys.len() <= 1 || total <= 1 {
        let all = keys
            .into_iter()
            .flat_map(|k| buckets.remove(&k).unwrap_or_default())
            .collect();
        return (all, Vec::new(), Vec::new());
    }
    if keys.len() == 2 {
        let mut sorted = keys;
        sorted.sort_by(|a, b| buckets[b].len().cmp(&buckets[a].len()));
        let big = buckets.remove(&sorted[0]).unwrap_or_default();
        let small = buckets.remove(&sorted[1]).unwrap_or_default();
        if test_ratio > valid_ratio {
            return (big, Vec::new(), small);
        }
        return (big, small, Vec::new());
    }

    let mut target_valid = ((total as f64 * valid_ratio).round() as usize).max(1);
    let mut target_test = ((total as f64 * test_ratio).round() as usize).max(1);
    if target_valid + target_test >= total {
        target_valid = target_valid.min(((total - 1) / 2).max(1)).max(1);
        target_test = target_test.min(total - 1 - target_valid).max(1);
    }

    let max_valid = (target_valid + 1)
        .max(((total as f64) * (valid_ratio * 2.2).max(0.25)).round() as usize)
        .min(total.saturating_sub(2))
        .max(1);
    let max_test = (target_test + 1)
        .max(((total as f64) * (test_ratio * 2.2).max(0.25)).round() as usize)
        .min(total.saturating_sub(2))
        .max(1);

    let ordered_keys: Vec<String> = if prefer_named_projects {
        keys.iter()
            .filter(|k| k.starts_with("proj:"))
            .chain(keys.iter().filter(|k| !k.starts_with("proj:")))
            .cloned()
            .collect()
    } else {
        keys.clone()
    };

    let mut valid_keys: HashSet<String> = HashSet::new();
    let mut valid_count = 0usize;
    for k in &ordered_keys {
        if ordered_keys.len() - valid_keys.len() <= 2 {
            break;
        }
        let b_len = buckets[k].len();
        if valid_count < target_valid && (valid_count + b_len <= max_valid) {
            valid_keys.insert(k.clone());
            valid_count += b_len;
        }
        if valid_count >= target_valid {
            break;
        }
    }

    let mut test_keys: HashSet<String> = HashSet::new();
    let mut test_count = 0usize;
    for k in &ordered_keys {
        if valid_keys.contains(k) {
            continue;
        }
        if ordered_keys.len() - valid_keys.len() - test_keys.len() <= 1 {
            break;
        }
        let b_len = buckets[k].len();
        if test_count < target_test && (test_count + b_len <= max_test) {
            test_keys.insert(k.clone());
            test_count += b_len;
        }
        if test_count >= target_test {
            break;
        }
    }

    if valid_keys.is_empty() {
        let unused: Vec<&String> = ordered_keys
            .iter()
            .filter(|k| !test_keys.contains(*k))
            .collect();
        let min_keep = if test_keys.is_empty() { 2 } else { 1 };
        if unused.len() > min_keep {
            if let Some(pick) = unused.into_iter().min_by_key(|k| {
                let prio = if prefer_named_projects && k.starts_with("proj:") {
                    0
                } else {
                    1
                };
                (prio, buckets[*k].len())
            }) {
                valid_keys.insert(pick.clone());
            }
        }
    }

    if test_keys.is_empty() {
        let unused: Vec<&String> = ordered_keys
            .iter()
            .filter(|k| !valid_keys.contains(*k))
            .collect();
        if unused.len() > 1 {
            if let Some(pick) = unused.into_iter().min_by_key(|k| {
                let prio = if prefer_named_projects && k.starts_with("proj:") {
                    0
                } else {
                    1
                };
                (prio, buckets[*k].len())
            }) {
                test_keys.insert(pick.clone());
            }
        }
    }

    let mut train_out: Vec<Value> = Vec::new();
    let mut valid_out: Vec<Value> = Vec::new();
    let mut test_out: Vec<Value> = Vec::new();
    for k in &keys {
        let vals = buckets.remove(k).unwrap_or_default();
        if valid_keys.contains(k) {
            valid_out.extend(vals);
        } else if test_keys.contains(k) {
            test_out.extend(vals);
        } else {
            train_out.extend(vals);
        }
    }
    (train_out, valid_out, test_out)
}

pub fn split_train_valid_test(
    records: &[Value],
    valid_ratio: f64,
    test_ratio: f64,
    seed: u64,
    split_strategy: &str,
) -> (Vec<Value>, Vec<Value>, Vec<Value>, String) {
    let v_ratio = valid_ratio.clamp(0.0, 0.5);
    let t_ratio = test_ratio.clamp(0.0, 0.5);
    if split_strategy == "deterministic_hash" && (v_ratio > 0.0 || t_ratio > 0.0) {
        return deterministic_hash_split(records, v_ratio, t_ratio, seed);
    }
    if t_ratio <= 0.0 {
        let (tr, va, eff) = split_train_valid(records, v_ratio, seed, split_strategy);
        return (tr, va, Vec::new(), eff);
    }
    if records.len() <= 1 {
        return (records.to_vec(), Vec::new(), Vec::new(), "none".to_string());
    }
    if v_ratio <= 0.0 {
        let (tr, te, eff) = split_train_valid(records, t_ratio, seed, split_strategy);
        return (tr, Vec::new(), te, eff);
    }

    let mut rng = SeededRng::new(seed);
    if split_strategy == "repo_grouped" {
        let mut keys: Vec<String> = Vec::new();
        let mut buckets: HashMap<String, Vec<Value>> = HashMap::new();
        for (idx, rec) in records.iter().enumerate() {
            let proj = record_project_lower(rec);
            let parent_cid = record_conv_id(rec, idx);
            let key = if is_generic_project_label(&proj) {
                format!("__conv_{parent_cid}")
            } else {
                format!("proj:{proj}")
            };
            if !buckets.contains_key(&key) {
                keys.push(key.clone());
            }
            buckets.entry(key).or_default().push(rec.clone());
        }
        let named_count = keys.iter().filter(|k| k.starts_with("proj:")).count();
        if keys.len() >= 3 && named_count >= 3 {
            let (tr, va, te) =
                assign_three_way_buckets(keys, buckets, v_ratio, t_ratio, &mut rng, true);
            if !tr.is_empty() && !va.is_empty() && !te.is_empty() {
                return (tr, va, te, "repo_grouped".to_string());
            }
        }
    }

    let mut c_keys: Vec<String> = Vec::new();
    let mut conv_buckets: HashMap<String, Vec<Value>> = HashMap::new();
    for (idx, rec) in records.iter().enumerate() {
        let cid = record_conv_id(rec, idx);
        if !conv_buckets.contains_key(&cid) {
            c_keys.push(cid.clone());
        }
        conv_buckets.entry(cid).or_default().push(rec.clone());
    }
    if c_keys.len() >= 2 {
        let (tr, va, te) =
            assign_three_way_buckets(c_keys, conv_buckets, v_ratio, t_ratio, &mut rng, false);
        return (tr, va, te, "random".to_string());
    }

    (records.to_vec(), Vec::new(), Vec::new(), "none".to_string())
}

fn compute_holdout_leak_check(
    train_records: &[Value],
    valid_records: &[Value],
    test_records: &[Value],
) -> HoldoutLeakCheck {
    let splits: Vec<&[Value]> = [train_records, valid_records, test_records]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    let mut conv_sets: Vec<HashSet<String>> = Vec::with_capacity(splits.len());
    let mut repo_sets: Vec<HashSet<String>> = Vec::with_capacity(splits.len());

    for sp in &splits {
        let mut c_set: HashSet<String> = HashSet::new();
        let mut r_set: HashSet<String> = HashSet::new();
        for rec in *sp {
            let meta = rec_meta(rec);
            if let Some(cid) = meta
                .and_then(|m| m.get("parent_conversation_id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    meta.and_then(|m| m.get("conversation_id"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
                .or_else(|| {
                    rec.get("session_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
            {
                c_set.insert(cid.trim().to_string());
            }
            let proj = record_project_lower(rec);
            if !proj.is_empty() && !is_generic_project_label(&proj) {
                r_set.insert(proj);
            }
        }
        conv_sets.push(c_set);
        repo_sets.push(r_set);
    }

    let mut zero_conv = true;
    let mut zero_repo = true;
    for i in 0..splits.len() {
        for j in (i + 1)..splits.len() {
            if !conv_sets[i].is_disjoint(&conv_sets[j]) {
                zero_conv = false;
            }
            if !repo_sets[i].is_disjoint(&repo_sets[j]) {
                zero_repo = false;
            }
        }
    }
    HoldoutLeakCheck {
        zero_conversation_overlap: zero_conv,
        zero_repo_overlap: zero_repo,
    }
}

fn deep_scrub_record(rec: &Value, fw: &mut SessionPrivacyFirewall) -> Value {
    fn walk(obj: &Value, fw: &mut SessionPrivacyFirewall) -> Value {
        match obj {
            Value::String(s) => Value::String(fw.scrub_text(s, false)),
            Value::Array(arr) => Value::Array(arr.iter().map(|item| walk(item, fw)).collect()),
            Value::Object(map) => {
                let mut out_d = Map::with_capacity(map.len());
                for (k, v) in map {
                    if k == "messages" && v.is_array() {
                        let arr = v.as_array().expect("checked");
                        out_d.insert(k.clone(), Value::Array(fw.scrub_messages(arr)));
                    } else if k == "metadata" && v.is_object() {
                        let mut meta_copy = v.as_object().expect("checked").clone();
                        if let Some(proj) = meta_copy
                            .get("project")
                            .and_then(|p| p.as_str())
                            .map(ToString::to_string)
                        {
                            let scrubbed_p = take_chars(&fw.scrub_text(&proj, false), 80);
                            meta_copy.insert("project".to_string(), Value::String(scrubbed_p));
                        }
                        out_d.insert(k.clone(), Value::Object(meta_copy));
                    } else if matches!(
                        k.as_str(),
                        "schema_version"
                            | "dataset_format"
                            | "conversation_id"
                            | "parent_conversation_id"
                            | "type"
                            | "ability"
                            | "mask"
                            | "style"
                            | "role"
                            | "from"
                            | "tool_call_id"
                            | "id"
                    ) {
                        out_d.insert(k.clone(), v.clone());
                    } else {
                        out_d.insert(k.clone(), walk(v, fw));
                    }
                }
                Value::Object(out_d)
            }
            other => other.clone(),
        }
    }
    walk(rec, fw)
}

fn write_jsonl_file(path: &Path, records: &[Value]) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for r in records {
        writer.write_all(to_py_json_string(r).as_bytes())?;
        writer.write_all(b"\n")?;
    }
    writer.flush()
}

// ---------------------------------------------------------------------------
// Main Public Export Entrypoint
// ---------------------------------------------------------------------------
pub fn export_sft_dataset(
    session_rows: &[Value],
    negative_rows: &[Value],
    output_dir: &Path,
    raw_config: &ExportConfig,
) -> io::Result<ExportReport> {
    fs::create_dir_all(output_dir)?;

    let mut cfg = raw_config.clone();
    if !SUPPORTED_DATASET_FORMATS.contains(&cfg.dataset_format.as_str()) {
        cfg.dataset_format = "sft".to_string();
    }
    if !matches!(cfg.tool_mode.as_str(), "native" | "unified") {
        cfg.tool_mode = "native".to_string();
    }
    if !matches!(
        cfg.split_strategy.as_str(),
        "repo_grouped" | "random" | "deterministic_hash"
    ) {
        cfg.split_strategy = "repo_grouped".to_string();
    }
    if !matches!(cfg.reasoning_history_mode.as_str(), "all" | "last_turn_only") {
        cfg.reasoning_history_mode = "all".to_string();
    }
    if !matches!(cfg.tool_args_format.as_str(), "json_string" | "object") {
        cfg.tool_args_format = "json_string".to_string();
    }
    if !matches!(cfg.system_prompt_mode.as_str(), "portable" | "preserve") {
        cfg.system_prompt_mode = "portable".to_string();
    }
    if !matches!(cfg.reasoning_fidelity_filter.as_str(), "any" | "full_cot_only") {
        cfg.reasoning_fidelity_filter = "any".to_string();
    }
    if cfg.parquet_row_group_size == 0 {
        cfg.parquet_row_group_size = DEFAULT_PARQUET_ROW_GROUP_SIZE;
    }
    let effective_write_parquet = match cfg.write_parquet {
        Some(v) => v,
        None => cfg.dataset_format == "verl",
    };

    let host_user = cfg.resolved_host_user();
    let host_home = cfg.resolved_host_home();
    let salt = cfg.resolved_salt();

    let mut prep_cfg = cfg.clone();
    if cfg.dataset_format != "sft" {
        prep_cfg.tool_args_format = "json_string".to_string();
        prep_cfg.emit_loss_mask = false;
    }

    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut sft_with_rows: Vec<(Value, Value)> = Vec::new();
    let mut rejected: Vec<Value> = Vec::new();
    let input_sessions_count = session_rows.len();

    for row in session_rows {
        let (rec_opt, errs) = prepare_portable_record(row, &prep_cfg, Some(&mut stats));
        if let Some(rec) = rec_opt {
            let mut row_lite = row.as_object().cloned().unwrap_or_default();
            row_lite.remove("messages");
            row_lite.remove("tool_definitions");
            sft_with_rows.push((rec, Value::Object(row_lite)));
        } else {
            rejected.push(json!({
                "id": row.get("id").cloned().unwrap_or(Value::Null),
                "errors": errs,
            }));
        }
    }

    let pre_dedup_count = sft_with_rows.len();
    if cfg.deduplicate_prefixes && !sft_with_rows.is_empty() {
        let recs: Vec<Value> = sft_with_rows.iter().map(|(r, _)| r.clone()).collect();
        let kept_idxs: HashSet<usize> = deduplicate_prefix_records(&recs, Some(&mut stats))
            .into_iter()
            .collect();
        sft_with_rows = sft_with_rows
            .into_iter()
            .enumerate()
            .filter_map(|(i, pair)| kept_idxs.contains(&i).then_some(pair))
            .collect();
    }
    let dedup_dropped = pre_dedup_count.saturating_sub(sft_with_rows.len());

    if cfg.deduplicate_near_duplicates && !sft_with_rows.is_empty() {
        let recs: Vec<Value> = sft_with_rows.iter().map(|(r, _)| r.clone()).collect();
        let kept_idxs: HashSet<usize> =
            deduplicate_near_duplicate_records(&recs, 0.90, Some(&mut stats))
                .into_iter()
                .collect();
        sft_with_rows = sft_with_rows
            .into_iter()
            .enumerate()
            .filter_map(|(i, pair)| kept_idxs.contains(&i).then_some(pair))
            .collect();
    }

    let needs_unsplit = matches!(
        cfg.dataset_format.as_str(),
        "preference"
            | "kto"
            | "nemo_rl_preference"
            | "nemo_gym_pivot"
            | "nemo_gym_turn_sim"
            | "atif"
            | "tool_eval"
            | "polar_trace"
    );
    let mut unsplit_sft_with_rows = if needs_unsplit {
        sft_with_rows.clone()
    } else {
        Vec::new()
    };

    if matches!(
        cfg.dataset_format.as_str(),
        "sft" | "llama_factory" | "prm" | "nemo_steerlm" | "megatron_packed"
    ) {
        if cfg.split_long_sessions {
            let mut windowed_sft: Vec<(Value, Value)> = Vec::new();
            for (rec, row) in sft_with_rows {
                let wins = split_record_into_context_windows(
                    &rec,
                    &row,
                    cfg.student_context,
                    &cfg.tool_mode,
                    Some(&mut stats),
                    true,
                    host_user.as_deref(),
                );
                if wins.is_empty() {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": ["exceeds_student_context_indivisible"],
                    }));
                    continue;
                }
                for w_rec in wins {
                    windowed_sft.push((w_rec, row.clone()));
                }
            }
            sft_with_rows = windowed_sft;
        } else {
            let mut budgeted_sft: Vec<(Value, Value)> = Vec::new();
            for (rec, row) in sft_with_rows {
                if let Some(fitted) = enforce_unsplit_context_budget(
                    &rec,
                    &row,
                    cfg.student_context,
                    &cfg.tool_mode,
                    Some(&mut stats),
                ) {
                    budgeted_sft.push((fitted, row));
                } else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": ["exceeds_student_context_unsplit"],
                    }));
                }
            }
            sft_with_rows = budgeted_sft;
        }
    }

    let mut row_by_conv: HashMap<String, (Value, Option<String>)> = HashMap::new();
    for (rec, row) in unsplit_sft_with_rows.iter().chain(sft_with_rows.iter()) {
        let rm = rec.get("metadata");
        let slim_id = row.get("id").cloned().unwrap_or(Value::Null);
        let slim_cwd = row.get("cwd").and_then(|v| v.as_str()).map(ToString::to_string);
        for k in &["conversation_id", "parent_conversation_id"] {
            if let Some(ck) = rm
                .and_then(|m| m.get(*k))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                row_by_conv.insert(ck.to_string(), (slim_id.clone(), slim_cwd.clone()));
            }
        }
    }

    let mut prepared: Vec<Value> = Vec::new();
    match cfg.dataset_format.as_str() {
        "sft" => {
            prepared = sft_with_rows.iter().map(|(r, _)| r.clone()).collect();
        }
        "preference" => {
            let (pref_pairs, pref_rej) = extract_preference_pairs(
                &unsplit_sft_with_rows,
                negative_rows,
                &cfg,
                Some(&mut stats),
                true,
            );
            prepared = pref_pairs;
            rejected.extend(pref_rej);
        }
        "grpo" => {
            let mut seen_keys: HashSet<String> = HashSet::new();
            for (rec, row) in &sft_with_rows {
                let (g_opt, g_errs) =
                    build_grpo_record(rec, row, true, host_user.as_deref());
                let Some(g_rec) = g_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": g_errs,
                    }));
                    continue;
                };
                let p_low = g_rec
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let pkey = take_chars(WS_COLLAPSE_RE.replace_all(&p_low, " ").trim(), 260);
                // When explicit rollout group metadata (`group_id` or `reward`) is supplied,
                // preserve distinct rollouts within the same prompt group for GRPO advantage normalization.
                let has_explicit_rollout = row
                    .get("group_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty())
                    || row.get("reward").and_then(|v| v.as_f64()).is_some();
                let dedup_key = if has_explicit_rollout {
                    let ans = g_rec.get("answer").and_then(|v| v.as_str()).unwrap_or("");
                    let gid = g_rec.get("group_id").and_then(|v| v.as_str()).unwrap_or("");
                    format!("{gid}|{}|{}", pkey, sha256_hex(ans))
                } else {
                    pkey
                };
                if !seen_keys.insert(dedup_key) {
                    *stats
                        .entry("duplicate_prompts_dropped".to_string())
                        .or_insert(0) += 1;
                    continue;
                }
                prepared.push(g_rec);
            }
            compute_grpo_group_advantages(&mut prepared);
        }
        "online_rl" => {
            let mut seen_prompts: HashSet<String> = HashSet::new();
            for (rec, row) in &sft_with_rows {
                let (o_opt, o_errs) =
                    build_online_rl_record(rec, row, true, host_user.as_deref());
                let Some(o_rec) = o_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": o_errs,
                    }));
                    continue;
                };
                let user_txt = o_rec
                    .get("prompt")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.last())
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let pkey = take_chars(WS_COLLAPSE_RE.replace_all(&user_txt, " ").trim(), 260);
                if !seen_prompts.insert(pkey) {
                    *stats
                        .entry("duplicate_prompts_dropped".to_string())
                        .or_insert(0) += 1;
                    continue;
                }
                prepared.push(o_rec);
            }
        }
        "kto" => {
            let (kto_rows, kto_rej) = extract_kto_records(
                &unsplit_sft_with_rows,
                negative_rows,
                &cfg,
                Some(&mut stats),
                true,
            );
            prepared = kto_rows;
            rejected.extend(kto_rej);
        }
        "verl" => {
            let mut seen_prompts: HashSet<String> = HashSet::new();
            for (rec, row) in &sft_with_rows {
                let (v_opt, v_errs) =
                    build_verl_record(rec, row, true, host_user.as_deref());
                let Some(v_rec) = v_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": v_errs,
                    }));
                    continue;
                };
                let user_txt = v_rec
                    .get("prompt")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.last())
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let pkey = take_chars(WS_COLLAPSE_RE.replace_all(&user_txt, " ").trim(), 260);
                if !seen_prompts.insert(pkey) {
                    *stats
                        .entry("duplicate_prompts_dropped".to_string())
                        .or_insert(0) += 1;
                    continue;
                }
                prepared.push(v_rec);
            }
        }
        "llama_factory" => {
            for (rec, row) in &sft_with_rows {
                let (lf_opt, lf_errs) =
                    build_llama_factory_record(rec, row, true, host_user.as_deref());
                let Some(lf_rec) = lf_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": lf_errs,
                    }));
                    continue;
                };
                prepared.push(lf_rec);
            }
        }
        "prm" => {
            for (rec, row) in &sft_with_rows {
                let (prm_opt, prm_errs) =
                    build_prm_record(rec, row, true, host_user.as_deref());
                let Some(prm_rec) = prm_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": prm_errs,
                    }));
                    continue;
                };
                prepared.push(prm_rec);
            }
        }
        "nemo_steerlm" => {
            for (rec, row) in &sft_with_rows {
                let (nm_opt, nm_errs) =
                    build_nemo_steerlm_record(rec, row, true, host_user.as_deref());
                let Some(nm_rec) = nm_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": nm_errs,
                    }));
                    continue;
                };
                prepared.push(nm_rec);
            }
        }
        "nemo_rl_preference" => {
            let neg_prep_cfg = prep_cfg.clone();
            let (nrp_rows, nrp_rej) = extract_nemo_rl_preference_records(
                &unsplit_sft_with_rows,
                negative_rows,
                is_tool_call_failed,
                estimate_messages_bpe_tokens,
                Some(|neg_row: &Value| prepare_portable_record(neg_row, &neg_prep_cfg, None)),
                Some(&mut stats),
                true,
                host_user.as_deref(),
                cfg.exclude_infra_errors,
            );
            prepared = nrp_rows;
            rejected.extend(nrp_rej);
        }
        "nemo_gym_pivot" => {
            for (rec, row) in &unsplit_sft_with_rows {
                let piv_rows = extract_nemo_gym_pivot_records(
                    rec,
                    row,
                    is_tool_call_failed,
                    estimate_text_bpe_tokens,
                    Some(&mut stats),
                );
                prepared.extend(piv_rows);
            }
        }
        "nemo_gym_turn_sim" => {
            for (rec, row) in &unsplit_sft_with_rows {
                let ts_rows = extract_nemo_gym_turn_sim_records(
                    rec,
                    row,
                    estimate_text_bpe_tokens,
                    Some(&mut stats),
                );
                prepared.extend(ts_rows);
            }
        }
        "atif" => {
            for (rec, row) in &unsplit_sft_with_rows {
                let (a_opt, a_errs) =
                    build_atif_v1_7_record(rec, row, estimate_text_bpe_tokens);
                let Some(a_rec) = a_opt else {
                    rejected.push(json!({
                        "id": row.get("id").cloned().unwrap_or(Value::Null),
                        "errors": a_errs,
                    }));
                    continue;
                };
                prepared.push(a_rec);
            }
        }
        "megatron_packed" => {
            let recs: Vec<Value> = sft_with_rows.iter().map(|(r, _)| r.clone()).collect();
            prepared = pack_records_for_megatron_sft(
                &recs,
                cfg.student_context,
                estimate_messages_bpe_tokens,
                Some(&mut stats),
            );
        }
        "tool_eval" => {
            for (rec, _row) in &unsplit_sft_with_rows {
                let te_rows = extract_tool_eval_samples(
                    rec,
                    is_tool_call_failed,
                    estimate_messages_bpe_tokens,
                    Some(&mut stats),
                );
                prepared.extend(te_rows);
            }
        }
        "polar_trace" => {
            for (rec, row) in &unsplit_sft_with_rows {
                prepared.extend(build_polar_trace_records(rec, row));
            }
        }
        "nemo_energon" => {
            let out_dir_opt = if cfg.include_media {
                Some(output_dir)
            } else {
                None
            };
            for (rec, row) in &sft_with_rows {
                prepared.push(build_nemo_energon_record(
                    rec,
                    row,
                    out_dir_opt,
                    cfg.media_root.as_deref(),
                    cfg.include_media,
                ));
            }
        }
        _ => {
            prepared = sft_with_rows.iter().map(|(r, _)| r.clone()).collect();
        }
    }

    sft_with_rows.clear();
    unsplit_sft_with_rows.clear();

    // Single authoritative JSON zero-leak verification gate
    let mut verified_prepared: Vec<Value> = Vec::with_capacity(prepared.len());
    for rec in prepared {
        let line = to_py_json_string(&rec);
        let leaks = verify_zero_leaks(&line, host_user.as_deref());
        if leaks.is_empty() {
            verified_prepared.push(rec);
            continue;
        }
        let cid = rec_meta(&rec)
            .and_then(|m| m.get("parent_conversation_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                rec_meta(&rec)
                    .and_then(|m| m.get("conversation_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                rec.get("session_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("")
            .to_string();
        let src_info = row_by_conv.get(&cid);

        if cfg.trust_pre_scrubbed {
            let sid_str = src_info
                .and_then(|(id_v, _)| id_v.as_str())
                .unwrap_or(&cid);
            let cwd_opt = src_info.and_then(|(_, cwd)| cwd.as_deref());
            let mut fw = SessionPrivacyFirewall::new(
                sid_str,
                cwd_opt,
                &[],
                host_home.as_deref(),
                host_user.as_deref(),
                salt.as_deref(),
            );
            let scrubbed_rec = deep_scrub_record(&rec, &mut fw);
            let scrubbed_line = to_py_json_string(&scrubbed_rec);
            let sft_ok = cfg.dataset_format != "sft" || validate_record(&scrubbed_rec).is_empty();
            if verify_zero_leaks(&scrubbed_line, host_user.as_deref()).is_empty() && sft_ok {
                *stats
                    .entry("fallback_rescrubbed_records".to_string())
                    .or_insert(0) += 1;
                verified_prepared.push(scrubbed_rec);
                continue;
            }
        }

        let rej_id = src_info
            .map(|(id_v, _)| id_v.clone())
            .unwrap_or_else(|| Value::String(cid));
        let errs: Vec<Value> = leaks
            .into_iter()
            .map(|lk| Value::String(format!("privacy_leak:{lk}")))
            .collect();
        rejected.push(json!({"id": rej_id, "errors": errs}));
    }
    prepared = verified_prepared;
    row_by_conv.clear();

    // Optional 13-gram benchmark decontamination gate
    let mut decontaminated_dropped: usize = 0;
    if !cfg.decontam_lockbox_paths.is_empty() && !prepared.is_empty() {
        let mut decontam = NgramDecontaminator::new(DEFAULT_DECONTAM_NGRAM);
        for lockbox in &cfg.decontam_lockbox_paths {
            let trimmed = lockbox.trim();
            if trimmed.is_empty() {
                continue;
            }
            decontam
                .load_jsonl_or_txt_file(Path::new(trimmed))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        }
        if !decontam.is_empty() {
            let mut clean_prepared: Vec<Value> = Vec::with_capacity(prepared.len());
            for rec in prepared {
                if decontam.is_record_contaminated(&rec) {
                    decontaminated_dropped += 1;
                    let cid = rec_meta(&rec)
                        .and_then(|m| m.get("conversation_id"))
                        .cloned()
                        .unwrap_or(Value::Null);
                    rejected.push(json!({
                        "id": cid,
                        "errors": ["benchmark_contaminated_13gram"],
                    }));
                } else {
                    clean_prepared.push(rec);
                }
            }
            if decontaminated_dropped > 0 {
                *stats
                    .entry("decontaminated_dropped".to_string())
                    .or_insert(0) += decontaminated_dropped;
            }
            prepared = clean_prepared;
        }
    }

    if cfg.max_rows_per_session > 0 && !prepared.is_empty() {
        prepared = cap_rows_per_session(prepared, cfg.max_rows_per_session, Some(&mut stats));
    }

    let (mut train_records, mut valid_records, mut test_records, effective_split) =
        split_train_valid_test(
            &prepared,
            cfg.valid_ratio,
            cfg.test_ratio,
            cfg.seed,
            &cfg.split_strategy,
        );
    let holdout_leak_check =
        compute_holdout_leak_check(&train_records, &valid_records, &test_records);

    let mut validation_hygiene_flags: BTreeMap<String, usize> = BTreeMap::new();
    for vr in &valid_records {
        if let Some(flags) = rec_meta(vr)
            .and_then(|m| m.get("hygiene_flags"))
            .and_then(|v| v.as_array())
        {
            for hf in flags {
                if let Some(s) = hf.as_str() {
                    *validation_hygiene_flags.entry(s.to_string()).or_insert(0) += 1;
                }
            }
        }
    }

    if cfg.dataset_format == "verl" {
        for (split_label, split_list) in [
            ("train", &mut train_records),
            ("valid", &mut valid_records),
            ("test", &mut test_records),
        ] {
            for (idx, r) in split_list.iter_mut().enumerate() {
                if let Some(ei) = r.get_mut("extra_info").and_then(|v| v.as_object_mut()) {
                    ei.insert("split".to_string(), Value::String(split_label.to_string()));
                    ei.insert("index".to_string(), json!(idx));
                }
            }
        }
    }

    let train_path = output_dir.join("train.jsonl");
    let valid_path = output_dir.join("valid.jsonl");
    let test_path = output_dir.join("test.jsonl");
    let train_parquet_path = output_dir.join("train.parquet");
    let valid_parquet_path = output_dir.join("valid.parquet");
    let test_parquet_path = output_dir.join("test.parquet");
    let dataset_info_path = output_dir.join("dataset_info.json");
    let report_path = output_dir.join("report.json");
    let train_packed_path = output_dir.join("train.jsonl.packed");
    let valid_packed_path = output_dir.join("valid.jsonl.packed");

    for stale in &[
        &train_path,
        &valid_path,
        &test_path,
        &train_parquet_path,
        &valid_parquet_path,
        &test_parquet_path,
        &dataset_info_path,
        &report_path,
        &train_packed_path,
        &valid_packed_path,
    ] {
        let _ = fs::remove_file(stale);
    }

    write_jsonl_file(&train_path, &train_records)?;
    if !valid_records.is_empty() {
        write_jsonl_file(&valid_path, &valid_records)?;
    }
    if !test_records.is_empty() {
        write_jsonl_file(&test_path, &test_records)?;
    }

    if cfg.dataset_format == "megatron_packed" {
        let pack_only = |recs: &[Value]| -> Vec<Value> {
            recs.iter()
                .map(|r| json!({"messages": r.get("messages").cloned().unwrap_or_else(|| json!([]))}))
                .collect()
        };
        write_jsonl_file(&train_packed_path, &pack_only(&train_records))?;
        if !valid_records.is_empty() {
            write_jsonl_file(&valid_packed_path, &pack_only(&valid_records))?;
        }
    }

    let mut parquet_written = false;
    if effective_write_parquet {
        let make_kv = |split: &str| -> Vec<(String, String)> {
            vec![
                ("dataset_format".to_string(), cfg.dataset_format.clone()),
                (
                    "schema_version".to_string(),
                    PORTABLE_SCHEMA_VERSION.to_string(),
                ),
                ("split".to_string(), split.to_string()),
            ]
        };
        let rg_size = cfg.parquet_row_group_size.max(1);
        if !train_records.is_empty() {
            write_records_to_parquet(
                &train_records,
                &train_parquet_path,
                rg_size,
                "gzip",
                Some(&make_kv("train")),
            )?;
            parquet_written = true;
        }
        if !valid_records.is_empty() {
            write_records_to_parquet(
                &valid_records,
                &valid_parquet_path,
                rg_size,
                "gzip",
                Some(&make_kv("valid")),
            )?;
            parquet_written = true;
        }
        if !test_records.is_empty() {
            write_records_to_parquet(
                &test_records,
                &test_parquet_path,
                rg_size,
                "gzip",
                Some(&make_kv("test")),
            )?;
            parquet_written = true;
        }
    }

    if cfg.dataset_format == "llama_factory" {
        let ds_base = output_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset");
        let make_entry = |file_name: &str| {
            json!({
                "file_name": file_name,
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    "system": "system",
                    "tools": "tools",
                },
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                    "observation_tag": "observation",
                    "function_tag": "function_call",
                },
            })
        };
        let mut lf_manifest = Map::new();
        lf_manifest.insert(format!("{ds_base}_train"), make_entry("train.jsonl"));
        if !valid_records.is_empty() {
            lf_manifest.insert(format!("{ds_base}_valid"), make_entry("valid.jsonl"));
        }
        if !test_records.is_empty() {
            lf_manifest.insert(format!("{ds_base}_test"), make_entry("test.jsonl"));
        }
        let formatted = serde_json::to_string_pretty(&Value::Object(lf_manifest))
            .unwrap_or_else(|_| "{}".to_string());
        fs::write(&dataset_info_path, format!("{formatted}\n"))?;
    }

    let mut token_estimates: Vec<usize> = prepared
        .iter()
        .map(|r| {
            rec_meta(r)
                .and_then(|m| m.get("token_estimate"))
                .and_then(|t| t.get("payload_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize
        })
        .collect();
    token_estimates.sort_unstable();

    let mut by_agent: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_model: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_outcome: BTreeMap<String, usize> = BTreeMap::new();
    for r in &prepared {
        let meta = rec_meta(r);
        let ag = meta
            .and_then(|m| m.get("agent"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let md = meta
            .and_then(|m| m.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let oc = meta
            .and_then(|m| m.get("labels"))
            .and_then(|l| l.get("outcome"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        *by_agent.entry(ag.to_string()).or_insert(0) += 1;
        *by_model.entry(md.to_string()).or_insert(0) += 1;
        *by_outcome.entry(oc.to_string()).or_insert(0) += 1;
    }

    let mut files_manifest: BTreeMap<String, String> = BTreeMap::new();
    files_manifest.insert(
        "train".to_string(),
        train_path.to_string_lossy().into_owned(),
    );
    files_manifest.insert(
        "report".to_string(),
        report_path.to_string_lossy().into_owned(),
    );
    if !valid_records.is_empty() {
        files_manifest.insert(
            "valid".to_string(),
            valid_path.to_string_lossy().into_owned(),
        );
    }
    if !test_records.is_empty() {
        files_manifest.insert("test".to_string(), test_path.to_string_lossy().into_owned());
    }
    if cfg.dataset_format == "megatron_packed" {
        if train_packed_path.is_file() {
            files_manifest.insert(
                "train_packed".to_string(),
                train_packed_path.to_string_lossy().into_owned(),
            );
        }
        if !valid_records.is_empty() && valid_packed_path.is_file() {
            files_manifest.insert(
                "valid_packed".to_string(),
                valid_packed_path.to_string_lossy().into_owned(),
            );
        }
    }
    if parquet_written {
        if !train_records.is_empty() && train_parquet_path.is_file() {
            files_manifest.insert(
                "train_parquet".to_string(),
                train_parquet_path.to_string_lossy().into_owned(),
            );
        }
        if !valid_records.is_empty() && valid_parquet_path.is_file() {
            files_manifest.insert(
                "valid_parquet".to_string(),
                valid_parquet_path.to_string_lossy().into_owned(),
            );
        }
        if !test_records.is_empty() && test_parquet_path.is_file() {
            files_manifest.insert(
                "test_parquet".to_string(),
                test_parquet_path.to_string_lossy().into_owned(),
            );
        }
    }
    if cfg.dataset_format == "llama_factory" {
        files_manifest.insert(
            "dataset_info".to_string(),
            dataset_info_path.to_string_lossy().into_owned(),
        );
    }

    let nemo_sidecars = write_nemo_config_sidecars(
        &cfg.dataset_format,
        output_dir,
        cfg.student_context,
        !valid_records.is_empty(),
        &cfg.reasoning_mode,
    )?;
    files_manifest.extend(nemo_sidecars);

    let est_tokens = if token_estimates.is_empty() {
        TokenStats {
            total: 0,
            median: 0,
            p95: 0,
            max: 0,
        }
    } else {
        let p95_idx =
            ((token_estimates.len() as f64 * 0.95) as usize).min(token_estimates.len() - 1);
        TokenStats {
            total: token_estimates.iter().sum(),
            median: token_estimates[token_estimates.len() / 2],
            p95: token_estimates[p95_idx],
            max: *token_estimates.last().unwrap(),
        }
    };

    let oversized_split = *stats.get("oversized_sessions_split").unwrap_or(&0);
    let report = ExportReport {
        schema_version: PORTABLE_SCHEMA_VERSION.to_string(),
        dataset_format: cfg.dataset_format,
        generated_at: Utc::now().to_rfc3339(),
        reasoning_mode: cfg.reasoning_mode,
        reasoning_history_mode: cfg.reasoning_history_mode,
        tool_mode: cfg.tool_mode,
        tool_args_format: cfg.tool_args_format,
        system_prompt_mode: cfg.system_prompt_mode,
        emit_loss_mask: cfg.emit_loss_mask,
        mask_errored_turns: cfg.mask_errored_turns,
        drop_absent_inputs: cfg.drop_absent_inputs,
        drop_last_user_placeholders: cfg.drop_last_user_placeholders,
        drop_flattened_tool_history: cfg.drop_flattened_tool_history,
        deduplicate_near_duplicates: cfg.deduplicate_near_duplicates,
        max_rows_per_session: cfg.max_rows_per_session,
        validation_hygiene_flags,
        split_strategy: cfg.split_strategy,
        effective_split_strategy: effective_split,
        holdout_leak_check,
        deduplicate_prefixes: cfg.deduplicate_prefixes,
        prefix_duplicates_dropped: dedup_dropped,
        decontaminated_dropped,
        split_long_sessions: cfg.split_long_sessions,
        strip_harness_scaffolding: cfg.strip_harness_scaffolding,
        parquet_exported: parquet_written,
        oversized_sessions_split: oversized_split,
        student_context: cfg.student_context,
        split_seed: cfg.seed,
        input_sessions: input_sessions_count,
        emitted_total: prepared.len(),
        train_records: train_records.len(),
        valid_records: valid_records.len(),
        test_records: test_records.len(),
        rejected_records: rejected.len(),
        rejected_details: rejected.into_iter().take(50).collect(),
        by_agent,
        by_model,
        by_outcome,
        estimated_tokens: est_tokens,
        transform_counts: stats,
        validation: ValidationSummary {
            errors: 0,
            zero_leak_verified: true,
        },
        files: files_manifest,
    };

    let report_json =
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string());
    fs::write(&report_path, format!("{report_json}\n"))?;
    Ok(report)
}
