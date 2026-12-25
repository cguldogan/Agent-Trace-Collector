//! Deterministic trajectory quality scoring, verification detection, and anti-pattern signals.
//!
//! Faithful Rust port of the deterministic portion of `src/curation.py`:
//! - `extract_shell_command`
//! - `detect_verification`
//! - `validate_tool_call_args_against_schema`
//! - `detect_cache_busting`
//! - `detect_user_corrections`
//! - `detect_trajectory_signals`
//! - `derive_outcome_and_verdict`

use crate::parsers::{take_chars, to_py_json_string, to_py_json_string_sorted};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

const SHELL_TOOL_NAMES: &[&str] = &[
    "bash",
    "run_command",
    "exec_command",
    "exec",
    "shell",
    "shell_command",
    "local_shell",
    "terminal",
];

const EDIT_SIGNAL_TOOLS: &[&str] = &[
    "edit",
    "edit_file",
    "multiedit",
    "str_replace",
    "str_replace_editor",
    "replace_string",
];

const READ_ONLY_SIGNAL_TOOLS: &[&str] = &["read", "read_file", "view", "view_file", "cat"];

const SEARCH_SIGNAL_TOOLS: &[&str] = &[
    "grep",
    "rg",
    "grep_search",
    "ripgrep",
    "search_files",
    "glob",
    "find_by_name",
    "list_files",
    "ls",
];

const WRITE_SIGNAL_TOOLS: &[&str] = &["write", "write_file", "create", "create_file"];

const PATH_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "filePath",
    "Path",
    "file",
    "AbsolutePath",
    "TargetFile",
    "filename",
];

static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("think block re"));

static THINK_CONTENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>(.*?)</think>").expect("think content re"));

static FENCE_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)```[^\n]*\n.*?```").expect("fence block re"));

static PIP_INSTALL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)\bpip3?['",\s]+install\b"#).expect("pip install re"));

static INFRA_MISSING_PY_MOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bModuleNotFoundError\b|\bNo module named\b)").expect("infra py mod re")
});

static INFRA_MISSING_PKG_BIN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bcommand not found\b|\bImportError:\s*cannot import\b|\bENOENT\b)")
        .expect("infra pkg bin re")
});

static INFRA_NETWORK_TIMEOUT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bECONNREFUSED\b|\bETIMEDOUT\b|Temporary failure in name resolution)")
        .expect("infra net timeout re")
});

static INFRA_PERM_DISK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bPermissionError\b|No space left on device|Read-only file system)")
        .expect("infra perm disk re")
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepetitionLoopResult {
    pub detected: bool,
    pub reason: Option<String>,
    pub repeat_count: usize,
}

impl RepetitionLoopResult {
    fn none() -> Self {
        Self {
            detected: false,
            reason: None,
            repeat_count: 0,
        }
    }

    fn hit(reason: impl Into<String>, repeat_count: usize) -> Self {
        Self {
            detected: true,
            reason: Some(reason.into()),
            repeat_count,
        }
    }
}

/// Cleanly extracts leading/embedded `<think>...</think>` blocks into
/// `(Some(reasoning), visible_content)` or `(None, content)` if none are present.
pub fn split_inline_think(content: &str) -> (Option<String>, String) {
    if !content.contains("<think>") || !content.contains("</think>") {
        return (None, content.to_string());
    }
    let mut parts: Vec<&str> = Vec::new();
    for caps in THINK_CONTENT_RE.captures_iter(content) {
        if let Some(m) = caps.get(1) {
            let trimmed = m.as_str().trim();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
    }
    let visible = THINK_BLOCK_RE.replace_all(content, "").trim().to_string();
    if parts.is_empty() {
        (None, visible)
    } else {
        (Some(parts.join("\n\n")), visible)
    }
}

/// Classifies reasoning fidelity as `"none"`, `"summarized"`, or `"full_cot"`.
///
/// Conservatively flags `"summarized"` for Anthropic summarized-thinking progress/recap
/// markers (`"Still writing"`, `"Still working"`, `"I'm trying to"`, `"I need to check"`,
/// `"Thinking Process:"`) on Claude/Anthropic models, or unambiguous line-start
/// `"Still writing"` / `"Still working"` stubs regardless of model name.
pub fn detect_reasoning_fidelity(model: &str, reasoning: &str) -> &'static str {
    let trimmed = reasoning.trim();
    if trimmed.is_empty() {
        return "none";
    }
    let low = trimmed.to_ascii_lowercase();
    let model_low = model.to_ascii_lowercase();
    let is_claude = model_low.contains("claude") || model_low.contains("anthropic");

    // Unambiguous Anthropic summarized-thinking progress stubs at line start.
    let has_progress_stub = low.lines().any(|ln| {
        let s = ln.trim_start();
        s.starts_with("still writing") || s.starts_with("still working")
    });
    if has_progress_stub {
        return "summarized";
    }

    if is_claude {
        const CLAUDE_SUMMARIZED_MARKERS: &[&str] = &[
            "still writing",
            "still working",
            "i'm trying to",
            "i need to check",
            "thinking process:",
        ];
        if CLAUDE_SUMMARIZED_MARKERS.iter().any(|m| low.contains(m)) {
            return "summarized";
        }
    }

    "full_cot"
}

fn is_table_or_rule_line(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    if t.starts_with('|') && t.ends_with('|') {
        return true;
    }
    t.bytes()
        .all(|b| matches!(b, b'-' | b'=' | b'_' | b'*' | b'#' | b'|' | b'+' | b':' | b' ' | b'/'))
}

fn normalize_ws_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[inline]
fn fnv1a_words(words: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for &b in w.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn check_prose_segment_repetition(
    segment: &str,
    label: &str,
    line_total_thresh: usize,
    line_consec_thresh: usize,
    ngram8_thresh: usize,
) -> Option<RepetitionLoopResult> {
    if segment.trim().is_empty() {
        return None;
    }
    let prose = FENCE_BLOCK_RE.replace_all(segment, "\n");

    // 1. Line-level consecutive and total repetition
    let mut line_counts: HashMap<String, usize> = HashMap::new();
    let mut prev_line = String::new();
    let mut consec_lines = 0usize;

    for raw_ln in prose.lines() {
        let norm = normalize_ws_lower(raw_ln);
        if norm.len() < 14
            || is_table_or_rule_line(&norm)
            || norm.chars().filter(|c| c.is_alphabetic()).count() < 6
        {
            consec_lines = 0;
            prev_line.clear();
            continue;
        }
        if norm == prev_line {
            consec_lines += 1;
            if consec_lines >= line_consec_thresh {
                return Some(RepetitionLoopResult::hit(
                    format!("consec_line_{label}"),
                    consec_lines,
                ));
            }
        } else {
            prev_line = norm.clone();
            consec_lines = 1;
        }
        let c = line_counts.entry(norm).or_insert(0);
        *c += 1;
    }

    if let Some((_, &max_c)) = line_counts.iter().max_by_key(|&(_, c)| c) {
        if max_c >= line_total_thresh {
            return Some(RepetitionLoopResult::hit(
                format!("repeat_line_{label}"),
                max_c,
            ));
        }
    }

    // 2. Consecutive repeated paragraphs (>= 3 identical non-trivial paragraphs)
    let mut prev_para = String::new();
    let mut consec_para = 0usize;
    for raw_para in prose.split("\n\n") {
        let norm = normalize_ws_lower(raw_para);
        if norm.len() < 20
            || is_table_or_rule_line(&norm)
            || norm.chars().filter(|c| c.is_alphabetic()).count() < 12
        {
            consec_para = 0;
            prev_para.clear();
            continue;
        }
        if norm == prev_para {
            consec_para += 1;
            if consec_para >= 3 {
                return Some(RepetitionLoopResult::hit(
                    format!("consec_paragraph_{label}"),
                    consec_para,
                ));
            }
        } else {
            prev_para = norm;
            consec_para = 1;
        }
    }

    // 3. Consecutive repeated sentences (>= 3 identical non-trivial sentences)
    let mut prev_sent = String::new();
    let mut consec_sent = 0usize;
    for raw_sent in prose.split(['.', '!', '?']) {
        let norm = normalize_ws_lower(raw_sent);
        if norm.len() < 20
            || is_table_or_rule_line(&norm)
            || norm.chars().filter(|c| c.is_alphabetic()).count() < 12
        {
            consec_sent = 0;
            prev_sent.clear();
            continue;
        }
        if norm == prev_sent {
            consec_sent += 1;
            if consec_sent >= 3 {
                return Some(RepetitionLoopResult::hit(
                    format!("consec_sentence_{label}"),
                    consec_sent,
                ));
            }
        } else {
            prev_sent = norm;
            consec_sent = 1;
        }
    }

    // 4. Sliding 8-word shingle repetition
    let lowered = prose.to_ascii_lowercase();
    let words: Vec<&str> = lowered.split_whitespace().collect();
    if words.len() >= 24 {
        let mut shingle_counts: HashMap<u64, usize> = HashMap::with_capacity(words.len());
        let alpha_lens: Vec<usize> = words
            .iter()
            .map(|w| w.bytes().filter(|b| b.is_ascii_alphabetic()).count())
            .collect();
        let mut win_alpha: usize = alpha_lens[..8].iter().sum();
        for i in 0..=(words.len() - 8) {
            if i > 0 {
                win_alpha = win_alpha - alpha_lens[i - 1] + alpha_lens[i + 7];
            }
            if win_alpha < 16 {
                continue;
            }
            let h = fnv1a_words(&words[i..i + 8]);
            let cnt = shingle_counts.entry(h).or_insert(0);
            *cnt += 1;
            if *cnt >= ngram8_thresh {
                return Some(RepetitionLoopResult::hit(format!("ngram8_{label}"), *cnt));
            }
        }
    }

    None
}

fn check_code_fences_repetition(text: &str) -> Option<RepetitionLoopResult> {
    for m in FENCE_BLOCK_RE.find_iter(text) {
        let block = m.as_str();
        let mut prev = "";
        let mut consec = 0usize;
        for raw_ln in block.lines().skip(1) {
            let ln = raw_ln.trim();
            if ln.starts_with("```") {
                break;
            }
            // Guard against normal CUDA unrolling, comments, and table/rule separators
            if ln.len() < 20
                || is_table_or_rule_line(ln)
                || ln.starts_with("#pragma")
                || ln.starts_with("//")
                || ln.starts_with('#')
            {
                consec = 0;
                prev = "";
                continue;
            }
            if ln == prev {
                consec += 1;
                if consec >= 8 {
                    return Some(RepetitionLoopResult::hit("consec_code_line", consec));
                }
            } else {
                prev = ln;
                consec = 1;
            }
        }
    }
    None
}

/// Detects degenerative text / chain-of-thought repetition loops in assistant responses.
///
/// Checks repeated lines, consecutive repeated sentences/paragraphs, and sliding 8-word
/// shingles across `<think>` blocks and visible prose while guarding against false
/// positives on normal code blocks, CUDA `#pragma unroll` patterns, and markdown tables.
pub fn detect_text_repetition_loop(text: &str) -> RepetitionLoopResult {
    if text.len() < 60 {
        return RepetitionLoopResult::none();
    }
    let (think_opt, visible) = split_inline_think(text);
    if let Some(ref think_text) = think_opt {
        if let Some(hit) = check_prose_segment_repetition(think_text, "think", 4, 3, 4) {
            return hit;
        }
    }
    if let Some(hit) = check_prose_segment_repetition(&visible, "visible", 6, 4, 5) {
        return hit;
    }
    if let Some(hit) = check_code_fences_repetition(text) {
        return hit;
    }
    RepetitionLoopResult::none()
}

pub(crate) fn detect_text_repetition_loop_for_reasoning(reasoning: &str) -> RepetitionLoopResult {
    if reasoning.len() < 60 {
        return RepetitionLoopResult::none();
    }
    if let Some(hit) = check_prose_segment_repetition(reasoning, "think", 4, 3, 4) {
        return hit;
    }
    if let Some(hit) = check_code_fences_repetition(reasoning) {
        return hit;
    }
    RepetitionLoopResult::none()
}

fn classify_infra_error_str(s: &str) -> Option<&'static str> {
    if s.is_empty() {
        return None;
    }
    if INFRA_MISSING_PY_MOD_RE.is_match(s) {
        return Some("missing_python_module");
    }
    if INFRA_MISSING_PKG_BIN_RE.is_match(s) || PIP_INSTALL_RE.is_match(s) {
        return Some("missing_package_or_binary");
    }
    if INFRA_NETWORK_TIMEOUT_RE.is_match(s) {
        return Some("sandbox_network_or_timeout");
    }
    if INFRA_PERM_DISK_RE.is_match(s) {
        return Some("sandbox_permission_or_disk");
    }
    None
}

/// Deterministically classifies sandbox/environment infrastructure errors vs. model mistakes.
///
/// Returns one of:
/// - `Some("missing_python_module")` (`ModuleNotFoundError`, `No module named`)
/// - `Some("missing_package_or_binary")` (`command not found`, `ImportError: cannot import`, `pip install`, `ENOENT`)
/// - `Some("sandbox_network_or_timeout")` (`ECONNREFUSED`, `ETIMEDOUT`, `Temporary failure in name resolution`)
/// - `Some("sandbox_permission_or_disk")` (`PermissionError`, `No space left on device`, `Read-only file system`)
/// - `None` for normal model mistakes or clean outputs.
pub fn classify_infra_error(text: &str, rejected_reason: Option<&str>) -> Option<&'static str> {
    if let Some(reason) = rejected_reason {
        if let Some(kind) = classify_infra_error_str(reason) {
            return Some(kind);
        }
    }
    classify_infra_error_str(text)
}

static UNRESOLVED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(unresolved|still failing|could not fix|unable to (?:fix|resolve)|gave up|",
        r"remains broken|did not (?:work|succeed)|not implemented)\b"
    ))
    .expect("unresolved re")
});

static VERIFY_PATTERNS: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    vec![
        ("pytest", Regex::new(r"\bpytest\b").expect("pytest re")),
        (
            "unittest",
            Regex::new(r"\bpython3?\s+-m\s+unittest\b").expect("unittest re"),
        ),
        (
            "playwright",
            Regex::new(r"\bplaywright\s+test\b").expect("playwright re"),
        ),
        (
            "node_test",
            Regex::new(
                r"\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b|\bnode\s+--test\b|\b(?:vitest|jest)\b",
            )
            .expect("node_test re"),
        ),
        (
            "dotnet_test",
            Regex::new(r"\bdotnet\s+(?:test|build)\b").expect("dotnet_test re"),
        ),
        ("go_test", Regex::new(r"\bgo\s+test\b").expect("go_test re")),
        (
            "cargo_test",
            Regex::new(r"\bcargo\s+(?:test|check)\b").expect("cargo_test re"),
        ),
        (
            "swift_test",
            Regex::new(r"\b(?:swift\s+test|xcodebuild\b[^\n]*\b(?:test|build))\b")
                .expect("swift_test re"),
        ),
        (
            "jvm_test",
            Regex::new(r"\b(?:\./gradlew|gradle|mvn)\s+(?:test|check|assemble)\b")
                .expect("jvm_test re"),
        ),
        (
            "typecheck",
            Regex::new(r"\b(?:tsc|pyright|mypy)\b").expect("typecheck re"),
        ),
        (
            "linter",
            Regex::new(r"\b(?:ruff|flake8|eslint|biome|swiftlint)\b").expect("linter re"),
        ),
        (
            "build",
            Regex::new(
                r"\b(?:npm|pnpm|yarn|bun|cargo|go)\s+build\b|\bdocker\s+compose\b[^\n]*\bbuild\b",
            )
            .expect("build re"),
        ),
        (
            "http_probe",
            Regex::new(r"\bcurl\b[^\n]*(?:health|localhost|127\.0\.0\.1)").expect("http_probe re"),
        ),
    ]
});

static ERROR_OUTPUT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?:traceback \(most recent call last\)|command exited with code [1-9]|",
        r"\bfailed\b.*(?:\d+\s+failed|exit code [1-9])|\berror:\s+|\bexception:\s+)"
    ))
    .expect("error output re")
});

static USER_CORRECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?:^|\b)(?:",
        r"no[,.!]?\s+(?:don't|do\s+not|stop|that'?s|it'?s|wait|revert|undo|not\s+that|actually|instead)",
        r"|that(?:'s|\s+is)\s+(?:wrong|incorrect|broken|not\s+what\s+i|not\s+right)",
        r"|you\s+(?:broke|missed|forgot|changed\s+the\s+wrong|edited\s+the\s+wrong|deleted\s+the\s+wrong)",
        r"|(?:please\s+)?(?:undo|revert)\s+(?:that|this|those|your\s+(?:change|edit|last))",
        r"|still\s+(?:failing|broken|getting\s+the\s+same\s+error|not\s+working)",
        r"|i\s+(?:asked|meant|said)\s+(?:you\s+)?to\b",
        r"|don't\s+(?:touch|edit|modify|change|delete|remove)\b",
        r")"
    ))
    .expect("user correction re")
});

fn is_shell_tool(name_low: &str) -> bool {
    SHELL_TOOL_NAMES.contains(&name_low)
}

fn is_edit_tool(name_low: &str) -> bool {
    EDIT_SIGNAL_TOOLS.contains(&name_low)
}

fn is_read_only_tool(name_low: &str) -> bool {
    READ_ONLY_SIGNAL_TOOLS.contains(&name_low)
}

fn is_search_tool(name_low: &str) -> bool {
    SEARCH_SIGNAL_TOOLS.contains(&name_low)
}

fn is_write_tool(name_low: &str) -> bool {
    WRITE_SIGNAL_TOOLS.contains(&name_low)
}

fn is_read_touch_tool(name_low: &str) -> bool {
    is_read_only_tool(name_low) || is_search_tool(name_low) || is_write_tool(name_low)
}

fn is_file_mutating_tool(name_low: &str) -> bool {
    is_write_tool(name_low)
        || is_edit_tool(name_low)
        || name_low == "apply_patch"
        || name_low == "patch"
}

fn value_as_nonempty_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(false)) => String::new(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Number(n)) => {
            if n.as_i64() == Some(0) || n.as_f64() == Some(0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(m)) if m.is_empty() => String::new(),
        Some(other) => to_py_json_string(other),
    }
}

fn value_as_plain_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => to_py_json_string(other),
    }
}

fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

pub fn extract_shell_command(tool_name: &str, args_val: Option<&Value>) -> String {
    let low = tool_name.to_ascii_lowercase();
    if !is_shell_tool(&low) {
        return String::new();
    }
    let parsed_owned: Value;
    let obj_val = match args_val {
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) => {
                parsed_owned = v;
                &parsed_owned
            }
            Err(_) => return s.clone(),
        },
        Some(Value::Null) | None => return String::new(),
        Some(other) => other,
    };
    if let Some(obj) = obj_val.as_object() {
        for k in &["command", "cmd", "CommandLine", "script", "input"] {
            if let Some(v) = obj.get(*k) {
                if let Some(s) = v.as_str() {
                    return s.to_string();
                }
                if let Some(arr) = v.as_array() {
                    let parts: Vec<String> =
                        arr.iter().map(|x| value_as_plain_str(Some(x))).collect();
                    return parts.join(" ");
                }
            }
        }
    }
    String::new()
}

pub fn detect_verification(
    messages: &[Value],
    tool_outcomes: &HashMap<String, String>,
) -> Value {
    // Preserve insertion order of call_ids (matching Python dict)
    let mut call_order: Vec<String> = Vec::new();
    let mut call_methods: HashMap<String, Vec<&'static str>> = HashMap::new();

    for msg in messages {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let cid = value_as_nonempty_str(tc.get("id"));
            let fn_obj = tc.get("function").and_then(|v| v.as_object());
            let tname = fn_obj
                .and_then(|f| f.get("name"))
                .map(|v| value_as_nonempty_str(Some(v)))
                .unwrap_or_default();
            let args_v = fn_obj.and_then(|f| f.get("arguments"));
            let cmd = extract_shell_command(&tname, args_v);
            if cmd.is_empty() {
                continue;
            }
            let matched: Vec<&'static str> = VERIFY_PATTERNS
                .iter()
                .filter_map(|(label, pat)| if pat.is_match(&cmd) { Some(*label) } else { None })
                .collect();
            if !matched.is_empty() && !cid.is_empty() {
                if !call_methods.contains_key(&cid) {
                    call_order.push(cid.clone());
                }
                call_methods.insert(cid, matched);
            }
        }
    }

    if call_methods.is_empty() {
        return json!({
            "has_verification": false,
            "status": "none",
            "methods": []
        });
    }

    let mut tool_outputs: HashMap<String, String> = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let cid = value_as_nonempty_str(m.get("tool_call_id"));
            if !cid.is_empty() {
                let content = value_as_nonempty_str(m.get("content"));
                tool_outputs.insert(cid, content);
            }
        }
    }

    let mut passed_methods: BTreeSet<&'static str> = BTreeSet::new();
    let mut any_failed = false;
    let mut last_status = "none";

    for cid in &call_order {
        let Some(methods) = call_methods.get(cid) else {
            continue;
        };
        let outcome = tool_outcomes
            .get(cid)
            .map(|s| s.as_str())
            .unwrap_or("completed");
        let out_text = tool_outputs.get(cid).map(|s| s.as_str()).unwrap_or("");
        let failed = outcome == "error" || ERROR_OUTPUT_RE.is_match(take_chars(out_text, 3000));
        if failed {
            any_failed = true;
            last_status = "failed";
        } else {
            for &m in methods {
                passed_methods.insert(m);
            }
            last_status = "passed";
        }
    }

    let has_verif = last_status == "passed";
    let methods_vec: Vec<&'static str> = passed_methods.into_iter().collect();
    json!({
        "has_verification": has_verif,
        "status": last_status,
        "methods": methods_vec,
        "recovered_after_failure": has_verif && any_failed,
    })
}

fn normalize_signal_path(raw: Option<&Value>) -> String {
    let Some(s) = raw.and_then(|v| v.as_str()) else {
        return String::new();
    };
    let mut p = s.trim().replace('\\', "/");
    if p.is_empty() {
        return String::new();
    }
    while let Some(rest) = p.strip_prefix("/workspace/project/") {
        p = rest.to_string();
    }
    if p == "/workspace/project" {
        return String::new();
    }
    while let Some(rest) = p.strip_prefix("./") {
        p = rest.to_string();
    }
    p.trim_start_matches('/').to_string()
}

fn parse_signal_tool_args(raw_args: Option<&Value>) -> (Map<String, Value>, String) {
    let (obj, norm_str) = match raw_args {
        Some(Value::Object(map)) => (
            map.clone(),
            to_py_json_string_sorted(&Value::Object(map.clone())),
        ),
        Some(Value::String(s)) => {
            let stripped = s.trim();
            match serde_json::from_str::<Value>(stripped) {
                Ok(Value::Object(map)) => {
                    let norm = to_py_json_string_sorted(&Value::Object(map.clone()));
                    (map, norm)
                }
                _ => (Map::new(), stripped.to_string()),
            }
        }
        _ => (Map::new(), String::new()),
    };
    let digest = sha256_hex(&norm_str);
    (obj, digest)
}

fn extract_signal_file_path(args_obj: &Map<String, Value>) -> String {
    for k in PATH_ARG_KEYS {
        if let Some(val) = args_obj.get(*k) {
            if let Some(s) = val.as_str() {
                if !s.trim().is_empty() {
                    let norm = normalize_signal_path(Some(val));
                    if !norm.is_empty() {
                        return norm;
                    }
                }
            }
        }
    }
    String::new()
}

fn record_search_output_paths(out_text: &str, touched_paths: &mut HashSet<String>) {
    if out_text.is_empty() {
        return;
    }
    for line in out_text.lines().take(200) {
        let s = line.trim();
        if s.is_empty() || s.chars().count() > 300 {
            continue;
        }
        let cand = match s.split_once(':') {
            Some((left, _)) => left.trim(),
            None => s,
        };
        if cand.is_empty() || cand.contains(' ') {
            continue;
        }
        let norm = normalize_signal_path(Some(&Value::String(cand.to_string())));
        if !norm.is_empty() && (norm.contains('/') || norm.contains('.')) {
            touched_paths.insert(norm);
        }
    }
}

pub fn validate_tool_call_args_against_schema(
    tool_name: &str,
    args_obj: &Map<String, Value>,
    tool_schemas_by_name: &HashMap<String, Value>,
) -> Vec<String> {
    let mut violations: Vec<String> = Vec::new();
    if args_obj.contains_key("__unparseable_arguments__") {
        return vec!["unparseable_arguments".to_string()];
    }
    let schema = tool_schemas_by_name
        .get(tool_name)
        .or_else(|| tool_schemas_by_name.get(&tool_name.to_ascii_lowercase()));
    let Some(schema_obj) = schema.and_then(|v| v.as_object()) else {
        return violations;
    };
    let fn_obj = schema_obj
        .get("function")
        .and_then(|v| v.as_object())
        .unwrap_or(schema_obj);
    let Some(params) = fn_obj.get("parameters").and_then(|v| v.as_object()) else {
        return violations;
    };
    if let Some(req_keys) = params.get("required").and_then(|v| v.as_array()) {
        for rk in req_keys {
            if let Some(rk_str) = rk.as_str() {
                if !args_obj.contains_key(rk_str) {
                    violations.push(format!("missing_required:{rk_str}"));
                }
            }
        }
    }
    let props = params.get("properties").and_then(|v| v.as_object());
    if let Some(props_map) = props {
        for (k, v) in args_obj {
            if v.is_null() {
                continue;
            }
            let Some(prop_def) = props_map.get(k).and_then(|p| p.as_object()) else {
                continue;
            };
            let Some(expected_t) = prop_def.get("type").and_then(|t| t.as_str()) else {
                continue;
            };
            let matches = match expected_t {
                "string" => v.is_string(),
                "integer" => v.as_i64().is_some() || v.as_u64().is_some(),
                "number" => v.is_number(),
                "boolean" => v.is_boolean(),
                "array" => v.is_array(),
                "object" => v.is_object(),
                _ => continue,
            };
            if !matches {
                violations.push(format!("type_mismatch:{k}:{expected_t}"));
            }
        }
    }
    violations
}

pub fn detect_cache_busting(turn_metrics: &[Value]) -> Value {
    let mut bust_turns: Vec<usize> = Vec::new();
    let mut prev_cr: i64 = 0;
    let mut prev_in: i64 = 0;

    for (idx, tm) in turn_metrics.iter().enumerate() {
        let Some(obj) = tm.as_object() else {
            continue;
        };
        let cr = obj
            .get("cache_read_tokens")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let in_raw = obj
            .get("input_tokens")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let in_t = in_raw + cr;
        if prev_cr >= 2000
            && in_t >= (prev_in as f64 * 0.80) as i64
            && cr < (prev_cr as f64 * 0.25) as i64
        {
            bust_turns.push(idx);
        }
        if cr > 0 || in_t > 0 {
            prev_cr = cr;
            prev_in = in_t;
        }
    }
    let cnt = bust_turns.len();
    json!({
        "cache_bust_turns": bust_turns,
        "cache_bust_count": cnt,
    })
}

pub fn detect_user_corrections(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let n = messages.len();
    for (idx, m) in messages.iter().enumerate() {
        if m.get("role").and_then(|v| v.as_str()) != Some("user") {
            continue;
        }
        let txt_raw = value_as_nonempty_str(m.get("content"));
        let txt = txt_raw.trim();
        if txt.chars().count() < 6 || !USER_CORRECTION_RE.is_match(take_chars(txt, 600)) {
            continue;
        }
        let mut rej_idx: Option<usize> = None;
        for p in (0..idx).rev() {
            let r = messages[p].get("role").and_then(|v| v.as_str());
            if r == Some("assistant") {
                rej_idx = Some(p);
                break;
            }
            if r == Some("user") {
                break;
            }
        }
        let Some(rej) = rej_idx else {
            continue;
        };
        let mut rec_idx: Option<usize> = None;
        for (q, msg_q) in messages.iter().enumerate().take(n).skip(idx + 1) {
            let r = msg_q.get("role").and_then(|v| v.as_str());
            if r == Some("user") {
                break;
            }
            if r == Some("assistant") {
                rec_idx = Some(q);
            }
        }
        if let Some(rec) = rec_idx {
            if rec > idx {
                out.push(json!({
                    "rejected_assistant_idx": rej,
                    "correction_user_idx": idx,
                    "recovery_assistant_idx": rec,
                }));
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ScalarKey {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
}

fn scalar_key_from_opt(v: Option<&Value>) -> ScalarKey {
    match v {
        None | Some(Value::Null) => ScalarKey::Null,
        Some(Value::Bool(b)) => ScalarKey::Bool(*b),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                ScalarKey::Int(i)
            } else if let Some(f) = n.as_f64() {
                if f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                    ScalarKey::Int(f as i64)
                } else {
                    ScalarKey::Str(n.to_string())
                }
            } else {
                ScalarKey::Str(n.to_string())
            }
        }
        Some(Value::String(s)) => ScalarKey::Str(s.clone()),
        Some(other) => ScalarKey::Str(to_py_json_string(other)),
    }
}

fn basename_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

pub fn detect_trajectory_signals(
    messages: &[Value],
    tool_outcomes: Option<&HashMap<String, String>>,
    verification_info: Option<&Value>,
    tool_definitions: Option<&[Value]>,
    turn_metrics: Option<&[Value]>,
) -> Value {
    let mut tool_out_by_id: HashMap<String, String> = HashMap::new();
    let mut tool_msg_err_by_id: HashMap<String, bool> = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let cid = value_as_nonempty_str(m.get("tool_call_id"));
            if !cid.is_empty() {
                tool_out_by_id.insert(cid.clone(), value_as_nonempty_str(m.get("content")));
                let is_err = m
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                tool_msg_err_by_id.insert(cid, is_err);
            }
        }
    }

    let mut effective_outcomes: HashMap<String, String> = tool_outcomes.cloned().unwrap_or_default();

    let mut doom_loop_turns_set: BTreeSet<usize> = BTreeSet::new();
    let mut thrash_turns_set: BTreeSet<usize> = BTreeSet::new();
    let mut blind_edit_turns_set: BTreeSet<usize> = BTreeSet::new();
    let mut invalid_arg_turns_set: BTreeSet<usize> = BTreeSet::new();
    let mut repetition_loop_turns_set: BTreeSet<usize> = BTreeSet::new();

    let mut tool_schemas_by_name: HashMap<String, Value> = HashMap::new();
    if let Some(defs) = tool_definitions {
        for td in defs {
            let Some(td_obj) = td.as_object() else {
                continue;
            };
            let fn_obj = td_obj
                .get("function")
                .and_then(|v| v.as_object())
                .unwrap_or(td_obj);
            let nm = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if !nm.is_empty() {
                tool_schemas_by_name.insert(nm.to_string(), td.clone());
                tool_schemas_by_name.insert(nm.to_ascii_lowercase(), td.clone());
            }
        }
    }

    type SigWinEntry = (usize, usize, bool, Option<String>);
    let mut consec_sig: Option<(String, String)> = None;
    let mut consec_run: Vec<(usize, bool, Option<String>)> = Vec::new();
    let mut sig_window: HashMap<(String, String), Vec<SigWinEntry>> = HashMap::new();

    let mut consec_err_turns: Vec<usize> = Vec::new();
    let mut touched_paths: HashSet<String> = HashSet::new();
    let mut read_counts: HashMap<(String, String, ScalarKey, ScalarKey), usize> = HashMap::new();
    let mut duplicate_read_count: usize = 0;
    let mut has_file_mutation = false;

    let mut assistant_step_idx: usize = 0;

    for (msg_idx, msg) in messages.iter().enumerate() {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let content_str = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let reasoning_str = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if detect_text_repetition_loop(content_str).detected
            || detect_text_repetition_loop_for_reasoning(reasoning_str).detected
        {
            repetition_loop_turns_set.insert(msg_idx);
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        if tcs.is_empty() {
            continue;
        }
        assistant_step_idx += 1;

        for tc in tcs {
            let cid = value_as_nonempty_str(tc.get("id"));
            let fn_obj = tc.get("function").and_then(|v| v.as_object());
            let tname_orig = fn_obj
                .and_then(|f| f.get("name"))
                .map(|v| value_as_nonempty_str(Some(v)))
                .unwrap_or_default();
            let tname_orig_trimmed = tname_orig.trim();
            let tname_low = tname_orig_trimmed.to_ascii_lowercase();
            let raw_args = fn_obj.and_then(|f| f.get("arguments"));
            let default_args = Value::String("{}".to_string());
            let raw_args_eff = raw_args.unwrap_or(&default_args);
            let (args_obj, args_hash) = parse_signal_tool_args(Some(raw_args_eff));

            if (!tool_schemas_by_name.is_empty()
                || args_obj.contains_key("__unparseable_arguments__"))
                && !validate_tool_call_args_against_schema(
                    tname_orig_trimmed,
                    &args_obj,
                    &tool_schemas_by_name,
                )
                .is_empty()
            {
                invalid_arg_turns_set.insert(msg_idx);
            }

            let has_out = !cid.is_empty() && tool_out_by_id.contains_key(&cid);
            let out_text = if has_out {
                tool_out_by_id.get(&cid).map(|s| s.as_str()).unwrap_or("")
            } else {
                ""
            };
            let out_hash = if has_out {
                Some(sha256_hex(take_chars(out_text.trim(), 4000)))
            } else {
                None
            };

            let is_err = if let Some(out_map) = tool_outcomes {
                if let Some(st) = out_map.get(&cid) {
                    st == "error"
                } else {
                    tool_msg_err_by_id.get(&cid).copied().unwrap_or(false)
                }
            } else {
                let mut err = tool_msg_err_by_id.get(&cid).copied().unwrap_or(false);
                if !err && is_shell_tool(&tname_low) && !out_text.is_empty() {
                    err = ERROR_OUTPUT_RE.is_match(take_chars(out_text, 1500));
                }
                if !cid.is_empty() {
                    effective_outcomes.insert(
                        cid.clone(),
                        if err {
                            "error".to_string()
                        } else {
                            "completed".to_string()
                        },
                    );
                }
                err
            };

            // 1. Doom loop: >= 3 consecutive OR >= 4 within 8-assistant-step sliding window
            let sig = (tname_low.clone(), args_hash);
            if consec_sig.as_ref() == Some(&sig) {
                consec_run.push((msg_idx, is_err, out_hash.clone()));
            } else {
                consec_sig = Some(sig.clone());
                consec_run = vec![(msg_idx, is_err, out_hash.clone())];
            }

            if consec_run.len() >= 3 {
                let err_idxs: Vec<usize> = consec_run
                    .iter()
                    .filter_map(|(mi, e, _)| if *e { Some(*mi) } else { None })
                    .collect();
                if err_idxs.len() >= 3 {
                    doom_loop_turns_set.extend(err_idxs);
                } else {
                    let mut by_out: HashMap<&str, Vec<usize>> = HashMap::new();
                    for (mi, _, oh) in &consec_run {
                        if let Some(h) = oh.as_deref() {
                            by_out.entry(h).or_default().push(*mi);
                        }
                    }
                    for idxs in by_out.values() {
                        if idxs.len() >= 3 {
                            doom_loop_turns_set.extend(idxs.iter().copied());
                        }
                    }
                }
            }

            let win = sig_window.entry(sig).or_default();
            win.push((assistant_step_idx, msg_idx, is_err, out_hash));
            let min_step = assistant_step_idx.saturating_sub(7);
            if let Some(first) = win.first() {
                if first.0 < min_step {
                    win.retain(|item| item.0 >= min_step);
                }
            }
            if win.len() >= 4 {
                let win_err_idxs: Vec<usize> = win
                    .iter()
                    .filter_map(|(_, mi, e, _)| if *e { Some(*mi) } else { None })
                    .collect();
                if win_err_idxs.len() >= 4 {
                    doom_loop_turns_set.extend(win_err_idxs);
                } else {
                    let mut win_by_out: HashMap<&str, Vec<usize>> = HashMap::new();
                    for (_, mi, _, oh) in win.iter() {
                        if let Some(h) = oh.as_deref() {
                            win_by_out.entry(h).or_default().push(*mi);
                        }
                    }
                    for idxs in win_by_out.values() {
                        if idxs.len() >= 4 {
                            doom_loop_turns_set.extend(idxs.iter().copied());
                        }
                    }
                }
            }

            // 2. Tool thrash: >= 5 consecutive errored tool calls without an intervening success
            if is_err {
                consec_err_turns.push(msg_idx);
                if consec_err_turns.len() >= 5 {
                    thrash_turns_set.extend(consec_err_turns.iter().copied());
                }
            } else {
                consec_err_turns.clear();
            }

            // 3. Edit without read & 4. Redundant reads & 5. Unverified edits
            let norm_path = extract_signal_file_path(&args_obj);

            if is_read_touch_tool(&tname_low) {
                if !norm_path.is_empty() {
                    touched_paths.insert(norm_path.clone());
                }
                if is_search_tool(&tname_low) && !out_text.is_empty() {
                    record_search_output_paths(out_text, &mut touched_paths);
                }
            }

            if is_edit_tool(&tname_low) && !norm_path.is_empty() {
                if !touched_paths.contains(&norm_path) {
                    blind_edit_turns_set.insert(msg_idx);
                }
                touched_paths.insert(norm_path.clone());
            }

            if is_read_only_tool(&tname_low) {
                if !norm_path.is_empty() {
                    let raw_offset = args_obj
                        .get("offset")
                        .or_else(|| args_obj.get("StartLine"))
                        .or_else(|| args_obj.get("start_line"));
                    let raw_limit = args_obj
                        .get("limit")
                        .or_else(|| args_obj.get("EndLine"))
                        .or_else(|| args_obj.get("end_line"));
                    let rkey = (
                        tname_low.clone(),
                        norm_path.clone(),
                        scalar_key_from_opt(raw_offset),
                        scalar_key_from_opt(raw_limit),
                    );
                    let cnt = read_counts.entry(rkey).or_insert(0);
                    *cnt += 1;
                    if *cnt >= 3 {
                        duplicate_read_count += 1;
                    }
                }
            } else if is_file_mutating_tool(&tname_low) {
                if !norm_path.is_empty() {
                    read_counts.retain(|k, _| k.1 != norm_path);
                } else {
                    let raw_str = match raw_args_eff {
                        Value::String(s) => s.clone(),
                        other => to_py_json_string(other),
                    };
                    read_counts.retain(|k, _| {
                        !(raw_str.contains(&k.1) || raw_str.contains(basename_of(&k.1)))
                    });
                }
            } else if is_shell_tool(&tname_low) && !read_counts.is_empty() {
                let cmd = extract_shell_command(&tname_low, Some(raw_args_eff));
                if !cmd.is_empty() {
                    read_counts.retain(|k, _| {
                        !(cmd.contains(&k.1) || cmd.contains(basename_of(&k.1)))
                    });
                }
            }

            if is_file_mutating_tool(&tname_low) {
                has_file_mutation = true;
            }
        }
    }

    let mut flags: Vec<&'static str> = Vec::new();
    let doom_loop_turns: Vec<usize> = doom_loop_turns_set.into_iter().collect();
    let thrash_turns: Vec<usize> = thrash_turns_set.into_iter().collect();
    let blind_edit_turns: Vec<usize> = blind_edit_turns_set.into_iter().collect();
    let invalid_arg_turns: Vec<usize> = invalid_arg_turns_set.into_iter().collect();
    let repetition_loop_turns: Vec<usize> = repetition_loop_turns_set.into_iter().collect();
    let cache_bust_info = detect_cache_busting(turn_metrics.unwrap_or(&[]));
    let corrected_turns = detect_user_corrections(messages);

    if !doom_loop_turns.is_empty() {
        flags.push("doom_loop");
    }
    if !thrash_turns.is_empty() {
        flags.push("tool_thrash");
    }
    if !blind_edit_turns.is_empty() {
        flags.push("edit_without_read");
    }
    if duplicate_read_count > 0 {
        flags.push("redundant_reads");
    }
    if !invalid_arg_turns.is_empty() {
        flags.push("invalid_tool_args");
    }
    if !repetition_loop_turns.is_empty() {
        flags.push("repetition_loop");
    }
    let cache_bust_count = cache_bust_info
        .get("cache_bust_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if cache_bust_count > 0 {
        flags.push("cache_busting");
    }
    if !corrected_turns.is_empty() {
        flags.push("user_correction");
    }
    if has_file_mutation {
        let computed_verif;
        let verif_obj = match verification_info {
            Some(v) => v,
            None => {
                computed_verif = detect_verification(messages, &effective_outcomes);
                &computed_verif
            }
        };
        if !verif_obj
            .get("has_verification")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            flags.push("unverified_edits");
        }
    }

    json!({
        "flags": flags,
        "doom_loop_turns": doom_loop_turns,
        "thrash_turns": thrash_turns,
        "blind_edit_turns": blind_edit_turns,
        "invalid_arg_turns": invalid_arg_turns,
        "repetition_loop_turns": repetition_loop_turns,
        "duplicate_read_count": duplicate_read_count,
        "cache_bust_turns": cache_bust_info.get("cache_bust_turns").cloned().unwrap_or_else(|| json!([])),
        "cache_bust_count": cache_bust_count,
        "corrected_turns": corrected_turns,
    })
}

pub fn derive_outcome_and_verdict(
    messages: &[Value],
    tool_outcomes: &HashMap<String, String>,
    tool_definitions: Option<&[Value]>,
    turn_metrics: Option<&[Value]>,
) -> (String, Value, Value) {
    let verif = detect_verification(messages, tool_outcomes);
    let has_verification = verif
        .get("has_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let sig_info = detect_trajectory_signals(
        messages,
        Some(tool_outcomes),
        Some(&verif),
        tool_definitions,
        turn_metrics,
    );
    let sig_flags: Vec<String> = sig_info
        .get("flags")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let final_msg = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"));
    let final_raw = final_msg
        .map(|m| value_as_nonempty_str(m.get("content")))
        .unwrap_or_default();
    let final_clean = THINK_BLOCK_RE.replace_all(&final_raw, "").trim().to_string();
    let final_has_tcs = final_msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    let ended_mid_tool = final_has_tcs && final_clean.is_empty();

    let errors = tool_outcomes.values().filter(|v| v.as_str() == "error").count();
    let successes = tool_outcomes
        .values()
        .filter(|v| v.as_str() == "completed")
        .count();
    let tool_calls: usize = messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        .map(|m| {
            m.get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0)
        })
        .sum();
    let user_turns = messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .count();

    let final_clean_chars = final_clean.chars().count();
    let substantive = final_clean_chars >= 30;
    let unresolved = UNRESOLVED_RE.is_match(&final_clean);

    let mut score: i32 = 3;
    let mut signals: Vec<String> = Vec::new();
    if has_verification {
        score += 1;
        let methods: Vec<&str> = verif
            .get("methods")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).take(3).collect())
            .unwrap_or_default();
        signals.push(format!("verified ({})", methods.join(", ")));
    }
    let recovered_after_failure = verif
        .get("recovered_after_failure")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if tool_calls > 0 && substantive && errors == 0 {
        score += 1;
        signals.push("clean tool run, substantive final".to_string());
    } else if tool_calls >= 2 && substantive && recovered_after_failure {
        score += 1;
        signals.push("recovered from failure & verified".to_string());
    }
    if !substantive {
        score -= 1;
        signals.push("final message not substantive".to_string());
    }
    if ended_mid_tool {
        score -= 1;
        signals.push("ended mid-tool call".to_string());
    }
    if tool_calls == 0 && user_turns <= 1 && final_clean_chars < 120 {
        score -= 1;
        signals.push("trivial non-agentic turn".to_string());
    }
    if errors > successes && tool_calls > 0 {
        score -= 1;
        signals.push(format!("{errors} tool error(s) vs {successes} success(es)"));
    }
    if sig_flags.iter().any(|f| f == "doom_loop" || f == "tool_thrash") {
        score -= 1;
        signals.push("doom-loop / tool thrashing detected".to_string());
    }
    let verif_status = verif.get("status").and_then(|v| v.as_str()).unwrap_or("none");
    if unresolved || verif_status == "failed" {
        score = score.min(2);
        signals.push("unresolved or failing verification".to_string());
    }

    score = score.clamp(1, 5);

    let outcome = if unresolved || ended_mid_tool || score <= 1 {
        if errors > 0 || unresolved || verif_status == "failed" {
            "failure"
        } else {
            "unknown"
        }
    } else if score >= 4 || (substantive && errors <= successes) {
        "success"
    } else if score == 3 {
        "partial"
    } else {
        "failure"
    };

    let tool_efficiency = if sig_flags
        .iter()
        .any(|f| f == "doom_loop" || f == "tool_thrash" || f == "redundant_reads")
    {
        "low"
    } else if tool_calls > 0 && errors == 0 {
        "high"
    } else {
        "medium"
    };
    let tool_correctness = if tool_calls > 0 && errors > successes {
        "no"
    } else if errors > 0 {
        "partial"
    } else {
        "yes"
    };
    let goal_completeness = if score >= 4 {
        "full"
    } else if score == 3 {
        "partial"
    } else {
        "failed"
    };

    let reason = if signals.is_empty() {
        "heuristic: standard trajectory".to_string()
    } else {
        format!("heuristic: {}", signals.join("; "))
    };

    let verdict = json!({
        "score": score,
        "completed": substantive && !unresolved && !ended_mid_tool && score >= 3,
        "topic": "",
        "reason": reason,
        "method": "heuristic",
        "signals": sig_flags,
        "tool_efficiency": tool_efficiency,
        "tool_correctness": tool_correctness,
        "user_frustration": "none",
        "goal_completeness": goal_completeness,
        "_signals_detail": sig_info,
    });

    (outcome.to_string(), verif, verdict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsers::tool_catalog::get_known_harness_tools;

    #[test]
    fn test_signals_and_verdict_basics() {
        let tools = get_known_harness_tools("claude-code");
        let tm = vec![
            json!({"input_tokens": 500, "cache_read_tokens": 8000}),
            json!({"input_tokens": 600, "cache_read_tokens": 8400}),
            json!({"input_tokens": 8800, "cache_read_tokens": 500}),
        ];
        let msgs = vec![
            json!({"role": "user", "content": "Refactor src/app.py to use async handlers."}),
            json!({
                "role": "assistant",
                "content": "I rewrote src/app.py using sync threads instead.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{\"timeout\": \"bad\"}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "user", "content": "No, don't use threads — that's wrong, use asyncio coroutines instead."}),
            json!({"role": "assistant", "content": "Good catch — switched src/app.py to asyncio async def handlers and verified."}),
        ];
        let mut outcomes = HashMap::new();
        outcomes.insert("c1".to_string(), "completed".to_string());
        let sig = detect_trajectory_signals(&msgs, Some(&outcomes), None, Some(&tools), Some(&tm));
        let flags: Vec<&str> = sig["flags"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(flags.contains(&"invalid_tool_args"));
        assert!(flags.contains(&"cache_busting"));
        assert!(flags.contains(&"user_correction"));
    }

    #[test]
    fn test_detect_text_repetition_loop_and_code_table_guards() {
        // 1. Degenerative CoT line loop inside <think>
        let cot_loop = "<think>\nPlanning the formatter fix.\nStill writing the formatter code...\nStill writing the formatter code...\nStill writing the formatter code...\nStill writing the formatter code...\n</think>\nHere is the final patch.";
        let res = detect_text_repetition_loop(cot_loop);
        assert!(res.detected);
        assert!(res.repeat_count >= 3);

        // 2. Sliding 8-word shingle loop inside <think>
        let shingle_loop = "<think>\nStill working out the lazy zstd wrapper, this time checking headers.\nStill working out the lazy zstd wrapper, this time checking trailers.\nStill working out the lazy zstd wrapper, this time checking framing.\nStill working out the lazy zstd wrapper, this time checking buffers.\n</think>\nDone.";
        let res_ng = detect_text_repetition_loop(shingle_loop);
        assert!(res_ng.detected);
        assert_eq!(res_ng.reason.as_deref(), Some("ngram8_think"));

        // 3. Consecutive repeated sentences in visible prose
        let sent_loop = "We verify the invariant across all worker threads carefully. We verify the invariant across all worker threads carefully. We verify the invariant across all worker threads carefully.";
        let res_s = detect_text_repetition_loop(sent_loop);
        assert!(res_s.detected);

        // 4. CUDA #pragma unroll & normal code block MUST NOT trigger false positive
        let cuda_code = "Here is the optimized Blackwell kernel:\n```cuda\n#pragma unroll\nfor (int i = 0; i < 4; ++i) { acc[i] += val[i]; }\n#pragma unroll\nfor (int i = 0; i < 4; ++i) { acc[i] += val[i]; }\n#pragma unroll\nfor (int i = 0; i < 4; ++i) { acc[i] += val[i]; }\n#pragma unroll\nfor (int i = 0; i < 4; ++i) { acc[i] += val[i]; }\n#pragma unroll\nfor (int i = 0; i < 4; ++i) { acc[i] += val[i]; }\n```\nBenchmark shows 2.1x speedup.";
        assert!(!detect_text_repetition_loop(cuda_code).detected);

        // 5. Markdown table with repeated rows MUST NOT trigger false positive
        let md_table = "| Team | W | D | L | Pts |\n|---|---|---|---|---|\n| A | 2 | 1 | 2 | 5 |\n| B | 2 | 1 | 2 | 5 |\n| C | 2 | 1 | 2 | 5 |\n| D | 2 | 1 | 2 | 5 |\n| E | 2 | 1 | 2 | 5 |\n| F | 2 | 1 | 2 | 5 |\n";
        assert!(!detect_text_repetition_loop(md_table).detected);

        // 6. Emits `repetition_loop` flag in detect_trajectory_signals (even without tool_calls)
        let msgs = vec![
            json!({"role": "user", "content": "Write a fused Triton kernel."}),
            json!({
                "role": "assistant",
                "reasoning_content": "Still writing the Triton kernel...\nStill writing the Triton kernel...\nStill writing the Triton kernel...\nStill writing the Triton kernel...",
                "content": "Here is the kernel."
            }),
        ];
        let sig = detect_trajectory_signals(&msgs, None, None, None, None);
        let flags: Vec<&str> = sig["flags"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(flags.contains(&"repetition_loop"));
        assert_eq!(sig["repetition_loop_turns"], json!([1]));
    }

    #[test]
    fn test_classify_infra_error() {
        assert_eq!(
            classify_infra_error("", Some("test_failed:ModuleNotFoundError: No module named 'scipy'")),
            Some("missing_python_module")
        );
        assert_eq!(
            classify_infra_error("bash: cargo: command not found", None),
            Some("missing_package_or_binary")
        );
        assert_eq!(
            classify_infra_error(
                "",
                Some("test_failed:subprocess.CalledProcessError: Command '['python3', '-m', 'pip', 'install', '--quiet', 'django']'")
            ),
            Some("missing_package_or_binary")
        );
        assert_eq!(
            classify_infra_error("ImportError: cannot import name 'foo' from 'bar'", None),
            Some("missing_package_or_binary")
        );
        assert_eq!(
            classify_infra_error("ENOENT: no such file or directory, spawn git", None),
            Some("missing_package_or_binary")
        );
        assert_eq!(
            classify_infra_error("dial tcp 127.0.0.1:5432: ECONNREFUSED", None),
            Some("sandbox_network_or_timeout")
        );
        assert_eq!(
            classify_infra_error("socket.gaierror: Temporary failure in name resolution", None),
            Some("sandbox_network_or_timeout")
        );
        assert_eq!(
            classify_infra_error("OSError: [Errno 28] No space left on device", None),
            Some("sandbox_permission_or_disk")
        );
        assert_eq!(
            classify_infra_error("PermissionError: [Errno 13] Permission denied: '/etc/hosts'", None),
            Some("sandbox_permission_or_disk")
        );
        // Model mistakes must NOT be classified as infra errors
        assert_eq!(
            classify_infra_error("AssertionError: expected 42, got 41", Some("math_mismatch")),
            None
        );
        assert_eq!(
            classify_infra_error("SyntaxError: invalid syntax", Some("kernel_syntax_error:invalid syntax")),
            None
        );
    }

    #[test]
    fn test_split_inline_think_and_reasoning_fidelity() {
        let (r, v) = split_inline_think("<think>\nStep 1: check bounds.\n</think>\nFinal answer: 42.");
        assert_eq!(r.as_deref(), Some("Step 1: check bounds."));
        assert_eq!(v, "Final answer: 42.");

        let (r2, v2) = split_inline_think("No think tags here.");
        assert!(r2.is_none());
        assert_eq!(v2, "No think tags here.");

        let (r3, v3) = split_inline_think("<think>First.</think> Mid <think>Second.</think> End.");
        assert_eq!(r3.as_deref(), Some("First.\n\nSecond."));
        assert_eq!(v3, "Mid End.");

        assert_eq!(detect_reasoning_fidelity("anthropic/claude-opus-5-5", "   "), "none");
        assert_eq!(
            detect_reasoning_fidelity("anthropic/claude-opus-5-5", "I'm trying to recall the exact commit for this fix."),
            "summarized"
        );
        assert_eq!(
            detect_reasoning_fidelity("anthropic/claude-fable-5-2", "Thinking Process:\n1. Inspect AST"),
            "summarized"
        );
        assert_eq!(
            detect_reasoning_fidelity("unknown", "Still writing the CUDA kernel..."),
            "summarized"
        );
        assert_eq!(
            detect_reasoning_fidelity(
                "antigravity/gemini-4-neon",
                "The primary optimization exploits the slice immediately following conv3d, eliminating redundant memory traffic."
            ),
            "full_cot"
        );
        assert_eq!(
            detect_reasoning_fidelity(
                "anthropic/claude-opus-5-5",
                "Let's derive the recurrence relation carefully: for n >= 2, a(n) = 2*a(n-1) + 1."
            ),
            "full_cot"
        );
    }

    #[test]
    #[ignore = "Requires ATC_OF10K_DIR pointing to OpenFrontier-10K JSONL exports"]
    fn bench_openfrontier_10k_ground_truth() {
        use std::fs::File;
        use std::io::{BufRead, BufReader};
        use std::path::PathBuf;

        let dir = PathBuf::from(
            std::env::var("ATC_OF10K_DIR").expect("set ATC_OF10K_DIR to OpenFrontier-10K dir"),
        );

        // 1. preferences.jsonl: repetition-loop & infra-error benchmarks
        let pref_file = File::open(dir.join("preferences.jsonl")).expect("open preferences.jsonl");
        let (mut l_tp, mut l_fp, mut l_fn, mut l_tn) = (0usize, 0usize, 0usize, 0usize);
        let (mut la_tp, mut la_fp, mut la_fn, mut la_tn) = (0usize, 0usize, 0usize, 0usize);
        let (mut i_tp, mut i_fp, mut i_fn, mut i_tn) = (0usize, 0usize, 0usize, 0usize);
        let mut chosen_loops = 0usize;
        let mut pref_total = 0usize;

        for line in BufReader::new(pref_file).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(&line).unwrap();
            pref_total += 1;
            let rr = row.get("rejected_reason").and_then(|v| v.as_str()).unwrap_or("");
            let is_infra_gt = row.get("is_infra_error").and_then(|v| v.as_bool()).unwrap_or(false);
            let rej_asst = row
                .get("rejected")
                .and_then(|v| v.as_array())
                .and_then(|a| a.last())
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let chosen_asst = row
                .get("chosen")
                .and_then(|v| v.as_array())
                .and_then(|a| a.last())
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");

            let loop_gt = rr.starts_with("loop_detected");
            let loop_all_gt = loop_gt || rr == "trace_loop" || rr == "too_short_or_loop";
            let loop_pred = detect_text_repetition_loop(rej_asst).detected;
            match (loop_gt, loop_pred) {
                (true, true) => l_tp += 1,
                (false, true) => l_fp += 1,
                (true, false) => l_fn += 1,
                (false, false) => l_tn += 1,
            }
            match (loop_all_gt, loop_pred) {
                (true, true) => la_tp += 1,
                (false, true) => la_fp += 1,
                (true, false) => la_fn += 1,
                (false, false) => la_tn += 1,
            }
            if detect_text_repetition_loop(chosen_asst).detected {
                chosen_loops += 1;
            }

            let infra_pred = classify_infra_error("", Some(rr)).is_some();
            match (is_infra_gt, infra_pred) {
                (true, true) => i_tp += 1,
                (false, true) => i_fp += 1,
                (true, false) => i_fn += 1,
                (false, false) => i_tn += 1,
            }
        }

        let l_prec = l_tp as f64 / (l_tp + l_fp).max(1) as f64;
        let l_rec = l_tp as f64 / (l_tp + l_fn).max(1) as f64;
        let la_prec = la_tp as f64 / (la_tp + la_fp).max(1) as f64;
        let la_rec = la_tp as f64 / (la_tp + la_fn).max(1) as f64;
        let i_prec = i_tp as f64 / (i_tp + i_fp).max(1) as f64;
        let i_rec = i_tp as f64 / (i_tp + i_fn).max(1) as f64;

        println!("=== preferences.jsonl (N={pref_total}) ===");
        println!("Repetition loop [loop_detected:*]: TP={l_tp} FP={l_fp} FN={l_fn} TN={l_tn} Prec={:.2}% Rec={:.2}%", l_prec * 100.0, l_rec * 100.0);
        println!("Repetition loop [all *loop*]:      TP={la_tp} FP={la_fp} FN={la_fn} TN={la_tn} Prec={:.2}% Rec={:.2}%", la_prec * 100.0, la_rec * 100.0);
        println!("Chosen unflagged loops caught: {chosen_loops} / {pref_total}");
        println!("Infra error:                       TP={i_tp} FP={i_fp} FN={i_fn} TN={i_tn} Prec={:.2}% Rec={:.2}%", i_prec * 100.0, i_rec * 100.0);

        // 2. default.jsonl: privacy zero-leak on of10k_000615, tech_tags_external, reasoning_fidelity
        let def_file = File::open(dir.join("default.jsonl")).expect("open default.jsonl");
        let mut def_total = 0usize;
        let mut pem_leaks_after_scrub = 0usize;
        let mut kernel_total = 0usize;
        let mut kernel_gpu_tagged = 0usize;
        let mut term_total = 0usize;
        let mut term_tagged = 0usize;
        let mut cyber_total = 0usize;
        let mut cyber_tagged = 0usize;
        let mut math_total = 0usize;
        let mut math_tagged = 0usize;
        let mut fidelity_by_model: HashMap<(String, &'static str), usize> = HashMap::new();

        for line in BufReader::new(def_file).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(&line).unwrap();
            def_total += 1;
            let id = row.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let domain = row.get("domain").and_then(|v| v.as_str()).unwrap_or("");
            let model = row.get("model").and_then(|v| v.as_str()).unwrap_or("unknown");
            let msgs = row
                .get("messages")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            if id == "of10k_000615" {
                let mut fw = crate::privacy::SessionPrivacyFirewall::new(id, None, &[], None, None, Some("bench"));
                let scrubbed = fw.scrub_messages(msgs);
                let ser = serde_json::to_string(&scrubbed).unwrap();
                let leaks = crate::privacy::verify_zero_leaks(&ser, None);
                if leaks.iter().any(|l| l.contains("PEM")) {
                    pem_leaks_after_scrub += 1;
                }
                println!("of10k_000615 verify_zero_leaks after scrub: {leaks:?}");
            }

            let tags = crate::tech_tags::detect_tech_tags_external(msgs, domain, "");
            match domain {
                "kernel" => {
                    kernel_total += 1;
                    if tags.iter().any(|t| t == "shaders-gpu") {
                        kernel_gpu_tagged += 1;
                    }
                }
                "terminal_code" => {
                    term_total += 1;
                    if !tags.is_empty() {
                        term_tagged += 1;
                    }
                }
                "cyber" => {
                    cyber_total += 1;
                    if !tags.is_empty() {
                        cyber_tagged += 1;
                    }
                }
                "ml_math" => {
                    math_total += 1;
                    if !tags.is_empty() {
                        math_tagged += 1;
                    }
                }
                _ => {}
            }

            let asst_content = msgs
                .last()
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let (think_opt, _) = split_inline_think(asst_content);
            let fid = detect_reasoning_fidelity(model, think_opt.as_deref().unwrap_or(""));
            *fidelity_by_model.entry((model.to_string(), fid)).or_insert(0) += 1;
        }

        println!("=== default.jsonl (N={def_total}) ===");
        println!("of10k_000615 PEM false positives: {pem_leaks_after_scrub}");
        println!("kernel shaders-gpu: {kernel_gpu_tagged} / {kernel_total} ({:.1}%)", 100.0 * kernel_gpu_tagged as f64 / kernel_total.max(1) as f64);
        println!("terminal_code tagged: {term_tagged} / {term_total} ({:.1}%)", 100.0 * term_tagged as f64 / term_total.max(1) as f64);
        println!("cyber tagged: {cyber_tagged} / {cyber_total} ({:.1}%)", 100.0 * cyber_tagged as f64 / cyber_total.max(1) as f64);
        println!("ml_math tagged (FP check): {math_tagged} / {math_total} ({:.2}%)", 100.0 * math_tagged as f64 / math_total.max(1) as f64);
        let mut fid_sorted: Vec<_> = fidelity_by_model.into_iter().collect();
        fid_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for ((m, f), c) in fid_sorted {
            println!("  fidelity {m:32} {f:10}: {c}");
        }

        assert!(l_prec >= 0.90, "precision below 90%: {l_prec}");
        assert!(l_rec >= 0.80, "recall below 80%: {l_rec}");
        assert_eq!(i_tp, 422);
        assert_eq!(i_fp, 0);
        assert_eq!(pem_leaks_after_scrub, 0);
    }
}
