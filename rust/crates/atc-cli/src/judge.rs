//! Async OpenAI-compatible LLM Quality Judge, Semantic PII Auditor, and Tech-Stack Verifier.
//!
//! 100% behavioral parity with `JudgeClient` and helpers in `src/curation.py` + `src/db.py`:
//! - Keep-alive pooled `reqwest::Client` (`rustls-tls`)
//! - Pre-flight `/models` reachability probe / Heuristic-Only circuit breaker
//! - Full 2-pass chunked LLM Judge (`judge_session`):
//!   - Pass 1: multi-axis quality verdict (1–5★), `task_type`, `difficulty`, `topic`,
//!     `user_frustration`, `tech_stacks`, `reason`, initial PII audit
//!   - Pass 2: bounded-concurrency (`tokio::sync::Semaphore`) full-coverage PII/secret chunk sweep
//!     with SHA-256 clean-chunk memoization (`metadata.pii_clean_chunks`) and mid-run cancellation
//! - 1-shot LLM SFT tech-stack verifier (`verify_tech_tags`) using structured tech evidence headers

use atc_core::curation::detect_verification;
use atc_core::tech_tags::detect_tech_tags;
use atc_db::schema::{is_legacy_judge_prompt, CANONICAL_TECH_SLUGS_DOC};
use atc_db::{normalize_llm_tech_list, JUDGE_SYSTEM};
use futures_util::stream::{FuturesUnordered, StreamExt};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

pub const DEFAULT_BASE_URL: &str = "http://host.docker.internal:4000/v1";
pub const DEFAULT_MODEL: &str = "GLM-5.3-Flash-EXL3";
pub const DEFAULT_TIMEOUT_SEC: u64 = 120;

pub const TECH_VERIFY_SYSTEM: &str = concat!(
    "You are a strict SFT dataset tech-stack verifier for coding-agent trajectories. ",
    "Your job is to determine WHICH programming languages/frameworks this trajectory would genuinely train a stack-specialized coding model on. ",
    "Reply with ONLY a JSON object matching this exact structure:\n",
    r#"{"reason": "<one concise sentence explaining which stacks were substantively worked on vs dropped>", "#,
    r#""tech_stacks": ["<canonical_slug>"]}"#,
    "\n\n",
    "Canonical slugs (use these exact names whenever applicable):\n`",
    "python, mlx, pytorch, swift, android-kotlin, java, dotnet, react, typescript, javascript, web-html-css, ",
    "rust, go, cpp-c, godot, blender-3d, unity, flutter-dart, ruby, php, elixir, zig, lua, shaders-gpu, ",
    "terraform-iac, docker-devops, sql-db, scala, clojure, haskell, julia, solidity, astro, svelte, vue, r-lang, nim, ocaml",
    "`\n\n",
    "Strict SFT Training Relevance Rules:\n",
    "1. INCLUDE a stack ONLY if the agent substantively wrote, edited, debugged, architected, queried, or actively built/tested code or technical configuration IN that stack.\n",
    "2. DROP speculative discovery probes (`cat package.json 2>/dev/null`, `ls`, `rg -g Cargo.toml`, non-existent files).\n",
    "3. DROP untouched monorepo sibling stacks: e.g., if a monorepo contains both C# (`.cs`/`.csproj`) and React/TS (`web/`), but THIS trajectory ONLY modified/debugged C# backend files (even if `AGENTS.md` mentions React or `npm run build` ran as a passive repo check), output ONLY `[\"dotnet\"]` (plus `\"sql-db\"` ONLY if SQL/EF queries or migrations were actually worked on).\n",
    "4. TypeScript vs JavaScript precision: if a frontend task writes `.ts`/`.tsx` TypeScript/React code without writing vanilla `.js`/`.mjs`/`.cjs` code, tag `\"typescript\"` (and `\"react\"` if React/JSX/TSX), NOT `\"javascript\"` just because `package.json` or `npm` was used.\n",
    "5. DROP ephemeral shell helper one-liners (`python3 -c`, `python3 - <<EOF`, `node -e`) when used merely as `jq`/`sed`/regex utilities while working on another language.\n",
    "6. DROP stacks that only appear inside prompt templates, benchmark descriptions, regex tables, documentation strings, or passing comparisons.\n",
    "7. If the trajectory is a pure operational app launch/stop (e.g., launching a game binary without writing, editing, or debugging code/scripts), general web/shopping research, SSH/OS housekeeping, or `non_coding`, output `\"tech_stacks\": []`.\n",
    "8. Keep internal thinking ultra-brief (<35 words) and output the JSON object immediately."
);

pub const PII_CHUNK_SYSTEM: &str = concat!(
    "You are a dedicated full-coverage semantic PII & sensitive-domain scanner for software-agent trajectories ",
    "(modeled on Presidio + Faker entity shielding). Inspect EVERY line of this transcript chunk and reply with ONLY JSON:\n",
    r#"{"pii_clean": <true|false>, "#,
    r#""sensitive_domain": <true|false>, "#,
    r#""pii_findings": ["<category-only description — NEVER echo raw names, companies, or digits here>"], "#,
    r#""pii_replacements": [{"find": "<exact literal substring from chunk, >= 4 chars>", "replace": "<realistic synthetic surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}"#,
    "\n\n",
    "Rules:\n",
    "1. Ignore programming syntax, C#/TypeScript/Python class/method/package names (`MediatR`, `Polly`, `FluentValidation`, `React`, `Tailwind`, `xUnit`, `Scalar`), UUIDs, git SHAs, and ALREADY-sanitized surrogates (`/workspace/project`, `dev`, `*@example.com`, `*.example.com`, `10.10.0.*`, `GB000000000`, `GB00EXAM*`, `0000_example_doc_id`, `00000000`, `EXAMPLE_REDACTED`, `4111-1111-1111-1111`, `QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `test_secret_*`, `tok_test_0000*`, `local_dev_pw`).\n",
    "2. Flag `pii_clean: false` and list EVERY exact raw literal in `pii_replacements` if you see ANY real person name (`person_name`), private client/vendor/employer/accountant company (`org_name`), street/postal address (`location`), real bank/tax/VAT/company/invoice number (`financial_id`), private non-example hostname/domain (`hostname`), or live password/credential (`secret`).\n",
    "3. Set `sensitive_domain: true` ONLY if this chunk contains REAL personal or client banking transactions, `.ofx`/bank statements, real tax/VAT accounting filings, real customer/supplier invoices, payroll/HR, medical/legal records, or personal webmail/inbox messages (NOT source code or unit tests for a ledger/billing software project using synthetic test data).\n",
    "4. NEVER repeat raw names or numbers inside `pii_findings`. Keep internal thinking brief (<80 words) and output JSON immediately."
);

static JSON_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\{.*\}").expect("json block re"));
static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("think block re"));
static PII_SIGNAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:\b(?:invoice|vat|hmrc|statement|acctid|iban|sort\s*code|payroll|gmail|mail\.google|drive\.google|dear\s+[a-z]|kind\s+regards|limited|ltd\b|llc\b|plc\b|account\s*number|remittance)\b|[£€]|\bGBP\b)",
    )
    .expect("pii signal re")
});
static PROPER_NOUN_PAIR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b").expect("proper noun re"));
static BOILERPLATE_BUILD_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:Determining projects to restore|Restored\s+/|All projects are up-to-date|Build succeeded\.|0 Warning\(s\)|0 Error\(s\)|Time Elapsed\s+\d|node_modules/|dist/assets/)",
    )
    .expect("boilerplate build re")
});
static BASE64_BLOB_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9+/=]{220,}").expect("base64 blob re"));
static NORM_DOM_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:ref|uid)[_=-]?\d+(?:_\d+)?\b").expect("dom ref re"));
static LONG_LINE_PII_SIGNAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:@|https?://|/users/|/home/|\\users\\|\b(?:name|author|owner|client|company|ltd|limited|inc|gmbh|corp|email|phone|mobile|tel|address|street|road|postcode|iban|vat|utr|hmrc|invoice|account|secret|token|apikey|api_key|password|passwd|bearer)\b)",
    )
    .expect("long line pii signal re")
});

// Tech evidence regexes matching `src/db.py::extract_tech_evidence`
static CODE_FENCE_LANG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"```([a-zA-Z0-9_+#-]+)\s*\n").expect("code fence lang re"));
static FAST_JSON_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""(?:path|file_path|filePath|Path|TargetFile|AbsolutePath|file|filename|notebook_path)"\s*:\s*"([^"\\]{1,300})""#)
        .expect("fast json path re")
});
static APPLY_PATCH_FILE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+(.+)$").expect("apply patch re")
});
static SHELL_REDIRECT_WRITE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:cat|tee)\s+(?:<<[-']?\w+['\"]?\s*)?>+\s*['"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})['"]?"#)
        .expect("shell redirect write re")
});
static SILENCED_FILE_PROBE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:cat|ls|head|tail|stat|file|test|\[)\b[^;&|\n]{0,200}2>\s*/dev/null")
        .expect("silenced file probe re")
});
static TOOL_FILE_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:no such file or directory|\benoent\b|file not found|does not exist|cannot stat|cannot access|not a directory)")
        .expect("tool file error re")
});
static INLINE_PY_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+(?:-c\b|-(?:\s+["']?\$?[^\s"']+)?\s*<<)"#)
        .expect("inline py helper re")
});
static INLINE_PY_ONELINER_STRIP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+-c\s+(?:'[^']*'|"[^"]*")"#)
        .expect("inline py oneliner re")
});
static INLINE_PY_HEREDOC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\bpython3?\b[^\n]*<<-?\s*['"]?([A-Za-z0-9_]+)['"]?"#).expect("py heredoc re")
});
static INLINE_PY_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bpython3?\b").expect("py split re"));
static TMP_PY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)(?:/private)?/tmp/[^\s"']*\.py\b"#).expect("tmp py re"));
static INLINE_NODE_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])node\s+(?:-[ec]|--eval|--check)\b(?:\s+(?:'[^']*'|\"[^\"]*\"))?"#)
        .expect("inline node helper re")
});
static INLINE_OTHER_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:ruby\s+-e|php\s+-r)\b(?:\s+(?:'[^']*'|\"[^\"]*\"))?"#)
        .expect("inline other helper re")
});
static ACTIVE_BUILD_EXEC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:",
        r"pytest|pyright|mypy|ruff|uv\s+(?:run|sync|pip|add|venv)|pip3?\s+install|python3?\s+(?:-m\s+\w+|[A-Za-z0-9_./-]+\.py)\b|",
        r"dotnet\s+(?:build|test|run|restore|publish|ef|add|new|watch)|",
        r"cargo\s+(?:build|test|check|clippy|run|bench)|rustc\b|",
        r"go\s+(?:build|test|run|mod|vet|generate)|",
        r"(?:npm|pnpm|yarn|bun)\s+(?:run|test|install|build|exec|create|ci)|",
        r"node\s+(?:--test\b|[A-Za-z0-9_./-]+\.m?c?js\b)|tsc\b|vitest\b|jest\b|playwright\s+test|vite\s+(?:build|dev)|",
        r"xcodebuild\b|xcrun\s+simctl|swift\s+(?:build|test|package|run)|",
        r"(?:\./)?gradlew?\b|mvn\s+(?:test|package|compile|verify|install)|",
        r"cmake\b|clang\+\+|g\+\+|gcc\b|nvcc\b|",
        r"godot\b|blender\b|flutter\s+(?:test|build|run|pub)|",
        r"bundle\s+exec|rspec\b|phpunit\b|artisan\b|mix\s+(?:test|compile|deps|phx)|",
        r"zig\s+(?:build|test|cc)|terraform\s+(?:plan|apply|init|validate|destroy)|",
        r"docker(?:\s+compose|-compose|\s+build)|kubectl\b",
        r")"
    ))
    .expect("active build exec re")
});

const TECH_FILE_TOOLS: &[&str] = &[
    "read",
    "read_file",
    "view",
    "view_file",
    "cat",
    "edit",
    "edit_file",
    "multiedit",
    "str_replace",
    "str_replace_editor",
    "replace_string",
    "write",
    "write_file",
    "create",
    "create_file",
    "notebookedit",
    "apply_patch",
    "patch",
];

const TECH_READ_ONLY_FILE_TOOLS: &[&str] = &["read", "read_file", "view", "view_file", "cat"];

const TECH_SHELL_TOOLS: &[&str] = &[
    "bash",
    "run_command",
    "exec_command",
    "exec",
    "shell",
    "shell_command",
    "local_shell",
    "terminal",
];

const TECH_PATH_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "filePath",
    "Path",
    "TargetFile",
    "AbsolutePath",
    "file",
    "filename",
    "notebook_path",
];

const KNOWN_FENCE_LANGS: &[&str] = &[
    "python",
    "py",
    "swift",
    "kotlin",
    "kt",
    "java",
    "csharp",
    "cs",
    "c#",
    "fsharp",
    "razor",
    "tsx",
    "jsx",
    "typescript",
    "ts",
    "javascript",
    "js",
    "html",
    "css",
    "scss",
    "vue",
    "svelte",
    "rust",
    "rs",
    "go",
    "golang",
    "cpp",
    "c++",
    "c",
    "objc",
    "gdscript",
    "gd",
    "dart",
    "ruby",
    "rb",
    "php",
    "elixir",
    "ex",
    "zig",
    "lua",
    "wgsl",
    "glsl",
    "hlsl",
    "metal",
    "cuda",
    "hcl",
    "terraform",
    "tf",
    "dockerfile",
    "sql",
    "postgresql",
    "pgsql",
    "sqlite",
    "scala",
    "clojure",
    "haskell",
    "julia",
    "solidity",
    "r",
    "nim",
    "ocaml",
];

const VALID_TASK_TYPES: &[&str] = &[
    "bugfix",
    "feature",
    "refactor",
    "devops",
    "testing",
    "research",
    "config",
    "non_coding",
    "other",
];
const VALID_DIFFICULTIES: &[&str] = &["easy", "medium", "hard"];
const VALID_TOOL_EFFICIENCY: &[&str] = &["high", "medium", "low"];
const VALID_TOOL_CORRECTNESS: &[&str] = &["yes", "partial", "no"];
const VALID_USER_FRUSTRATION: &[&str] = &["none", "resolved", "unresolved"];
const VALID_GOAL_COMPLETENESS: &[&str] = &["full", "partial", "failed"];

/// Safe char-boundary prefix slice (never panics on multi-byte UTF-8).
pub fn take_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Remove `<think>...</think>` reasoning preambles emitted by thinking models.
pub fn strip_think_blocks(text: &str) -> String {
    THINK_BLOCK_RE.replace_all(text, "").into_owned()
}

/// Deterministic 20-hex-char SHA-256 prefix matching Python `hashlib.sha256(...).hexdigest()[:20]`.
pub fn chunk_sha256_prefix(chunk_text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(chunk_text.as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..20].to_string()
}

/// Structured tech-stack evidence extracted across 100% of session turns.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TechEvidence {
    pub edited_files: Vec<String>,
    pub read_files: Vec<String>,
    pub failed_probes: Vec<String>,
    pub build_test_cmds: Vec<String>,
    pub code_fences: Vec<String>,
    pub candidate_tags: Vec<String>,
}

fn is_active_build_exec(text: &str) -> bool {
    for m in ACTIVE_BUILD_EXEC_RE.find_iter(text) {
        let s = m.as_str();
        if s.len() >= 3
            && s[..2].eq_ignore_ascii_case("go")
            && s.as_bytes()[2].is_ascii_whitespace()
            && m.start() >= 3
        {
            let prev = &text[m.start() - 3..m.start()];
            if prev.eq_ignore_ascii_case("no-")
                || (prev[..2].eq_ignore_ascii_case("no") && prev.as_bytes()[2].is_ascii_whitespace())
            {
                continue;
            }
        }
        return true;
    }
    false
}

fn is_scratch_or_system_path(p: &str) -> bool {
    let low = p.trim().replace('\\', "/").to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    for prefix in [
        "/tmp/",
        "/private/tmp/",
        "/var/folders/",
        "/opt/homebrew/",
        "/usr/local/homebrew/",
        "/applications/",
    ] {
        if low.starts_with(prefix) {
            return true;
        }
    }
    low.contains("/node_modules/")
        || low.contains("/.gitnexus/")
        || low.contains("homebrew-cask/")
        || low.contains("homebrew-core/")
}

fn normalize_evidence_path(raw_path: &str) -> String {
    let mut p = raw_path
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .replace('\\', "/");
    while let Some(rest) = p.strip_prefix("/workspace/project/") {
        p = rest.to_string();
    }
    while let Some(rest) = p.strip_prefix("./") {
        p = rest.to_string();
    }
    p
}

fn strip_inline_python_helpers(cmd_text: &str) -> String {
    let mut cleaned = INLINE_PY_ONELINER_STRIP_RE
        .replace_all(cmd_text, " ")
        .into_owned();
    if cleaned.contains("<<") && cleaned.to_ascii_lowercase().contains("python") {
        let mut kept_lines = Vec::new();
        let mut delim: Option<String> = None;
        for ln in cleaned.lines() {
            if let Some(ref d) = delim {
                if ln.trim() == d {
                    delim = None;
                }
                continue;
            }
            if let Some(caps) = INLINE_PY_HEREDOC_RE.captures(ln) {
                if let Some(m) = caps.get(1) {
                    delim = Some(m.as_str().to_string());
                    let prefix = INLINE_PY_SPLIT_RE.splitn(ln, 2).next().unwrap_or("");
                    if !prefix.trim().is_empty() {
                        kept_lines.push(prefix.to_string());
                    }
                    continue;
                }
            }
            kept_lines.push(ln.to_string());
        }
        cleaned = kept_lines.join("\n");
    }
    let step1 = INLINE_PY_HELPER_RE.replace_all(&cleaned, " ");
    TMP_PY_RE.replace_all(&step1, " ").into_owned()
}

fn collect_failed_tool_call_ids(messages: &[Value]) -> HashSet<String> {
    let mut failed = HashSet::new();
    for m in messages {
        let Some(obj) = m.as_object() else { continue };
        if obj.get("role").and_then(Value::as_str) != Some("tool") {
            continue;
        }
        let cid = obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if cid.is_empty() {
            continue;
        }
        if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
            failed.insert(cid.to_string());
            continue;
        }
        let content = obj.get("content").and_then(Value::as_str).unwrap_or("");
        let head = take_chars(content, 360);
        if !head.is_empty() && TOOL_FILE_ERROR_RE.is_match(head) {
            failed.insert(cid.to_string());
        }
    }
    failed
}

/// Extract 100%-turn structured tech-stack evidence across mutated files, succeeded reads,
/// failed/silenced probes, active build/test commands, and assistant code fences.
pub fn extract_tech_evidence(
    messages: &[Value],
    project: &str,
    title: &str,
    cwd: &str,
    topic: &str,
) -> TechEvidence {
    let failed_ids = collect_failed_tool_call_ids(messages);

    let mut edited_files: Vec<String> = Vec::new();
    let mut seen_edited: HashSet<String> = HashSet::new();
    let mut read_files: Vec<String> = Vec::new();
    let mut seen_read: HashSet<String> = HashSet::new();
    let mut failed_probes: Vec<String> = Vec::new();
    let mut seen_failed: HashSet<String> = HashSet::new();
    let mut build_cmds: Vec<String> = Vec::new();
    let mut seen_cmds: HashSet<String> = HashSet::new();
    let mut code_fences: Vec<String> = Vec::new();
    let mut seen_fences: HashSet<String> = HashSet::new();

    for m in messages {
        let Some(obj) = m.as_object() else { continue };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(c) = obj.get("content").and_then(Value::as_str) {
                if c.contains("```") {
                    for caps in CODE_FENCE_LANG_RE.captures_iter(take_chars(c, 6000)) {
                        if let Some(m_lang) = caps.get(1) {
                            let fl = m_lang.as_str().to_ascii_lowercase();
                            if KNOWN_FENCE_LANGS.contains(&fl.as_str())
                                && seen_fences.insert(fl.clone())
                            {
                                code_fences.push(fl);
                            }
                        }
                    }
                }
            }
        }

        let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        for tc in tcs {
            let Some(tc_obj) = tc.as_object() else {
                continue;
            };
            let cid = tc_obj
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let is_failed = !cid.is_empty() && failed_ids.contains(cid);
            let fn_obj = tc_obj.get("function").and_then(Value::as_object);
            let tname_low = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let raw_args = fn_obj.and_then(|f| f.get("arguments"));
            let (args_obj, args_head): (Option<&Map<String, Value>>, String) = match raw_args {
                Some(Value::Object(map)) => (
                    Some(map),
                    take_chars(&serde_json::to_string(map).unwrap_or_default(), 2400).to_string(),
                ),
                Some(Value::String(s)) => (None, take_chars(s, 2400).to_string()),
                _ => (None, String::new()),
            };

            if TECH_FILE_TOOLS.contains(&tname_low.as_str()) {
                let mut paths: Vec<String> = Vec::new();
                if let Some(map) = args_obj {
                    for pk in TECH_PATH_ARG_KEYS {
                        if let Some(pv) = map.get(*pk).and_then(Value::as_str) {
                            if !pv.is_empty() {
                                paths.push(pv.to_string());
                            }
                        }
                    }
                } else if !args_head.is_empty() {
                    for caps in FAST_JSON_PATH_RE.captures_iter(take_chars(&args_head, 1000)) {
                        if let Some(pm) = caps.get(1) {
                            paths.push(pm.as_str().to_string());
                        }
                    }
                }
                if matches!(tname_low.as_str(), "apply_patch" | "patch") && !args_head.is_empty() {
                    let unesc = args_head.replace("\\n", "\n");
                    for caps in APPLY_PATCH_FILE_RE.captures_iter(&unesc) {
                        if let Some(pf) = caps.get(1) {
                            paths.push(pf.as_str().to_string());
                        }
                    }
                }

                let is_read_only = TECH_READ_ONLY_FILE_TOOLS.contains(&tname_low.as_str());
                for p_raw in paths {
                    let np = normalize_evidence_path(&p_raw);
                    if np.is_empty() || is_scratch_or_system_path(&p_raw) {
                        continue;
                    }
                    if is_failed {
                        if failed_probes.len() < 12 && seen_failed.insert(np.clone()) {
                            failed_probes.push(np);
                        }
                    } else if is_read_only {
                        if read_files.len() < 28 && seen_read.insert(np.clone()) {
                            read_files.push(np);
                        }
                    } else if edited_files.len() < 36 && seen_edited.insert(np.clone()) {
                        edited_files.push(np);
                    }
                }
            } else if TECH_SHELL_TOOLS.contains(&tname_low.as_str()) && !args_head.is_empty() {
                let unesc = args_head.replace("\\n", "\n").replace("\\\"", "\"");
                if unesc.contains("*** Begin Patch") {
                    for caps in APPLY_PATCH_FILE_RE.captures_iter(&unesc) {
                        if let Some(pf) = caps.get(1) {
                            let pf_s = pf.as_str();
                            let np = normalize_evidence_path(pf_s);
                            if !np.is_empty()
                                && !is_scratch_or_system_path(pf_s)
                                && edited_files.len() < 36
                                && seen_edited.insert(np.clone())
                            {
                                edited_files.push(np);
                            }
                        }
                    }
                }
                for caps in SHELL_REDIRECT_WRITE_RE.captures_iter(&unesc) {
                    if let Some(wf) = caps.get(1) {
                        let wf_s = wf.as_str();
                        let np = normalize_evidence_path(wf_s);
                        if !np.is_empty()
                            && !is_scratch_or_system_path(wf_s)
                            && edited_files.len() < 36
                            && seen_edited.insert(np.clone())
                        {
                            edited_files.push(np);
                        }
                    }
                }
                for sp_m in SILENCED_FILE_PROBE_RE.find_iter(&unesc) {
                    let probe_snip = take_chars(sp_m.as_str().trim(), 90).to_string();
                    if failed_probes.len() < 12 && seen_failed.insert(probe_snip.clone()) {
                        failed_probes.push(probe_snip);
                    }
                }
                let py_stripped = strip_inline_python_helpers(&unesc);
                let node_stripped = INLINE_NODE_HELPER_RE.replace_all(&py_stripped, " ");
                let other_stripped = INLINE_OTHER_HELPER_RE.replace_all(&node_stripped, " ");
                let stripped_cmd = SILENCED_FILE_PROBE_RE
                    .replace_all(&other_stripped, " ")
                    .into_owned();
                if !is_failed && is_active_build_exec(&stripped_cmd) {
                    let first_line = stripped_cmd
                        .lines()
                        .map(str::trim)
                        .find(|ln| !ln.is_empty())
                        .map(|ln| take_chars(ln, 130).to_string())
                        .unwrap_or_default();
                    if !first_line.is_empty()
                        && build_cmds.len() < 16
                        && seen_cmds.insert(first_line.clone())
                    {
                        build_cmds.push(first_line);
                    }
                }
            }
        }
    }

    let candidate_tags = detect_tech_tags(messages, project, title, cwd, topic);
    let read_files_dedup: Vec<String> = read_files
        .into_iter()
        .filter(|rf| !seen_edited.contains(rf))
        .collect();

    TechEvidence {
        edited_files,
        read_files: read_files_dedup,
        failed_probes,
        build_test_cmds: build_cmds,
        code_fences,
        candidate_tags,
    }
}

/// Format structured tech evidence header for LLM Judge & Tech-Verify prompts.
pub fn format_tech_evidence_header(
    ev: &TechEvidence,
    project: &str,
    cwd: &str,
    title: &str,
) -> String {
    let mut lines = vec!["STRUCTURED TECH EVIDENCE (FULL TRAJECTORY):".to_string()];
    if !project.is_empty() || !cwd.is_empty() || !title.is_empty() {
        lines.push(format!(
            "- Project: {} | CWD: {} | Title: {}",
            if project.is_empty() { "(none)" } else { project },
            if cwd.is_empty() { "(none)" } else { cwd },
            take_chars(title, 100)
        ));
    }
    lines.push(format!(
        "- Files Edited/Written: {}",
        if ev.edited_files.is_empty() {
            "(NONE — zero files edited/created)".to_string()
        } else {
            ev.edited_files.join(", ")
        }
    ));
    let read_slice: Vec<&str> = ev.read_files.iter().take(20).map(String::as_str).collect();
    lines.push(format!(
        "- Files Read (succeeded): {}",
        if read_slice.is_empty() {
            "(none)".to_string()
        } else {
            read_slice.join(", ")
        }
    ));
    if !ev.failed_probes.is_empty() {
        let probes: Vec<&str> = ev
            .failed_probes
            .iter()
            .take(8)
            .map(String::as_str)
            .collect();
        lines.push(format!(
            "- Failed/Silenced File Probes (IGNORE for tagging): {}",
            probes.join(", ")
        ));
    }
    let cmds: Vec<&str> = ev
        .build_test_cmds
        .iter()
        .take(10)
        .map(String::as_str)
        .collect();
    lines.push(format!(
        "- Active Build/Test/Exec Commands: {}",
        if cmds.is_empty() {
            "(none)".to_string()
        } else {
            cmds.join(" ; ")
        }
    ));
    if !ev.code_fences.is_empty() {
        lines.push(format!(
            "- Assistant Code Fences: {}",
            ev.code_fences.join(", ")
        ));
    }
    lines.push(format!(
        "- Heuristic Candidate Tags: {}",
        if ev.candidate_tags.is_empty() {
            "(none)".to_string()
        } else {
            ev.candidate_tags.join(", ")
        }
    ));
    lines.join("\n")
}

fn pii_domain_signal_score(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let sample = take_chars(text, 4000);
    let mut score = PII_SIGNAL_RE.find_iter(sample).count() * 3;
    if sample.contains('@') && !sample.contains("@example.") {
        score += 4;
    }
    score += PROPER_NOUN_PAIR_RE.find_iter(sample).count().min(6);
    score
}

fn even_indices(total: usize, count: usize) -> Vec<usize> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    if total <= count {
        return (0..total).collect();
    }
    if count == 1 {
        return vec![total / 2];
    }
    let mut out: Vec<usize> = (0..count)
        .map(|i| ((i * (total - 1)) as f64 / (count - 1) as f64).round() as usize)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn msg_str_field(m: &Value, key: &str) -> String {
    match m.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// Condense a trajectory into the Pass-1 Judge prompt matching `src/curation.py::condense_for_judge`.
pub fn condense_for_judge(
    messages: &[Value],
    tool_error_count: usize,
    max_chars: usize,
    include_pii_samples: bool,
    project: &str,
    cwd: &str,
    title: &str,
) -> String {
    let users: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(|m| msg_str_field(m, "content"))
        .filter(|c| !c.is_empty())
        .collect();

    let mut tool_seq: Vec<String> = Vec::new();
    let mut assistant_steps: Vec<String> = Vec::new();
    let mut all_tool_outputs: Vec<(usize, usize, String)> = Vec::new();

    for (idx, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            let raw_txt = msg_str_field(m, "content");
            let txt = strip_think_blocks(&raw_txt).trim().to_string();
            let mut call_summaries = Vec::new();
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let fn_obj = call.get("function").and_then(Value::as_object);
                    let tname = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("?");
                    tool_seq.push(tname.to_string());
                    let args_str = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .unwrap_or_default();
                    let args_preview = take_chars(&args_str, 350);
                    call_summaries.push(format!("{tname}({args_preview})"));
                }
            }
            if !txt.is_empty() || !call_summaries.is_empty() {
                let mut step_line = format!("[Turn {idx}] ");
                if !txt.is_empty() {
                    step_line.push_str(take_chars(&txt, 600));
                }
                if !call_summaries.is_empty() {
                    step_line.push_str(if !txt.is_empty() {
                        " | calls: "
                    } else {
                        "calls: "
                    });
                    let joined: Vec<&str> =
                        call_summaries.iter().take(5).map(String::as_str).collect();
                    step_line.push_str(&joined.join("; "));
                }
                assistant_steps.push(step_line);
            }
        } else if role == "tool" && include_pii_samples {
            let out = msg_str_field(m, "content").trim().to_string();
            if !out.is_empty() {
                let sig = pii_domain_signal_score(&out);
                let snippet = format!("[ToolOut {idx}] {}", take_chars(&out, 450));
                all_tool_outputs.push((idx, sig, snippet));
            }
        }
    }

    let mut tool_samples: Vec<String> = Vec::new();
    if !all_tool_outputs.is_empty() {
        let mut by_sig: Vec<usize> = (0..all_tool_outputs.len()).collect();
        by_sig.sort_by(|&a, &b| {
            all_tool_outputs[b]
                .1
                .cmp(&all_tool_outputs[a].1)
                .then_with(|| a.cmp(&b))
        });
        let mut chosen: Vec<usize> = by_sig.into_iter().take(10).collect();
        chosen.extend(even_indices(all_tool_outputs.len(), 6));
        chosen.sort_unstable();
        chosen.dedup();
        chosen.truncate(16);
        tool_samples = chosen
            .into_iter()
            .map(|i| all_tool_outputs[i].2.clone())
            .collect();
    }

    let final_raw = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|m| msg_str_field(m, "content"))
        .unwrap_or_default();
    let final_txt = strip_think_blocks(&final_raw).trim().to_string();

    let user_budget = (max_chars / 5).max(1200);
    let steps_budget = ((max_chars as f64 * 0.43) as usize).max(1500);
    let tools_budget = ((max_chars as f64 * 0.17) as usize).max(900);
    let final_budget = (max_chars / 5).max(1000);

    let verif_info = detect_verification(messages, &HashMap::new());
    let has_verif = verif_info
        .get("has_verification")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let verif_methods: Vec<String> = verif_info
        .get("methods")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let sampled_steps: Vec<String> = if assistant_steps.len() > 36 {
        let mid_pool = &assistant_steps[12..assistant_steps.len() - 12];
        let mid_picks: Vec<String> = even_indices(mid_pool.len(), 12)
            .into_iter()
            .map(|i| mid_pool[i].clone())
            .collect();
        let mut out = Vec::with_capacity(38);
        out.extend_from_slice(&assistant_steps[..12]);
        out.push(format!(
            "... (stratified middle sample: {} of {} middle turns) ...",
            mid_picks.len(),
            mid_pool.len()
        ));
        out.extend(mid_picks);
        out.push("... (tail turns) ...".to_string());
        out.extend_from_slice(&assistant_steps[assistant_steps.len() - 12..]);
        out
    } else {
        assistant_steps
    };

    let sampled_users: Vec<&String> = if users.len() > 4 {
        users
            .iter()
            .take(2)
            .chain(users.iter().skip(users.len() - 2))
            .collect()
    } else {
        users.iter().take(4).collect()
    };

    let ev = extract_tech_evidence(messages, project, title, cwd, "");
    let tech_header = format_tech_evidence_header(&ev, project, cwd, title);

    let verif_label = if verif_methods.is_empty() {
        "none".to_string()
    } else {
        verif_methods.join(", ")
    };

    let mut parts = vec![format!(
        "TOTAL MESSAGES: {} | TOOL CALLS: {} | TOOL ERRORS: {} | VERIFICATION DETECTED: {} ({})",
        messages.len(),
        tool_seq.len(),
        tool_error_count,
        if has_verif { "True" } else { "False" },
        verif_label
    )];
    if !tech_header.is_empty() {
        parts.push(tech_header);
    }

    let per_user_cap = user_budget / sampled_users.len().max(1);
    let user_block: String = sampled_users
        .iter()
        .map(|u| take_chars(u, per_user_cap))
        .collect::<Vec<_>>()
        .join("\n---\n");
    parts.push(format!(
        "USER REQUEST(S):\n{}",
        take_chars(&user_block, user_budget)
    ));

    let tool_seq_str = if tool_seq.len() > 60 {
        let mut s: Vec<&str> = tool_seq.iter().take(30).map(String::as_str).collect();
        s.push("...");
        s.extend(
            tool_seq
                .iter()
                .skip(tool_seq.len() - 30)
                .map(String::as_str),
        );
        s.join(" > ")
    } else {
        tool_seq.join(" > ")
    };
    parts.push(format!(
        "TOOL SEQUENCE ({}): {}",
        tool_seq.len(),
        tool_seq_str
    ));

    let steps_joined = sampled_steps.join("\n");
    parts.push(format!(
        "ASSISTANT STEPS & ARGUMENTS (HEAD + MIDDLE + TAIL):\n{}",
        take_chars(&steps_joined, steps_budget)
    ));

    if include_pii_samples && !tool_samples.is_empty() {
        let tools_joined = tool_samples.join("\n");
        parts.push(format!(
            "TOOL OUTPUT SAMPLES (HIGH-SIGNAL + STRATIFIED):\n{}",
            take_chars(&tools_joined, tools_budget)
        ));
    }

    parts.push(format!(
        "FINAL ASSISTANT MESSAGE:\n{}",
        take_chars(&final_txt, final_budget)
    ));

    take_chars(&parts.join("\n\n"), max_chars).to_string()
}

/// Build a compact (~3K–5.5K char) 100%-file-coverage evidence digest for fast 1-shot LLM tech-stack verification.
#[allow(clippy::too_many_arguments)]
pub fn condense_for_tech_verify(
    messages: &[Value],
    project: &str,
    cwd: &str,
    title: &str,
    topic: &str,
    judge_reason: &str,
    task_type: &str,
    current_tags: &[String],
    max_chars: usize,
) -> String {
    let ev = extract_tech_evidence(messages, project, title, cwd, topic);
    let ev_header = format_tech_evidence_header(&ev, project, cwd, title);

    let users: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(|m| msg_str_field(m, "content").trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();

    let mut asst_samples: Vec<String> = Vec::new();
    for (idx, m) in messages.iter().enumerate() {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let txt = strip_think_blocks(&msg_str_field(m, "content"))
            .trim()
            .to_string();
        let mut c_prev = Vec::new();
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in calls.iter().take(4) {
                let fn_obj = tc.get("function").and_then(Value::as_object);
                let name = fn_obj
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                let args = fn_obj
                    .and_then(|f| f.get("arguments"))
                    .map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_default();
                c_prev.push(format!("{name}({})", take_chars(&args, 160)));
            }
        }
        if !txt.is_empty() || !c_prev.is_empty() {
            let mut line = format!("[Turn {idx}] ");
            if !txt.is_empty() {
                line.push_str(take_chars(&txt, 280));
            }
            if !c_prev.is_empty() {
                if !txt.is_empty() {
                    line.push_str(" | ");
                }
                line.push_str(&c_prev.join("; "));
            }
            asst_samples.push(line);
        }
    }

    let sampled_asst: Vec<String> = if asst_samples.len() > 12 {
        even_indices(asst_samples.len(), 12)
            .into_iter()
            .map(|i| asst_samples[i].clone())
            .collect()
    } else {
        asst_samples
    };

    let final_msg = messages
        .iter()
        .rev()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|m| {
            strip_think_blocks(&msg_str_field(m, "content"))
                .trim()
                .to_string()
        })
        .find(|s| !s.is_empty())
        .unwrap_or_default();

    let meta_lines = [
        format!(
            "TASK TYPE: {} | PRIOR JUDGE TOPIC: {}",
            if task_type.is_empty() {
                "unknown"
            } else {
                task_type
            },
            if topic.is_empty() { "(none)" } else { topic }
        ),
        format!(
            "PRIOR JUDGE SUMMARY: {}",
            if judge_reason.is_empty() {
                "(none)"
            } else {
                judge_reason
            }
        ),
        format!(
            "HEURISTIC CANDIDATE TAGS: {}",
            if current_tags.is_empty() {
                "(none)".to_string()
            } else {
                current_tags.join(", ")
            }
        ),
    ]
    .join("\n");

    let mut blocks = vec![
        meta_lines,
        ev_header,
        format!(
            "INITIAL USER PROMPT:\n{}",
            users
                .first()
                .map(|u| take_chars(u, 900))
                .unwrap_or("(none)")
        ),
    ];
    if users.len() > 1 {
        if let Some(last) = users.last() {
            blocks.push(format!("LAST USER PROMPT:\n{}", take_chars(last, 500)));
        }
    }
    if !sampled_asst.is_empty() {
        let joined = sampled_asst.join("\n");
        blocks.push(format!(
            "SAMPLED ASSISTANT & TOOL ACTIONS:\n{}",
            take_chars(&joined, 2000)
        ));
    }
    if !final_msg.is_empty() {
        blocks.push(format!(
            "FINAL ASSISTANT RESPONSE:\n{}",
            take_chars(&final_msg, 800)
        ));
    }

    let combined = blocks
        .into_iter()
        .filter(|b| !b.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    take_chars(&combined, max_chars).to_string()
}

fn compact_oversized_machine_line(line: &str, max_line_chars: usize) -> String {
    let char_len = line.chars().count();
    if char_len <= max_line_chars {
        return line.to_string();
    }
    let byte_at_char = |c_idx: usize| -> usize {
        line.char_indices()
            .nth(c_idx)
            .map(|(b, _)| b)
            .unwrap_or(line.len())
    };
    let head_end = byte_at_char(900);
    let tail_start = byte_at_char(char_len.saturating_sub(500)).max(head_end);

    let mut spans: Vec<(usize, usize)> = Vec::new();
    if head_end < tail_start {
        let mid = &line[head_end..tail_start];
        for m in LONG_LINE_PII_SIGNAL_RE.find_iter(mid) {
            let abs_start = head_end + m.start();
            let abs_end = head_end + m.end();
            // Back up/forward safely along char boundaries (~140 bytes)
            let mut s = abs_start.saturating_sub(140).max(head_end);
            while s < abs_start && !line.is_char_boundary(s) {
                s += 1;
            }
            let mut e = (abs_end + 140).min(tail_start);
            while e > abs_end && !line.is_char_boundary(e) {
                e -= 1;
            }
            if let Some(last) = spans.last_mut() {
                if s <= last.1 + 40 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            spans.push((s, e));
            if spans.len() >= 8 {
                break;
            }
        }
    }

    let mut parts: Vec<&str> = Vec::with_capacity(spans.len() + 2);
    parts.push(&line[..head_end]);
    for (s, e) in spans {
        parts.push(&line[s..e]);
    }
    parts.push(&line[tail_start..]);
    parts.join(" ...<MACHINE_BLOB_ELIDED>... ")
}

fn clean_text_for_pii_scan(raw: &str, seen_long_lines: &mut HashSet<String>) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let cleaned = BASE64_BLOB_RE.replace_all(raw, "<BASE64_BLOB>");
    let mut kept_lines = Vec::new();
    for line_raw in cleaned.lines() {
        if BOILERPLATE_BUILD_LINE_RE.is_match(line_raw) {
            continue;
        }
        let line = if line_raw.chars().count() > 2500 {
            compact_oversized_machine_line(line_raw, 2500)
        } else {
            line_raw.to_string()
        };
        let stripped = line.trim();
        if stripped.chars().count() >= 20 {
            let dedup_key = NORM_DOM_REF_RE.replace_all(stripped, "REF").into_owned();
            if !seen_long_lines.insert(dedup_key) {
                continue;
            }
        }
        kept_lines.push(line);
    }
    kept_lines.join("\n").trim().to_string()
}

/// Build 100%-unique-line sliding chunks across all user prompts, assistant turns, thinking blocks,
/// tool call arguments, and tool outputs. Returns `(chunks, needs_multi_pass)`.
pub fn build_pii_scan_chunks(messages: &[Value], chunk_chars: usize) -> (Vec<String>, bool) {
    let chunk_chars = chunk_chars.max(6000);
    let mut segments: Vec<String> = Vec::new();
    let mut had_truncation_vs_pass1 = messages.len() > 20;
    let mut seen_long_lines: HashSet<String> = HashSet::new();

    for (idx, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("unknown");
        let mut pieces: Vec<String> = Vec::new();

        let reasoning_raw = msg_str_field(m, "reasoning_content");
        let reasoning = clean_text_for_pii_scan(&reasoning_raw, &mut seen_long_lines);
        if !reasoning.is_empty() {
            if reasoning.chars().count() > 400 {
                had_truncation_vs_pass1 = true;
            }
            pieces.push(format!("[Think {idx}] {reasoning}"));
        }

        let content_raw = msg_str_field(m, "content");
        let content = clean_text_for_pii_scan(&content_raw, &mut seen_long_lines);
        if !content.is_empty() {
            let clen = content.chars().count();
            if (role == "assistant" && clen > 600) || (role == "tool" && clen > 450) {
                had_truncation_vs_pass1 = true;
            }
            pieces.push(format!("[{} {idx}] {content}", role.to_ascii_uppercase()));
        }

        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let fn_obj = tc.get("function").and_then(Value::as_object);
                    let tname = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("?");
                    let targs_raw = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .unwrap_or_default();
                    let targs = clean_text_for_pii_scan(&targs_raw, &mut seen_long_lines);
                    if targs.chars().count() > 350 {
                        had_truncation_vs_pass1 = true;
                    }
                    if !targs.is_empty() {
                        pieces.push(format!("[ToolCall {idx}:{tname}] {targs}"));
                    }
                }
            }
        }

        if pieces.is_empty() {
            continue;
        }
        let block = pieces.join("\n");
        if block.chars().count() <= chunk_chars {
            segments.push(block);
        } else {
            had_truncation_vs_pass1 = true;
            let char_offsets: Vec<usize> = block.char_indices().map(|(b, _)| b).collect();
            let total_chars = char_offsets.len();
            let mut start_c = 0usize;
            while start_c < total_chars {
                let end_c = (start_c + chunk_chars).min(total_chars);
                let start_b = char_offsets[start_c];
                let mut end_b = if end_c < total_chars {
                    char_offsets[end_c]
                } else {
                    block.len()
                };
                if end_c < total_chars {
                    let mid_c = start_c + chunk_chars / 2;
                    let mid_b = char_offsets[mid_c.min(total_chars - 1)];
                    if mid_b < end_b {
                        if let Some(rel_nl) = block[mid_b..end_b].rfind('\n') {
                            end_b = mid_b + rel_nl + 1;
                        }
                    }
                }
                segments.push(block[start_b..end_b].to_string());
                if end_b >= block.len() {
                    break;
                }
                start_c = char_offsets.partition_point(|&b| b < end_b);
            }
        }
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut cur_buf: Vec<String> = Vec::new();
    let mut cur_len = 0usize;
    for seg in segments {
        let seg_len = seg.chars().count();
        let sep_len = if cur_buf.is_empty() { 0 } else { 2 };
        if !cur_buf.is_empty() && cur_len + sep_len + seg_len > chunk_chars {
            chunks.push(cur_buf.join("\n\n"));
            cur_buf = vec![seg];
            cur_len = seg_len;
        } else {
            cur_buf.push(seg);
            cur_len += sep_len + seg_len;
        }
    }
    if !cur_buf.is_empty() {
        chunks.push(cur_buf.join("\n\n"));
    }

    let needs_multi_pass = chunks.len() > 1 || had_truncation_vs_pass1;
    (chunks, needs_multi_pass)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PiiReplacement {
    pub find: String,
    pub replace: String,
    pub category: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PiiChunkVerdict {
    pub pii_clean: bool,
    pub sensitive_domain: bool,
    pub pii_findings: Vec<String>,
    pub pii_replacements: Vec<PiiReplacement>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TechVerifyVerdict {
    pub tech_stacks: Vec<String>,
    pub reason: String,
    pub model: String,
}

fn extract_replacements_list(raw_repls: Option<&Value>, limit: usize) -> Vec<PiiReplacement> {
    let Some(arr) = raw_repls.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for r in arr.iter().take(limit) {
        let Some(obj) = r.as_object() else { continue };
        let find_raw = obj
            .get("find")
            .and_then(|v| match v {
                Value::String(s) => Some(s.clone()),
                Value::Null => None,
                other => Some(other.to_string()),
            })
            .unwrap_or_default();
        let find_val = take_chars(find_raw.trim(), 120).to_string();
        if find_val.chars().count() < 4 {
            continue;
        }
        let replace_raw = obj
            .get("replace")
            .and_then(|v| match v {
                Value::String(s) => Some(s.clone()),
                Value::Null => None,
                other => Some(other.to_string()),
            })
            .unwrap_or_default();
        let cat_raw = obj
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("semantic_pii");
        out.push(PiiReplacement {
            find: find_val,
            replace: take_chars(replace_raw.trim(), 80).to_string(),
            category: take_chars(cat_raw.trim(), 40).to_string(),
        });
    }
    out
}

/// Parse a Pass-2 PII chunk scan response JSON.
pub fn parse_pii_chunk_verdict(text: &str) -> Option<PiiChunkVerdict> {
    let m = JSON_BLOCK_RE.find(text)?;
    let obj: Map<String, Value> = serde_json::from_str(m.as_str()).ok()?;
    let mut replacements = extract_replacements_list(obj.get("pii_replacements"), 60);
    let mut pii_clean = match obj.get("pii_clean").and_then(Value::as_bool) {
        Some(b) => b,
        None => replacements.is_empty(),
    };
    if !replacements.is_empty() {
        pii_clean = false;
    }
    let sensitive_domain = obj
        .get("sensitive_domain")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut findings: Vec<String> = obj
        .get("pii_findings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .take(15)
                .map(|x| {
                    let s = match x {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    take_chars(&s, 200).to_string()
                })
                .collect()
        })
        .unwrap_or_default();
    if pii_clean && !sensitive_domain {
        findings.clear();
        replacements.clear();
    }
    Some(PiiChunkVerdict {
        pii_clean,
        sensitive_domain,
        pii_findings: findings,
        pii_replacements: replacements,
    })
}

/// Parse a 1-shot tech-stack verification verdict JSON.
pub fn parse_tech_verify_verdict(text: &str, model_name: &str) -> Option<TechVerifyVerdict> {
    let m = JSON_BLOCK_RE.find(text)?;
    let obj: Map<String, Value> = serde_json::from_str(m.as_str()).ok()?;
    let raw_stacks = obj.get("tech_stacks").or_else(|| obj.get("tech_tags"));
    let stacks = normalize_llm_tech_list(raw_stacks)?;
    let reason = obj
        .get("reason")
        .and_then(Value::as_str)
        .map(|s| take_chars(s, 300).to_string())
        .unwrap_or_default();
    Some(TechVerifyVerdict {
        tech_stacks: stacks,
        reason,
        model: model_name.to_string(),
    })
}

/// Parse a Pass-1 LLM judge verdict JSON into the canonical DB verdict object.
pub fn parse_verdict(text: &str, model_name: &str) -> Option<Value> {
    let m = JSON_BLOCK_RE.find(text)?;
    let obj: Map<String, Value> = serde_json::from_str(m.as_str()).ok()?;

    let score_f = obj.get("score").and_then(Value::as_f64)?;
    if !(1.0..=5.0).contains(&score_f) {
        return None;
    }

    let ttype_raw = obj
        .get("task_type")
        .and_then(Value::as_str)
        .unwrap_or("other")
        .trim()
        .to_ascii_lowercase();
    let ttype = if VALID_TASK_TYPES.contains(&ttype_raw.as_str()) {
        ttype_raw
    } else {
        "other".to_string()
    };

    let diff_raw = obj
        .get("difficulty")
        .and_then(Value::as_str)
        .unwrap_or("medium")
        .trim()
        .to_ascii_lowercase();
    let diff = if VALID_DIFFICULTIES.contains(&diff_raw.as_str()) {
        diff_raw
    } else {
        "medium".to_string()
    };

    let sensitive_domain = obj
        .get("sensitive_domain")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut int_score = score_f as i64;
    if ttype == "non_coding" {
        int_score = int_score.min(2);
    }

    let mut replacements = extract_replacements_list(obj.get("pii_replacements"), 60);
    let mut pii_clean = match obj.get("pii_clean").and_then(Value::as_bool) {
        Some(b) => b,
        None => replacements.is_empty(),
    };
    if !replacements.is_empty() {
        pii_clean = false;
    }
    let mut findings: Vec<String> = obj
        .get("pii_findings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .take(20)
                .map(|x| {
                    let s = match x {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    take_chars(&s, 200).to_string()
                })
                .collect()
        })
        .unwrap_or_default();
    if pii_clean && !sensitive_domain {
        findings.clear();
        replacements.clear();
    }

    let completed = obj
        .get("completed")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let tool_eff_raw = obj
        .get("tool_efficiency")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let tool_eff = if VALID_TOOL_EFFICIENCY.contains(&tool_eff_raw.as_str()) {
        tool_eff_raw
    } else if int_score >= 4 {
        "high".to_string()
    } else {
        "medium".to_string()
    };

    let tool_corr_raw = obj
        .get("tool_correctness")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let tool_corr = if VALID_TOOL_CORRECTNESS.contains(&tool_corr_raw.as_str()) {
        tool_corr_raw
    } else if int_score >= 4 {
        "yes".to_string()
    } else {
        "partial".to_string()
    };

    let user_frust_raw = obj
        .get("user_frustration")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let user_frust = if VALID_USER_FRUSTRATION.contains(&user_frust_raw.as_str()) {
        user_frust_raw
    } else {
        "none".to_string()
    };

    let goal_comp_raw = obj
        .get("goal_completeness")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let goal_comp = if VALID_GOAL_COMPLETENESS.contains(&goal_comp_raw.as_str()) {
        goal_comp_raw
    } else if completed {
        "full".to_string()
    } else {
        "partial".to_string()
    };

    let mut tech_stacks = normalize_llm_tech_list(obj.get("tech_stacks"));
    if ttype == "non_coding" && tech_stacks.is_some() {
        tech_stacks = Some(Vec::new());
    }

    let topic = obj
        .get("topic")
        .and_then(Value::as_str)
        .map(|s| take_chars(s, 90).to_string())
        .unwrap_or_default();
    let reason = obj
        .get("reason")
        .and_then(Value::as_str)
        .map(|s| take_chars(s, 350).to_string())
        .unwrap_or_default();

    let mut out = Map::new();
    out.insert("score".to_string(), json!(int_score));
    out.insert("completed".to_string(), json!(completed));
    out.insert("task_type".to_string(), json!(ttype));
    out.insert("difficulty".to_string(), json!(diff));
    out.insert("sensitive_domain".to_string(), json!(sensitive_domain));
    out.insert("topic".to_string(), json!(topic));
    out.insert("reason".to_string(), json!(reason));
    out.insert("tool_efficiency".to_string(), json!(tool_eff));
    out.insert("tool_correctness".to_string(), json!(tool_corr));
    out.insert("user_frustration".to_string(), json!(user_frust));
    out.insert("goal_completeness".to_string(), json!(goal_comp));
    out.insert("pii_clean".to_string(), json!(pii_clean));
    out.insert("pii_findings".to_string(), json!(findings));
    out.insert(
        "pii_replacements".to_string(),
        serde_json::to_value(replacements).unwrap_or_else(|_| json!([])),
    );
    out.insert("method".to_string(), json!("llm"));
    out.insert("model".to_string(), json!(model_name));
    if let Some(stacks) = tech_stacks {
        out.insert("tech_stacks".to_string(), json!(stacks));
    }
    Some(Value::Object(out))
}

/// Configuration for [`JudgeClient`].
#[derive(Debug, Clone)]
pub struct JudgeConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub reasoning_effort: String,
    pub timeout_sec: u64,
    pub max_chars: usize,
    pub enable_pii_audit: bool,
    pub system_prompt: String,
    pub max_pii_chunks: usize,
}

impl Default for JudgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key: None,
            reasoning_effort: "low".to_string(),
            timeout_sec: DEFAULT_TIMEOUT_SEC,
            max_chars: 24_000,
            enable_pii_audit: true,
            system_prompt: JUDGE_SYSTEM.to_string(),
            max_pii_chunks: 128,
        }
    }
}

impl JudgeConfig {
    pub fn from_value(cfg: &Value) -> Self {
        let obj = cfg.as_object();
        let get_str = |k: &str, default: &str| -> String {
            obj.and_then(|m| m.get(k))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default.to_string())
        };
        let get_bool = |k: &str, default: bool| -> bool {
            obj.and_then(|m| m.get(k))
                .and_then(Value::as_bool)
                .unwrap_or(default)
        };
        let get_i64 = |k: &str, default: i64| -> i64 {
            obj.and_then(|m| m.get(k))
                .and_then(Value::as_i64)
                .unwrap_or(default)
        };

        let raw_sp = obj
            .and_then(|m| m.get("system_prompt"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let system_prompt = if raw_sp.is_empty() || is_legacy_judge_prompt(&raw_sp) {
            JUDGE_SYSTEM.to_string()
        } else {
            raw_sp
        };

        let raw_mpc = obj
            .and_then(|m| m.get("max_pii_chunks"))
            .and_then(Value::as_i64)
            .unwrap_or(128);
        let max_pii_chunks = if raw_mpc <= 0 {
            10_000
        } else {
            raw_mpc.max(1) as usize
        };

        let api_key = obj
            .and_then(|m| m.get("api_key"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let base_url = obj
            .and_then(|m| m.get("base_url"))
            .and_then(Value::as_str)
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let enabled = get_bool("enabled", true)
            && !matches!(
                base_url.to_ascii_lowercase().as_str(),
                "" | "none" | "off" | "disabled"
            );

        Self {
            enabled,
            base_url,
            model: get_str("model", DEFAULT_MODEL),
            api_key,
            reasoning_effort: get_str("reasoning_effort", "low"),
            timeout_sec: DEFAULT_TIMEOUT_SEC,
            max_chars: get_i64("max_input_chars", 24_000).max(2000) as usize,
            enable_pii_audit: get_bool("enable_pii_audit", true),
            system_prompt,
            max_pii_chunks,
        }
    }
}

/// Async cancellation callback invoked between Pass-2 chunks.
pub type CancelCheckFn = Arc<dyn Fn() -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

/// Progress callback invoked with `(done_chunks, total_active_chunks)` during Pass-2 PII sweep.
pub type ProgressCb = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// Parameters for [`JudgeClient::judge_session`].
pub struct JudgeSessionRequest<'a> {
    pub messages: &'a [Value],
    pub tool_error_count: usize,
    pub chunk_workers: usize,
    pub skip_pass2_if_unusable: bool,
    pub project: &'a str,
    pub cwd: &'a str,
    pub title: &'a str,
    pub known_clean_chunk_hashes: Option<&'a [String]>,
    pub chunk_semaphore: Option<Arc<Semaphore>>,
    pub progress_cb: Option<ProgressCb>,
    pub cancel_check: Option<CancelCheckFn>,
}

impl<'a> JudgeSessionRequest<'a> {
    pub fn new(messages: &'a [Value]) -> Self {
        Self {
            messages,
            tool_error_count: 0,
            chunk_workers: 1,
            skip_pass2_if_unusable: false,
            project: "",
            cwd: "",
            title: "",
            known_clean_chunk_hashes: None,
            chunk_semaphore: None,
            progress_cb: None,
            cancel_check: None,
        }
    }
}

/// Parameters for [`JudgeClient::verify_tech_tags`].
pub struct TechVerifyRequest<'a> {
    pub messages: &'a [Value],
    pub project: &'a str,
    pub cwd: &'a str,
    pub title: &'a str,
    pub topic: &'a str,
    pub judge_reason: &'a str,
    pub task_type: &'a str,
    pub current_tags: &'a [String],
}

/// Async OpenAI-compatible LLM Judge & Semantic PII Auditor client.
#[derive(Clone)]
pub struct JudgeClient {
    config: JudgeConfig,
    chat_url: String,
    models_url: String,
    http: reqwest::Client,
}

impl JudgeClient {
    pub fn new(config: JudgeConfig) -> Result<Self, String> {
        let base = config.base_url.trim().trim_end_matches('/').to_string();
        let chat_url = format!("{base}/chat/completions");
        let models_url = format!("{base}/models");
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_sec.max(10)))
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(16)
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("failed to build reqwest client: {e}"))?;
        Ok(Self {
            config: JudgeConfig {
                base_url: base,
                ..config
            },
            chat_url,
            models_url,
            http,
        })
    }

    pub fn from_config(cfg: &Value) -> Result<Self, String> {
        Self::new(JudgeConfig::from_value(cfg))
    }

    pub fn with_overrides(&self, enable_pii_audit: bool, max_pii_chunks: usize) -> Result<Self, String> {
        let mut next = self.config.clone();
        next.enable_pii_audit = enable_pii_audit;
        next.max_pii_chunks = if max_pii_chunks == 0 {
            10_000
        } else {
            max_pii_chunks
        };
        Ok(Self {
            config: next,
            chat_url: self.chat_url.clone(),
            models_url: self.models_url.clone(),
            http: self.http.clone(),
        })
    }

    #[allow(dead_code)]
    pub fn config(&self) -> &JudgeConfig {
        &self.config
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled && !self.config.base_url.is_empty() && !self.config.model.is_empty()
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(ref key) = self.config.api_key {
            req.bearer_auth(key)
        } else {
            req
        }
    }

    /// Fast non-destructive HTTP/TCP preflight against `/models` (Heuristic-Only circuit breaker).
    pub async fn probe_reachable(&self, timeout_sec: f64) -> (bool, String) {
        let low = self.config.base_url.trim().to_ascii_lowercase();
        if low.is_empty() || matches!(low.as_str(), "none" | "off" | "disabled") {
            return (false, "empty or disabled base_url".to_string());
        }
        let dur = Duration::from_secs_f64(timeout_sec.max(0.5));
        let req = self.apply_auth(self.http.get(&self.models_url).timeout(dur));
        match req.send().await {
            // Any HTTP status (including 401/404 on /models) proves the server accepted TCP + HTTP
            Ok(_) => (true, String::new()),
            Err(e) => (false, e.to_string()),
        }
    }

    /// Fetch available chat models from `/models` (filtering out embedding/image/audio models).
    #[allow(dead_code)]
    pub async fn list_models(&self) -> Result<Vec<Value>, String> {
        let req = self.apply_auth(
            self.http
                .get(&self.models_url)
                .timeout(Duration::from_secs(10)),
        );
        let resp = req
            .send()
            .await
            .map_err(|e| format!("list_models request failed: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("list_models returned HTTP {status}"));
        }
        let payload: Value = resp
            .json()
            .await
            .map_err(|e| format!("list_models invalid JSON: {e}"))?;
        let items = payload
            .get("data")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut models = Vec::new();
        for item in items {
            let Some(obj) = item.as_object() else { continue };
            let Some(id) = obj.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let mode = obj.get("mode").and_then(Value::as_str).unwrap_or("");
            if matches!(
                mode,
                "image_generation" | "embedding" | "audio_transcription" | "tts"
            ) {
                continue;
            }
            models.push(json!({
                "id": id,
                "max_input_tokens": obj.get("max_input_tokens").cloned().unwrap_or(Value::Null),
                "max_output_tokens": obj.get("max_output_tokens").cloned().unwrap_or(Value::Null),
            }));
        }
        Ok(models)
    }

    async fn post_chat(&self, payload: &Map<String, Value>) -> Result<Value, String> {
        let resp = self
            .apply_auth(self.http.post(&self.chat_url).json(payload))
            .send()
            .await
            .map_err(|e| format!("chat request failed: {e}"))?;
        let status = resp.status();
        if status.is_success() {
            return resp
                .json::<Value>()
                .await
                .map_err(|e| format!("chat response invalid JSON: {e}"));
        }
        let code = status.as_u16();
        let body_text = resp.text().await.unwrap_or_default();
        if (code == 400 || code == 422)
            && (payload.contains_key("reasoning_effort") || payload.contains_key("response_format"))
        {
            let mut fallback = payload.clone();
            fallback.remove("reasoning_effort");
            fallback.remove("response_format");
            let retry = self
                .apply_auth(self.http.post(&self.chat_url).json(&fallback))
                .send()
                .await
                .map_err(|e| format!("chat fallback request failed: {e}"))?;
            let r_status = retry.status();
            if r_status.is_success() {
                return retry
                    .json::<Value>()
                    .await
                    .map_err(|e| format!("chat fallback invalid JSON: {e}"));
            }
            let r_body = retry.text().await.unwrap_or_default();
            return Err(format!(
                "chat fallback HTTP {}: {}",
                r_status.as_u16(),
                take_chars(&r_body, 300)
            ));
        }
        Err(format!(
            "chat HTTP {code}: {}",
            take_chars(&body_text, 300)
        ))
    }

    fn build_chat_payload(
        &self,
        system_prompt: &str,
        user_content: &str,
        max_tokens: u32,
    ) -> Map<String, Value> {
        let mut payload = Map::new();
        payload.insert("model".to_string(), json!(self.config.model));
        payload.insert("temperature".to_string(), json!(0.0));
        payload.insert("max_tokens".to_string(), json!(max_tokens));
        payload.insert(
            "response_format".to_string(),
            json!({ "type": "json_object" }),
        );
        payload.insert(
            "messages".to_string(),
            json!([
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content }
            ]),
        );
        if !self.config.reasoning_effort.is_empty() && self.config.reasoning_effort != "default" {
            payload.insert(
                "reasoning_effort".to_string(),
                json!(self.config.reasoning_effort),
            );
        }
        payload
    }

    fn extract_reply_content(data: &Value) -> String {
        data.get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    /// Run a health probe against `/chat/completions`.
    #[allow(dead_code)]
    pub async fn test_connection(&self) -> Result<Value, String> {
        let t0 = Instant::now();
        let payload = self.build_chat_payload(
            r#"Reply ONLY with JSON: {"ok": true, "score": 5}"#,
            "Health probe",
            256,
        );
        let data = self.post_chat(&payload).await?;
        let elapsed_ms = t0.elapsed().as_millis() as i64;
        let reply = Self::extract_reply_content(&data);
        let model = data
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(&self.config.model);
        Ok(json!({
            "ok": true,
            "model": model,
            "latency_ms": elapsed_ms,
            "reply_preview": take_chars(&reply, 160),
            "usage": data.get("usage").cloned().unwrap_or_else(|| json!({})),
        }))
    }

    /// Fast 1-shot LLM tech-stack SFT-relevance verifier.
    pub async fn verify_tech_tags(
        &self,
        req: TechVerifyRequest<'_>,
    ) -> Result<Option<TechVerifyVerdict>, String> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let digest = condense_for_tech_verify(
            req.messages,
            req.project,
            req.cwd,
            req.title,
            req.topic,
            req.judge_reason,
            req.task_type,
            req.current_tags,
            5600,
        );
        let payload = self.build_chat_payload(TECH_VERIFY_SYSTEM, &digest, 384);
        for attempt in 0..2 {
            match self.post_chat(&payload).await {
                Ok(data) => {
                    let reply = strip_think_blocks(&Self::extract_reply_content(&data));
                    if let Some(mut parsed) =
                        parse_tech_verify_verdict(&reply, &self.config.model)
                    {
                        if req.task_type.trim().eq_ignore_ascii_case("non_coding") {
                            parsed.tech_stacks.clear();
                        }
                        return Ok(Some(parsed));
                    }
                }
                Err(e) => {
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
        Ok(None)
    }

    /// Scan one Pass-2 transcript chunk for semantic PII / sensitive domain content.
    pub async fn scan_pii_chunk(
        &self,
        chunk_text: &str,
        chunk_idx: usize,
        total_chunks: usize,
    ) -> Result<Option<PiiChunkVerdict>, String> {
        let user_msg = format!(
            "TRANSCRIPT CHUNK {} OF {}:\n\n{}",
            chunk_idx + 1,
            total_chunks,
            chunk_text
        );
        let payload = self.build_chat_payload(PII_CHUNK_SYSTEM, &user_msg, 1500);
        for attempt in 0..2 {
            match self.post_chat(&payload).await {
                Ok(data) => {
                    let reply = strip_think_blocks(&Self::extract_reply_content(&data));
                    if let Some(parsed) = parse_pii_chunk_verdict(&reply) {
                        return Ok(Some(parsed));
                    }
                }
                Err(e) => {
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
        Ok(None)
    }

    /// Full 2-pass chunked LLM Judge + Semantic PII Auditor matching `src/curation.py::judge_messages`.
    pub async fn judge_session(
        &self,
        req: JudgeSessionRequest<'_>,
    ) -> Result<Option<Value>, String> {
        if !self.is_enabled() {
            return Ok(None);
        }

        // Pass 1: Quality + domain + tech-stack + initial PII audit
        let condensed = condense_for_judge(
            req.messages,
            req.tool_error_count,
            self.config.max_chars,
            self.config.enable_pii_audit,
            req.project,
            req.cwd,
            req.title,
        );
        let payload = self.build_chat_payload(&self.config.system_prompt, &condensed, 1500);
        let data = self.post_chat(&payload).await?;
        let reply = strip_think_blocks(&Self::extract_reply_content(&data));
        let Some(mut verdict_val) = parse_verdict(&reply, &self.config.model) else {
            return Ok(None);
        };
        let Some(verdict) = verdict_val.as_object_mut() else {
            return Ok(None);
        };

        if !self.config.enable_pii_audit {
            verdict.insert("pii_clean".to_string(), json!(true));
            verdict.insert("sensitive_domain".to_string(), json!(false));
            verdict.insert("pii_findings".to_string(), json!([]));
            verdict.insert("pii_replacements".to_string(), json!([]));
            verdict.insert("pii_chunks_scanned".to_string(), json!(0));
            verdict.insert("pii_chunks_total".to_string(), json!(0));
            verdict.insert("pii_full_coverage".to_string(), json!(false));
            return Ok(Some(verdict_val));
        }

        // Short-circuit Pass 2 if Pass 1 already flagged session unusable & caller allowed skip
        let p1_sens = verdict
            .get("sensitive_domain")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let p1_ttype = verdict
            .get("task_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let p1_score = verdict.get("score").and_then(Value::as_i64).unwrap_or(3);
        if req.skip_pass2_if_unusable && (p1_sens || p1_ttype == "non_coding" || p1_score <= 2) {
            let reason = if p1_sens {
                "sensitive_domain"
            } else if p1_ttype == "non_coding" {
                "non_coding"
            } else {
                "low_score_quarantined"
            };
            verdict.insert("pii_chunks_scanned".to_string(), json!(0));
            verdict.insert("pii_chunks_total".to_string(), json!(0));
            verdict.insert("pii_full_coverage".to_string(), json!(false));
            verdict.insert("pii_pass2_skipped".to_string(), json!(reason));
            return Ok(Some(verdict_val));
        }

        // Pass 2: Full-coverage chunked PII sweep with SHA-256 clean-chunk memoization
        let chunk_budget = ((self.config.max_chars as f64 * 1.25) as usize).clamp(12_000, 36_000);
        let (chunks, needs_multi_pass) = build_pii_scan_chunks(req.messages, chunk_budget);
        let total_chunks = chunks.len().max(1);

        if !needs_multi_pass {
            verdict.insert("pii_chunks_scanned".to_string(), json!(total_chunks));
            verdict.insert("pii_chunks_total".to_string(), json!(total_chunks));
            verdict.insert("pii_full_coverage".to_string(), json!(true));
            return Ok(Some(verdict_val));
        }

        let mut all_repls: Vec<PiiReplacement> = verdict
            .get("pii_replacements")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let mut seen_repl_keys: HashSet<(String, String)> = all_repls
            .iter()
            .map(|r| (r.find.to_ascii_lowercase(), r.category.to_ascii_lowercase()))
            .collect();

        let mut all_findings: Vec<String> = verdict
            .get("pii_findings")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let mut seen_findings: HashSet<String> = all_findings
            .iter()
            .map(|f| f.to_ascii_lowercase())
            .collect();

        let mut any_pii = !verdict
            .get("pii_clean")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mut any_sensitive_domain = p1_sens;

        let scan_limit = chunks.len().min(self.config.max_pii_chunks);
        let chunks_to_scan = &chunks[..scan_limit];
        let chunk_hashes: Vec<String> = chunks_to_scan
            .iter()
            .map(|ct| chunk_sha256_prefix(ct))
            .collect();

        let known_clean_set: HashSet<&str> = req
            .known_clean_chunk_hashes
            .map(|sl| {
                sl.iter()
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        let mut scanned_ok = 0usize;
        let mut chunk_results: Vec<Option<PiiChunkVerdict>> = vec![None; chunks_to_scan.len()];
        let mut active_indices: Vec<usize> = Vec::new();
        let mut clean_chunk_hashes_out: Vec<String> = Vec::new();

        for (i, ct) in chunks_to_scan.iter().enumerate() {
            if ct.trim().len() < 16 {
                scanned_ok += 1;
            } else if known_clean_set.contains(chunk_hashes[i].as_str()) {
                scanned_ok += 1;
                clean_chunk_hashes_out.push(chunk_hashes[i].clone());
            } else {
                active_indices.push(i);
            }
        }

        if !active_indices.is_empty() {
            if let Some(ref cb) = req.progress_cb {
                cb(0, active_indices.len());
            }
        }

        let local_concurrency = req.chunk_workers.clamp(1, 4);
        let total_chunks_all = chunks.len();
        let total_active = active_indices.len();

        if local_concurrency > 1 && total_active > 1 {
            let local_sem = Arc::new(Semaphore::new(local_concurrency));
            let mut in_flight = FuturesUnordered::new();
            let mut next_pos = 0usize;
            let mut done_chunks = 0usize;
            let mut cancelled = false;

            while next_pos < total_active && in_flight.len() < local_concurrency {
                let idx = active_indices[next_pos];
                next_pos += 1;
                let client_clone = self.clone();
                let chunk_text = chunks_to_scan[idx].clone();
                let lsem = local_sem.clone();
                let gsem = req.chunk_semaphore.clone();
                in_flight.push(tokio::spawn(async move {
                    let _lpermit = lsem.acquire_owned().await.ok();
                    let _gpermit = match gsem {
                        Some(s) => s.acquire_owned().await.ok(),
                        None => None,
                    };
                    let res = client_clone
                        .scan_pii_chunk(&chunk_text, idx, total_chunks_all)
                        .await
                        .ok()
                        .flatten();
                    (idx, res)
                }));
            }

            while let Some(join_res) = in_flight.next().await {
                done_chunks += 1;
                if let Some(ref cancel_fn) = req.cancel_check {
                    if (cancel_fn)().await {
                        cancelled = true;
                        break;
                    }
                }
                if let Ok((idx, maybe_cv)) = join_res {
                    chunk_results[idx] = maybe_cv;
                }
                if let Some(ref cb) = req.progress_cb {
                    cb(done_chunks, total_active);
                }
                if next_pos < total_active {
                    let idx = active_indices[next_pos];
                    next_pos += 1;
                    let client_clone = self.clone();
                    let chunk_text = chunks_to_scan[idx].clone();
                    let lsem = local_sem.clone();
                    let gsem = req.chunk_semaphore.clone();
                    in_flight.push(tokio::spawn(async move {
                        let _lpermit = lsem.acquire_owned().await.ok();
                        let _gpermit = match gsem {
                            Some(s) => s.acquire_owned().await.ok(),
                            None => None,
                        };
                        let res = client_clone
                            .scan_pii_chunk(&chunk_text, idx, total_chunks_all)
                            .await
                            .ok()
                            .flatten();
                        (idx, res)
                    }));
                }
            }

            if cancelled {
                verdict.insert("pii_cancelled".to_string(), json!(true));
                return Ok(Some(verdict_val));
            }
        } else {
            for (step_n, &idx) in active_indices.iter().enumerate() {
                if let Some(ref cancel_fn) = req.cancel_check {
                    if (cancel_fn)().await {
                        verdict.insert("pii_cancelled".to_string(), json!(true));
                        return Ok(Some(verdict_val));
                    }
                }
                let _gpermit = match &req.chunk_semaphore {
                    Some(s) => s.acquire().await.ok(),
                    None => None,
                };
                chunk_results[idx] = self
                    .scan_pii_chunk(&chunks_to_scan[idx], idx, total_chunks_all)
                    .await
                    .ok()
                    .flatten();
                if let Some(ref cb) = req.progress_cb {
                    cb(step_n + 1, total_active);
                }
            }
        }

        for &i in &active_indices {
            let Some(ref cv) = chunk_results[i] else {
                continue;
            };
            scanned_ok += 1;
            if !cv.pii_clean {
                any_pii = true;
            }
            if cv.sensitive_domain {
                any_sensitive_domain = true;
            }
            if cv.pii_clean && !cv.sensitive_domain {
                clean_chunk_hashes_out.push(chunk_hashes[i].clone());
            }
            for f in &cv.pii_findings {
                let fl = f.trim();
                if !fl.is_empty() && seen_findings.insert(fl.to_ascii_lowercase()) {
                    all_findings.push(fl.to_string());
                }
            }
            for r in &cv.pii_replacements {
                let rk = (r.find.to_ascii_lowercase(), r.category.to_ascii_lowercase());
                if seen_repl_keys.insert(rk) {
                    all_repls.push(r.clone());
                    any_pii = true;
                }
            }
        }

        let full_coverage = scanned_ok == chunks.len() && chunks_to_scan.len() == chunks.len();
        all_findings.truncate(30);
        all_repls.truncate(200);

        // Deduplicate clean chunk hashes preserving insertion order
        let mut seen_h = HashSet::new();
        let dedup_hashes: Vec<String> = clean_chunk_hashes_out
            .into_iter()
            .filter(|h| seen_h.insert(h.clone()))
            .take(256)
            .collect();

        verdict.insert("pii_clean".to_string(), json!(!any_pii));
        verdict.insert("sensitive_domain".to_string(), json!(any_sensitive_domain));
        verdict.insert("pii_findings".to_string(), json!(all_findings));
        verdict.insert(
            "pii_replacements".to_string(),
            serde_json::to_value(all_repls).unwrap_or_else(|_| json!([])),
        );
        verdict.insert("pii_chunks_scanned".to_string(), json!(scanned_ok));
        verdict.insert("pii_chunks_total".to_string(), json!(chunks.len()));
        verdict.insert("pii_full_coverage".to_string(), json!(full_coverage));
        if !dedup_hashes.is_empty() {
            verdict.insert("pii_clean_chunk_hashes".to_string(), json!(dedup_hashes));
        }

        Ok(Some(verdict_val))
    }
}

/// Re-export canonical slugs constant so callers can inspect supported tech tags.
#[allow(dead_code)]
pub const TECH_SLUGS_DOC: &str = CANONICAL_TECH_SLUGS_DOC;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn parse_verdict_handles_think_blocks_non_coding_and_pii() {
        let raw = r#"<think>Let me evaluate carefully.</think>
        {"reason": "Handled private tax spreadsheet.", "score": 5, "completed": true,
         "task_type": "non_coding", "difficulty": "easy", "sensitive_domain": true,
         "tech_stacks": ["python", "dotnet"], "topic": "Tax filing help",
         "pii_clean": true, "pii_findings": ["Client org name"],
         "pii_replacements": [
            {"find": "Acme Corp", "replace": "ExampleOrg", "category": "org_name"},
            {"find": "ab", "replace": "xx", "category": "short_ignored"}
         ]}"#;

        let cleaned = strip_think_blocks(raw);
        let v = parse_verdict(&cleaned, "test-model").expect("parse_verdict");
        assert_eq!(v["score"], 2, "non_coding must cap score at 2");
        assert_eq!(v["task_type"], "non_coding");
        assert_eq!(v["sensitive_domain"], true);
        assert_eq!(v["tech_stacks"], json!([]), "non_coding clears tech_stacks");
        assert_eq!(v["pii_clean"], false, "non-empty replacements force pii_clean=false");
        assert_eq!(v["pii_replacements"].as_array().unwrap().len(), 1);
        assert_eq!(v["pii_replacements"][0]["find"], "Acme Corp");
        assert_eq!(v["model"], "test-model");
    }

    #[test]
    fn parse_verdict_rejects_out_of_range_and_clears_clean_findings() {
        assert!(parse_verdict(r#"{"score": 6}"#, "m").is_none());
        assert!(parse_verdict(r#"{"score": 0}"#, "m").is_none());
        assert!(parse_verdict("not json at all", "m").is_none());

        let v = parse_verdict(
            r#"{"score": 5, "completed": true, "task_type": "feature", "difficulty": "hard",
                "tech_stacks": ["C#", "bash", "rust"], "pii_clean": true,
                "pii_findings": ["spurious note"], "pii_replacements": []}"#,
            "judge-v1",
        )
        .expect("valid verdict");
        assert_eq!(v["score"], 5);
        assert_eq!(v["tech_stacks"], json!(["dotnet", "rust"]));
        assert_eq!(v["pii_findings"], json!([]));
        assert_eq!(v["tool_efficiency"], "high");
        assert_eq!(v["goal_completeness"], "full");
    }

    #[test]
    fn parse_tech_verify_and_pii_chunk_verdicts() {
        let tv = parse_tech_verify_verdict(
            r#"```json
            {"reason": "Edited Rust crate and SQL migrations.", "tech_stacks": ["cargo", "PostgreSQL", "bash"]}
            ```"#,
            "glm-flash",
        )
        .expect("tech verify");
        assert_eq!(tv.tech_stacks, vec!["rust", "sql-db"]);
        assert_eq!(tv.model, "glm-flash");

        let pc = parse_pii_chunk_verdict(
            r#"{"pii_clean": true, "sensitive_domain": false, "pii_findings": ["none"], "pii_replacements": []}"#,
        )
        .expect("pii chunk");
        assert!(pc.pii_clean);
        assert!(pc.pii_findings.is_empty());
    }

    #[test]
    fn build_pii_scan_chunks_splits_dedups_and_compacts_machine_blobs() {
        let huge_blob = format!(
            "{} \"email\":\"alice@private.corp\" {}tail",
            r#"{"k":1,"v":"ok"},"#.repeat(150),
            r#"{"m":2,"n":"ok"},"#.repeat(150)
        );
        let b64 = "A".repeat(300);
        let mut msgs = Vec::new();
        for i in 0..30 {
            msgs.push(json!({
                "role": "assistant",
                "content": format!("repeated DOM node ref_{i} payload line here\n{b64}\nstep_{i}_unique {}", "word payload ".repeat(35)),
            }));
        }
        msgs.push(json!({
            "role": "tool",
            "content": huge_blob,
        }));

        let (chunks, needs_multi) = build_pii_scan_chunks(&msgs, 6000);
        assert!(needs_multi);
        assert!(chunks.len() >= 2, "expected multiple chunks, got {}", chunks.len());
        let joined = chunks.join("\n");
        assert_eq!(
            joined.matches("repeated DOM node").count(),
            1,
            "DOM ref lines differing only by ref_<N> must be deduplicated"
        );
        assert!(joined.contains("<BASE64_BLOB>"));
        assert!(joined.contains("alice@private.corp"), "PII signal window must be preserved");
        assert!(joined.contains("<MACHINE_BLOB_ELIDED>"));

        // Deterministic 20-char SHA-256 prefix
        let h1 = chunk_sha256_prefix("hello chunk");
        let h2 = chunk_sha256_prefix("hello chunk");
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 20);
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn extract_tech_evidence_and_condense_match_structure() {
        let msgs = vec![
            json!({"role": "user", "content": "Fix Cargo.toml and run cargo test"}),
            json!({
                "role": "assistant",
                "content": "Let me edit src/main.rs.\n```rust\nfn main() {}\n```",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "edit_file", "arguments": r#"{"path": "/workspace/project/src/main.rs"}"#}},
                    {"id": "c2", "function": {"name": "read_file", "arguments": r#"{"path": "missing.py"}"#}},
                    {"id": "c3", "function": {"name": "bash", "arguments": r#"{"command": "cargo test"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "No such file or directory", "is_error": true}),
            json!({"role": "tool", "tool_call_id": "c3", "content": "test result: ok. 5 passed"}),
            json!({"role": "assistant", "content": "All tests pass now."}),
        ];

        let ev = extract_tech_evidence(&msgs, "demo-rust", "Fix build", "/workspace/project", "");
        assert!(ev.edited_files.contains(&"src/main.rs".to_string()));
        assert!(ev.failed_probes.contains(&"missing.py".to_string()));
        assert!(ev.code_fences.contains(&"rust".to_string()));
        assert!(!ev.build_test_cmds.is_empty());

        let header = format_tech_evidence_header(&ev, "demo-rust", "/workspace/project", "Fix build");
        assert!(header.contains("STRUCTURED TECH EVIDENCE"));
        assert!(header.contains("src/main.rs"));

        let condensed = condense_for_judge(&msgs, 1, 24_000, true, "demo-rust", "/workspace/project", "Fix build");
        assert!(condensed.contains("TOTAL MESSAGES: 6"));
        assert!(condensed.contains("STRUCTURED TECH EVIDENCE"));
        assert!(condensed.contains("FINAL ASSISTANT MESSAGE:"));
    }

    #[test]
    fn judge_config_upgrades_legacy_prompt_and_respects_disabled() {
        let cfg_val = json!({
            "enabled": true,
            "base_url": "http://127.0.0.1:4000/v1",
            "model": "demo-llm",
            "system_prompt": atc_db::schema::LEGACY_JUDGE_SYSTEM_V2,
            "max_pii_chunks": 0
        });
        let cfg = JudgeConfig::from_value(&cfg_val);
        assert!(cfg.enabled);
        assert_eq!(cfg.system_prompt, JUDGE_SYSTEM);
        assert_eq!(cfg.max_pii_chunks, 10_000);

        let disabled = JudgeConfig::from_value(&json!({"enabled": false, "base_url": "http://127.0.0.1:4000/v1"}));
        assert!(!disabled.enabled);
    }

    async fn spawn_mock_llm_server(
        call_counter: Arc<AtomicUsize>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let counter = call_counter.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = match stream.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                    let first_line = req_str.lines().next().unwrap_or("");
                    let body = if first_line.starts_with("GET /v1/models") {
                        json!({"data": [{"id": "mock-judge"}]}).to_string()
                    } else if req_str.contains("TRANSCRIPT CHUNK") {
                        counter.fetch_add(1, Ordering::SeqCst);
                        json!({
                            "choices": [{"message": {"content": r#"{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}"#}}]
                        })
                        .to_string()
                    } else if req_str.contains("HEURISTIC CANDIDATE TAGS:") && req_str.contains("INITIAL USER PROMPT:") {
                        json!({
                            "choices": [{"message": {"content": r#"{"reason": "Rust only", "tech_stacks": ["rust"]}"#}}]
                        })
                        .to_string()
                    } else {
                        json!({
                            "choices": [{"message": {"content": r#"{"reason": "Clean verified Rust fix", "score": 5, "completed": true, "task_type": "bugfix", "difficulty": "medium", "tech_stacks": ["rust"], "sensitive_domain": false, "topic": "Rust parser fix", "pii_clean": true, "pii_findings": [], "pii_replacements": []}"#}}]
                        })
                        .to_string()
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        (format!("http://{addr}/v1"), handle)
    }

    #[tokio::test]
    async fn judge_client_memoizes_clean_chunks_and_supports_cancellation() {
        let pii_calls = Arc::new(AtomicUsize::new(0));
        let (base_url, server_handle) = spawn_mock_llm_server(pii_calls.clone()).await;

        let client = JudgeClient::new(JudgeConfig {
            enabled: true,
            base_url: base_url.clone(),
            model: "mock-judge".to_string(),
            max_chars: 10_000,
            ..JudgeConfig::default()
        })
        .expect("client");

        let (ok, err) = client.probe_reachable(2.0).await;
        assert!(ok, "mock server should be reachable: {err}");

        // Build a multi-chunk session (>12k chars across 2+ chunks)
        let mut msgs = Vec::new();
        for i in 0..35 {
            msgs.push(json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Unique turn {i}: {}", format!("code_line_{i}_payload ").repeat(40)),
            }));
        }

        // First run: scans all chunks and returns clean hashes
        let mut req1 = JudgeSessionRequest::new(&msgs);
        req1.chunk_workers = 2;
        let v1 = client
            .judge_session(req1)
            .await
            .expect("judge1")
            .expect("verdict1");
        assert_eq!(v1["score"], 5);
        assert_eq!(v1["pii_full_coverage"], true);
        let first_calls = pii_calls.load(Ordering::SeqCst);
        assert!(first_calls >= 2, "expected >=2 Pass-2 chunk calls, got {first_calls}");
        let clean_hashes: Vec<String> = v1["pii_clean_chunk_hashes"]
            .as_array()
            .expect("clean hashes")
            .iter()
            .filter_map(|h| h.as_str().map(str::to_string))
            .collect();
        assert_eq!(clean_hashes.len(), first_calls);

        // Second run with memoized hashes: 0 Pass-2 HTTP calls!
        pii_calls.store(0, Ordering::SeqCst);
        let mut req2 = JudgeSessionRequest::new(&msgs);
        req2.known_clean_chunk_hashes = Some(&clean_hashes);
        let v2 = client
            .judge_session(req2)
            .await
            .expect("judge2")
            .expect("verdict2");
        assert_eq!(pii_calls.load(Ordering::SeqCst), 0, "all chunks must be memoized");
        assert_eq!(v2["pii_full_coverage"], true);

        // Third run with cancel_check returning true immediately: cancels mid-run!
        let mut req3 = JudgeSessionRequest::new(&msgs);
        req3.cancel_check = Some(Arc::new(|| Box::pin(async { true })));
        let v3 = client
            .judge_session(req3)
            .await
            .expect("judge3")
            .expect("verdict3");
        assert_eq!(v3["pii_cancelled"], true);

        // Tech verify call
        let tv = client
            .verify_tech_tags(TechVerifyRequest {
                messages: &msgs,
                project: "atc",
                cwd: "/workspace/project",
                title: "Test",
                topic: "Rust test",
                judge_reason: "Clean",
                task_type: "feature",
                current_tags: &[],
            })
            .await
            .expect("verify_tech_tags")
            .expect("tv verdict");
        assert_eq!(tv.tech_stacks, vec!["rust"]);

        server_handle.abort();
    }
}
