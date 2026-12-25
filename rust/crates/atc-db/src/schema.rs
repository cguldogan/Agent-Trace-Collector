//! PostgreSQL 16 schema definition, idempotent initialization with advisory lock,
//! LLM judge config defaults/masking, and tech-tag normalization helpers.
//!
//! 100% schema & behavioral parity with `src/db.py`.

use crate::error::DbResult;
use deadpool_postgres::Pool;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashSet};
use std::env;
use std::sync::LazyLock;

/// Advisory lock ID serializing concurrent container startups (`worker` + `web`) during DDL init.
pub const SCHEMA_INIT_LOCK_ID: i64 = 8430002;

/// Advisory lock ID preventing concurrent session enrichment backfills.
pub const BACKFILL_ADVISORY_LOCK_ID: i64 = 84302027;

/// Algorithm version for deterministic `tech_tags` enrichment.
pub const TECH_TAGS_ALGO_VERSION: u32 = atc_core::tech_tags::TECH_TAGS_ALGO_VERSION;

/// Version of the 1-shot LLM tech-stack verification pass.
pub const TECH_VERIFY_VERSION: i32 = 1;

/// Exact PostgreSQL 16 schema matching `src/db.py::SCHEMA_SQL`.
pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS worker_config (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    scan_interval_sec INT NOT NULL DEFAULT 3600,
    next_scan_at TIMESTAMPTZ,
    mode TEXT NOT NULL DEFAULT 'idle',
    current_agent TEXT,
    cycles_completed BIGINT NOT NULL DEFAULT 0,
    files_ingested BIGINT NOT NULL DEFAULT 0,
    sessions_upserted BIGINT NOT NULL DEFAULT 0,
    files_rescued BIGINT NOT NULL DEFAULT 0,
    last_cycle_ms INT NOT NULL DEFAULT 0,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS ingest_sources (
    source_key TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    mtime_ns BIGINT NOT NULL,
    size_bytes BIGINT NOT NULL,
    session_count INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_scanned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_on_host_at TIMESTAMPTZ,
    last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingest_sources_agent_status ON ingest_sources (agent, status);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    raw_session_id TEXT NOT NULL,
    parent_session_id TEXT,
    is_subagent BOOLEAN NOT NULL DEFAULT FALSE,
    source_key TEXT,
    source_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    source_deleted_at TIMESTAMPTZ,
    project TEXT NOT NULL DEFAULT '',
    cwd TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    primary_model TEXT NOT NULL DEFAULT 'unknown',
    models_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    started_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    message_count INT NOT NULL DEFAULT 0,
    user_turn_count INT NOT NULL DEFAULT 0,
    assistant_turn_count INT NOT NULL DEFAULT 0,
    tool_call_count INT NOT NULL DEFAULT 0,
    tool_success_count INT NOT NULL DEFAULT 0,
    tool_error_count INT NOT NULL DEFAULT 0,
    has_thinking BOOLEAN NOT NULL DEFAULT FALSE,
    has_verification BOOLEAN NOT NULL DEFAULT FALSE,
    outcome TEXT NOT NULL DEFAULT 'unknown',
    heuristic_score SMALLINT NOT NULL DEFAULT 3,
    llm_score SMALLINT,
    effective_score SMALLINT GENERATED ALWAYS AS (COALESCE(llm_score, heuristic_score)) STORED,
    privacy_quarantine BOOLEAN NOT NULL DEFAULT FALSE,
    privacy_approved BOOLEAN NOT NULL DEFAULT FALSE,
    privacy_risk TEXT NOT NULL DEFAULT 'clean',
    judged_by_model TEXT,
    judged_at TIMESTAMPTZ,
    task_type TEXT,
    difficulty TEXT,
    llm_pii_clean BOOLEAN,
    llm_pii_findings JSONB NOT NULL DEFAULT '[]'::jsonb,
    judge JSONB NOT NULL DEFAULT '{}'::jsonb,
    input_tokens BIGINT NOT NULL DEFAULT 0,
    output_tokens BIGINT NOT NULL DEFAULT 0,
    cache_read_tokens BIGINT NOT NULL DEFAULT 0,
    cache_write_tokens BIGINT NOT NULL DEFAULT 0,
    estimated_sft_tokens INT NOT NULL DEFAULT 0,
    tools_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    tool_definitions JSONB NOT NULL DEFAULT '[]'::jsonb,
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

ALTER TABLE sessions ADD COLUMN IF NOT EXISTS judged_by_model TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS judged_at TIMESTAMPTZ;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS task_type TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS difficulty TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS llm_pii_clean BOOLEAN;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS llm_pii_findings JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS tech_tags JSONB;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS signals JSONB;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS estimated_cost_usd DOUBLE PRECISION;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS cache_savings_usd DOUBLE PRECISION;
ALTER TABLE worker_heartbeats ADD COLUMN IF NOT EXISTS active_items JSONB NOT NULL DEFAULT '[]'::jsonb;

CREATE INDEX IF NOT EXISTS idx_sessions_filter
    ON sessions (agent, primary_model, effective_score DESC, is_subagent, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_timeline
    ON sessions (is_subagent, COALESCE(started_at, ingested_at) DESC)
    INCLUDE (effective_score, estimated_sft_tokens, estimated_cost_usd, cache_savings_usd);
CREATE INDEX IF NOT EXISTS idx_sessions_activity
    ON sessions (is_subagent, COALESCE(updated_at, started_at, ingested_at) DESC)
    INCLUDE (effective_score, estimated_sft_tokens, estimated_cost_usd, cache_savings_usd);
CREATE INDEX IF NOT EXISTS idx_sessions_unjudged_queue
    ON sessions (is_subagent, privacy_quarantine, COALESCE(estimated_sft_tokens, 0))
    WHERE llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan');
CREATE INDEX IF NOT EXISTS idx_sessions_rescued ON sessions (source_deleted) WHERE source_deleted = TRUE;
CREATE INDEX IF NOT EXISTS idx_sessions_privacy ON sessions (privacy_quarantine, privacy_approved);
CREATE INDEX IF NOT EXISTS idx_sessions_tools_gin ON sessions USING GIN (tools_used);
DROP INDEX IF EXISTS idx_sessions_meta_gin;
CREATE INDEX IF NOT EXISTS idx_sessions_fts ON sessions
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(project, '')));
CREATE INDEX IF NOT EXISTS idx_sessions_tech_tags_gin ON sessions USING GIN (tech_tags);
CREATE INDEX IF NOT EXISTS idx_sessions_signals_gin ON sessions USING GIN (signals);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions (parent_session_id) WHERE parent_session_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS export_runs (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    filters JSONB NOT NULL DEFAULT '{}'::jsonb,
    options JSONB NOT NULL DEFAULT '{}'::jsonb,
    train_records INT NOT NULL DEFAULT 0,
    valid_records INT NOT NULL DEFAULT 0,
    rejected_records INT NOT NULL DEFAULT 0,
    output_dir TEXT NOT NULL,
    report JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- =========================================================================
-- Strictly Isolated External Datasets Compartment (zero overlap with sessions)
-- =========================================================================

CREATE TABLE IF NOT EXISTS external_datasets (
    id TEXT PRIMARY KEY,
    slug TEXT NOT NULL,
    display_name TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    license TEXT NOT NULL DEFAULT '',
    record_kind TEXT NOT NULL DEFAULT 'mixed',
    row_count INTEGER NOT NULL DEFAULT 0,
    sft_count INTEGER NOT NULL DEFAULT 0,
    dpo_count INTEGER NOT NULL DEFAULT 0,
    grpo_count INTEGER NOT NULL DEFAULT 0,
    verified_count INTEGER NOT NULL DEFAULT 0,
    scrubbed_count INTEGER NOT NULL DEFAULT 0,
    quarantined_count INTEGER NOT NULL DEFAULT 0,
    loop_count INTEGER NOT NULL DEFAULT 0,
    infra_error_count INTEGER NOT NULL DEFAULT 0,
    full_cot_count INTEGER NOT NULL DEFAULT 0,
    summarized_cot_count INTEGER NOT NULL DEFAULT 0,
    total_tokens BIGINT NOT NULL DEFAULT 0,
    subsets_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    domains_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    models_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    tech_tags_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    audit_report_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS external_records (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES external_datasets(id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,
    subset TEXT NOT NULL DEFAULT 'default',
    record_kind TEXT NOT NULL DEFAULT 'sft',
    domain TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    rejected_model TEXT NOT NULL DEFAULT '',
    difficulty TEXT NOT NULL DEFAULT '',
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    reasoning_fidelity TEXT NOT NULL DEFAULT 'none',
    title TEXT NOT NULL DEFAULT '',
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    chosen JSONB NOT NULL DEFAULT '[]'::jsonb,
    rejected JSONB NOT NULL DEFAULT '[]'::jsonb,
    rejected_reason TEXT NOT NULL DEFAULT '',
    is_infra_error BOOLEAN NOT NULL DEFAULT FALSE,
    infra_error_kind TEXT NOT NULL DEFAULT '',
    group_id TEXT NOT NULL DEFAULT '',
    passed BOOLEAN,
    reward DOUBLE PRECISION,
    advantage DOUBLE PRECISION,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    privacy_status TEXT NOT NULL DEFAULT 'clean',
    privacy_quarantine BOOLEAN NOT NULL DEFAULT FALSE,
    privacy_audit JSONB NOT NULL DEFAULT '{}'::jsonb,
    has_repetition_loop BOOLEAN NOT NULL DEFAULT FALSE,
    tech_tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    signals JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    search_text TEXT NOT NULL DEFAULT '',
    imported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ext_records_dataset_filter
    ON external_records (dataset_id, subset, record_kind, domain, privacy_status);
CREATE INDEX IF NOT EXISTS idx_ext_records_group
    ON external_records (dataset_id, group_id) WHERE group_id <> '';
CREATE INDEX IF NOT EXISTS idx_ext_records_tech_tags_gin
    ON external_records USING GIN (tech_tags);
CREATE INDEX IF NOT EXISTS idx_ext_records_fts
    ON external_records
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(domain, '') || ' ' || coalesce(source, '') || ' ' || coalesce(model, '') || ' ' || left(coalesce(search_text, ''), 4000)));
"#;

pub const LOCAL_STUDENT_MODEL_PATTERNS: &[&str] = &[
    "%glm%",
    "litellm/%",
    "%-exl3%",
    "%-4bit%",
    "%-8bit%",
    "%-gguf%",
    "%-mlx%",
    "%-awq%",
    "%35b%",
    "%27b%",
    "%14b%",
    "%7b%",
    "%8b%",
];

pub fn is_local_student_model(model_name: &str) -> bool {
    let low = model_name.trim().to_ascii_lowercase();
    if low.is_empty() || low == "unknown" || low.starts_with("litellm/") {
        return true;
    }
    const SUBSTRS: &[&str] = &[
        "glm", "-exl3", "-4bit", "-8bit", "-gguf", "-mlx", "-awq", "35b", "27b", "14b", "7b", "8b",
    ];
    SUBSTRS.iter().any(|sub| low.contains(sub))
}

pub const CANONICAL_TECH_SLUGS_DOC: &str = "python, mlx, pytorch, swift, android-kotlin, java, dotnet, react, typescript, javascript, web-html-css, rust, go, cpp-c, godot, blender-3d, unity, flutter-dart, ruby, php, elixir, zig, lua, shaders-gpu, terraform-iac, docker-devops, sql-db, scala, clojure, haskell, julia, solidity, astro, svelte, vue, r-lang, nim, ocaml";

pub const LEGACY_JUDGE_SYSTEM_V1: &str = concat!(
    "You are a strict data-quality judge AND privacy scrubber for coding-agent SFT training data. ",
    "Reply with ONLY a JSON object matching this exact structure:\n",
    r#"{"score": <1-5>, "completed": <true|false>, "#,
    r#""task_type": "<bugfix|feature|refactor|devops|testing|research|config|other>", "#,
    r#""difficulty": "<easy|medium|hard>", "#,
    r#""topic": "<2-5 word task summary>", "#,
    r#""reason": "<one concise sentence>", "#,
    r#""pii_clean": <true|false>, "#,
    r#""pii_findings": ["<short description of any real leaked PII/secret>"], "#,
    r#""pii_replacements": [{"find": "<exact literal substring from transcript>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|hostname|secret>"}]}"#,
    "\n\n",
    "Scoring rubric:\n",
    "- 5: Task clearly completed, clean tool usage, and verified (or undeniably correct & complete).\n",
    "- 4: Solidly completed with sensible tool/code steps, minor or no explicit test run.\n",
    "- 3: Plausibly completed or decent Q&A, some inefficiency or unverified assumptions.\n",
    "- 2: Partial, repetitive flailing, or uncertain outcome.\n",
    "- 1: Failed, abandoned mid-task, empty stub, or broken loop.\n\n",
    "Privacy & Auto-Scrubbing rubric (`pii_clean` & `pii_replacements`):\n",
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`, `pii_replacements: []`): ",
    "`/workspace/project`, `dev`, `dev1@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, ",
    "`local_dev_pw`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, `test_secret_*`, ",
    "`tok_test_0000*`, git commit SHAs, and UUIDs.\n",
    "- Set `pii_clean: false` ONLY if you see REAL unsanitized personal names, private client/company domains or names, ",
    "real passwords, or live unmasked credentials remaining in the text.\n",
    "- Whenever `pii_clean` is `false`, populate `pii_replacements` with EVERY exact literal substring (`find`, >= 4 chars) ",
    "and a valid format-preserving surrogate (`replace`, e.g. `Alex Dev`, `ExampleCorp`, `service.example.com`, `test_secret_demo01`) ",
    "so the trajectory can be automatically scrubbed without breaking code syntax."
);

pub const LEGACY_JUDGE_SYSTEM_V2: &str = concat!(
    "You are a strict coding-SFT data-quality judge, domain classifier, AND semantic PII auditor. ",
    "Reply with ONLY a JSON object matching this exact structure:\n",
    r#"{"score": <1-5>, "completed": <true|false>, "#,
    r#""task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", "#,
    r#""difficulty": "<easy|medium|hard>", "#,
    r#""sensitive_domain": <true|false>, "#,
    r#""topic": "<2-5 word generic task summary — NO real names>", "#,
    r#""reason": "<one concise sentence — NO real names or IDs>", "#,
    r#""pii_clean": <true|false>, "#,
    r#""pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], "#,
    r#""pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}"#,
    "\n\n",
    "Coding-SFT Quality & Domain Rubric:\n",
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n",
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n",
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n",
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n",
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n",
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n",
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n",
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): ",
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, ",
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, ",
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, ",
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n",
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n",
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
);

pub const LEGACY_JUDGE_SYSTEM_V3: &str = concat!(
    "You are a strict coding-SFT data-quality judge, multi-axis trajectory evaluator, domain classifier, AND semantic PII auditor. ",
    "Reply with ONLY a JSON object matching this exact structure (write `reason` BEFORE `score`):\n",
    r#"{"reason": "<one concise sentence explaining the verdict — NO real names or IDs>", "#,
    r#""score": <1-5>, "completed": <true|false>, "#,
    r#""goal_completeness": "<full|partial|failed>", "#,
    r#""tool_efficiency": "<high|medium|low>", "#,
    r#""tool_correctness": "<yes|partial|no>", "#,
    r#""user_frustration": "<none|resolved|unresolved>", "#,
    r#""task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", "#,
    r#""difficulty": "<easy|medium|hard>", "#,
    r#""sensitive_domain": <true|false>, "#,
    r#""topic": "<2-5 word generic task summary — NO real names>", "#,
    r#""pii_clean": <true|false>, "#,
    r#""pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], "#,
    r#""pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}"#,
    "\n\n",
    "Coding-SFT Quality & Domain Rubric:\n",
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n",
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n",
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n",
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n",
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n",
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n",
    "Multi-Axis Evaluation Rubric:\n",
    "- `tool_efficiency` (`high|medium|low`): Penalize duplicate cache-blind file reads, missed batching, or doom-loops; exempt legitimate retries after transient tool errors.\n",
    "- `tool_correctness` (`yes|partial|no`): Judge tool choice, schema-valid arguments, and logical carry-over from prior tool outputs.\n",
    "- `user_frustration` (`none|resolved|unresolved`): Judge STRICTLY from explicit user turns (repeated corrections, impatience, abandonment) — never infer satisfaction just because the assistant's sign-off is polite.\n",
    "- `goal_completeness` (`full|partial|failed`): Whether the user's objective was fully satisfied, only partially completed, or failed.\n\n",
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n",
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): ",
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, ",
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, ",
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, ",
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n",
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n",
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
);

pub const JUDGE_SYSTEM: &str = concat!(
    "You are a strict coding-SFT data-quality judge, multi-axis trajectory evaluator, SFT tech-stack curator, domain classifier, AND semantic PII auditor. ",
    "Reply with ONLY a JSON object matching this exact structure (write `reason` BEFORE `score`):\n",
    r#"{"reason": "<one concise sentence explaining the verdict — NO real names or IDs>", "#,
    r#""score": <1-5>, "completed": <true|false>, "#,
    r#""goal_completeness": "<full|partial|failed>", "#,
    r#""tool_efficiency": "<high|medium|low>", "#,
    r#""tool_correctness": "<yes|partial|no>", "#,
    r#""user_frustration": "<none|resolved|unresolved>", "#,
    r#""task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", "#,
    r#""difficulty": "<easy|medium|hard>", "#,
    r#""tech_stacks": ["<canonical_slug>"], "#,
    r#""sensitive_domain": <true|false>, "#,
    r#""topic": "<2-5 word generic task summary — NO real names>", "#,
    r#""pii_clean": <true|false>, "#,
    r#""pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], "#,
    r#""pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}"#,
    "\n\n",
    "Coding-SFT Quality & Domain Rubric:\n",
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n",
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n",
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n",
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n",
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n",
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, set `\"tech_stacks\": []`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n",
    "Strict SFT Tech-Stack Relevance Rubric (`tech_stacks`):\n",
    "- Prefer exact canonical slugs from: `python, mlx, pytorch, swift, android-kotlin, java, dotnet, react, typescript, javascript, web-html-css, rust, go, cpp-c, godot, blender-3d, unity, flutter-dart, ruby, php, elixir, zig, lua, shaders-gpu, terraform-iac, docker-devops, sql-db, scala, clojure, haskell, julia, solidity, astro, svelte, vue, r-lang, nim, ocaml`.\n",
    "- INCLUDE a stack ONLY if this trajectory substantively writes, edits, debugs, builds/tests, or deeply analyzes code/queries/manifests in that stack such that it is genuinely useful training data for a model specialized in that stack.\n",
    "- EXCLUDE: (1) speculative probes (`cat package.json 2>/dev/null`, `rg -g Cargo.toml`, missing files), (2) untouched sibling stacks in a monorepo (e.g., pure C#/`dotnet` backend fix where `AGENTS.md` mentions React/npm, or pure `.ts`/`.tsx` TypeScript work where no vanilla JS was written -> tag `typescript`/`react`, NOT `javascript`), (3) one-liner shell helpers (`python3 -c`, `node -e`) used only to parse JSON/text for another stack, (4) string literals/prompts describing other languages, and (5) pure operational app-launch / process-check / non-coding runs with zero software engineering (`[]`).\n\n",
    "Multi-Axis Evaluation Rubric:\n",
    "- `tool_efficiency` (`high|medium|low`): Penalize duplicate cache-blind file reads, missed batching, or doom-loops; exempt legitimate retries after transient tool errors.\n",
    "- `tool_correctness` (`yes|partial|no`): Judge tool choice, schema-valid arguments, and logical carry-over from prior tool outputs.\n",
    "- `user_frustration` (`none|resolved|unresolved`): Judge STRICTLY from explicit user turns (repeated corrections, impatience, abandonment) — never infer satisfaction just because the assistant's sign-off is polite.\n",
    "- `goal_completeness` (`full|partial|failed`): Whether the user's objective was fully satisfied, only partially completed, or failed.\n\n",
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n",
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): ",
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, ",
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, ",
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, ",
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n",
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n",
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
);

pub fn is_legacy_judge_prompt(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed == LEGACY_JUDGE_SYSTEM_V1.trim()
        || trimmed == LEGACY_JUDGE_SYSTEM_V2.trim()
        || trimmed == LEGACY_JUDGE_SYSTEM_V3.trim()
}

pub fn parse_llm_enabled_env() -> bool {
    if let Ok(raw_en) = env::var("LLM_ENABLED") {
        let s = raw_en.trim().to_ascii_lowercase();
        if !s.is_empty() {
            return !matches!(s.as_str(), "0" | "false" | "no" | "off" | "disabled" | "none");
        }
    }
    if let Ok(raw_url) = env::var("LLM_BASE_URL") {
        let s = raw_url.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "" | "none" | "off" | "disabled") {
            return false;
        }
    }
    true
}

pub fn default_llm_config() -> Map<String, Value> {
    let raw_url = env::var("LLM_BASE_URL")
        .unwrap_or_else(|_| "http://host.docker.internal:4000/v1".to_string());
    let clean_url = if matches!(
        raw_url.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "disabled"
    ) {
        String::new()
    } else {
        raw_url
    };
    let api_key = env::var("LLM_API_KEY").unwrap_or_default();
    let model = env::var("LLM_MODEL").unwrap_or_else(|_| "GLM-5.3-Flash-EXL3".to_string());

    let mut m = Map::new();
    m.insert("enabled".to_string(), Value::Bool(parse_llm_enabled_env()));
    m.insert("base_url".to_string(), Value::String(clean_url));
    m.insert("api_key".to_string(), Value::String(api_key));
    m.insert("model".to_string(), Value::String(model));
    m.insert(
        "reasoning_effort".to_string(),
        Value::String("low".to_string()),
    );
    m.insert("max_input_chars".to_string(), json!(24000));
    m.insert("max_pii_chunks".to_string(), json!(128));
    m.insert("concurrency".to_string(), json!(2));
    m.insert("batch_size".to_string(), json!(25));
    m.insert("enable_pii_audit".to_string(), Value::Bool(true));
    m.insert("auto_scrub_pii".to_string(), Value::Bool(true));
    m.insert("quarantine_on_llm_pii".to_string(), Value::Bool(true));
    m.insert("rejudge_outdated_models".to_string(), Value::Bool(false));
    m.insert("include_subagents".to_string(), Value::Bool(true));
    m.insert(
        "system_prompt".to_string(),
        Value::String(JUDGE_SYSTEM.to_string()),
    );
    m
}

pub fn mask_llm_config(cfg: &Map<String, Value>) -> Map<String, Value> {
    let mut out = cfg.clone();
    let key = out
        .get("api_key")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let has_key = !key.is_empty();
    let preview = if key.chars().count() > 8 {
        let prefix: String = key.chars().take(5).collect();
        let suffix: String = key
            .chars()
            .rev()
            .take(4)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        format!("{prefix}...{suffix}")
    } else if has_key {
        "***".to_string()
    } else {
        "(none)".to_string()
    };
    out.insert("has_api_key".to_string(), Value::Bool(has_key));
    out.insert("api_key_preview".to_string(), Value::String(preview));
    out.insert("api_key".to_string(), Value::String(String::new()));

    let raw_sp = out
        .get("system_prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let eff_sp = if raw_sp.is_empty() || is_legacy_judge_prompt(&raw_sp) {
        JUDGE_SYSTEM.to_string()
    } else {
        raw_sp
    };
    let is_custom = eff_sp != JUDGE_SYSTEM;
    out.insert("system_prompt".to_string(), Value::String(eff_sp));
    out.insert(
        "default_system_prompt".to_string(),
        Value::String(JUDGE_SYSTEM.to_string()),
    );
    out.insert("is_custom_prompt".to_string(), Value::Bool(is_custom));
    out
}

pub const KNOWN_AUTO_TECH_TAGS: &[&str] = &[
    "python",
    "mlx",
    "pytorch",
    "swift",
    "android-kotlin",
    "java",
    "dotnet",
    "react",
    "typescript",
    "javascript",
    "web-html-css",
    "rust",
    "go",
    "cpp-c",
    "godot",
    "blender-3d",
    "unity",
    "flutter-dart",
    "ruby",
    "php",
    "elixir",
    "zig",
    "lua",
    "shaders-gpu",
    "terraform-iac",
    "docker-devops",
    "sql-db",
    "scala",
    "clojure",
    "haskell",
    "julia",
    "solidity",
    "astro",
    "svelte",
    "vue",
    "r-lang",
    "nim",
    "ocaml",
];

pub fn filter_tech_tag_synonyms(tok: &str) -> &'static [&'static str] {
    match tok {
        "cpp" | "c++" => &["cpp", "cpp-c"],
        "c" => &["c", "cpp-c"],
        "kotlin" => &["kotlin", "android-kotlin"],
        "android" => &["android", "android-kotlin"],
        "sql" => &["sql", "sql-db"],
        "postgres" => &["postgres", "postgresql", "sql-db"],
        "postgresql" => &["postgresql", "postgres", "sql-db"],
        "sqlite" => &["sqlite", "sql-db"],
        "docker" => &["docker", "docker-devops"],
        "kubernetes" => &["kubernetes", "k8s", "docker-devops"],
        "k8s" => &["k8s", "kubernetes", "docker-devops"],
        "devops" => &["devops", "docker-devops"],
        "html" => &["html", "web-html-css"],
        "css" => &["css", "web-html-css"],
        "tailwind" => &["tailwind", "web-html-css"],
        "flutter" => &["flutter", "flutter-dart"],
        "dart" => &["dart", "flutter-dart"],
        "terraform" => &["terraform", "terraform-iac"],
        "blender" => &["blender", "blender-3d"],
        "golang" => &["golang", "go"],
        "js" => &["js", "javascript"],
        "ts" => &["ts", "typescript"],
        "r" => &["r", "r-lang"],
        _ => &[],
    }
}

static TECH_TAG_SLUG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9._+-]{0,23}$").expect("tech tag slug re"));
static MULTI_WS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("multi ws re"));

fn tech_tag_alias(s: &str) -> Option<&'static str> {
    match s {
        ".net" | "dotnet" | "c#" | "csharp" | "f#" | "fsharp" | "asp.net" | "aspnet" => {
            Some("dotnet")
        }
        "next.js" | "nextjs" => Some("nextjs"),
        "c++" | "cpp" => Some("cpp"),
        "tailwind css" | "tailwindcss" | "tailwind" => Some("tailwind"),
        "node.js" | "nodejs" => Some("nodejs"),
        "vue.js" => Some("vue"),
        "react.js" => Some("react"),
        "nuxt.js" => Some("nuxt"),
        "three.js" => Some("threejs"),
        _ => None,
    }
}

/// Normalize a user-supplied tech stack tag into a canonical slug matching `src/db.py::normalize_tech_tag`.
pub fn normalize_tech_tag(raw: &str) -> Option<String> {
    let collapsed = MULTI_WS_RE
        .replace_all(raw.trim(), " ")
        .to_ascii_lowercase();
    if collapsed.is_empty() {
        return None;
    }
    if let Some(a) = tech_tag_alias(&collapsed) {
        return Some(a.to_string());
    }
    let dashed = collapsed.replace(' ', "-");
    if let Some(a) = tech_tag_alias(&dashed) {
        return Some(a.to_string());
    }
    if TECH_TAG_SLUG_RE.is_match(&dashed) {
        return Some(dashed);
    }
    None
}

fn llm_canonical_tech_alias(s: &str) -> Option<&'static str> {
    match s {
        "py" | "python3" | "fastapi" | "django" | "flask" | "pytest" => Some("python"),
        "mlx-lm" | "mlx_lm" | "mlx-vlm" | "mflux" | "coreml" => Some("mlx"),
        "torch" | "vllm" => Some("pytorch"),
        "swiftui" | "ios" | "xcode" | "uikit" | "appkit" | "macos-swift" => Some("swift"),
        "kotlin" | "android" | "jetpack-compose" | "gradle" => Some("android-kotlin"),
        "jvm" | "maven" | "spring" | "spring-boot" | "springboot" => Some("java"),
        ".net" | "c#" | "csharp" | "f#" | "fsharp" | "asp.net" | "aspnet" | "asp.net-core"
        | "efcore" | "ef-core" | "blazor" | "xunit" => Some("dotnet"),
        "reactjs" | "react.js" | "nextjs" | "next.js" | "react-native" | "jsx" | "tsx" => {
            Some("react")
        }
        "ts" | "vitest" => Some("typescript"),
        "js" | "node" | "nodejs" | "node.js" | "vite" | "playwright" => Some("javascript"),
        "html" | "css" | "scss" | "html-css" | "html/css" | "tailwind" | "tailwindcss"
        | "tailwind-css" => Some("web-html-css"),
        "cargo" | "rs" => Some("rust"),
        "golang" => Some("go"),
        "c" | "c++" | "cpp" | "c/c++" | "c-cpp" | "cmake" | "objc" | "objective-c" => Some("cpp-c"),
        "gdscript" | "godot4" | "godot-4" => Some("godot"),
        "blender" | "bpy" => Some("blender-3d"),
        "unity3d" => Some("unity"),
        "flutter" | "dart" => Some("flutter-dart"),
        "rails" | "ruby-on-rails" | "homebrew" => Some("ruby"),
        "laravel" | "mediawiki" => Some("php"),
        "phoenix" => Some("elixir"),
        "luajit" => Some("lua"),
        "cuda" | "metal" | "wgsl" | "glsl" | "hlsl" | "shaders" | "webgpu" => Some("shaders-gpu"),
        "terraform" | "hcl" | "iac" | "bicep" => Some("terraform-iac"),
        "docker" | "dockerfile" | "docker-compose" | "kubernetes" | "k8s" | "github-actions"
        | "ci-cd" | "devops" => Some("docker-devops"),
        "sql" | "postgres" | "postgresql" | "sqlite" | "sqlite3" | "mysql" | "database" => {
            Some("sql-db")
        }
        "r" => Some("r-lang"),
        "vue.js" | "vuejs" | "nuxt" | "nuxt.js" => Some("vue"),
        "sveltekit" => Some("svelte"),
        _ => None,
    }
}

fn is_llm_ignored_generic_tag(s: &str) -> bool {
    matches!(
        s,
        "" | "none"
            | "null"
            | "n/a"
            | "na"
            | "unknown"
            | "other"
            | "non_coding"
            | "non-coding"
            | "general"
            | "bash"
            | "sh"
            | "zsh"
            | "shell"
            | "powershell"
            | "terminal"
            | "cli"
            | "git"
            | "github"
            | "gitlab"
            | "json"
            | "jsonl"
            | "yaml"
            | "yml"
            | "toml"
            | "xml"
            | "markdown"
            | "md"
            | "text"
            | "txt"
            | "csv"
            | "linux"
            | "macos"
            | "windows"
            | "unix"
            | "ssh"
            | "http"
            | "https"
            | "rest"
            | "api"
            | "regex"
    )
}

pub fn normalize_llm_tech_tag(raw: &str) -> Option<String> {
    let s = MULTI_WS_RE
        .replace_all(raw.trim(), " ")
        .to_ascii_lowercase();
    if s.is_empty() || is_llm_ignored_generic_tag(&s) {
        return None;
    }
    if let Some(a) = llm_canonical_tech_alias(&s) {
        return Some(a.to_string());
    }
    let s_dash = s.replace([' ', '/'], "-");
    if is_llm_ignored_generic_tag(&s_dash) {
        return None;
    }
    if let Some(a) = llm_canonical_tech_alias(&s_dash) {
        return Some(a.to_string());
    }
    if TECH_TAG_SLUG_RE.is_match(&s_dash) {
        return Some(s_dash);
    }
    None
}

pub fn normalize_llm_tech_list(raw_val: Option<&Value>) -> Option<Vec<String>> {
    let arr = raw_val?.as_array()?;
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in arr.iter().take(20) {
        if let Some(s) = item.as_str() {
            if let Some(norm) = normalize_llm_tech_tag(s) {
                if seen.insert(norm.clone()) {
                    out.push(norm);
                }
            }
        }
    }
    Some(out)
}

pub fn normalize_llm_tech_slice(items: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for s in items.iter().take(20) {
        if let Some(norm) = normalize_llm_tech_tag(s) {
            if seen.insert(norm.clone()) {
                out.push(norm);
            }
        }
    }
    out
}

pub fn merge_pinned_and_hidden_tech_tags<'a>(
    auto_tags: impl IntoIterator<Item = &'a str>,
    meta: Option<&Map<String, Value>>,
) -> Vec<String> {
    let mut merged: BTreeSet<String> = BTreeSet::new();
    for t in auto_tags {
        let s = t.trim().to_ascii_lowercase();
        if !s.is_empty() {
            merged.insert(s);
        }
    }
    if let Some(m) = meta {
        if let Some(arr) = m.get("pinned_tech_tags").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let clean = s.trim().to_ascii_lowercase();
                    if !clean.is_empty() {
                        merged.insert(clean);
                    }
                }
            }
        }
        if let Some(arr) = m.get("hidden_tech_tags").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let clean = s.trim().to_ascii_lowercase();
                    if !clean.is_empty() {
                        merged.remove(&clean);
                    }
                }
            }
        }
    }
    merged.into_iter().collect()
}

/// Idempotently initialize the PostgreSQL 16 schema and default `worker_config` entries,
/// serialized with `pg_advisory_xact_lock(8430002)` so concurrent `worker` and `web`
/// startups never deadlock on DDL.
pub async fn init_schema(pool: &Pool, default_interval_sec: i32) -> DbResult<()> {
    let mut client = pool.get().await?;
    let tx = client.transaction().await?;
    tx.execute("SELECT pg_advisory_xact_lock($1)", &[&SCHEMA_INIT_LOCK_ID])
        .await?;
    tx.batch_execute(SCHEMA_SQL).await?;

    let interval_json = Value::from(default_interval_sec);
    tx.execute(
        "INSERT INTO worker_config (key, value, updated_at) \
         VALUES ('scan_interval_sec', $1, NOW()) \
         ON CONFLICT (key) DO NOTHING",
        &[&interval_json],
    )
    .await?;

    let llm_cfg_json = Value::Object(default_llm_config());
    tx.execute(
        "INSERT INTO worker_config (key, value, updated_at) \
         VALUES ('llm_config', $1, NOW()) \
         ON CONFLICT (key) DO NOTHING",
        &[&llm_cfg_json],
    )
    .await?;

    tx.commit().await?;
    Ok(())
}
