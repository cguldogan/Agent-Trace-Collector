//! Comprehensive unit & real-data smoke tests for all 12 Tier 1 & Tier 2 parsers
//! and their canonical tool catalogs.

use atc_core::parsers::cline::parse_cline_task_file;
use atc_core::parsers::crush::parse_crush_db;
use atc_core::parsers::gemini_cli::parse_gemini_cli_file;
use atc_core::parsers::goose::{parse_goose_db, parse_goose_file};
use atc_core::parsers::hermes::{parse_hermes_db, parse_hermes_file};
use atc_core::parsers::kimi_code::parse_kimi_file;
use atc_core::parsers::mistral_vibe::parse_vibe_file;
use atc_core::parsers::openclaw::parse_openclaw_file;
use atc_core::parsers::openhands::parse_openhands_path;
use atc_core::parsers::pi::parse_pi_file;
use atc_core::parsers::qwen_code::parse_qwen_file;
use atc_core::parsers::tool_catalog::get_known_harness_tools;
use atc_core::parsers::zcode::parse_zcode_db;
use atc_core::parsers::{ParseConfig, SqliteIncrementalFilter};
use rusqlite::Connection;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new(prefix: &str) -> Self {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("atc_test_{prefix}_{ts}_{seq}"));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn test_cfg() -> ParseConfig {
    ParseConfig {
        host_home: Some("/Users/dev".to_string()),
        host_user: Some("dev".to_string()),
        salt: Some("unit-test-salt".to_string()),
        ..Default::default()
    }
}

#[test]
fn test_all_12_tool_catalogs_non_empty() {
    let agents = [
        "hermes",
        "zcode",
        "cline",
        "pi",
        "gemini-cli",
        "goose",
        "crush",
        "kimi-code",
        "qwen-code",
        "mistral-vibe",
        "openhands",
        "openclaw",
    ];
    for agent in agents {
        let tools = get_known_harness_tools(agent);
        assert!(
            tools.len() >= 5,
            "expected >=5 canonical tools for {agent}, got {}",
            tools.len()
        );
        for t in &tools {
            assert_eq!(t.get("type").and_then(|v| v.as_str()), Some("function"));
            let name = t
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            assert!(!name.is_empty(), "empty tool name in {agent} catalog");
        }
    }
}

#[test]
fn test_hermes_db_wal_and_incremental() {
    let dir = TestDir::new("hermes_db");
    let db_path = dir.path().join("state.db");
    let con = Connection::open(&db_path).unwrap();
    con.execute_batch(
        r#"
        PRAGMA journal_mode = WAL;
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            model TEXT,
            system_prompt TEXT,
            parent_session_id TEXT,
            started_at REAL NOT NULL,
            ended_at REAL,
            message_count INTEGER DEFAULT 0,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            cache_read_tokens INTEGER DEFAULT 0,
            cache_write_tokens INTEGER DEFAULT 0,
            reasoning_tokens INTEGER DEFAULT 0,
            title TEXT,
            cwd TEXT
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            tool_call_id TEXT,
            tool_calls TEXT,
            tool_name TEXT,
            timestamp REAL NOT NULL,
            reasoning TEXT,
            reasoning_content TEXT,
            active INTEGER NOT NULL DEFAULT 1,
            compacted INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE session_model_usage (
            session_id TEXT NOT NULL,
            model TEXT NOT NULL,
            api_call_count INTEGER NOT NULL DEFAULT 1,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            cache_write_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0
        );
        "#,
    )
    .unwrap();

    con.execute(
        "INSERT INTO sessions VALUES (?1, 'cli', 'qwen/qwen3.6-27b', 'You are Hermes.', NULL, 1778643808.5, 1778643900.25, 4, 1200, 350, 200, 50, 40, 'Fix unit tests', '/Users/dev/src/myrepo')",
        ["ses_root"],
    )
    .unwrap();
    con.execute(
        "INSERT INTO sessions VALUES (?1, 'cli', 'google/gemma-4-e4b', NULL, 'ses_root', 1778643850.0, 1778643880.0, 2, 400, 100, 0, 0, 0, 'Subtask', '/Users/dev/src/myrepo')",
        ["ses_child"],
    )
    .unwrap();

    // Inactive compacted duplicate row should be skipped
    con.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active, compacted) VALUES ('ses_root', 'user', 'OLD COMPACTED DUPLICATE', 1778643808.5, 0, 1)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active) VALUES ('ses_root', 'user', 'Run cargo test and fix any failure', 1778643809.0, 1)",
        [],
    )
    .unwrap();
    let tc_json = json!([{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\":\"cargo test\"}"}}]).to_string();
    con.execute(
        "INSERT INTO messages (session_id, role, content, tool_calls, timestamp, reasoning_content, active) VALUES ('ses_root', 'assistant', '', ?1, 1778643810.0, 'Let me run the test suite.', 1)",
        [tc_json],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content, tool_call_id, timestamp, active) VALUES ('ses_root', 'tool', 'test result: ok. 12 passed; 0 failed', 'call_1', 1778643812.0, 1)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active) VALUES ('ses_root', 'assistant', 'All 12 tests pass.', 1778643815.0, 1)",
        [],
    )
    .unwrap();

    // Child session messages
    con.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active) VALUES ('ses_child', 'user', 'Inspect config', 1778643851.0, 1)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active) VALUES ('ses_child', 'assistant', 'Config looks clean.', 1778643860.0, 1)",
        [],
    )
    .unwrap();

    let cfg = test_cfg();
    let sessions = parse_hermes_db(&db_path.to_string_lossy(), &cfg, None);
    assert_eq!(sessions.len(), 2);

    let root = sessions.iter().find(|s| s.raw_session_id == "ses_root").unwrap();
    assert_eq!(root.agent, "hermes");
    assert_eq!(root.primary_model, "qwen/qwen3.6-27b");
    assert!(!root.is_subagent);
    assert_eq!(root.input_tokens, 1200);
    assert_eq!(root.output_tokens, 390);
    assert_eq!(root.cache_read_tokens, 200);
    assert_eq!(root.cache_write_tokens, 50);
    assert_eq!(root.tool_call_count, 1);
    assert!(root.has_thinking);
    assert_eq!(root.tools_used, vec!["terminal".to_string()]);
    assert!(root
        .messages
        .iter()
        .all(|m| m.get("content").and_then(|v| v.as_str()) != Some("OLD COMPACTED DUPLICATE")));

    let child = sessions.iter().find(|s| s.raw_session_id == "ses_child").unwrap();
    assert!(child.is_subagent);
    assert_eq!(child.parent_session_id.as_deref(), Some("hermes:ses_root"));

    // Incremental skip when known_sessions matches updated_at & message_count
    let mut known = HashMap::new();
    known.insert(
        root.id.clone(),
        (root.updated_at.clone(), root.message_count as i64),
    );
    let filter = SqliteIncrementalFilter {
        known_sessions: Some(known),
        ..Default::default()
    };
    let inc = parse_hermes_db(&db_path.to_string_lossy(), &cfg, Some(&filter));
    assert_eq!(inc.len(), 1);
    assert_eq!(inc[0].raw_session_id, "ses_child");
}

#[test]
fn test_hermes_json_and_jsonl_files() {
    let dir = TestDir::new("hermes_files");
    let json_path = dir.path().join("session_20260510_022159_abc.json");
    fs::write(
        &json_path,
        json!({
            "session_id": "20260510_022159_abc",
            "model": "google/gemma-4-e4b",
            "session_start": "2026-05-10T02:22:09.725513",
            "last_updated": "2026-05-10T02:23:00.000000",
            "system_prompt": "Be helpful.",
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
            "messages": [
                {"role": "user", "content": "Read Cargo.toml"},
                {"role": "assistant", "content": "", "reasoning": "Need to inspect Cargo.toml", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "[package]\nname = \"demo\""},
                {"role": "assistant", "content": "The crate is named demo."}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let cfg = test_cfg();
    let s1 = parse_hermes_file(&json_path.to_string_lossy(), &cfg);
    assert_eq!(s1.len(), 1);
    assert_eq!(s1[0].raw_session_id, "20260510_022159_abc");
    assert_eq!(s1[0].primary_model, "google/gemma-4-e4b");
    assert_eq!(s1[0].tool_call_count, 1);
    assert!(s1[0].has_thinking);

    let jsonl_path = dir.path().join("20260510_025141_xyz.jsonl");
    let lines = [
        json!({"role": "session_meta", "model": "qwen/qwen3.6-27b", "timestamp": "2026-05-10T02:51:41Z"}).to_string(),
        json!({"role": "user", "content": "Hello", "timestamp": "2026-05-10T02:52:00Z"}).to_string(),
        json!({"role": "assistant", "content": "Hi there!", "reasoning_content": "Greeting.", "timestamp": "2026-05-10T02:52:05Z"}).to_string(),
    ]
    .join("\n");
    fs::write(&jsonl_path, lines).unwrap();
    let s2 = parse_hermes_file(&jsonl_path.to_string_lossy(), &cfg);
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].primary_model, "qwen/qwen3.6-27b");
    assert!(s2[0].has_thinking);
}

#[test]
fn test_zcode_db_synthetic() {
    let dir = TestDir::new("zcode_db");
    let db_path = dir.path().join("db.sqlite");
    let con = Connection::open(&db_path).unwrap();
    con.execute_batch(
        r#"
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            parent_id TEXT,
            directory TEXT NOT NULL,
            title TEXT NOT NULL,
            version TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL
        );
        CREATE TABLE message (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            data TEXT NOT NULL,
            sequence INTEGER
        );
        CREATE TABLE part (
            id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            data TEXT NOT NULL,
            sequence INTEGER
        );
        CREATE TABLE model_usage (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_input_tokens INTEGER NOT NULL DEFAULT 0,
            cache_creation_input_tokens INTEGER NOT NULL DEFAULT 0
        );
        "#,
    )
    .unwrap();

    con.execute(
        "INSERT INTO session VALUES ('sess_1', NULL, '/Users/dev/src/app', 'Build feature', '0.16.9', 1791170930663, 1791170949788)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO message VALUES ('m1', 'sess_1', 1791170930665, ?1, 0)",
        [json!({"role": "user"}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO message VALUES ('m2', 'sess_1', 1791170931209, ?1, 1)",
        [json!({"role": "assistant", "modelId": "GLM-5.3-Flash-EXL3"}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO part VALUES ('p1', 'm1', 'sess_1', 1791170930665, ?1, 0)",
        [json!({"type": "text", "text": "Read manifest.js"}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO part VALUES ('p2', 'm2', 'sess_1', 1791170931210, ?1, 0)",
        [json!({"type": "reasoning", "text": "I should read manifest.js first."}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO part VALUES ('p3', 'm2', 'sess_1', 1791170931220, ?1, 1)",
        [json!({
            "type": "tool",
            "callID": "call_read_1",
            "tool": "Read",
            "state": {"status": "completed", "input": {"file_path": "manifest.js"}, "output": "export default [];"}
        })
        .to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO part VALUES ('p4', 'm2', 'sess_1', 1791170931230, ?1, 2)",
        [json!({"type": "text", "text": "Manifest is empty."}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO model_usage VALUES ('u1', 'sess_1', 'GLM-5.3-Flash-EXL3', 34000, 120, 45, 30000, 0)",
        [],
    )
    .unwrap();

    let sessions = parse_zcode_db(&db_path.to_string_lossy(), &test_cfg(), None);
    assert_eq!(sessions.len(), 1);
    let s = &sessions[0];
    assert_eq!(s.agent, "zcode");
    assert_eq!(s.primary_model, "GLM-5.3-Flash-EXL3");
    assert_eq!(s.input_tokens, 34000);
    assert_eq!(s.output_tokens, 165);
    assert_eq!(s.cache_read_tokens, 30000);
    assert_eq!(s.tool_call_count, 1);
    assert!(s.has_thinking);
    assert_eq!(
        s.metadata.get("agent_version").and_then(|v| v.as_str()),
        Some("0.16.9")
    );
}

#[test]
fn test_cline_xml_and_native_tools() {
    let dir = TestDir::new("cline");
    let task_dir = dir.path().join("1769771161571");
    fs::create_dir_all(&task_dir).unwrap();

    fs::write(
        task_dir.join("task_metadata.json"),
        json!({
            "files_in_context": [{"path": "index.html"}],
            "model_usage": [{"ts": 1769771161579_i64, "model_id": "qwen/qwen3-coder-30b"}],
            "environment_history": [{"ts": 1769771161578_i64, "cline_version": "3.56.1"}]
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        task_dir.join("ui_messages.json"),
        json!([
            {"ts": 1769771161771_i64, "type": "say", "say": "api_req_started", "text": json!({"tokensIn": 15860, "tokensOut": 250, "cacheReads": 1000, "cacheWrites": 200, "cost": 0.02}).to_string()},
            {"ts": 1769771200000_i64, "type": "say", "say": "completion_result", "text": "Done"}
        ])
        .to_string(),
    )
    .unwrap();
    let hist_path = task_dir.join("api_conversation_history.json");
    fs::write(
        &hist_path,
        json!([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<task>\nBuild a Three.js animation\n</task>"},
                    {"type": "text", "text": "<environment_details>\n# Current Working Directory (/Users/dev/src/demo-app)\n</environment_details>"}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "<thinking>\nLet's write index.html first.\n</thinking>\nI will create index.html:\n<write_to_file>\n<path>index.html</path>\n<content><h1>Hello</h1></content>\n</write_to_file>"}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[write_to_file for 'index.html'] Result:\nThe content was successfully saved to index.html."},
                    {"type": "text", "text": "<environment_details>\n# Current Working Directory (/Users/dev/src/demo-app)\n</environment_details>"}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "<attempt_completion>\n<result>Created index.html.</result>\n</attempt_completion>"}
                ]
            }
        ])
        .to_string(),
    )
    .unwrap();

    let sessions = parse_cline_task_file(&hist_path.to_string_lossy(), &test_cfg());
    assert_eq!(sessions.len(), 1);
    let s = &sessions[0];
    assert_eq!(s.agent, "cline");
    assert_eq!(s.raw_session_id, "1769771161571");
    assert_eq!(s.primary_model, "qwen/qwen3-coder-30b");
    assert_eq!(s.project, "demo-app");
    assert_eq!(s.title, "Build a Three.js animation");
    assert_eq!(s.input_tokens, 15860);
    assert_eq!(s.output_tokens, 250);
    assert_eq!(s.cache_read_tokens, 1000);
    assert_eq!(s.cache_write_tokens, 200);
    assert_eq!(s.tool_call_count, 1);
    assert_eq!(s.tools_used, vec!["write_to_file".to_string()]);
    assert!(s.has_thinking);
}

#[test]
fn test_pi_and_openclaw_parsers() {
    let dir = TestDir::new("pi_openclaw");
    let pi_path = dir.path().join("pi_session.jsonl");
    let lines = [
        json!({"type": "session", "id": "pi_001", "cwd": "/Users/dev/src/piapp", "timestamp": "2026-06-01T10:00:00Z", "parentSession": "/tmp/parent_000.jsonl"}).to_string(),
        json!({"type": "model_change", "id": "mc1", "parentId": null, "modelId": "claude-sonnet-4-5", "timestamp": "2026-06-01T10:00:01Z"}).to_string(),
        json!({"type": "thinking_level_change", "id": "tl1", "parentId": "mc1", "thinkingLevel": "high", "timestamp": "2026-06-01T10:00:02Z"}).to_string(),
        json!({"type": "message", "id": "m1", "parentId": "tl1", "timestamp": "2026-06-01T10:00:03Z", "message": {"role": "user", "content": [{"type": "text", "text": "List files"}]}}).to_string(),
        json!({"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-06-01T10:00:04Z", "message": {"role": "assistant", "model": "claude-sonnet-4-5", "usage": {"input": 500, "output": 80, "cacheRead": 200}, "content": [{"type": "thinking", "thinking": "Run ls."}, {"type": "toolCall", "id": "tc1", "name": "ls", "arguments": {"path": "."}}]}}).to_string(),
        json!({"type": "message", "id": "m3", "parentId": "m2", "timestamp": "2026-06-01T10:00:05Z", "message": {"role": "toolResult", "toolCallId": "tc1", "content": [{"type": "text", "text": "README.md\nsrc/"}], "isError": false}}).to_string(),
        json!({"type": "message", "id": "m4", "parentId": "m3", "timestamp": "2026-06-01T10:00:06Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Found README.md and src/."}]}}).to_string(),
    ]
    .join("\n");
    fs::write(&pi_path, &lines).unwrap();

    let pi_res = parse_pi_file(&pi_path.to_string_lossy(), &test_cfg());
    assert_eq!(pi_res.len(), 1);
    assert_eq!(pi_res[0].agent, "pi");
    assert_eq!(pi_res[0].primary_model, "claude-sonnet-4-5");
    assert!(pi_res[0].is_subagent);
    assert_eq!(pi_res[0].parent_session_id.as_deref(), Some("pi:parent_000"));
    assert_eq!(pi_res[0].tool_call_count, 1);
    assert!(pi_res[0].has_thinking);

    let oc_res = parse_openclaw_file(&pi_path.to_string_lossy(), &test_cfg());
    assert_eq!(oc_res.len(), 1);
    assert_eq!(oc_res[0].agent, "openclaw");
    assert_eq!(
        oc_res[0].parent_session_id.as_deref(),
        Some("openclaw:parent_000")
    );
}

#[test]
fn test_gemini_cli_json_and_jsonl() {
    let dir = TestDir::new("gemini_cli");
    let json_path = dir.path().join("session-2026-06-01.json");
    fs::write(
        &json_path,
        json!({
            "sessionId": "gem_sess_1",
            "projectHash": "abc123",
            "startTime": "2026-06-01T12:00:00Z",
            "lastUpdated": "2026-06-01T12:05:00Z",
            "messages": [
                {"id": "1", "timestamp": "2026-06-01T12:00:01Z", "type": "user", "content": "Check git status"},
                {
                    "id": "2",
                    "timestamp": "2026-06-01T12:00:05Z",
                    "type": "gemini",
                    "model": "gemini-2.5-pro",
                    "content": "Running git status.",
                    "thoughts": [{"subject": "Check repo", "description": "Inspect working tree"}],
                    "tokens": {"input": 900, "output": 120, "cached": 400, "thoughts": 30},
                    "toolCalls": [{
                        "id": "tc_git",
                        "name": "run_shell_command",
                        "args": {"command": "git status"},
                        "status": "success",
                        "result": [{"functionResponse": {"id": "tc_git", "name": "run_shell_command", "response": {"output": "nothing to commit"}}}]
                    }]
                },
                {"id": "3", "timestamp": "2026-06-01T12:00:10Z", "type": "info", "content": "Rate limit info"}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let sessions = parse_gemini_cli_file(&json_path.to_string_lossy(), &test_cfg());
    assert_eq!(sessions.len(), 1);
    let s = &sessions[0];
    assert_eq!(s.agent, "gemini-cli");
    assert_eq!(s.raw_session_id, "gem_sess_1");
    assert_eq!(s.primary_model, "gemini-2.5-pro");
    assert_eq!(s.input_tokens, 900);
    assert_eq!(s.output_tokens, 150);
    assert_eq!(s.cache_read_tokens, 400);
    assert_eq!(s.tool_call_count, 1);
    assert!(s.has_thinking);

    // JSONL variant
    let jsonl_path = dir.path().join("chat.jsonl");
    let lines = [
        json!({"sessionId": "gem_jsonl_2", "startTime": "2026-06-02T08:00:00Z"}).to_string(),
        json!({"type": "user", "content": "Hi Gemini", "timestamp": "2026-06-02T08:00:01Z"}).to_string(),
        json!({"type": "gemini", "model": "gemini-2.5-flash", "content": "Hello!", "timestamp": "2026-06-02T08:00:02Z"}).to_string(),
    ]
    .join("\n");
    fs::write(&jsonl_path, lines).unwrap();
    let s2 = parse_gemini_cli_file(&jsonl_path.to_string_lossy(), &test_cfg());
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].raw_session_id, "gem_jsonl_2");
    assert_eq!(s2[0].primary_model, "gemini-2.5-flash");
}

#[test]
fn test_goose_db_and_legacy_jsonl() {
    let dir = TestDir::new("goose");
    let db_path = dir.path().join("sessions.db");
    let con = Connection::open(&db_path).unwrap();
    con.execute_batch(
        r#"
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            name TEXT,
            working_dir TEXT,
            created_at TEXT,
            updated_at TEXT,
            accumulated_input_tokens INTEGER,
            accumulated_output_tokens INTEGER,
            model_config_json TEXT
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content_json TEXT NOT NULL,
            created_timestamp INTEGER
        );
        "#,
    )
    .unwrap();
    con.execute(
        "INSERT INTO sessions VALUES ('g1', 'Refactor CLI', '/Users/dev/src/cli', '2026-06-01T09:00:00Z', '2026-06-01T09:05:00Z', 2400, 600, ?1)",
        [json!({"model_name": "claude-sonnet-4-5"}).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content_json, created_timestamp) VALUES ('g1', 'user', ?1, 1780304400)",
        [json!([{"type": "text", "text": "Run pytest"}]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content_json, created_timestamp) VALUES ('g1', 'assistant', ?1, 1780304405)",
        [json!([
            {"type": "thinking", "thinking": "Let's invoke developer__shell"},
            {"type": "redactedThinking", "data": "..."},
            {"type": "toolRequest", "id": "req_1", "toolCall": {"status": "success", "value": {"name": "developer__shell", "arguments": {"command": "pytest"}}}}
        ]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content_json, created_timestamp) VALUES ('g1', 'user', ?1, 1780304410)",
        [json!([
            {"type": "toolResponse", "id": "req_1", "toolResult": {"status": "success", "value": [{"type": "text", "text": "3 passed"}]}}
        ]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages (session_id, role, content_json, created_timestamp) VALUES ('g1', 'assistant', ?1, 1780304415)",
        [json!([{"type": "text", "text": "All 3 tests passed."}]).to_string()],
    )
    .unwrap();

    let s_db = parse_goose_db(&db_path.to_string_lossy(), &test_cfg(), None);
    assert_eq!(s_db.len(), 1);
    assert_eq!(s_db[0].agent, "goose");
    assert_eq!(s_db[0].primary_model, "claude-sonnet-4-5");
    assert_eq!(s_db[0].tool_call_count, 1);
    assert!(s_db[0].has_thinking);
    assert_eq!(s_db[0].input_tokens, 2400);

    // Legacy JSONL
    let jsonl_path = dir.path().join("legacy_goose.jsonl");
    let lines = [
        json!({"description": "Legacy task", "working_dir": "/Users/dev/src/old", "model_name": "gpt-4.1", "accumulated_input_tokens": 500, "accumulated_output_tokens": 100}).to_string(),
        json!({"role": "user", "created": 1780304400, "content": [{"type": "text", "text": "Hello goose"}]}).to_string(),
        json!({"role": "assistant", "created": 1780304410, "content": [{"type": "text", "text": "Ready to help!"}]}).to_string(),
    ]
    .join("\n");
    fs::write(&jsonl_path, lines).unwrap();
    let s_file = parse_goose_file(&jsonl_path.to_string_lossy(), &test_cfg());
    assert_eq!(s_file.len(), 1);
    assert_eq!(s_file[0].title, "Legacy task");
    assert_eq!(s_file[0].primary_model, "gpt-4.1");
}

#[test]
fn test_crush_db_synthetic() {
    let dir = TestDir::new("crush");
    let db_path = dir.path().join("crush.db");
    let con = Connection::open(&db_path).unwrap();
    con.execute_batch(
        r#"
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            parent_session_id TEXT,
            title TEXT,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            cost REAL,
            created_at INTEGER,
            updated_at INTEGER
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            parts TEXT NOT NULL,
            model TEXT,
            provider TEXT,
            created_at INTEGER,
            finished_at INTEGER
        );
        "#,
    )
    .unwrap();
    con.execute(
        "INSERT INTO sessions VALUES ('c_sub', 'c_parent', 'Fix lint', 1500, 400, 0.015, 1780304400, 1780304500)",
        [],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages VALUES ('m1', 'c_sub', 'user', ?1, NULL, NULL, 1780304401, 1780304401)",
        [json!([{"type": "text", "data": {"text": "Run go vet"}}]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages VALUES ('m2', 'c_sub', 'assistant', ?1, 'claude-opus-4-6', 'anthropic', 1780304402, 1780304405)",
        [json!([
            {"type": "reasoning", "data": {"thinking": "Execute go vet via bash"}},
            {"type": "tool_call", "data": {"id": "tc_1", "name": "bash", "input": "{\"command\":\"go vet ./...\"}"}}
        ]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages VALUES ('m3', 'c_sub', 'tool', ?1, NULL, NULL, 1780304406, 1780304406)",
        [json!([{"type": "tool_result", "data": {"tool_call_id": "tc_1", "content": "ok", "is_error": false}}]).to_string()],
    )
    .unwrap();
    con.execute(
        "INSERT INTO messages VALUES ('m4', 'c_sub', 'assistant', ?1, 'claude-opus-4-6', 'anthropic', 1780304407, 1780304408)",
        [json!([{"type": "text", "data": {"text": "go vet passed cleanly."}}]).to_string()],
    )
    .unwrap();

    let sessions = parse_crush_db(&db_path.to_string_lossy(), &test_cfg(), None);
    assert_eq!(sessions.len(), 1);
    let s = &sessions[0];
    assert_eq!(s.agent, "crush");
    assert!(s.is_subagent);
    assert_eq!(s.parent_session_id.as_deref(), Some("crush:c_parent"));
    assert_eq!(s.primary_model, "claude-opus-4-6");
    assert_eq!(s.tool_call_count, 1);
    assert!(s.has_thinking);
}

#[test]
fn test_kimi_code_context_and_wire() {
    let dir = TestDir::new("kimi");
    let ses_dir = dir.path().join("sess_kimi_42");
    fs::create_dir_all(&ses_dir).unwrap();
    fs::write(
        ses_dir.join("state.json"),
        json!({
            "title": "Optimize query",
            "working_dir": "/Users/dev/src/backend",
            "model": "kimi-k2-thinking",
            "created_at": "2026-06-05T10:00:00Z",
            "updated_at": "2026-06-05T10:02:00Z"
        })
        .to_string(),
    )
    .unwrap();
    let ctx_path = ses_dir.join("context.jsonl");
    let lines = [
        json!({"role": "user", "content": "Check SQL index"}).to_string(),
        json!({"role": "assistant", "content": [{"type": "think", "think": "Inspect schema.sql"}, {"type": "text", "text": "Reading schema."}], "tool_calls": [{"id": "k1", "type": "function", "function": {"name": "ReadFile", "arguments": "{\"path\":\"schema.sql\"}"}}]}).to_string(),
        json!({"role": "tool", "tool_call_id": "k1", "content": "CREATE INDEX idx_a ON t(a);"}).to_string(),
        json!({"role": "_usage", "input_tokens": 1800, "output_tokens": 220, "cache_read_input_tokens": 900}).to_string(),
        json!({"role": "assistant", "content": "Index already exists."}).to_string(),
    ]
    .join("\n");
    fs::write(&ctx_path, lines).unwrap();

    let s1 = parse_kimi_file(&ctx_path.to_string_lossy(), &test_cfg());
    assert_eq!(s1.len(), 1);
    assert_eq!(s1[0].agent, "kimi-code");
    assert_eq!(s1[0].raw_session_id, "sess_kimi_42");
    assert_eq!(s1[0].primary_model, "kimi-k2-thinking");
    assert_eq!(s1[0].input_tokens, 1800);
    assert_eq!(s1[0].cache_read_tokens, 900);
    assert_eq!(s1[0].tool_call_count, 1);
    assert!(s1[0].has_thinking);

    // wire.jsonl test
    let wire_path = ses_dir.join("wire.jsonl");
    let wlines = [
        json!({"timestamp": 1780653600.0, "message": {"type": "TurnBegin", "payload": {"user_input": "Run tests"}}}).to_string(),
        json!({"timestamp": 1780653601.0, "message": {"type": "ContentPart", "payload": {"type": "think", "think": "Execute shell"}}}).to_string(),
        json!({"timestamp": 1780653602.0, "message": {"type": "ToolCall", "payload": {"id": "wk1", "function": {"name": "Shell", "arguments": "{\"command\":\"pytest\"}"}}}}).to_string(),
        json!({"timestamp": 1780653603.0, "message": {"type": "ToolResult", "payload": {"tool_call_id": "wk1", "return_value": {"output": "ok", "is_error": false}}}}).to_string(),
        json!({"timestamp": 1780653604.0, "message": {"type": "ContentPart", "payload": {"type": "text", "text": "Tests passed."}}}).to_string(),
        json!({"timestamp": 1780653605.0, "message": {"type": "StatusUpdate", "payload": {"token_usage": {"input_other": 600, "input_cache_read": 300, "output": 90}}}}).to_string(),
        json!({"timestamp": 1780653606.0, "message": {"type": "TurnEnd", "payload": {}}}).to_string(),
    ]
    .join("\n");
    fs::write(&wire_path, wlines).unwrap();
    let s2 = parse_kimi_file(&wire_path.to_string_lossy(), &test_cfg());
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].tool_call_count, 1);
    assert_eq!(s2[0].input_tokens, 600);
    assert_eq!(s2[0].cache_read_tokens, 300);
}

#[test]
fn test_qwen_code_jsonl() {
    let dir = TestDir::new("qwen_code");
    let p = dir.path().join("chat_q1.jsonl");
    let lines = [
        json!({"uuid": "u1", "parentUuid": null, "sessionId": "qwen_s1", "timestamp": "2026-06-06T09:00:00Z", "type": "user", "cwd": "/Users/dev/src/qapp", "message": {"role": "user", "parts": [{"text": "Inspect main.rs"}]}}).to_string(),
        json!({"uuid": "u2", "parentUuid": "u1", "sessionId": "qwen_s1", "timestamp": "2026-06-06T09:00:05Z", "type": "assistant", "model": "qwen3-coder-plus", "usageMetadata": {"promptTokenCount": 1100, "candidatesTokenCount": 180, "thoughtsTokenCount": 40, "cachedContentTokenCount": 500}, "message": {"role": "model", "parts": [{"thought": true, "text": "Need to read main.rs"}, {"functionCall": {"name": "read_file", "args": {"path": "src/main.rs"}}}]}}).to_string(),
        json!({"uuid": "u3", "parentUuid": "u2", "sessionId": "qwen_s1", "timestamp": "2026-06-06T09:00:06Z", "type": "user", "message": {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "fn main() {}"}}}]}}).to_string(),
        json!({"uuid": "u4", "parentUuid": "u3", "sessionId": "qwen_s1", "timestamp": "2026-06-06T09:00:08Z", "type": "assistant", "model": "qwen3-coder-plus", "message": {"role": "model", "parts": [{"text": "main.rs has an empty main function."}]}}).to_string(),
    ]
    .join("\n");
    fs::write(&p, lines).unwrap();

    let sessions = parse_qwen_file(&p.to_string_lossy(), &test_cfg());
    assert_eq!(sessions.len(), 1);
    let s = &sessions[0];
    assert_eq!(s.agent, "qwen-code");
    assert_eq!(s.raw_session_id, "qwen_s1");
    assert_eq!(s.primary_model, "qwen3-coder-plus");
    assert_eq!(s.input_tokens, 1100);
    assert_eq!(s.output_tokens, 220);
    assert_eq!(s.cache_read_tokens, 500);
    assert_eq!(s.tool_call_count, 1);
    assert!(s.has_thinking);
}

#[test]
fn test_mistral_vibe_root_and_subagent() {
    let dir = TestDir::new("mistral_vibe");
    let ses_dir = dir.path().join("session_20260607_abc");
    let sub_dir = ses_dir.join("agents").join("explore_1");
    fs::create_dir_all(&sub_dir).unwrap();

    fs::write(
        ses_dir.join("meta.json"),
        json!({
            "session_id": "vibe_root_1",
            "title": "Add API route",
            "start_time": "2026-06-07T14:00:00Z",
            "end_time": "2026-06-07T14:10:00Z",
            "environment": {"working_directory": "/Users/dev/src/api"},
            "config": {"active_model": "devstral-small-2505"},
            "stats": {"session_prompt_tokens": 3200, "session_completion_tokens": 410}
        })
        .to_string(),
    )
    .unwrap();
    let root_msgs = ses_dir.join("messages.jsonl");
    fs::write(
        &root_msgs,
        [
            json!({"role": "user", "content": "Add /health endpoint"}).to_string(),
            json!({"role": "assistant", "content": "", "reasoning_content": "Check existing routes", "tool_calls": [{"id": "v1", "type": "function", "function": {"name": "grep", "arguments": "{\"pattern\":\"router\"}"}}]}).to_string(),
            json!({"role": "tool", "tool_call_id": "v1", "content": "src/routes.rs:10"}).to_string(),
            json!({"role": "assistant", "content": "Added /health to src/routes.rs."}).to_string(),
        ]
        .join("\n"),
    )
    .unwrap();

    let sub_msgs = sub_dir.join("messages.jsonl");
    fs::write(
        &sub_msgs,
        [
            json!({"role": "user", "content": "Find route handlers"}).to_string(),
            json!({"role": "assistant", "content": "Found src/routes.rs"}).to_string(),
        ]
        .join("\n"),
    )
    .unwrap();

    let s_root = parse_vibe_file(&root_msgs.to_string_lossy(), &test_cfg());
    assert_eq!(s_root.len(), 1);
    assert_eq!(s_root[0].agent, "mistral-vibe");
    assert_eq!(s_root[0].raw_session_id, "vibe_root_1");
    assert_eq!(s_root[0].primary_model, "devstral-small-2505");
    assert!(!s_root[0].is_subagent);
    assert_eq!(s_root[0].input_tokens, 3200);
    assert_eq!(s_root[0].output_tokens, 410);
    assert_eq!(s_root[0].tool_call_count, 1);

    let s_sub = parse_vibe_file(&sub_msgs.to_string_lossy(), &test_cfg());
    assert_eq!(s_sub.len(), 1);
    assert!(s_sub[0].is_subagent);
    assert_eq!(
        s_sub[0].parent_session_id.as_deref(),
        Some("mistral-vibe:vibe_root_1")
    );
}

#[test]
fn test_openhands_dir_and_trajectory() {
    let dir = TestDir::new("openhands");
    let conv_dir = dir.path().join("conv_001");
    let events_dir = conv_dir.join("events");
    fs::create_dir_all(&events_dir).unwrap();

    fs::write(
        conv_dir.join("base_state.json"),
        json!({
            "id": "oh_conv_001",
            "workspace": {"working_dir": "/Users/dev/src/ohrepo"},
            "agent": {"llm": {"model": "claude-sonnet-4-5"}},
            "metrics": {"accumulated_token_usage": {"prompt_tokens": 4100, "completion_tokens": 520, "cache_read_tokens": 1200}}
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        events_dir.join("event-0.json"),
        json!({"id": 0, "timestamp": "2026-06-08T10:00:00Z", "source": "user", "action": "message", "args": {"content": "Fix failing test"}}).to_string(),
    )
    .unwrap();
    fs::write(
        events_dir.join("event-1.json"),
        json!({"id": 1, "timestamp": "2026-06-08T10:00:05Z", "source": "agent", "action": "run", "args": {"command": "pytest", "thought": "Run pytest first"}}).to_string(),
    )
    .unwrap();
    fs::write(
        events_dir.join("event-2.json"),
        json!({"id": 2, "cause": 1, "timestamp": "2026-06-08T10:00:08Z", "observation": "run", "content": "1 passed", "extras": {"exit_code": 0}}).to_string(),
    )
    .unwrap();
    fs::write(
        events_dir.join("event-10.json"),
        json!({"id": 10, "timestamp": "2026-06-08T10:00:12Z", "source": "agent", "action": "finish", "args": {"thought": "Tests are green", "final_thought": "Fixed and verified."}}).to_string(),
    )
    .unwrap();

    let s1 = parse_openhands_path(&conv_dir.to_string_lossy(), &test_cfg());
    assert_eq!(s1.len(), 1);
    assert_eq!(s1[0].agent, "openhands");
    assert_eq!(s1[0].raw_session_id, "oh_conv_001");
    assert_eq!(s1[0].primary_model, "claude-sonnet-4-5");
    assert_eq!(s1[0].input_tokens, 4100);
    assert_eq!(s1[0].output_tokens, 520);
    assert_eq!(s1[0].tool_call_count, 1);
    assert!(s1[0].has_thinking);

    // v1 SDK standalone trajectory.json
    let traj_path = dir.path().join("trajectory.json");
    fs::write(
        &traj_path,
        json!([
            {"kind": "MessageEvent", "source": "user", "llm_message": {"role": "user", "content": [{"type": "text", "text": "Read README"}]}, "timestamp": "2026-06-08T11:00:00Z"},
            {"kind": "ActionEvent", "thought": "Inspect README", "tool_name": "file_read", "tool_call_id": "oh1", "action": {"path": "README.md"}, "timestamp": "2026-06-08T11:00:02Z"},
            {"kind": "ObservationEvent", "tool_call_id": "oh1", "observation": {"content": "# Project"}, "timestamp": "2026-06-08T11:00:03Z"},
            {"kind": "MessageEvent", "source": "agent", "llm_message": {"role": "assistant", "content": "README says # Project."}, "timestamp": "2026-06-08T11:00:05Z"}
        ])
        .to_string(),
    )
    .unwrap();
    let s2 = parse_openhands_path(&traj_path.to_string_lossy(), &test_cfg());
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].tool_call_count, 1);
    assert!(s2[0].has_thinking);
}

#[test]
fn test_real_local_hermes_zcode_cline_smoke() {
    let cfg = ParseConfig {
        host_home: Some("/Users/cguldogan".to_string()),
        host_user: Some("cguldogan".to_string()),
        salt: Some("smoke-test".to_string()),
        ..Default::default()
    };

    // 1. Real Hermes state.db + sessions/
    let hermes_db = Path::new("/Users/cguldogan/.hermes/state.db");
    if hermes_db.is_file() {
        let sessions = parse_hermes_db(&hermes_db.to_string_lossy(), &cfg, None);
        let subagents = sessions.iter().filter(|s| s.is_subagent).count();
        let total_tools: usize = sessions.iter().map(|s| s.tool_call_count).sum();
        let models: HashSet<&str> = sessions.iter().map(|s| s.primary_model.as_str()).collect();
        eprintln!(
            "[SMOKE] Hermes state.db: {} sessions ({} subagents), {} tool calls, models={:?}",
            sessions.len(),
            subagents,
            total_tools,
            models
        );
        assert!(
            !sessions.is_empty(),
            "expected real Hermes sessions from state.db"
        );
        assert!(sessions.iter().all(|s| s.agent == "hermes"));
    }

    let hermes_sessions_dir = Path::new("/Users/cguldogan/.hermes/sessions");
    if hermes_sessions_dir.is_dir() {
        let mut parsed_files = 0usize;
        if let Ok(rd) = fs::read_dir(hermes_sessions_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() {
                    let res = parse_hermes_file(&p.to_string_lossy(), &cfg);
                    parsed_files += res.len();
                }
            }
        }
        eprintln!("[SMOKE] Hermes sessions/ files: {parsed_files} sessions");
    }

    // 2. Real ZCode db.sqlite
    let zcode_db = Path::new("/Users/cguldogan/.zcode/cli/db/db.sqlite");
    if zcode_db.is_file() {
        let sessions = parse_zcode_db(&zcode_db.to_string_lossy(), &cfg, None);
        let total_tools: usize = sessions.iter().map(|s| s.tool_call_count).sum();
        let total_in: i64 = sessions.iter().map(|s| s.input_tokens).sum();
        let models: HashSet<&str> = sessions.iter().map(|s| s.primary_model.as_str()).collect();
        eprintln!(
            "[SMOKE] ZCode db.sqlite: {} sessions, {} tool calls, {} input tokens, models={:?}",
            sessions.len(),
            total_tools,
            total_in,
            models
        );
        assert!(
            !sessions.is_empty(),
            "expected real ZCode sessions from db.sqlite"
        );
        assert!(sessions.iter().all(|s| s.agent == "zcode"));
        assert!(sessions.iter().all(|s| s.primary_model != "unknown"));
    }

    // 3. Real Cline tasks/
    let cline_tasks = Path::new(
        "/Users/cguldogan/Library/Application Support/Code/User/globalStorage/saoudrizwan.claude-dev/tasks",
    );
    if cline_tasks.is_dir() {
        let mut parsed = Vec::new();
        if let Ok(rd) = fs::read_dir(cline_tasks) {
            for ent in rd.flatten() {
                let hist = ent.path().join("api_conversation_history.json");
                if hist.is_file() {
                    parsed.extend(parse_cline_task_file(&hist.to_string_lossy(), &cfg));
                }
            }
        }
        let total_tools: usize = parsed.iter().map(|s| s.tool_call_count).sum();
        let total_in: i64 = parsed.iter().map(|s| s.input_tokens).sum();
        let models: HashSet<&str> = parsed.iter().map(|s| s.primary_model.as_str()).collect();
        let projects: HashSet<&str> = parsed.iter().map(|s| s.project.as_str()).collect();
        eprintln!(
            "[SMOKE] Cline tasks/: {} sessions, {} tool calls, {} input tokens, models={:?}, projects={:?}",
            parsed.len(),
            total_tools,
            total_in,
            models,
            projects
        );
        assert!(
            !parsed.is_empty(),
            "expected real Cline sessions from local tasks dir"
        );
        assert!(parsed.iter().all(|s| s.agent == "cline"));
    }
}
