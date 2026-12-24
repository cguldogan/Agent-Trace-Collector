"""Phase 2 Rust Parser & Curation Differential Parity Test Suite.

Proves exact Python-vs-Rust behavioral parity across:
  1. All 7 coding-agent parsers (`ATC_RUST_PARSERS=off` vs `on`):
     - `claude-code` (DAG branching, compact_boundary/logicalParentUuid, >32KB attachment,
       subagents, redacted_thinking, web_search_tool_result, cache 5m/1h, turn_metrics)
     - `codex` (rollout JSONL + all response_item variants + read-only WAL `state_*.sqlite`
       backfill + subagent thread_spawn + dynamic/additional tools + turn_metrics)
     - `opencode` (SQLite v1 + v2 schemas + WAL snapshot + authorizer credential isolation +
       incremental `known_sessions` / `changed_session_ids` / `since_ms`)
     - `kilo` (`kilo.db` SQLite WAL + subagent parent linkage)
     - `antigravity` (`USER_INPUT`, `SYSTEM_MESSAGE` subagent lineage, `PLANNER_RESPONSE`
       stringified args, `TOOL_RESULT` id/name/FIFO matching)
     - `omp` (`id -> parentId` DAG with `activeLeafId`, `model_usage`/`model_change` bridging,
       `parentSession` subagent, thinking + toolCall/toolResult)
     - `copilot-cli` (`events.jsonl` with fast-skip telemetry, model changes, tokenDetails,
       toolRequests, tool.execution_complete)
  2. Deterministic curation (`ATC_RUST_CURATION=off` vs `on`):
     - `detect_trajectory_signals` (`doom_loop`, `tool_thrash`, `edit_without_read`,
       `redundant_reads`, `invalid_tool_args`, `cache_busting`, `user_correction`,
       `unverified_edits`, `tool_outcomes=None` inference)
     - `derive_outcome_and_verdict` (1-5★ heuristic rubric, verification recovery,
       unresolved/failing caps, ended-mid-tool, trivial turns)
  3. `shadow` mode (`ATC_RUST_PARSERS=shadow`, `ATC_RUST_CURATION=shadow`) with ZERO diff warnings
  4. Multi-threaded concurrent parsing under GIL release (`ThreadPoolExecutor`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from typing import Any, Dict, List
from unittest import mock

from src import rust_bridge
from src.curation import derive_outcome_and_verdict, detect_trajectory_signals
from src.parsers.antigravity import parse_antigravity_file
from src.parsers.claude_code import parse_claude_file
from src.parsers.codex import parse_codex_file
from src.parsers.copilot import parse_copilot_file
from src.parsers.kilo import parse_kilo_db
from src.parsers.omp import parse_omp_file
from src.parsers.opencode import parse_opencode_db
from src.parsers.tool_catalog import get_known_harness_tools


class _WarnCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _create_claude_fixtures(base: Path) -> Dict[str, str]:
    proj = base / "proj_demo"
    proj.mkdir(parents=True, exist_ok=True)
    main_path = proj / "sess-claude-main.jsonl"
    big_attachment_blob = "X" * 34000
    lines = [
        {"type": "api-request-blob", "payload": "ignored"},
        {
            "type": "user",
            "uuid": "u1",
            "parentUuid": None,
            "sessionId": "claude-main-001",
            "cwd": "/Users/testdev/src/demo-app",
            "version": "2.1.95",
            "timestamp": "2026-12-20T10:00:00Z",
            "message": {"role": "user", "content": "Fix failing pytest tests in src/calc.py and contact alice@corp.io"},
        },
        # Abandoned side branch off u1 (must be ignored by DAG resolution)
        {
            "type": "assistant",
            "uuid": "a_abandoned",
            "parentUuid": "u1",
            "timestamp": "2026-12-20T10:00:02Z",
            "message": {
                "id": "m_abandoned",
                "model": "claude-opus-4-6",
                "content": [{"type": "text", "text": "Abandoned wrong attempt"}],
            },
        },
        # Active branch: streamed assistant message sharing message.id with thinking + redacted_thinking + tool_use + server_tool_use + web_search_tool_result
        {
            "type": "assistant",
            "uuid": "a1_part0",
            "parentUuid": "u1",
            "apiBlockIndex": 0,
            "timestamp": "2026-12-20T10:00:05Z",
            "message": {
                "id": "m1",
                "model": "claude-opus-4-6",
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 120,
                    "cache_read_input_tokens": 6000,
                    "cache_creation_input_tokens": 800,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 500,
                        "ephemeral_1h_input_tokens": 300,
                    },
                },
                "content": [
                    {"type": "thinking", "thinking": "Let me inspect calc.py first."},
                    {"type": "redacted_thinking", "data": "opaque"},
                ],
            },
        },
        {
            "type": "assistant",
            "uuid": "a1_part1",
            "parentUuid": "a1_part0",
            "apiBlockIndex": 1,
            "timestamp": "2026-12-20T10:00:06Z",
            "message": {
                "id": "m1",
                "model": "claude-opus-4-6",
                "content": [
                    {"type": "tool_use", "id": "t_read", "name": "Read", "input": {"file_path": "/Users/testdev/src/demo-app/src/calc.py"}},
                    {"type": "server_tool_use", "id": "ws_1", "name": "WebSearch", "input": {"query": "pytest parametrize"}},
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "ws_1",
                        "content": [
                            {"type": "web_search_result", "title": "Pytest Docs", "url": "https://docs.pytest.org"},
                        ],
                    },
                ],
            },
        },
        # Large attachment (>32KB) bridging a1_part1 -> att_1 -> u2
        {
            "type": "attachment",
            "uuid": "att_1",
            "parentUuid": "a1_part1",
            "timestamp": "2026-12-20T10:00:07Z",
            "blob": big_attachment_blob,
        },
        {
            "type": "user",
            "uuid": "u2",
            "parentUuid": "att_1",
            "timestamp": "2026-12-20T10:00:08Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t_read", "content": "def add(a, b):\n    return a - b\n"},
                ],
            },
        },
        # Compact boundary node using logicalParentUuid
        {
            "type": "system",
            "subtype": "compact_boundary",
            "uuid": "cb_1",
            "parentUuid": None,
            "logicalParentUuid": "u2",
            "timestamp": "2026-12-20T10:00:09Z",
        },
        # Synthetic compact summary should be skipped since real user turn exists
        {
            "type": "user",
            "uuid": "u_compact",
            "parentUuid": "cb_1",
            "isCompactSummary": True,
            "timestamp": "2026-12-20T10:00:10Z",
            "message": {"role": "user", "content": "Summary of earlier conversation..."},
        },
        {
            "type": "assistant",
            "uuid": "a2",
            "parentUuid": "u_compact",
            "timestamp": "2026-12-20T10:00:12Z",
            "message": {
                "id": "m2",
                "model": "claude-opus-4-6",
                "usage": {
                    "input_tokens": 6400,
                    "output_tokens": 110,
                    "cache_read_input_tokens": 200,
                    "cache_creation_input_tokens": 6000,
                },
                "content": [
                    {"type": "tool_use", "id": "t_edit", "name": "Edit", "input": {"file_path": "/Users/testdev/src/demo-app/src/calc.py", "old_string": "a - b", "new_string": "a + b"}},
                    {"type": "tool_use", "id": "t_bash", "name": "Bash", "input": {"command": "pytest -q"}},
                ],
            },
        },
        {
            "type": "user",
            "uuid": "u3",
            "parentUuid": "a2",
            "timestamp": "2026-12-20T10:00:15Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t_edit", "content": "File updated."},
                    {"type": "tool_result", "tool_use_id": "t_bash", "content": "4 passed in 0.12s"},
                ],
            },
        },
        {
            "type": "assistant",
            "uuid": "a3",
            "parentUuid": "u3",
            "timestamp": "2026-12-20T10:00:18Z",
            "message": {
                "id": "m3",
                "model": "claude-opus-4-6",
                "content": [{"type": "text", "text": "Fixed the subtraction bug in src/calc.py and verified all 4 pytest tests pass cleanly."}],
            },
        },
        {"type": "ai-title", "aiTitle": "Fix calc.py add bug for alice@corp.io"},
    ]
    main_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n{truncated_json_tail", encoding="utf-8")

    # Nested subagent fixture
    sub_dir = proj / "claude-main-001" / "subagents"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / "agent-helper-1.jsonl"
    sub_lines = [
        {
            "type": "user",
            "uuid": "su1",
            "parentUuid": None,
            "isSidechain": True,
            "sessionId": "claude-main-001",
            "cwd": "/Users/testdev/src/demo-app",
            "timestamp": "2026-12-20T10:01:00Z",
            "message": {"role": "user", "content": "Check edge cases in calc.py"},
        },
        {
            "type": "assistant",
            "uuid": "sa1",
            "parentUuid": "su1",
            "isSidechain": True,
            "timestamp": "2026-12-20T10:01:05Z",
            "message": {
                "id": "sm1",
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "Reviewed calc.py edge cases including negative inputs and floats; everything looks solid."}],
            },
        },
    ]
    sub_path.write_text("\n".join(json.dumps(x) for x in sub_lines), encoding="utf-8")
    return {"main": str(main_path), "subagent": str(sub_path)}


def _create_codex_fixtures(base: Path) -> Dict[str, str]:
    codex_root = base / "codex_home"
    sess_dir = codex_root / "sessions" / "2026" / "12" / "20"
    sess_dir.mkdir(parents=True, exist_ok=True)

    # Create WAL-mode state_5.sqlite with thread metadata backfill
    state_db = codex_root / "state_5.sqlite"
    con = sqlite3.connect(str(state_db))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA wal_autocheckpoint=0")
    con.execute(
        """
        CREATE TABLE threads (
            id TEXT PRIMARY KEY,
            model TEXT,
            model_provider TEXT,
            cwd TEXT,
            title TEXT,
            attached_thread_parent_id TEXT,
            source TEXT,
            thread_source TEXT,
            agent_nickname TEXT,
            agent_path TEXT
        )
        """
    )
    main_uuid = "11111111-2222-3333-4444-555555555555"
    sub_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    con.execute(
        "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            main_uuid,
            "gpt-5-codex",
            "openai",
            "/Users/testdev/src/rust-cli",
            "Implement cargo test suite\nsecond line ignored",
            None,
            None,
            None,
            None,
            None,
        ),
    )
    con.execute(
        "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            sub_uuid,
            "gpt-5-codex",
            "openai",
            "/Users/testdev/src/rust-cli",
            "",
            main_uuid,
            json.dumps({"subagent": {"thread_spawn": {"parent_thread_id": main_uuid}}}),
            "subagent",
            "tester",
            "/root/tester",
        ),
    )
    con.commit()
    con.close()

    main_rollout = sess_dir / f"rollout-2026-12-20T11-00-00-{main_uuid}.jsonl"
    main_lines = [
        {"type": "world_state", "payload": {"huge": "skipped"}},
        {
            "type": "session_meta",
            "timestamp": "2026-12-20T11:00:00Z",
            "payload": {
                "id": main_uuid,
                "cli_version": "0.18.2",
                "base_instructions": {"text": "You are Codex CLI operating in /Users/testdev/src/rust-cli."},
                "dynamic_tools": [
                    {
                        "name": "custom_lint",
                        "description": "Run custom linter.",
                        "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:01Z",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>skip me</environment_context>"}]},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:02Z",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run cargo test and fix any failures."}]},
        },
        {
            "type": "token_usage_record",
            "timestamp": "2026-12-20T11:00:03Z",
            "service_tier": "priority",
            "payload": {
                "response_id": "resp_1",
                "usage": {
                    "input_tokens": 1200,
                    "output_tokens": 250,
                    "input_tokens_details": {"cached_tokens": 600},
                    "output_tokens_details": {"reasoning_tokens": 90},
                },
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:04Z",
            "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Check test suite first."}], "content": [{"type": "reasoning_text", "text": "Running cargo test."}]},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:05Z",
            "payload": {"type": "local_shell_call", "call_id": "ls_1", "action": {"command": ["cargo", "test"], "working_directory": "/Users/testdev/src/rust-cli"}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:06Z",
            "payload": {"type": "local_shell_call_output", "call_id": "ls_1", "output": "Exit code: 1\nFAILED: test_parse"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:07Z",
            "payload": {"type": "custom_tool_call", "call_id": "ap_1", "name": "apply_patch", "input": "*** Update File: src/lib.rs\n+fixed"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:08Z",
            "payload": {"type": "custom_tool_call_output", "call_id": "ap_1", "output": "Success"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:09Z",
            "payload": {"type": "mcp_call", "call_id": "mcp_1", "server_label": "docs", "name": "search", "arguments": "{\"q\": \"rust\"}", "output": {"hits": 2}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:10Z",
            "payload": {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"query": "rusqlite wal"}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:11Z",
            "payload": {
                "type": "code_interpreter_call",
                "id": "ci_1",
                "status": "completed",
                "code": "print(1+1)",
                "outputs": [{"type": "logs", "logs": "2"}, {"type": "image", "image_url": "data:image/png;base64,AAA"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:12Z",
            "payload": {"type": "computer_call", "call_id": "cu_1", "action": {"type": "screenshot"}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:13Z",
            "payload": {"type": "computer_call_output", "call_id": "cu_1", "output": {"type": "computer_screenshot", "current_url": "http://localhost:3000"}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:14Z",
            "payload": {"type": "function_call", "call_id": "fc_1", "name": "exec_command", "arguments": "{\"cmd\": \"cargo test\"}"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:15Z",
            "payload": {"type": "function_call_output", "call_id": "fc_1", "output": "test result: ok. 12 passed; 0 failed"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:00:16Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Fixed src/lib.rs and re-ran cargo test; all 12 tests now pass cleanly."}]},
        },
    ]
    main_rollout.write_text("\n".join(json.dumps(x) for x in main_lines), encoding="utf-8")

    # Subagent rollout with event_msg token_count fallback & agent_message
    sub_rollout = sess_dir / f"rollout-2026-12-20T11-05-00-{sub_uuid}.jsonl"
    sub_lines = [
        {"type": "session_meta", "timestamp": "2026-12-20T11:05:00Z", "payload": {"id": sub_uuid, "session_id": main_uuid}},
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:05:01Z",
            "payload": {"type": "agent_message", "author": "/root", "recipient": "/root/tester", "content": "Verify release build."},
        },
        {
            "type": "event_msg",
            "timestamp": "2026-12-20T11:05:02Z",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 900,
                        "output_tokens": 150,
                        "cached_input_tokens": 300,
                        "reasoning_output_tokens": 40,
                    }
                },
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-20T11:05:03Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Release build verified cleanly with zero warnings."}]},
        },
    ]
    sub_rollout.write_text("\n".join(json.dumps(x) for x in sub_lines), encoding="utf-8")
    return {"main": str(main_rollout), "subagent": str(sub_rollout)}


def _create_opencode_like_db(root_dir: Path, db_filename: str) -> Path:
    root_dir.mkdir(parents=True, exist_ok=True)
    db_path = root_dir / db_filename
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA wal_autocheckpoint=0")
    con.execute("CREATE TABLE credential (id TEXT, secret TEXT)")
    con.execute("INSERT INTO credential VALUES ('openai', 'sk-proj-NEVERREAD1234567890abcdef')")
    con.execute(
        """
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            parent_id TEXT,
            directory TEXT,
            title TEXT,
            model TEXT,
            time_created INTEGER,
            time_updated INTEGER,
            tokens_input INTEGER,
            tokens_output INTEGER,
            tokens_reasoning INTEGER,
            tokens_cache_read INTEGER,
            tokens_cache_write INTEGER
        )
        """
    )
    con.execute("CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT)")
    con.execute("CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
    con.execute(
        """
        CREATE TABLE session_v2 (
            id TEXT PRIMARY KEY,
            parent_id TEXT,
            directory TEXT,
            title TEXT,
            model TEXT,
            time_created INTEGER,
            time_updated INTEGER,
            tokens_input INTEGER,
            tokens_output INTEGER,
            tokens_reasoning INTEGER,
            tokens_cache_read INTEGER,
            tokens_cache_write INTEGER
        )
        """
    )
    con.execute("CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, seq INTEGER, time_created INTEGER, type TEXT, data TEXT)")

    # v1 session 1 (root)
    con.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ses_v1_1",
            None,
            "/Users/testdev/src/web-app",
            "Fix React state hook",
            json.dumps({"id": "glm-5.3", "providerID": "local"}),
            1734700000000,
            1734700100000,
            1500,
            300,
            50,
            400,
            100,
        ),
    )
    con.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?)",
        ("m1", "ses_v1_1", 1734700001000, json.dumps({"role": "user"})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p1", "m1", "ses_v1_1", 1734700001000, json.dumps({"type": "text", "text": "Fix useMemo dependencies in src/App.tsx"})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p1b", "m1", "ses_v1_1", 1734700001500, json.dumps({"type": "image", "mime": "image/png"})),
    )
    con.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?)",
        ("m2", "ses_v1_1", 1734700005000, json.dumps({"role": "assistant", "modelID": "claude-sonnet-4-5"})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p2a", "m2", "ses_v1_1", 1734700005100, json.dumps({"type": "reasoning", "text": "Check App.tsx first."})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        (
            "p2b",
            "m2",
            "ses_v1_1",
            1734700005200,
            json.dumps({
                "type": "tool",
                "callID": "oc_1",
                "tool": "read",
                "state": {"status": "completed", "input": {"filePath": "/Users/testdev/src/web-app/src/App.tsx"}, "output": "export function App() {}"},
            }),
        ),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p2c", "m2", "ses_v1_1", 1734700005300, json.dumps({"type": "step-finish"})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        (
            "p2d",
            "m2",
            "ses_v1_1",
            1734700005400,
            json.dumps({
                "type": "tool",
                "callID": "oc_2",
                "tool": "bash",
                "state": {"status": "completed", "input": {"command": "npm test"}, "output": "Tests passed!"},
            }),
        ),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p2e", "m2", "ses_v1_1", 1734700005500, json.dumps({"type": "step-finish"})),
    )
    con.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
        ("p2f", "m2", "ses_v1_1", 1734700005600, json.dumps({"type": "text", "text": "Updated useMemo deps in src/App.tsx and verified npm test passes."})),
    )

    # v2 session 2 (subagent of ses_v1_1)
    con.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ses_v2_2",
            "ses_v1_1",
            "/Users/testdev/src/web-app",
            "Subagent typecheck",
            "claude-sonnet-4-5",
            1734700200000,
            1734700300000,
            0,
            0,
            0,
            0,
            0,
        ),
    )
    con.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
        ("vm1", "ses_v2_2", 1, 1734700201000, "user", json.dumps({"content": [{"type": "text", "text": "Run tsc --noEmit"}]})),
    )
    con.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
        (
            "vm2",
            "ses_v2_2",
            2,
            1734700205000,
            "assistant",
            json.dumps({
                "model": "claude-sonnet-4-5",
                "tokens": {"input": 400, "output": 80, "reasoning": 20},
                "content": [
                    {"type": "reasoning", "text": "Run TypeScript compiler."},
                    {
                        "type": "tool-call",
                        "toolCallId": "v2_tc1",
                        "toolName": "bash",
                        "args": {"command": "tsc --noEmit"},
                        "result": {"type": "text", "value": "0 errors"},
                    },
                    {"type": "text", "text": "TypeScript check passed with 0 errors across the project."},
                ],
            }),
        ),
    )
    con.commit()
    con.close()
    return db_path


def _create_antigravity_fixtures(base: Path) -> Dict[str, str]:
    main_logs = base / "agy_brain" / "conv-main-1234" / ".system_generated" / "logs"
    main_logs.mkdir(parents=True, exist_ok=True)
    main_p = main_logs / "transcript_full.jsonl"
    main_lines = [
        {
            "type": "USER_INPUT",
            "step_index": 0,
            "created_at": "2026-12-20T12:00:00Z",
            "content": "Preamble <USER_REQUEST>Add unit tests for parser.py</USER_REQUEST>",
        },
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "created_at": "2026-12-20T12:00:05Z",
            "model": "gemini-3-pro",
            "input_tokens": 1000,
            "output_tokens": 200,
            "cache_read_tokens": 500,
            "thinking": "Let's read parser.py and run unittest.",
            "content": "Reading parser.py first.",
            "tool_calls": [
                {"id": "nat_1", "name": "read_file", "args": {"Path": "\"/Users/testdev/src/app/parser.py\"", "StartLine": 1}},
                {"id": "nat_2", "name": "run_command", "args": {"CommandLine": "python3 -m unittest -q"}},
            ],
        },
        {
            "type": "TOOL_RESULT",
            "step_index": 2,
            "created_at": "2026-12-20T12:00:06Z",
            "tool_call_id": "nat_1",
            "content": "def parse(): return 1",
        },
        {
            "type": "GENERIC",
            "step_index": 3,
            "created_at": "2026-12-20T12:00:07Z",
            "tool_name": "run_command",
            "content": "Ran 5 tests in 0.02s\nOK",
        },
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 4,
            "created_at": "2026-12-20T12:00:10Z",
            "model": "gemini-3-pro",
            "content": "Verified all 5 unit tests in parser.py pass cleanly.",
        },
    ]
    main_p.write_text("\n".join(json.dumps(x) for x in main_lines), encoding="utf-8")

    # Subagent transcript with SYSTEM_MESSAGE preamble mentioning <SYSTEM_MESSAGE>
    sub_logs = base / "agy_brain" / "conv-sub-5678" / ".system_generated" / "logs"
    sub_logs.mkdir(parents=True, exist_ok=True)
    sub_p = sub_logs / "transcript_full.jsonl"
    sub_lines = [
        {
            "type": "SYSTEM_MESSAGE",
            "step_index": 0,
            "created_at": "2026-12-20T12:05:00Z",
            "content": (
                "The following is a <SYSTEM_MESSAGE> not sent by user.\n"
                "<SYSTEM_MESSAGE>\n"
                "[Message] timestamp=2026-12-20T12:05:00Z sender=conv-main-1234/sub priority=HIGH content=Audit privacy rules.\n"
                "</SYSTEM_MESSAGE>"
            ),
        },
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "created_at": "2026-12-20T12:05:05Z",
            "model": "gemini-3-pro",
            "content": "Completed privacy rule audit across all modules with zero leaks detected.",
        },
    ]
    sub_p.write_text("\n".join(json.dumps(x) for x in sub_lines), encoding="utf-8")
    return {"main": str(main_p), "subagent": str(sub_p)}


def _create_omp_fixture(base: Path) -> str:
    omp_dir = base / "omp" / "agent" / "sessions"
    omp_dir.mkdir(parents=True, exist_ok=True)
    p = omp_dir / "omp-sess-1.jsonl"
    lines = [
        {
            "type": "session",
            "id": "omp-sess-1",
            "cwd": "/Users/testdev/src/go-svc",
            "title": "Initial Go title",
            "parentSession": "/Users/testdev/.omp/agent/sessions/parent-omp-001.jsonl",
            "timestamp": "2026-12-20T13:00:00Z",
        },
        {"type": "title_change", "id": "t1", "parentId": None, "title": "Fix Go HTTP handler", "timestamp": "2026-12-20T13:00:01Z"},
        {"type": "model_change", "id": "mc1", "parentId": "t1", "model": "openai/gpt-5", "timestamp": "2026-12-20T13:00:02Z"},
        {
            "type": "message",
            "id": "n1",
            "parentId": "mc1",
            "timestamp": "2026-12-20T13:00:03Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "Fix handler timeout and run go test."}]},
        },
        {
            "type": "message",
            "id": "n2",
            "parentId": "n1",
            "timestamp": "2026-12-20T13:00:05Z",
            "message": {
                "role": "assistant",
                "model": "gpt-5",
                "usage": {"input": 700, "output": 140, "cacheRead": 200, "cacheWrite": 50},
                "content": [
                    {"type": "thinking", "thinking": "Run go test to reproduce."},
                    {"type": "toolCall", "id": "omp_c1", "name": "bash", "arguments": {"command": "go test ./..."}},
                ],
            },
        },
        {
            "type": "message",
            "id": "n3",
            "parentId": "n2",
            "timestamp": "2026-12-20T13:00:07Z",
            "message": {"role": "toolResult", "toolCallId": "omp_c1", "content": [{"type": "text", "text": "ok  \tgithub.com/example/go-svc\t0.15s"}], "isError": False},
        },
        {
            "type": "message",
            "id": "n4",
            "parentId": "n3",
            "timestamp": "2026-12-20T13:00:10Z",
            "message": {"role": "assistant", "model": "gpt-5", "content": "Fixed handler timeout and verified go test ./... passes cleanly."},
        },
        # Dead branch off n1 that should be ignored because model_usage points activeLeafId to n4
        {
            "type": "message",
            "id": "n_dead",
            "parentId": "n1",
            "timestamp": "2026-12-20T13:00:11Z",
            "message": {"role": "assistant", "content": "Dead branch text"},
        },
        {"type": "model_usage", "id": "mu1", "parentId": "n4", "activeLeafId": "n4", "timestamp": "2026-12-20T13:00:12Z"},
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    return str(p)


def _create_copilot_fixture(base: Path) -> str:
    cp_dir = base / "copilot" / "session-state" / "cp-sess-uuid-42"
    cp_dir.mkdir(parents=True, exist_ok=True)
    p = cp_dir / "events.jsonl"
    lines = [
        {"type": "model.messages_snapshot", "data": {"huge": "skipped"}},
        {
            "type": "session.start",
            "timestamp": "2026-12-20T14:00:00Z",
            "data": {
                "sessionId": "cp-sess-uuid-42",
                "selectedModel": "claude-sonnet-4-5",
                "context": {"cwd": "/Users/testdev/src/py-tools"},
            },
        },
        {"type": "session.model_change", "timestamp": "2026-12-20T14:00:01Z", "data": {"newModel": "gpt-5"}},
        {"type": "user.message", "timestamp": "2026-12-20T14:00:02Z", "data": {"content": "Check ruff linting on src/."}},
        {
            "type": "assistant.message",
            "timestamp": "2026-12-20T14:00:05Z",
            "data": {
                "model": "gpt-5",
                "reasoningText": "Invoke bash tool with ruff check.",
                "content": "Running ruff check.",
                "toolRequests": [
                    {"toolCallId": "cp_t1", "name": "bash", "arguments": {"command": "ruff check src/"}},
                ],
            },
        },
        {
            "type": "tool.execution_complete",
            "timestamp": "2026-12-20T14:00:07Z",
            "data": {
                "toolCallId": "cp_t1",
                "success": True,
                "result": {"content": [{"type": "text", "text": "All checks passed!"}]},
            },
        },
        {
            "type": "assistant.message",
            "timestamp": "2026-12-20T14:00:09Z",
            "data": {
                "model": "gpt-5",
                "content": "Ruff check completed across src/ with zero lint warnings.",
            },
        },
        {
            "type": "session.shutdown",
            "timestamp": "2026-12-20T14:00:10Z",
            "data": {"currentModel": "gpt-5", "tokenDetails": {"inputTokens": 850, "outputTokens": 190}},
        },
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    return str(p)


@unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
class Phase2RustParserAndCurationParityTests(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.env_base = {
            "HOST_HOME": "/Users/testdev",
            "HOST_USER": "testdev",
            "REDACT_SALT": "phase2-parity-salt",
            "MEDIA_CAPTURE_ENABLED": "false",
            "TRACE_IGNORE_PROJECTS": "",
        }
        self.claude_paths = _create_claude_fixtures(self.base)
        self.codex_paths = _create_codex_fixtures(self.base)
        self.opencode_dir = self.base / "opencode_share"
        _create_opencode_like_db(self.opencode_dir, "opencode.db")
        self.kilo_dir = self.base / "kilo_share"
        _create_opencode_like_db(self.kilo_dir, "kilo.db")
        self.agy_paths = _create_antigravity_fixtures(self.base)
        self.omp_path = _create_omp_fixture(self.base)
        self.copilot_path = _create_copilot_fixture(self.base)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_parser_parity(self, parse_fn, *args, **kwargs) -> List[Any]:
        with mock.patch.dict(os.environ, {**self.env_base, "ATC_RUST_MODE": "off", "ATC_RUST_PARSERS": "off", "ATC_RUST_CURATION": "off"}):
            py_res = parse_fn(*args, **kwargs)
        with mock.patch.dict(os.environ, {**self.env_base, "ATC_RUST_MODE": "on", "ATC_RUST_PARSERS": "on", "ATC_RUST_CURATION": "on"}):
            rs_res = parse_fn(*args, **kwargs)
        self.assertEqual(len(py_res), len(rs_res))
        self.assertGreater(len(py_res), 0)
        for py_s, rs_s in zip(py_res, rs_res):
            self.assertEqual(asdict(py_s), asdict(rs_s))
        return rs_res

    def test_rust_status_exposes_phase2_modes(self) -> None:
        with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "off", "ATC_RUST_PARSERS": "shadow", "ATC_RUST_CURATION": "on"}):
            st = rust_bridge.rust_status()
            self.assertTrue(st["available"])
            self.assertEqual(st["modes"]["parsers"], "shadow")
            self.assertEqual(st["modes"]["curation"], "on")

    def test_claude_code_parser_parity(self) -> None:
        main_s = self._assert_parser_parity(parse_claude_file, self.claude_paths["main"])[0]
        self.assertEqual(main_s.id, "claude-code:claude-main-001")
        self.assertEqual(main_s.metadata["harness_version"], "2.1.95")
        self.assertTrue(main_s.metadata["has_redacted_thinking"])
        self.assertIn("cache_busting", main_s.signals)
        self.assertTrue(main_s.has_verification)
        self.assertNotIn("alice@corp.io", main_s.title)
        self.assertNotIn("Abandoned wrong attempt", json.dumps(main_s.messages))

        sub_s = self._assert_parser_parity(parse_claude_file, self.claude_paths["subagent"])[0]
        self.assertTrue(sub_s.is_subagent)
        self.assertEqual(sub_s.parent_session_id, "claude-code:claude-main-001")

    def test_codex_parser_parity_with_wal_state_backfill(self) -> None:
        main_s = self._assert_parser_parity(parse_codex_file, self.codex_paths["main"])[0]
        self.assertEqual(main_s.primary_model, "gpt-5-codex")
        self.assertEqual(main_s.metadata["harness_version"], "0.18.2")
        self.assertIn("Codex CLI", main_s.metadata["native_system_prompt"])
        self.assertEqual(main_s.metadata["usage_breakdown"]["service_tier"], "priority")
        self.assertEqual(main_s.title, "Implement cargo test suite")
        self.assertTrue(main_s.has_verification)
        self.assertTrue(main_s.metadata["verification"]["recovered_after_failure"])

        sub_s = self._assert_parser_parity(parse_codex_file, self.codex_paths["subagent"])[0]
        self.assertTrue(sub_s.is_subagent)
        self.assertEqual(sub_s.parent_session_id, "codex:11111111-2222-3333-4444-555555555555")
        self.assertEqual(sub_s.input_tokens, 900)
        self.assertEqual(sub_s.title, "[tester] /root/tester")

    def test_opencode_and_kilo_sqlite_wal_and_incremental_parity(self) -> None:
        oc_all = self._assert_parser_parity(parse_opencode_db, str(self.opencode_dir))
        self.assertEqual({s.id for s in oc_all}, {"opencode:ses_v1_1", "opencode:ses_v2_2"})
        # Never leaks credential table secret
        self.assertNotIn("NEVERREAD", json.dumps([asdict(s) for s in oc_all]))

        # Incremental known_sessions skips unchanged ses_v1_1
        v1 = next(s for s in oc_all if s.id == "opencode:ses_v1_1")
        known = {"opencode:ses_v1_1": (v1.updated_at, v1.message_count)}
        oc_inc = self._assert_parser_parity(parse_opencode_db, str(self.opencode_dir), known_sessions=known)
        self.assertEqual([s.id for s in oc_inc], ["opencode:ses_v2_2"])

        # Direct Rust changed_session_ids + since_ms filters
        native = rust_bridge.get_native_module()
        raw_by_id = json.loads(
            native.parse_opencode_db_json(
                str(self.opencode_dir / "opencode.db"),
                changed_session_ids=["ses_v1_1"],
                host_home="/Users/testdev",
                host_user="testdev",
                salt="phase2-parity-salt",
            )
        )
        self.assertEqual([r["id"] for r in raw_by_id], ["opencode:ses_v1_1"])
        raw_since = json.loads(
            native.parse_opencode_db_json(
                str(self.opencode_dir / "opencode.db"),
                since_ms=1734700250000,
                host_home="/Users/testdev",
                host_user="testdev",
                salt="phase2-parity-salt",
            )
        )
        self.assertEqual([r["id"] for r in raw_since], ["opencode:ses_v2_2"])

        # Kilo DB
        kilo_all = self._assert_parser_parity(parse_kilo_db, str(self.kilo_dir))
        self.assertEqual({s.id for s in kilo_all}, {"kilo:ses_v1_1", "kilo:ses_v2_2"})

    def test_antigravity_omp_and_copilot_parser_parity(self) -> None:
        agy_main = self._assert_parser_parity(parse_antigravity_file, self.agy_paths["main"])[0]
        self.assertEqual(agy_main.id, "antigravity:conv-main-1234")
        self.assertTrue(agy_main.has_verification)

        agy_sub = self._assert_parser_parity(parse_antigravity_file, self.agy_paths["subagent"])[0]
        self.assertTrue(agy_sub.is_subagent)
        self.assertEqual(agy_sub.parent_session_id, "antigravity:conv-main-1234")

        omp_s = self._assert_parser_parity(parse_omp_file, self.omp_path)[0]
        self.assertEqual(omp_s.id, "omp:omp-sess-1")
        self.assertTrue(omp_s.is_subagent)
        self.assertEqual(omp_s.parent_session_id, "omp:parent-omp-001")
        self.assertNotIn("Dead branch text", json.dumps(omp_s.messages))

        cp_s = self._assert_parser_parity(parse_copilot_file, self.copilot_path)[0]
        self.assertEqual(cp_s.id, "copilot-cli:cp-sess-uuid-42")
        self.assertEqual(cp_s.input_tokens, 850)
        self.assertTrue(cp_s.has_verification)

    def test_curation_signals_and_verdict_parity(self) -> None:
        tools = get_known_harness_tools("claude-code")
        # Construct trajectory exercising doom_loop, tool_thrash, edit_without_read,
        # redundant_reads, invalid_tool_args, cache_busting, user_correction, unverified_edits
        msgs: List[Dict[str, Any]] = [
            {"role": "user", "content": "Update src/service.py to handle retries."},
            # Blind edit (edit_without_read) + invalid tool args (missing required + bool-as-int)
            {
                "role": "assistant",
                "content": "Editing directly.",
                "tool_calls": [
                    {"id": "e1", "type": "function", "function": {"name": "Edit", "arguments": json.dumps({"file_path": "/workspace/project/src/service.py", "old_string": "a", "new_string": "b"})}},
                    {"id": "b_bad", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"timeout": True})}},
                ],
            },
            {"role": "tool", "tool_call_id": "e1", "content": "ok"},
            {"role": "tool", "tool_call_id": "b_bad", "content": "Error: missing command", "is_error": True},
            # 3 redundant identical reads on untouched file
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/src/util.py", "offset": 1, "limit": 50})}}]},
            {"role": "tool", "tool_call_id": "r1", "content": "same file"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r2", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/src/util.py", "offset": 1, "limit": 50})}}]},
            {"role": "tool", "tool_call_id": "r2", "content": "same file"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r3", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/src/util.py", "offset": 1, "limit": 50})}}]},
            {"role": "tool", "tool_call_id": "r3", "content": "same file"},
            # 5 consecutive errored calls -> doom_loop + tool_thrash
            {"role": "assistant", "content": "", "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "badcmd"})}}]},
            {"role": "tool", "tool_call_id": "d1", "content": "command exited with code 1", "is_error": True},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "d2", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "badcmd"})}}]},
            {"role": "tool", "tool_call_id": "d2", "content": "command exited with code 1", "is_error": True},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "d3", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "badcmd"})}}]},
            {"role": "tool", "tool_call_id": "d3", "content": "command exited with code 1", "is_error": True},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "d4", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "badcmd2"})}}]},
            {"role": "tool", "tool_call_id": "d4", "content": "command exited with code 1", "is_error": True},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "d5", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "badcmd3"})}}]},
            {"role": "tool", "tool_call_id": "d5", "content": "command exited with code 1", "is_error": True},
            # User correction + recovery
            {"role": "user", "content": "No, don't run badcmd — that's wrong, fix service.py properly."},
            {"role": "assistant", "content": "<think>Fixing now</think>I updated src/service.py cleanly with proper retry backoff."},
        ]
        outcomes = {
            "e1": "completed",
            "b_bad": "error",
            "r1": "completed",
            "r2": "completed",
            "r3": "completed",
            "d1": "error",
            "d2": "error",
            "d3": "error",
            "d4": "error",
            "d5": "error",
        }
        tm = [
            {"input_tokens": 500, "cache_read_tokens": 5000},
            {"input_tokens": 5200, "cache_read_tokens": 300},
        ]

        # Test both with explicit outcomes and with tool_outcomes=None
        for tok in (outcomes, None):
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "off", "ATC_RUST_CURATION": "off"}):
                py_sig = detect_trajectory_signals(msgs, tok, tool_definitions=tools, turn_metrics=tm)
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "on", "ATC_RUST_CURATION": "on"}):
                rs_sig = detect_trajectory_signals(msgs, tok, tool_definitions=tools, turn_metrics=tm)
            self.assertEqual(py_sig, rs_sig)
            for expected_flag in (
                "doom_loop",
                "tool_thrash",
                "edit_without_read",
                "redundant_reads",
                "invalid_tool_args",
                "cache_busting",
                "user_correction",
                "unverified_edits",
            ):
                self.assertIn(expected_flag, rs_sig["flags"])

        # Verdict parity across multiple scenarios
        scenarios = [
            (msgs, outcomes, tools, tm),
            # Trivial non-agentic turn
            (
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                {},
                None,
                None,
            ),
            # Unresolved final message
            (
                [
                    {"role": "user", "content": "Fix build"},
                    {"role": "assistant", "content": "I tried several things but the build is still failing and unresolved."},
                ],
                {},
                None,
                None,
            ),
            # Ended mid-tool
            (
                [
                    {"role": "user", "content": "Check logs"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "app.py"},
                ],
                {"c1": "completed"},
                None,
                None,
            ),
        ]
        for s_msgs, s_out, s_tools, s_tm in scenarios:
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "off", "ATC_RUST_CURATION": "off"}):
                py_v = derive_outcome_and_verdict(s_msgs, s_out, tool_definitions=s_tools, turn_metrics=s_tm)
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "on", "ATC_RUST_CURATION": "on"}):
                rs_v = derive_outcome_and_verdict(s_msgs, s_out, tool_definitions=s_tools, turn_metrics=s_tm)
            self.assertEqual(py_v, rs_v)

    def test_shadow_mode_emits_zero_warnings_across_all_7_parsers_and_curation(self) -> None:
        handler = _WarnCollector()
        rust_bridge.log.addHandler(handler)
        try:
            with mock.patch.dict(
                os.environ,
                {
                    **self.env_base,
                    "ATC_RUST_MODE": "shadow",
                    "ATC_RUST_PARSERS": "shadow",
                    "ATC_RUST_CURATION": "shadow",
                },
            ):
                parse_claude_file(self.claude_paths["main"])
                parse_claude_file(self.claude_paths["subagent"])
                parse_codex_file(self.codex_paths["main"])
                parse_codex_file(self.codex_paths["subagent"])
                parse_opencode_db(str(self.opencode_dir))
                parse_kilo_db(str(self.kilo_dir))
                parse_antigravity_file(self.agy_paths["main"])
                parse_antigravity_file(self.agy_paths["subagent"])
                parse_omp_file(self.omp_path)
                parse_copilot_file(self.copilot_path)
                derive_outcome_and_verdict(
                    [
                        {"role": "user", "content": "Run tests"},
                        {"role": "assistant", "content": "Running pytest.", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\": \"pytest -q\"}"}}]},
                        {"role": "tool", "tool_call_id": "t1", "content": "3 passed"},
                        {"role": "assistant", "content": "All 3 pytest unit tests passed cleanly with zero warnings."},
                    ],
                    {"t1": "completed"},
                )
        finally:
            rust_bridge.log.removeHandler(handler)
        self.assertEqual(
            [r.getMessage() for r in handler.records],
            [],
            f"Unexpected shadow-mode diffs: {[r.getMessage() for r in handler.records]}",
        )

    def test_multithreaded_concurrent_rust_parsing(self) -> None:
        jobs = [
            (parse_claude_file, self.claude_paths["main"]),
            (parse_claude_file, self.claude_paths["subagent"]),
            (parse_codex_file, self.codex_paths["main"]),
            (parse_codex_file, self.codex_paths["subagent"]),
            (parse_opencode_db, str(self.opencode_dir)),
            (parse_kilo_db, str(self.kilo_dir)),
            (parse_antigravity_file, self.agy_paths["main"]),
            (parse_omp_file, self.omp_path),
            (parse_copilot_file, self.copilot_path),
        ] * 3
        with mock.patch.dict(os.environ, {**self.env_base, "ATC_RUST_MODE": "on", "ATC_RUST_PARSERS": "on", "ATC_RUST_CURATION": "on"}):
            with ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(lambda fn_arg: fn_arg[0](fn_arg[1]), jobs))
        self.assertEqual(len(results), len(jobs))
        for res in results:
            self.assertGreater(len(res), 0)


if __name__ == "__main__":
    unittest.main()
