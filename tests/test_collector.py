"""Unit & integration tests for agent-trace-collector:
- All 5 agent trace parsers (Claude Code + subagents + partial line, Codex, OpenCode v1+v2, OMP, Antigravity)
- Kilo Code (`kilo.db`, OpenCode fork): own `kilo:` namespace, credential table unreadable, default data dir
- SFT-Safe Privacy Firewall (format-preserving surrogates, .env blanking, assistant-secret quarantine, SHA/UUID preservation)
- Background worker incremental cache, anti-truncation monotonic guard, and deleted-file rescue tombstoning
- SFT dataset export (`opencode-sft/v2` schema, reasoning modes, zero-leak gate, train/valid split)
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parsers import NormalizedSession
from src.parsers.antigravity import parse_antigravity_file
from src.parsers.claude_code import parse_claude_file
from src.parsers.codex import parse_codex_file
from src.parsers.copilot import discover_copilot_files, parse_copilot_file
from src.parsers.kilo import parse_kilo_db
from src.parsers.omp import discover_omp_files, parse_omp_file
from src.parsers.opencode import _open_readonly_sqlite, parse_opencode_db
from src.privacy import SessionPrivacyFirewall, verify_zero_leaks
from src.sft_pipeline import export_sft_dataset, prepare_portable_record
from src.worker import default_trace_roots, maybe_run_archive_backup, run_scan_cycle


class FakeMemoryStore:
    """In-memory mirror of PostgresTraceStore's worker & export contract (including monotonic & tombstone rules)."""

    def __init__(self) -> None:
        self.sources: Dict[str, Dict[str, Any]] = {}
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.heartbeats: int = 0
        self.interval: int = 3600

    def get_scan_interval(self, fallback: int = 3600) -> int:
        return self.interval or fallback

    def update_heartbeat(self, **_kwargs: Any) -> None:
        self.heartbeats += 1

    def load_source_signatures(self, agent: Optional[str] = None) -> Dict[str, Tuple[int, int, str]]:
        return {
            k: (v["mtime_ns"], v["size_bytes"], v["status"])
            for k, v in self.sources.items()
            if not agent or v["agent"] == agent
        }

    def upsert_source_and_sessions(
        self,
        *,
        source_key: str,
        agent: str,
        mtime_ns: int,
        size_bytes: int,
        sessions: Sequence[NormalizedSession],
        error: Optional[str] = None,
    ) -> int:
        for s in sessions:
            row = asdict(s)
            row["effective_score"] = s.heuristic_score
            row["source_deleted"] = False
            row["llm_score"] = None
            row["judged_by_model"] = None
            prev = self.sessions.get(s.id)
            if prev:
                if row["message_count"] < prev["message_count"]:
                    # Monotonic anti-truncation guard (<)
                    row = dict(prev)
                    row["source_deleted"] = False
                elif row["message_count"] == prev["message_count"] and row["estimated_sft_tokens"] <= prev.get("estimated_sft_tokens", 0) + 32:
                    # Same-length unchanged re-scan (= and <= +32 tokens): preserve in-place LLM semantic PII scrubs & existing LLM Judge score
                    row = dict(prev)
                    if s.primary_model != "unknown":
                        row["primary_model"] = s.primary_model
                        row["models_used"] = list(s.models_used)
                    row["source_deleted"] = False
                else:
                    # Live session grew (> turns OR mid-stream > +32 tokens): take new content and reset llm_score!
                    row["llm_score"] = None
                    row["judged_by_model"] = None
                    row["effective_score"] = s.heuristic_score
            self.sessions[s.id] = row

        self.sources[source_key] = {
            "agent": agent,
            "mtime_ns": mtime_ns,
            "size_bytes": size_bytes,
            "status": "error" if error else "active",
        }
        return len(sessions)

    def mark_missing_sources_deleted(self, agent: str, seen_keys: Set[str]) -> int:
        rescued = 0
        for sk, meta in self.sources.items():
            if meta["agent"] == agent and meta["status"] == "active" and sk not in seen_keys:
                meta["status"] = "deleted_on_host"
                rescued += 1
                for s in self.sessions.values():
                    if s["source_key"] == sk:
                        s["source_deleted"] = True
        return rescued

    def export_backup_snapshot(self, out_path: str) -> int:
        import gzip

        if not self.sessions and os.path.isfile(out_path) and os.path.getsize(out_path) > 64:
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with gzip.open(out_path, "wt", encoding="utf-8") as gz:
            for sid in sorted(self.sessions):
                gz.write(json.dumps(self.sessions[sid], ensure_ascii=False) + "\n")
        return len(self.sessions)

    def sync_corpus_verification_results(self, results_path: str) -> int:
        if not results_path or not os.path.isfile(results_path):
            return 0
        latest: Dict[str, Dict[str, Any]] = {}
        with open(results_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    if isinstance(rec.get("session_id"), str) and rec["session_id"].strip():
                        latest[rec["session_id"].strip()] = rec
        updated = 0
        for sid, rec in latest.items():
            row = self.sessions.get(f"claude-code:{sid}")
            if not row:
                continue
            passed = bool(rec.get("passed_verification"))
            row.setdefault("metadata", {})["corpus_verification"] = {
                "passed": passed,
                "checks": rec.get("checks") or {},
            }
            if passed:
                row["has_verification"] = True
                row["outcome"] = "success"
                row["heuristic_score"] = max(int(row.get("heuristic_score") or 3), 5)
            updated += 1
        return updated


class CollectorTestSuite(unittest.TestCase):
    _shared_rsa_key_pem: Optional[bytes] = None

    @classmethod
    def setUpClass(cls) -> None:
        import subprocess
        openssl_bin = shutil.which("openssl")
        if openssl_bin:
            res = subprocess.run([openssl_bin, "genrsa", "2048"], check=True, capture_output=True)
            cls._shared_rsa_key_pem = res.stdout

    def setUp(self) -> None:
        self._old_env = dict(os.environ)
        os.environ["HOST_HOME"] = "/Users/jdoeuser"
        os.environ["HOST_USER"] = "jdoeuser"
        os.environ["REDACT_SALT"] = "unit-test-deterministic-salt"

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._old_env)

    def test_sft_safe_privacy_firewall_surrogates_and_allowlist(self) -> None:
        fw = SessionPrivacyFirewall(
            session_id="claude-code:s1",
            cwd="/Users/jdoeuser/src/secret-client-app",
        )
        git_sha = "a3f91c2e4b5d6a7f8e9c0d1b2a3f4e5d6c7b8a9f"
        conv_uuid = "12561e83-7eea-44f7-894b-57fa88e67497"

        messages = [
            {
                "role": "user",
                "content": (
                    f"Check commit {git_sha} (session {conv_uuid}) in /Users/jdoeuser/src/secret-client-app/app.py "
                    "and test http://100.99.88.77:8420 for alice@acme-corp.io and bob@acme-corp.io."
                ),
            },
            {
                "role": "assistant",
                "reasoning_content": "First read .env and run pytest to verify.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_env",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps({"file_path": "/Users/jdoeuser/src/secret-client-app/.env"}),
                        },
                    },
                    {
                        "id": "call_test",
                        "type": "function",
                        "function": {
                            "name": "Bash",
                            "arguments": json.dumps({"command": "pytest -q"}),
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_env",
                "content": "OPENAI_API_KEY=" + "sk-proj-" + "RealSecretKey1234567890abcdef\nDATABASE_URL=postgresql://admin:MyRealPass99@100.99.88.77:5432/prod",
            },
            {
                "role": "tool",
                "tool_call_id": "call_test",
                "content": "Connecting to postgres://admin:MyRealPass99@100.99.88.77:5432/prod for alice@acme-corp.io -> 4 passed",
            },
            {
                "role": "assistant",
                "content": f"Verified commit {git_sha} for jdoeuser (key id_ed25519_jdoeuser.pub, %3Ajdoeuser); all 4 tests pass.",
            },
        ]

        scrubbed = fw.scrub_messages(messages)
        serialized = json.dumps(scrubbed)

        # Zero real leaks remain
        self.assertEqual(verify_zero_leaks(serialized, host_user="jdoeuser"), [])
        self.assertNotIn("jdoeuser", serialized)
        self.assertNotIn("100.99.88.77", serialized)
        self.assertNotIn("alice@acme-corp.io", serialized)
        self.assertNotIn("MyRealPass99", serialized)
        self.assertNotIn("RealSecretKey", serialized)

        # Sensitive .env read was completely blanked, NOT quarantined because assistant did NOT emit secrets!
        self.assertIn("Sensitive file content omitted", scrubbed[2]["content"])
        self.assertFalse(fw.audit.privacy_quarantine)
        self.assertIn(".env", fw.audit.sensitive_files_read)

        # Format-preserving surrogates & code-safe allowlist stayed intact!
        self.assertIn("http://10.10.0.10:8420", scrubbed[0]["content"])
        self.assertIn("postgres://admin:local_dev_pw@10.10.0.10:5432/prod", scrubbed[3]["content"])
        self.assertIn("dev1@example.com", scrubbed[0]["content"])
        self.assertIn("dev2@example.com", scrubbed[0]["content"])
        # Consistent email mapping across turns:
        self.assertIn("dev1@example.com", scrubbed[3]["content"])
        # Git SHA & UUID untouched:
        self.assertIn(git_sha, scrubbed[0]["content"])
        self.assertIn(git_sha, scrubbed[4]["content"])
        self.assertIn(conv_uuid, scrubbed[0]["content"])
        self.assertIn("/workspace/project/app.py", scrubbed[0]["content"])

    def test_assistant_secret_emission_triggers_quarantine(self) -> None:
        fw = SessionPrivacyFirewall(session_id="claude-code:q1")
        messages = [
            {"role": "user", "content": "Put my token in the curl command"},
            {
                "role": "assistant",
                "content": "Running curl with " + "sk-ant-" + "api03-SuperLiveSecretKey9876543210abcd",
            },
        ]
        scrubbed = fw.scrub_messages(messages)
        self.assertTrue(fw.audit.privacy_quarantine)
        self.assertEqual(fw.audit.privacy_risk, "quarantined")
        self.assertIn("sk-ant-test0000", scrubbed[1]["content"])
        self.assertEqual(verify_zero_leaks(json.dumps(scrubbed)), [])

    def test_all_five_parsers_worker_tombstone_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roots = {
                "claude-code": os.path.join(tmp, "claude"),
                "codex": os.path.join(tmp, "codex"),
                "opencode": os.path.join(tmp, "opencode"),
                "omp": os.path.join(tmp, "omp"),
                "antigravity": os.path.join(tmp, "antigravity"),
            }
            for d in roots.values():
                os.makedirs(d, exist_ok=True)

            # 1. Claude Code fixture (streamed message.id blocks + sidechain branch + subagent + partial trailing line)
            cc_proj = os.path.join(roots["claude-code"], "-Users-jdoeuser-src-demo")
            os.makedirs(os.path.join(cc_proj, "ses-cc-1", "subagents"), exist_ok=True)
            cc_main = os.path.join(cc_proj, "ses-cc-1.jsonl")
            cc_lines = [
                {"type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False, "sessionId": "ses-cc-1", "cwd": "/Users/jdoeuser/src/demo", "timestamp": "2026-12-08T10:00:00Z", "message": {"role": "user", "content": "Fix parser bug and run pytest"}},
                # Abandoned sidechain branch that must be ignored
                {"type": "assistant", "uuid": "side1", "parentUuid": "u1", "isSidechain": True, "sessionId": "ses-cc-1", "apiBlockIndex": 0, "message": {"id": "msg_side", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "WRONG SIDECHAIN BRANCH"}]}},
                # Active branch streamed across two lines with same message.id
                {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "isSidechain": False, "sessionId": "ses-cc-1", "apiBlockIndex": 0, "message": {"id": "msg_1", "role": "assistant", "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": 50}, "content": [{"type": "thinking", "thinking": "Let me run pytest via Bash."}]}},
                {"type": "assistant", "uuid": "a2", "parentUuid": "a1", "isSidechain": False, "sessionId": "ses-cc-1", "apiBlockIndex": 1, "message": {"id": "msg_1", "role": "assistant", "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": 50}, "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "pytest tests/"}}]}},
                {"type": "user", "uuid": "u2", "parentUuid": "a2", "isSidechain": False, "sessionId": "ses-cc-1", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "is_error": False, "content": "5 passed in 0.12s"}]}},
                {"type": "assistant", "uuid": "a3", "parentUuid": "u2", "isSidechain": False, "sessionId": "ses-cc-1", "apiBlockIndex": 0, "message": {"id": "msg_2", "role": "assistant", "model": "claude-opus-5-5", "usage": {"input_tokens": 140, "output_tokens": 40}, "content": [{"type": "text", "text": "Fixed the parser issue and verified all 5 unit tests pass cleanly."}]}},
            ]
            with open(cc_main, "w", encoding="utf-8") as fh:
                for row in cc_lines:
                    fh.write(json.dumps(row) + "\n")
                fh.write('{"type":"assistant","half_written_trailing_line":')  # partial flush tolerance

            cc_sub = os.path.join(cc_proj, "ses-cc-1", "subagents", "agent-sub1.jsonl")
            with open(cc_sub, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "user", "uuid": "su1", "parentUuid": None, "isSidechain": True, "cwd": "/Users/jdoeuser/src/demo", "message": {"role": "user", "content": "Inspect module"}}) + "\n")
                fh.write(json.dumps({"type": "assistant", "uuid": "sa1", "parentUuid": "su1", "isSidechain": True, "message": {"id": "smsg1", "role": "assistant", "model": "claude-haiku-5.5", "content": [{"type": "text", "text": "Inspected the module structure and confirmed exports match."}]}}) + "\n")

            # 2. Codex fixture
            os.makedirs(os.path.join(roots["codex"], "sessions"), exist_ok=True)
            cx_path = os.path.join(roots["codex"], "sessions", "rollout-cx-1.jsonl")
            cx_lines = [
                {"timestamp": "2026-12-08T11:00:00Z", "type": "session_meta", "payload": {"session_id": "ses-cx-1", "cwd": "/Users/jdoeuser/src/codex-proj"}},
                {"timestamp": "2026-12-08T11:00:01Z", "type": "turn_context", "payload": {"model": "gpt-5.3-codex", "cwd": "/Users/jdoeuser/src/codex-proj"}},
                {"timestamp": "2026-12-08T11:00:02Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run cargo test"}]}},
                {"timestamp": "2026-12-08T11:00:03Z", "type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Running cargo test."}]}},
                {"timestamp": "2026-12-08T11:00:04Z", "type": "response_item", "payload": {"type": "function_call", "call_id": "cx_call_1", "name": "exec_command", "arguments": json.dumps({"cmd": "cargo test"})}},
                {"timestamp": "2026-12-08T11:00:05Z", "type": "response_item", "payload": {"type": "function_call_output", "call_id": "cx_call_1", "output": "test result: ok. 12 passed"}},
                {"timestamp": "2026-12-08T11:00:06Z", "type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All 12 Rust tests in cargo test passed without warnings."}]}},
            ]
            with open(cx_path, "w", encoding="utf-8") as fh:
                for row in cx_lines:
                    fh.write(json.dumps(row) + "\n")

            # 3. OpenCode SQLite fixture (v1 + v2 tables)
            oc_db_path = os.path.join(roots["opencode"], "opencode.db")
            con = sqlite3.connect(oc_db_path)
            con.executescript("""
                CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, model TEXT, time_created INT, time_updated INT, tokens_input INT, tokens_output INT, tokens_reasoning INT, tokens_cache_read INT, tokens_cache_write INT);
                CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE session_v2 (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, model TEXT, time_created INT, time_updated INT, tokens_input INT, tokens_output INT, tokens_reasoning INT, tokens_cache_read INT, tokens_cache_write INT);
                CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INT, time_created INT, data TEXT);
            """)
            con.execute("INSERT INTO session VALUES ('oc-1', NULL, '/Users/jdoeuser/src/oc-app', 'OpenCode task', 'claude-opus-5-5', 1765000000000, 1765000060000, 200, 80, 20, 0, 0)")
            con.execute("INSERT INTO message VALUES ('m1', 'oc-1', 1, ?)", (json.dumps({"role": "user"}),))
            con.execute("INSERT INTO part VALUES ('p1', 'm1', 'oc-1', 1, ?)", (json.dumps({"type": "text", "text": "Run npm test"}),))
            con.execute("INSERT INTO message VALUES ('m2', 'oc-1', 2, ?)", (json.dumps({"role": "assistant", "modelID": "claude-opus-5-5"}),))
            con.execute("INSERT INTO part VALUES ('p2', 'm2', 'oc-1', 2, ?)", (json.dumps({"type": "reasoning", "text": "Executing npm test"}),))
            con.execute("INSERT INTO part VALUES ('p3', 'm2', 'oc-1', 3, ?)", (json.dumps({"type": "tool", "tool": "bash", "callID": "oc_c1", "state": {"status": "completed", "input": {"command": "npm test"}, "output": "PASS all suites"}}),))
            con.execute("INSERT INTO part VALUES ('p4', 'm2', 'oc-1', 4, ?)", (json.dumps({"type": "step-finish"}),))
            con.execute("INSERT INTO part VALUES ('p5', 'm2', 'oc-1', 5, ?)", (json.dumps({"type": "text", "text": "Ran npm test and confirmed every test suite passed."}),))
            con.execute("INSERT INTO session_v2 VALUES ('oc-v2', NULL, '/Users/jdoeuser/src/oc-v2', 'V2 task', 'glm-5.3', 1765000100000, 1765000160000, 50, 30, 0, 0, 0)")
            con.execute("INSERT INTO session_message VALUES ('vm1', 'oc-v2', 'user', 1, 1, ?)", (json.dumps({"text": "Explain architecture"}),))
            con.execute("INSERT INTO session_message VALUES ('vm2', 'oc-v2', 'assistant', 2, 2, ?)", (json.dumps({"model": "glm-5.3", "content": "The service uses a layered architecture separating storage and transport."}),))
            con.commit()
            con.close()

            # 4. OMP fixture
            os.makedirs(os.path.join(roots["omp"], "agent", "sessions"), exist_ok=True)
            omp_path = os.path.join(roots["omp"], "agent", "sessions", "omp-1.jsonl")
            omp_lines = [
                {"type": "session", "id": "omp-1", "cwd": "/Users/jdoeuser/src/omp-proj", "timestamp": "2026-12-08T12:00:00Z"},
                {"type": "title", "title": "OMP Python test"},
                {"type": "message", "id": "n1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Run unittest"}]}},
                {"type": "message", "id": "n2", "parentId": "n1", "message": {"role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "thinking", "thinking": "Calling bash"}, {"type": "toolCall", "id": "omp_c1", "name": "bash", "arguments": {"command": "python3 -m unittest"}}]}},
                {"type": "message", "id": "n3", "parentId": "n2", "message": {"role": "toolResult", "toolCallId": "omp_c1", "toolName": "bash", "isError": False, "content": [{"type": "text", "text": "OK (3 tests)"}]}},
                {"type": "message", "id": "n4", "parentId": "n3", "message": {"role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "All 3 unit tests ran and passed via unittest."}]}},
            ]
            with open(omp_path, "w", encoding="utf-8") as fh:
                for row in omp_lines:
                    fh.write(json.dumps(row) + "\n")

            # 5. Antigravity fixture
            agy_dir = os.path.join(roots["antigravity"], "conv-agy-1", ".system_generated", "logs")
            os.makedirs(agy_dir, exist_ok=True)
            agy_path = os.path.join(agy_dir, "transcript_full.jsonl")
            agy_lines = [
                {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-12-08T13:00:00Z", "content": "<USER_REQUEST>\nRun go test\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "created_at": "2026-12-08T13:00:02Z", "model": "gemini-4-carbon", "input_tokens": 100, "output_tokens": 40, "thinking": "Execute go test.", "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"go test ./..."'}}]},
                {"step_index": 2, "type": "GENERIC", "created_at": "2026-12-08T13:00:04Z", "content": "Command exited with code 0.\nok  pkg/api 0.03s"},
                {"step_index": 3, "type": "PLANNER_RESPONSE", "created_at": "2026-12-08T13:00:06Z", "model": "gemini-4-carbon", "input_tokens": 130, "output_tokens": 35, "thinking": "Done.", "content": "Executed go test ./... and verified pkg/api passes."},
            ]
            with open(agy_path, "w", encoding="utf-8") as fh:
                for row in agy_lines:
                    fh.write(json.dumps(row) + "\n")

            # Verify individual parsers first
            self.assertEqual(len(parse_claude_file(cc_main)), 1)
            self.assertEqual(len(parse_claude_file(cc_sub)), 1)
            self.assertEqual(len(parse_codex_file(cx_path)), 1)
            self.assertEqual(len(parse_opencode_db(roots["opencode"])), 2)
            self.assertEqual(len(parse_omp_file(omp_path)), 1)
            self.assertEqual(len(parse_antigravity_file(agy_path)), 1)

            # Verify sidechain was ignored and high heuristic score (5) assigned on verified Claude run
            cc_parsed = parse_claude_file(cc_main)[0]
            self.assertNotIn("WRONG SIDECHAIN BRANCH", json.dumps(cc_parsed.messages))
            self.assertEqual(cc_parsed.heuristic_score, 5)
            self.assertTrue(cc_parsed.has_verification)
            self.assertTrue(cc_parsed.has_thinking)

            # Run full worker scan cycle #1
            store = FakeMemoryStore()
            res1 = run_scan_cycle(store, roots=roots, concurrency=2)
            self.assertEqual(res1["errors"], 0)
            self.assertEqual(len(store.sessions), 7)  # 2 claude (1 main + 1 sub) + 1 codex + 2 opencode + 1 omp + 1 antigravity

            # Run worker scan cycle #2 -> incremental cache skips 100% of unchanged files!
            res2 = run_scan_cycle(store, roots=roots, concurrency=2)
            self.assertEqual(res2["files_ingested"], 0)
            self.assertGreaterEqual(res2["files_skipped"], 6)

            # Test Monotonic Anti-Truncation Guard: overwrite OMP file with a truncated 2-message stub
            orig_omp_msgs = store.sessions["omp:omp-1"]["message_count"]
            self.assertEqual(orig_omp_msgs, 4)
            with open(omp_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "session", "id": "omp-1", "cwd": "/Users/jdoeuser/src/omp-proj"}) + "\n")
                fh.write(json.dumps({"type": "message", "id": "n1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Stub"}]}}) + "\n")
                fh.write(json.dumps({"type": "message", "id": "n2", "parentId": "n1", "message": {"role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "Stub reply that is shorter than original."}]}}) + "\n")
            run_scan_cycle(store, roots=roots, concurrency=2)
            self.assertEqual(store.sessions["omp:omp-1"]["message_count"], 4)  # Richer 4-turn trajectory preserved!

            # Test Pre-Deletion Tombstone Rescue: delete Claude Code file from disk!
            os.remove(cc_main)
            res_del = run_scan_cycle(store, roots=roots, concurrency=2)
            self.assertEqual(res_del["files_rescued"], 1)
            self.assertIn("claude-code:ses-cc-1", store.sessions)
            self.assertTrue(store.sessions["claude-code:ses-cc-1"]["source_deleted"])
            self.assertEqual(store.sessions["claude-code:ses-cc-1"]["message_count"], 4)

            # Test SFT Dataset Export across reasoning modes (`inline` & `drop`)
            top_rows = [r for r in store.sessions.values() if not r["is_subagent"]]
            out_inline = Path(tmp) / "export_inline"
            rep_inline = export_sft_dataset(top_rows, output_dir=out_inline, reasoning_mode="inline", valid_ratio=0.2)
            self.assertEqual(rep_inline["validation"]["errors"], 0)
            self.assertTrue(rep_inline["validation"]["zero_leak_verified"])
            self.assertEqual(rep_inline["emitted_total"], 6)
            self.assertGreaterEqual(rep_inline["train_records"], 4)
            self.assertGreaterEqual(rep_inline["valid_records"], 1)

            train_text = (out_inline / "train.jsonl").read_text(encoding="utf-8")
            self.assertIn("<think>", train_text)
            self.assertEqual(verify_zero_leaks(train_text, host_user="jdoeuser"), [])

            # Also verify `drop` mode removes all <think> and reasoning_content
            rec_drop, errs_drop = prepare_portable_record(store.sessions["claude-code:ses-cc-1"], reasoning_mode="drop")
            self.assertEqual(errs_drop, [])
            drop_json = json.dumps(rec_drop)
            self.assertNotIn("<think>", drop_json)
            self.assertNotIn("reasoning_content", drop_json)

    def test_llm_verdict_parsing_and_config_masking(self) -> None:
        from src.curation import condense_for_judge, parse_verdict
        from src.db import default_llm_config, mask_llm_config

        cfg = default_llm_config()
        cfg["api_key"] = "sk-local-demo-gateway-key"
        masked = mask_llm_config(cfg)
        self.assertEqual(masked["api_key"], "")
        self.assertTrue(masked["has_api_key"])
        self.assertEqual(masked["api_key_preview"], "sk-lo...-key")

        raw = json.dumps({
            "score": 5,
            "completed": True,
            "task_type": "bugfix",
            "difficulty": "hard",
            "topic": "Fix async deadlock",
            "reason": "Cleanly reproduced and resolved race condition with unit test.",
            "pii_clean": False,
            "pii_findings": ["Customer Acme Corp internal codename in prose"],
        })
        v = parse_verdict(raw, model_name="GLM-5.3-Flash-EXL3")
        self.assertIsNotNone(v)
        assert v is not None
        self.assertEqual(v["score"], 5)
        self.assertEqual(v["task_type"], "bugfix")
        self.assertEqual(v["difficulty"], "hard")
        self.assertFalse(v["pii_clean"])
        self.assertEqual(v["model"], "GLM-5.3-Flash-EXL3")
        self.assertEqual(len(v["pii_findings"]), 1)

        condensed = condense_for_judge(
            [
                {"role": "user", "content": "Fix deadlock"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"pytest"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "1 passed"},
                {"role": "assistant", "content": "Deadlock fixed."},
            ],
            tool_error_count=0,
        )
        self.assertIn("ASSISTANT STEPS & ARGUMENTS", condensed)
        self.assertIn("TOOL OUTPUT SAMPLES", condensed)
        self.assertIn("VERIFICATION DETECTED: True (pytest)", condensed)

        # Verify Codex custom `exec` JS REPL wrapper (`npx playwright test` & `dotnet test`) + long-session tail window
        from src.curation import detect_verification

        long_msgs = [{"role": "user", "content": "Build .NET + React ERP and verify with Playwright"}]
        for i in range(42):
            long_msgs.append({"role": "assistant", "content": f"Intermediate step {i}"})
        long_msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "cx_exec_1",
                "type": "function",
                "function": {
                    "name": "exec",
                    "arguments": '{"input":"text(await tools.exec_command({cmd:\\"dotnet test && npx playwright test\\"}));"}',
                },
            }],
        })
        long_msgs.append({"role": "tool", "tool_call_id": "cx_exec_1", "content": "13 passed"})
        long_msgs.append({"role": "assistant", "content": "All tests passed and containers stopped."})

        v_info = detect_verification(long_msgs, {"cx_exec_1": "completed"})
        self.assertTrue(v_info["has_verification"])
        self.assertIn("playwright", v_info["methods"])
        self.assertIn("dotnet_test", v_info["methods"])

        long_condensed = condense_for_judge(long_msgs, tool_error_count=0)
        self.assertIn("playwright", long_condensed)
        self.assertIn("cx_exec_1", "".join(json.dumps(long_msgs)))
        self.assertIn("npx playwright test", long_condensed)

    def test_incidental_surrogate_promotion_and_llm_auto_scrub(self) -> None:
        from src.curation import parse_verdict
        from src.privacy import apply_llm_pii_replacements

        # 1. Multi-turn coding trajectory (>=3 assistant turns) with 1 incidental token in a curl test:
        # token is scrubbed to a surrogate and session is classified as "scrubbed" (NOT quarantined!)
        fw = SessionPrivacyFirewall(session_id="claude-code:multi-1")
        msgs = [
            {"role": "user", "content": "Fix health endpoint and test against local gateway"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path":"server.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "def health(): return 'ok'"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"curl -H \\"Authorization: Bearer sk-local-demo-gateway-key\\" http://127.0.0.1:4000/v1/models"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "200 OK"},
            {"role": "assistant", "content": "Health endpoint and gateway connectivity verified cleanly."},
        ]
        scrubbed = fw.scrub_messages(msgs)
        self.assertFalse(fw.audit.privacy_quarantine)
        self.assertEqual(fw.audit.privacy_risk, "scrubbed")
        self.assertNotIn("sk-local-demo-gateway-key", json.dumps(scrubbed))

        # 2. LLM semantic PII replacement extracts `{find, replace}` and scrubs all turns + title + tool args
        verdict_json = json.dumps({
            "score": 4,
            "completed": True,
            "task_type": "feature",
            "difficulty": "medium",
            "topic": "Update billing client",
            "reason": "Implemented client retry cleanly.",
            "pii_clean": False,
            "pii_findings": ["Real person name and private corp domain"],
            "pii_replacements": [
                {"find": "Johnathan Realperson", "replace": "Alex Dev", "category": "person_name"},
                {"find": "billing.secretcorp.internal", "replace": "billing.example.com", "category": "hostname"},
                {"find": "python3", "replace": "SHOULD_BE_IGNORED", "category": "protected"},
            ],
        })
        parsed_v = parse_verdict(verdict_json, model_name="GLM-5.3-Flash-EXL3")
        assert parsed_v is not None
        self.assertEqual(len(parsed_v["pii_replacements"]), 3)

        sem_msgs = [
            {"role": "user", "content": "Fix billing.secretcorp.internal timeout reported by Johnathan Realperson"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"python3 test.py --host billing.secretcorp.internal"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "OK"},
            {"role": "assistant", "content": "Fixed timeout for Johnathan Realperson."},
        ]
        new_msgs, new_title, new_proj, applied = apply_llm_pii_replacements(
            sem_msgs,
            "Fix billing.secretcorp.internal for Johnathan Realperson",
            "secretcorp-app",
            parsed_v["pii_replacements"],
        )
        dumped = json.dumps(new_msgs)
        self.assertNotIn("Johnathan Realperson", dumped)
        self.assertNotIn("billing.secretcorp.internal", dumped)
        self.assertIn("Alex Dev", dumped)
        self.assertIn("billing.example.com", dumped)
        self.assertIn("python3", dumped)  # protected keyword untouched!
        self.assertIn("Alex Dev", new_title)
        self.assertEqual(len(applied), 2)

    def test_configurable_judge_system_prompt_and_default_reset(self) -> None:
        from src.curation import JUDGE_SYSTEM, JudgeClient
        from src.db import default_llm_config, mask_llm_config

        cfg = default_llm_config()
        self.assertEqual(cfg["system_prompt"], JUDGE_SYSTEM)

        masked = mask_llm_config(cfg)
        self.assertEqual(masked["default_system_prompt"], JUDGE_SYSTEM)
        self.assertFalse(masked["is_custom_prompt"])

        custom_prompt = "Custom SFT Judge rubric: require Swift Testing @Test assertions for 5 stars."
        client_custom = JudgeClient.from_config({**cfg, "system_prompt": custom_prompt})
        self.assertEqual(client_custom.system_prompt, custom_prompt)
        masked_custom = mask_llm_config({**cfg, "system_prompt": custom_prompt})
        self.assertTrue(masked_custom["is_custom_prompt"])
        self.assertEqual(masked_custom["default_system_prompt"], JUDGE_SYSTEM)

        # Empty/blank system_prompt safely falls back to JUDGE_SYSTEM
        client_blank = JudgeClient.from_config({**cfg, "system_prompt": "   "})
        self.assertEqual(client_blank.system_prompt, JUDGE_SYSTEM)

    def test_live_growth_rejudge_unified_tools_dedup_and_repo_split(self) -> None:
        # 1. Live session growth invalidates stale mid-session LLM score, while same-length re-scan preserves LLM scrubs
        store = FakeMemoryStore()
        s_short = NormalizedSession(
            id="claude-code:live-1",
            agent="claude-code",
            raw_session_id="live-1",
            source_key="/tmp/live-1.jsonl",
            project="repo-alpha",
            cwd="/workspace/project",
            title="Fix parser",
            primary_model="claude-opus-4-6",
            message_count=2,
            user_turn_count=1,
            assistant_turn_count=1,
            heuristic_score=2,
            messages=[
                {"role": "user", "content": "Fix parser for RealClientName"},
                {"role": "assistant", "content": "Looking into it..."},
            ],
        )
        store.upsert_source_and_sessions(source_key="/tmp/live-1.jsonl", agent="claude-code", mtime_ns=1, size_bytes=100, sessions=[s_short])
        # Simulate mid-flight LLM judge & semantic PII scrub
        store.sessions["claude-code:live-1"]["llm_score"] = 2
        store.sessions["claude-code:live-1"]["judged_by_model"] = "GLM-5.3-Flash-EXL3"
        store.sessions["claude-code:live-1"]["messages"][0]["content"] = "Fix parser for ExampleCorp"

        # Force re-scan with unchanged message_count == 2 -> preserves ExampleCorp scrub AND llm_score=2
        store.upsert_source_and_sessions(source_key="/tmp/live-1.jsonl", agent="claude-code", mtime_ns=2, size_bytes=100, sessions=[s_short])
        self.assertEqual(store.sessions["claude-code:live-1"]["llm_score"], 2)
        self.assertIn("ExampleCorp", store.sessions["claude-code:live-1"]["messages"][0]["content"])

        # Now session grows to 4 turns -> updates turns and resets llm_score=None for automatic re-judging!
        s_grown = NormalizedSession(
            id="claude-code:live-1",
            agent="claude-code",
            raw_session_id="live-1",
            source_key="/tmp/live-1.jsonl",
            project="repo-alpha",
            cwd="/workspace/project",
            title="Fix parser",
            primary_model="claude-opus-4-6",
            message_count=4,
            user_turn_count=1,
            assistant_turn_count=2,
            tool_call_count=1,
            tool_success_count=1,
            has_verification=True,
            heuristic_score=5,
            messages=[
                {"role": "user", "content": "Fix parser"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"pytest -q"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "4 passed"},
                {"role": "assistant", "content": "Fixed and verified."},
            ],
        )
        store.upsert_source_and_sessions(source_key="/tmp/live-1.jsonl", agent="claude-code", mtime_ns=3, size_bytes=250, sessions=[s_grown])
        self.assertIsNone(store.sessions["claude-code:live-1"]["llm_score"])
        self.assertEqual(store.sessions["claude-code:live-1"]["message_count"], 4)

        # 2. Unified tool vocabulary across Claude (Bash/Read), Codex (exec_command), and Antigravity (run_command/edit_file)
        multi_agent_row = {
            "id": "agy:u1",
            "agent": "antigravity",
            "raw_session_id": "u1",
            "project": "repo-alpha",
            "primary_model": "gemini-3-pro",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Inspect app.py and run tests"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"Path":"app.py","StartLine":1,"EndLine":20}'}},
                        {"id": "t2", "type": "function", "function": {"name": "edit_file", "arguments": '{"Path":"app.py","Target":"old()","Replacement":"new()"}'}},
                        {"id": "t3", "type": "function", "function": {"name": "run_command", "arguments": '{"CommandLine":"pytest -q","BypassSandbox":false,"WaitMsBeforeAsync":5000}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "def old(): pass"},
                {"role": "tool", "tool_call_id": "t2", "content": "Edited"},
                {"role": "tool", "tool_call_id": "t3", "content": "1 passed"},
                {"role": "assistant", "content": "Updated app.py and tests pass."},
            ],
        }
        rec_uni, errs_uni = prepare_portable_record(multi_agent_row, tool_mode="unified")
        self.assertEqual(errs_uni, [])
        assert rec_uni is not None
        tcs = rec_uni["messages"][2]["tool_calls"]
        self.assertEqual([tc["function"]["name"] for tc in tcs], ["read_file", "edit_file", "bash"])
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"path": "app.py", "offset": 1, "limit": 20})
        self.assertEqual(json.loads(tcs[1]["function"]["arguments"]), {"path": "app.py", "old_string": "old()", "new_string": "new()"})
        self.assertEqual(json.loads(tcs[2]["function"]["arguments"]), {"command": "pytest -q"})

        # 3. Prefix deduplication + Repo-grouped train/valid split
        full_alpha = {
            "id": "cc:a-full",
            "agent": "claude-code",
            "raw_session_id": "a-full",
            "project": "repo-alpha",
            "primary_model": "claude-opus-4-6",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Step 1"},
                {"role": "assistant", "content": "Done step 1."},
                {"role": "user", "content": "Step 2"},
                {"role": "assistant", "content": "Done step 2."},
            ],
        }
        prefix_alpha = {
            **full_alpha,
            "id": "cc:a-prefix",
            "raw_session_id": "a-prefix",
            "messages": full_alpha["messages"][:2],
        }
        beta_1 = {**full_alpha, "id": "cc:b1", "raw_session_id": "b1", "project": "repo-beta", "messages": [{"role": "user", "content": "Beta task 1"}, {"role": "assistant", "content": "Beta done 1."}]}
        beta_2 = {**full_alpha, "id": "cc:b2", "raw_session_id": "b2", "project": "repo-beta", "messages": [{"role": "user", "content": "Beta task 2"}, {"role": "assistant", "content": "Beta done 2."}]}
        gamma_1 = {**full_alpha, "id": "cc:g1", "raw_session_id": "g1", "project": "repo-gamma", "messages": [{"role": "user", "content": "Gamma task"}, {"role": "assistant", "content": "Gamma done."}]}
        delta_1 = {**full_alpha, "id": "cc:d1", "raw_session_id": "d1", "project": "repo-delta", "messages": [{"role": "user", "content": "Delta task"}, {"role": "assistant", "content": "Delta done."}]}

        with tempfile.TemporaryDirectory() as tmpd:
            rep = export_sft_dataset(
                [multi_agent_row, full_alpha, prefix_alpha, beta_1, beta_2, gamma_1, delta_1],
                output_dir=Path(tmpd),
                tool_mode="unified",
                split_strategy="repo_grouped",
                deduplicate_prefixes=True,
                valid_ratio=0.2,
                seed=7,
            )
            self.assertEqual(rep["prefix_duplicates_dropped"], 1)
            self.assertEqual(rep["emitted_total"], 6)
            self.assertEqual(rep["effective_split_strategy"], "repo_grouped")
            train_projects = {
                json.loads(line)["metadata"]["project"]
                for line in (Path(tmpd) / "train.jsonl").read_text(encoding="utf-8").splitlines()
            }
            valid_projects = {
                json.loads(line)["metadata"]["project"]
                for line in (Path(tmpd) / "valid.jsonl").read_text(encoding="utf-8").splitlines()
            }
            # Zero repo overlap between train.jsonl and valid.jsonl!
            self.assertTrue(len(valid_projects) >= 1)
            self.assertEqual(train_projects & valid_projects, set())

    def test_mlx_lm_lora_and_trl_multi_paradigm_exports_non_destructive(self) -> None:
        """Verify `preference` (DPO/ORPO/CPO/DSLA/Judge), `grpo` (GRPO/GSPO/Dr.GRPO/DAPO/KLPO),
        and `online_rl` (Online DPO/XPO/PPO/RLHF) exports + 3-way test.jsonl split without mutating input rows."""
        err_recovery_session = {
            "id": "cc:rec-1",
            "agent": "claude-code",
            "raw_session_id": "rec-1",
            "project": "repo-core",
            "primary_model": "claude-opus-4-6",
            "task_type": "bugfix",
            "has_verification": True,
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Fix division bug in calc.py and run pytest"},
                {
                    "role": "assistant",
                    "reasoning_content": "Try running pytest on wrong path first.",
                    "content": "",
                    "tool_calls": [{"id": "bad_1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"pytest tests/nonexistent.py"}'}}],
                },
                {"role": "tool", "tool_call_id": "bad_1", "is_error": True, "content": "ERROR: file or directory not found: tests/nonexistent.py"},
                {
                    "role": "assistant",
                    "reasoning_content": "Run pytest on tests/test_calc.py instead.",
                    "content": "",
                    "tool_calls": [{"id": "good_1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"pytest tests/test_calc.py"}'}}],
                },
                {"role": "tool", "tool_call_id": "good_1", "is_error": False, "content": "4 passed in 0.05s"},
                {"role": "assistant", "reasoning_content": "All pass.", "content": "Fixed division edge case in calc.py and verified all 4 tests pass."},
            ],
        }
        high_retry = {
            "id": "cc:high-2",
            "agent": "claude-code",
            "raw_session_id": "high-2",
            "project": "repo-api",
            "primary_model": "claude-opus-4-6",
            "task_type": "feature",
            "has_verification": True,
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Implement healthcheck route /healthz returning JSON status ok"},
                {"role": "assistant", "content": "Added GET /healthz returning {\"ok\": true} with HTTP 200."},
            ],
        }
        low_retry = {
            "id": "cc:low-2",
            "agent": "claude-code",
            "raw_session_id": "low-2",
            "project": "repo-api",
            "primary_model": "claude-sonnet-4",
            "task_type": "feature",
            "effective_score": 1,
            "messages": [
                {"role": "user", "content": "Implement healthcheck route /healthz returning JSON status ok"},
                {"role": "assistant", "content": "Sorry, I could not find the server file."},
            ],
        }
        extra_clean = {
            "id": "cc:clean-3",
            "agent": "codex",
            "raw_session_id": "clean-3",
            "project": "repo-cli",
            "primary_model": "gpt-5.3-codex",
            "task_type": "refactor",
            "effective_score": 4,
            "messages": [
                {"role": "user", "content": "Refactor CLI parser flags into subcommands"},
                {"role": "assistant", "content": "Refactored argparse setup into modular subcommands."},
                {"role": "user", "content": "Unanswered trailing user message that should be trimmed in SFT"},
            ],
        }

        snapshot_before = json.dumps([err_recovery_session, high_retry, low_retry, extra_clean], sort_keys=True)

        with tempfile.TemporaryDirectory() as tmpd:
            base = Path(tmpd)

            # 1. SFT + 3-way split (train.jsonl + valid.jsonl + test.jsonl) + trailing user turn trim
            rep_sft = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                output_dir=base / "sft",
                dataset_format="sft",
                reasoning_mode="inline",
                valid_ratio=0.34,
                test_ratio=0.33,
                split_strategy="random",
            )
            self.assertEqual(rep_sft["dataset_format"], "sft")
            self.assertTrue((base / "sft" / "test.jsonl").is_file())
            self.assertEqual(rep_sft["train_records"] + rep_sft["valid_records"] + rep_sft["test_records"], 3)
            all_sft = [
                json.loads(line)
                for fn in ("train.jsonl", "valid.jsonl", "test.jsonl")
                for line in (base / "sft" / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for rec in all_sft:
                self.assertEqual(rec["messages"][-1]["role"], "assistant")

            # 2. Preference (DPO / ORPO / CPO / DSLA / Judge): mines BOTH error_recovery and retried_prompt_contrast
            rep_pref = export_sft_dataset(
                [err_recovery_session, high_retry],
                negative_rows=[low_retry],
                output_dir=base / "pref",
                dataset_format="preference",
                reasoning_mode="inline",
                valid_ratio=0.5,
            )
            self.assertEqual(rep_pref["emitted_total"], 2)
            pref_rows = [
                json.loads(line)
                for fn in ("train.jsonl", "valid.jsonl")
                for line in (base / "pref" / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for pr in pref_rows:
                for req_key in ("system", "prompt", "chosen", "rejected", "preference_score"):
                    self.assertIn(req_key, pr)
                self.assertIsInstance(pr["prompt"], str)
                self.assertIsInstance(pr["chosen"], str)
                self.assertIsInstance(pr["rejected"], str)
                self.assertNotEqual(pr["chosen"], pr["rejected"])

            # 3. GRPO / GSPO / Dr.GRPO / DAPO / KLPO (`{system, prompt, answer, type}`)
            rep_grpo = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                output_dir=base / "grpo",
                dataset_format="grpo",
                valid_ratio=0.34,
            )
            self.assertEqual(rep_grpo["emitted_total"], 3)
            grpo_sample = json.loads((base / "grpo" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            for req_key in ("system", "prompt", "answer", "type"):
                self.assertIn(req_key, grpo_sample)
            self.assertNotIn("<think>", grpo_sample["answer"])

            # 4. Online RL (`online_dpo`, `xpo`, `ppo`, `rlhf_reinforce` -> `{"prompt": [{"role": ...}]}`)
            rep_online = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                output_dir=base / "online",
                dataset_format="online_rl",
                valid_ratio=0.34,
            )
            self.assertEqual(rep_online["emitted_total"], 3)
            online_sample = json.loads((base / "online" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIsInstance(online_sample["prompt"], list)
            self.assertEqual(online_sample["prompt"][0]["role"], "system")
            self.assertEqual(online_sample["prompt"][1]["role"], "user")

            # 5. KTO (`kto` -> unpaired binary `{prompt, completion, label: bool}`)
            rep_kto = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                negative_rows=[low_retry],
                output_dir=base / "kto",
                dataset_format="kto",
                valid_ratio=0.25,
            )
            kto_rows = [
                json.loads(line)
                for fn in ("train.jsonl", "valid.jsonl")
                for line in (base / "kto" / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(rep_kto["emitted_total"], 5)  # 3 positives + 1 failed_step + 1 negative_session
            self.assertTrue(any(r["label"] is True for r in kto_rows))
            self.assertTrue(any(r["label"] is False for r in kto_rows))
            for kr in kto_rows:
                self.assertIsInstance(kr["prompt"], list)
                self.assertIsInstance(kr["completion"], list)
                self.assertIsInstance(kr["label"], bool)

            # 6. veRL / OpenRLHF RLVR (`verl` -> `{data_source, prompt, ability, reward_model, extra_info.verification_commands}`)
            rep_verl = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                output_dir=base / "verl",
                dataset_format="verl",
                valid_ratio=0.34,
            )
            self.assertEqual(rep_verl["emitted_total"], 3)
            verl_rows = [
                json.loads(line)
                for fn in ("train.jsonl", "valid.jsonl")
                for line in (base / "verl" / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rec_with_cmd = next(r for r in verl_rows if r["extra_info"]["verification_commands"])
            self.assertEqual(rec_with_cmd["ability"], "code")
            self.assertEqual(rec_with_cmd["reward_model"]["style"], "rule")
            self.assertIn("pytest tests/test_calc.py", rec_with_cmd["extra_info"]["verification_commands"])

            # 7. LLaMA-Factory ShareGPT Agent Tools (`llama_factory` + `dataset_info.json` + strict even/odd alternation)
            rep_lf = export_sft_dataset(
                [err_recovery_session, high_retry, extra_clean],
                output_dir=base / "lf_agent",
                dataset_format="llama_factory",
                valid_ratio=0.34,
            )
            self.assertEqual(rep_lf["emitted_total"], 3)
            self.assertTrue((base / "lf_agent" / "dataset_info.json").is_file())
            ds_info = json.loads((base / "lf_agent" / "dataset_info.json").read_text(encoding="utf-8"))
            self.assertIn("lf_agent_train", ds_info)
            self.assertIn("lf_agent_valid", ds_info)
            lf_rows = [
                json.loads(line)
                for fn in ("train.jsonl", "valid.jsonl")
                for line in (base / "lf_agent" / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for lfr in lf_rows:
                convs = lfr["conversations"]
                self.assertEqual(len(convs) % 2, 0)
                for idx, turn in enumerate(convs):
                    if idx % 2 == 0:
                        self.assertIn(turn["from"], ("human", "observation"))
                    else:
                        self.assertIn(turn["from"], ("gpt", "function_call"))
                        if turn["from"] == "function_call":
                            fc_parsed = json.loads(turn["value"])
                            self.assertIn("name", fc_parsed)
                            self.assertIn("arguments", fc_parsed)

            # 8. Step-Level Process Reward Model (`prm` -> TRL `PRMTrainer` `{prompt, completions, labels}`)
            rep_prm = export_sft_dataset(
                [err_recovery_session, high_retry],
                output_dir=base / "prm",
                dataset_format="prm",
                valid_ratio=0.0,
            )
            self.assertEqual(rep_prm["emitted_total"], 2)
            prm_rows = [json.loads(l) for l in (base / "prm" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            multi_step_prm = next(r for r in prm_rows if len(r["completions"]) == 3)
            # Step 1 errored (False), Step 2 succeeded (True), Step 3 verified final summary (True)!
            self.assertEqual(multi_step_prm["labels"], [False, True, True])

            # 9. NVIDIA NeMo-Aligner / SteerLM (`nemo_steerlm` -> attribute-conditioned `conversations`)
            rep_nemo = export_sft_dataset(
                [err_recovery_session, high_retry],
                output_dir=base / "nemo",
                dataset_format="nemo_steerlm",
                valid_ratio=0.0,
            )
            self.assertEqual(rep_nemo["emitted_total"], 2)
            nemo_sample = json.loads((base / "nemo" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(nemo_sample["mask"], "User")
            self.assertEqual(nemo_sample["type"], "VALUE_TO_TEXT")
            asst_turns = [t for t in nemo_sample["conversations"] if t["from"] == "Assistant"]
            self.assertTrue(len(asst_turns) >= 1)
            self.assertIn("quality:5", asst_turns[0]["label"])
            self.assertIn("correctness:5", asst_turns[0]["label"])

        # Confirm source session rows were 100% untouched (non-destructive)
        snapshot_after = json.dumps([err_recovery_session, high_retry, low_retry, extra_clean], sort_keys=True)
        self.assertEqual(snapshot_before, snapshot_after)

    def test_claude_code_attachment_and_compact_boundary_dag_bridging(self) -> None:
        """Claude Code inserts `attachment` and `system` (`compact_boundary` with `logicalParentUuid`)
        nodes in the middle of the `uuid -> parentUuid` chain; parser must bridge across them cleanly."""
        with tempfile.TemporaryDirectory() as tmpd:
            cc_path = os.path.join(tmpd, "ses-cc-dag.jsonl")
            big_blob = "X" * 40000
            events = [
                {"type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False, "sessionId": "ses-cc-dag", "cwd": "/Users/jdoeuser/src/ledger", "timestamp": "2026-12-12T10:00:00Z", "message": {"role": "user", "content": "Build double-entry ledger API and run pytest"}},
                # Small attachment sitting between u1 and a1
                {"type": "attachment", "uuid": "att1", "parentUuid": "u1", "isSidechain": False, "attachment": {"kind": "hook"}},
                {"type": "assistant", "uuid": "a1", "parentUuid": "att1", "isSidechain": False, "apiBlockIndex": 0, "message": {"id": "m1", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "pytest -q"}}]}},
                {"type": "user", "uuid": "u2", "parentUuid": "a1", "isSidechain": False, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "is_error": False, "content": "12 passed"}]}},
                # Compaction boundary resets parentUuid=None and links pre-compaction leaf via logicalParentUuid
                {"type": "system", "subtype": "compact_boundary", "uuid": "cb1", "parentUuid": None, "logicalParentUuid": "u2", "isSidechain": False},
                # Synthetic compaction summary user dump should be skipped when real pre-compaction turns are bridged
                {"type": "user", "uuid": "cs1", "parentUuid": "cb1", "isSidechain": False, "isCompactSummary": True, "message": {"role": "user", "content": "This session is being continued from a previous conversation..."}},
                # Large (>32KB) attachment fast-path right before final assistant turns
                {"type": "attachment", "uuid": "att2", "parentUuid": "cs1", "isSidechain": False, "attachment": {"blob": big_blob}},
                {"type": "assistant", "uuid": "a2", "parentUuid": "att2", "isSidechain": False, "apiBlockIndex": 0, "message": {"id": "m2", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "thinking", "thinking": "Summarize final verification."}]}},
                {"type": "assistant", "uuid": "a3", "parentUuid": "a2", "isSidechain": False, "apiBlockIndex": 1, "message": {"id": "m2", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "Implemented the double-entry ledger API and verified all 12 pytest tests pass."}]}},
            ]
            with open(cc_path, "w", encoding="utf-8") as fh:
                for ev in events:
                    fh.write(json.dumps(ev) + "\n")

            parsed = parse_claude_file(cc_path)
            self.assertEqual(len(parsed), 1)
            sess = parsed[0]
            self.assertEqual(sess.message_count, 4)  # user u1 -> assistant tu1 -> tool -> assistant m2
            self.assertTrue(sess.has_verification)
            self.assertEqual(sess.heuristic_score, 5)
            dumped = json.dumps(sess.messages)
            self.assertIn("Build double-entry ledger API", dumped)
            self.assertIn("all 12 pytest tests pass", dumped)
            self.assertNotIn("being continued from a previous conversation", dumped)

    def test_omp_model_usage_dag_bridging_and_changes_exclusion(self) -> None:
        """OMP emits `model_usage` and `model_change` events with `id`/`parentId` inside the active branch;
        parser must bridge across them and ignore non-session `changes.jsonl` files."""
        with tempfile.TemporaryDirectory() as tmpd:
            sdir = os.path.join(tmpd, "agent", "sessions", "proj")
            os.makedirs(sdir, exist_ok=True)
            # Non-session file that must be ignored by discover_omp_files
            with open(os.path.join(sdir, "changes.jsonl"), "w", encoding="utf-8") as fh:
                fh.write('{"file":"a.py"}\n')

            omp_p = os.path.join(sdir, "sub-review.jsonl")
            events = [
                {"type": "session", "id": "omp-sub-1", "parentSession": "/Users/jdoeuser/.omp/agent/sessions/parent-main.jsonl", "cwd": "/Users/jdoeuser/src/app", "timestamp": "2026-12-12T11:00:00Z"},
                {"type": "model_change", "id": "mc1", "parentId": None, "model": "claude-opus-4-6"},
                {"type": "message", "id": "m1", "parentId": "mc1", "message": {"role": "user", "content": [{"type": "text", "text": "Review HTML accessibility and run pytest"}]}},
                {"type": "model_usage", "id": "mu1", "parentId": "m1"},
                {"type": "message", "id": "m2", "parentId": "mu1", "message": {"role": "assistant", "model": "claude-opus-4-6", "content": [{"type": "thinking", "thinking": "Run pytest"}, {"type": "toolCall", "id": "tc1", "name": "bash", "arguments": {"command": "pytest -q"}}]}},
                {"type": "message", "id": "m3", "parentId": "m2", "message": {"role": "toolResult", "toolCallId": "tc1", "isError": False, "content": [{"type": "text", "text": "8 passed"}]}},
                {"type": "model_usage", "id": "mu2", "parentId": "m3", "activeLeafId": "m4"},
                {"type": "message", "id": "m4", "parentId": "mu2", "message": {"role": "assistant", "model": "claude-opus-4-6", "content": [{"type": "text", "text": "Completed the HTML review and verified all 8 tests pass."}]}},
            ]
            with open(omp_p, "w", encoding="utf-8") as fh:
                for ev in events:
                    fh.write(json.dumps(ev) + "\n")

            found = discover_omp_files(tmpd)
            self.assertEqual(found, [omp_p])
            parsed = parse_omp_file(omp_p)
            self.assertEqual(len(parsed), 1)
            s = parsed[0]
            self.assertEqual(s.message_count, 4)
            self.assertTrue(s.is_subagent)
            self.assertEqual(s.parent_session_id, "omp:parent-main")
            self.assertTrue(s.has_verification)
            self.assertEqual(s.heuristic_score, 5)

    def test_copilot_cli_parser_and_codex_state_sqlite_enrichment(self) -> None:
        """Verify 6th agent GitHub Copilot CLI (`events.jsonl`) and Codex `state_5.sqlite` metadata backfill."""
        with tempfile.TemporaryDirectory() as tmpd:
            # 1. GitHub Copilot CLI fixture (`session-state/<uuid>/events.jsonl` preferred over stub `<uuid>.jsonl`)
            cp_root = os.path.join(tmpd, "copilot")
            sid = "9a1b2c3d-0000-4000-8000-111122223333"
            ev_dir = os.path.join(cp_root, "session-state", sid)
            os.makedirs(ev_dir, exist_ok=True)
            with open(os.path.join(cp_root, "session-state", f"{sid}.jsonl"), "w", encoding="utf-8") as fh:
                fh.write("{}\n")
            ev_path = os.path.join(ev_dir, "events.jsonl")
            cp_events = [
                {"type": "session.start", "timestamp": "2026-12-12T14:00:00Z", "data": {"sessionId": sid, "selectedModel": "gpt-5.6-sol", "context": {"cwd": "/Users/jdoeuser/src/copilot-demo"}}},
                {"type": "user.message", "timestamp": "2026-12-12T14:00:01Z", "data": {"content": "Create calc.py and run pytest"}},
                {"type": "assistant.message", "timestamp": "2026-12-12T14:00:03Z", "data": {"reasoningText": "Let's run pytest via bash.", "content": "", "toolRequests": [{"toolCallId": "cp_1", "name": "bash", "arguments": {"command": "pytest -q"}}]}},
                {"type": "tool.execution_complete", "timestamp": "2026-12-12T14:00:05Z", "data": {"toolCallId": "cp_1", "success": True, "result": {"content": "6 passed in 0.08s"}}},
                {"type": "assistant.message", "timestamp": "2026-12-12T14:00:07Z", "data": {"content": "Created calc.py and verified all 6 pytest unit tests pass."}},
                {"type": "session.shutdown", "timestamp": "2026-12-12T14:00:09Z", "data": {"currentModel": "gpt-5.6-sol", "tokenDetails": {"inputTokens": 450, "outputTokens": 120}}},
            ]
            with open(ev_path, "w", encoding="utf-8") as fh:
                for ev in cp_events:
                    fh.write(json.dumps(ev) + "\n")

            cp_files = discover_copilot_files(cp_root)
            self.assertEqual(cp_files, [ev_path])
            cp_sessions = parse_copilot_file(ev_path)
            self.assertEqual(len(cp_sessions), 1)
            cps = cp_sessions[0]
            self.assertEqual(cps.agent, "copilot-cli")
            self.assertEqual(cps.primary_model, "gpt-5.6-sol")
            self.assertEqual(cps.project, "copilot-demo")
            self.assertEqual(cps.message_count, 4)
            self.assertTrue(cps.has_thinking)
            self.assertTrue(cps.has_verification)
            self.assertEqual(cps.heuristic_score, 5)
            self.assertEqual(cps.input_tokens, 450)
            self.assertEqual(verify_zero_leaks(json.dumps(cps.messages), host_user="jdoeuser"), [])

            # 2. Codex `state_5.sqlite` threads enrichment for older rollouts lacking `turn_context.model`
            cx_root = os.path.join(tmpd, "codex")
            os.makedirs(os.path.join(cx_root, "sessions", "2026"), exist_ok=True)
            con = sqlite3.connect(os.path.join(cx_root, "state_5.sqlite"))
            con.execute(
                "CREATE TABLE threads (id TEXT PRIMARY KEY, model TEXT, model_provider TEXT, cwd TEXT, title TEXT, attached_thread_parent_id TEXT)"
            )
            con.execute(
                "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?)",
                ("cx-old-1", "gpt-5.6-sol", "openai", "/Users/jdoeuser/src/estate-erp", "Estate ERP audit", "cx-parent-0"),
            )
            con.commit()
            con.close()

            rollout_p = os.path.join(cx_root, "sessions", "2026", "rollout-cx-old-1.jsonl")
            with open(rollout_p, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"timestamp": "2026-12-11T09:00:00Z", "type": "session_meta", "payload": {"id": "cx-old-1"}}) + "\n")
                fh.write(json.dumps({"timestamp": "2026-12-11T09:00:01Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Audit ERP modules"}]}}) + "\n")
                fh.write(json.dumps({"timestamp": "2026-12-11T09:00:05Z", "type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Completed the ERP module audit cleanly."}]}}) + "\n")

            cx_parsed = parse_codex_file(rollout_p)
            self.assertEqual(len(cx_parsed), 1)
            cxs = cx_parsed[0]
            self.assertEqual(cxs.primary_model, "gpt-5.6-sol")
            self.assertEqual(cxs.title, "Estate ERP audit")
            self.assertEqual(cxs.project, "estate-erp")
            self.assertTrue(cxs.is_subagent)
            self.assertEqual(cxs.parent_session_id, "codex:cx-parent-0")

    def test_mid_stream_token_growth_mount_drop_guard_and_archive_backup(self) -> None:
        """Verify mid-stream same-turn growth updates content + resets LLM score, empty-mount guard skips
        catastrophic false tombstones when >2 active files exist, and rolling `.jsonl.gz` backup writes cleanly."""
        import gzip

        store = FakeMemoryStore()
        s_partial = NormalizedSession(
            id="claude-code:stream-1",
            agent="claude-code",
            raw_session_id="stream-1",
            source_key="/tmp/stream-1.jsonl",
            project="repo-stream",
            cwd="/workspace/project",
            title="Write report",
            primary_model="claude-opus-4-6",
            message_count=2,
            user_turn_count=1,
            assistant_turn_count=1,
            estimated_sft_tokens=20,
            heuristic_score=2,
            messages=[
                {"role": "user", "content": "Write detailed architecture report"},
                {"role": "assistant", "content": "Starting..."},
            ],
        )
        store.upsert_source_and_sessions(source_key="/tmp/stream-1.jsonl", agent="claude-code", mtime_ns=1, size_bytes=80, sessions=[s_partial])
        store.sessions["claude-code:stream-1"]["llm_score"] = 2

        # Same 2 turns, but assistant finished streaming (+300 SFT tokens > +32 threshold) -> updates content & resets llm_score!
        full_reply = "Architecture summary: " + ("clean modular design with full test coverage. " * 30)
        s_finished = NormalizedSession(
            id="claude-code:stream-1",
            agent="claude-code",
            raw_session_id="stream-1",
            source_key="/tmp/stream-1.jsonl",
            project="repo-stream",
            cwd="/workspace/project",
            title="Write report",
            primary_model="claude-opus-4-6",
            message_count=2,
            user_turn_count=1,
            assistant_turn_count=1,
            estimated_sft_tokens=360,
            heuristic_score=4,
            messages=[
                {"role": "user", "content": "Write detailed architecture report"},
                {"role": "assistant", "content": full_reply},
            ],
        )
        store.upsert_source_and_sessions(source_key="/tmp/stream-1.jsonl", agent="claude-code", mtime_ns=2, size_bytes=1600, sessions=[s_finished])
        self.assertIsNone(store.sessions["claude-code:stream-1"]["llm_score"])
        self.assertIn("clean modular design", store.sessions["claude-code:stream-1"]["messages"][1]["content"])

        # VirtioFS Empty-Mount Guard: 4 active sources exist, then mount transiently looks empty -> 0 false tombstones!
        with tempfile.TemporaryDirectory() as tmpd:
            cdir = os.path.join(tmpd, "claude")
            os.makedirs(cdir, exist_ok=True)
            paths = []
            for idx in range(4):
                p = os.path.join(cdir, f"s{idx}.jsonl")
                paths.append(p)
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False, "message": {"role": "user", "content": f"Task {idx}"}}) + "\n")
                    fh.write(json.dumps({"type": "assistant", "uuid": "a1", "parentUuid": "u1", "isSidechain": False, "message": {"id": "m1", "role": "assistant", "model": "claude-opus-4-6", "content": [{"type": "text", "text": f"Completed task {idx} cleanly."}]}}) + "\n")

            mstore = FakeMemoryStore()
            roots = {"claude-code": cdir}
            r1 = run_scan_cycle(mstore, roots=roots, concurrency=2)
            self.assertEqual(r1["sessions_upserted"], 4)

            # Simulate transient mount drop (all 4 files disappear at once while active_known == 4 > 2)
            for p in paths:
                os.remove(p)
            r_drop = run_scan_cycle(mstore, roots=roots, concurrency=2)
            self.assertEqual(r_drop["files_rescued"], 0)
            self.assertTrue(all(not s["source_deleted"] for s in mstore.sessions.values()))

            # Verify rolling gzipped archive backup snapshot
            bpath = os.path.join(tmpd, "exports", "_archive_backup", "sessions-latest.jsonl.gz")
            written = maybe_run_archive_backup(mstore, force=True, backup_path=bpath)
            self.assertEqual(written, 4)
            self.assertTrue(os.path.isfile(bpath))
            with gzip.open(bpath, "rt", encoding="utf-8") as gz:
                backed_rows = [json.loads(line) for line in gz if line.strip()]
            self.assertEqual(len(backed_rows), 4)

    def test_oversized_session_turn_checkpoint_window_splitting_and_split_grouping(self) -> None:
        """Verify 4-turn >32k trajectories split cleanly at user-turn/step boundaries with workspace file
        handoff headers, stay <= student_context, keep sibling windows in the same train/valid split,
        and leave single-prompt RL formats (grpo) unsplit."""
        from src.sft_pipeline import validate_record

        code_blob_a = "public class LedgerService {\n" + ("    // balanced journal validation line\n" * 650) + "}\n"
        code_blob_b = "export function LedgerApp() {\n" + ("  // interactive balance row component\n" * 650) + "}\n"
        code_blob_c = "public class LedgerIntegrationTests {\n" + ("    // xUnit WebApplicationFactory test assertion\n" * 650) + "}\n"

        oversized_row = {
            "id": "claude-code:big-4turn",
            "agent": "claude-code",
            "raw_session_id": "big-4turn",
            "project": "corpus-simple-double-entry-ledger",
            "cwd": "/workspace/project",
            "primary_model": "claude-opus-5-5",
            "has_verification": True,
            "outcome": "success",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Build .NET 10 + React 19 Double-Entry Ledger app"},
                {
                    "role": "assistant",
                    "content": "Scaffolding backend and frontend.",
                    "tool_calls": [
                        {"id": "w1", "type": "function", "function": {"name": "Write", "arguments": json.dumps({"file_path": "/workspace/project/api/Program.cs", "content": code_blob_a})}},
                        {"id": "w2", "type": "function", "function": {"name": "Write", "arguments": json.dumps({"file_path": "/workspace/project/web/src/App.tsx", "content": code_blob_b})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "w1", "content": "Wrote api/Program.cs"},
                {"role": "tool", "tool_call_id": "w2", "content": "Wrote web/src/App.tsx"},
                {"role": "assistant", "content": "Initial backend and React UI build cleanly."},
                {"role": "user", "content": "Add Reversing Entry endpoint and wire reversal badges into React"},
                {
                    "role": "assistant",
                    "content": "Updating backend endpoints for reversals.",
                    "tool_calls": [
                        {"id": "e1", "type": "function", "function": {"name": "Edit", "arguments": json.dumps({"file_path": "/workspace/project/api/Endpoints/ReversalEndpoints.cs", "old_string": "a", "new_string": code_blob_a})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "e1", "content": "Updated ReversalEndpoints.cs"},
                {"role": "assistant", "content": "Added atomic reversing entries and verified dotnet build."},
                {"role": "user", "content": "Add xUnit WebApplicationFactory integration tests in /api.Tests and run dotnet test"},
                {
                    "role": "assistant",
                    "content": "Creating xUnit integration suite.",
                    "tool_calls": [
                        {"id": "w3", "type": "function", "function": {"name": "Write", "arguments": json.dumps({"file_path": "/workspace/project/api.Tests/LedgerTests.cs", "content": code_blob_c})}},
                        {"id": "b1", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "dotnet test"})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "w3", "content": "Wrote api.Tests/LedgerTests.cs"},
                {"role": "tool", "tool_call_id": "b1", "content": "Passed! - Failed: 0, Passed: 18"},
                {"role": "assistant", "content": "All 18 xUnit integration tests pass."},
            ],
        }
        other_repo_row = {
            "id": "claude-code:small-other",
            "agent": "claude-code",
            "raw_session_id": "small-other",
            "project": "corpus-simple-expense-tracker",
            "cwd": "/workspace/project",
            "primary_model": "claude-sonnet-5-5",
            "has_verification": True,
            "outcome": "success",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Run dotnet test on expense tracker"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"dotnet test"}'}}]},
                {"role": "tool", "tool_call_id": "s1", "content": "Passed: 10"},
                {"role": "assistant", "content": "All 10 expense tracker tests pass."},
            ],
        }

        with tempfile.TemporaryDirectory() as tmpd:
            out_sft = Path(tmpd) / "sft_windowed"
            rep = export_sft_dataset(
                [oversized_row, other_repo_row],
                output_dir=out_sft,
                student_context=16384,
                split_long_sessions=True,
                valid_ratio=0.35,
                split_strategy="repo_grouped",
            )
            self.assertEqual(rep["oversized_sessions_split"], 1)
            self.assertGreaterEqual(rep["emitted_total"], 4)  # 3+ windows for big-4turn + 1 for small-other

            train_recs = [json.loads(l) for l in (out_sft / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            valid_recs = [json.loads(l) for l in (out_sft / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            all_recs = train_recs + valid_recs

            for r in all_recs:
                self.assertEqual(validate_record(r), [])
                self.assertLessEqual(r["metadata"]["token_estimate"]["payload_tokens"], 16384)

            # Continuation windows include [Prior Session Context] with touched file paths (api/Program.cs)
            cont_windows = [r for r in all_recs if r["metadata"].get("window_index", 1) >= 2]
            self.assertGreaterEqual(len(cont_windows), 2)
            self.assertTrue(any("api/Program.cs" in r["messages"][1]["content"] for r in cont_windows))
            # Final xUnit test turn was preserved in the final window (not clipped!)
            self.assertTrue(any("All 18 xUnit integration tests pass." in json.dumps(r["messages"]) for r in cont_windows))

            # Sibling windows never leak across train.jsonl and valid.jsonl
            train_parents = {r["metadata"].get("parent_conversation_id") or r["metadata"]["conversation_id"] for r in train_recs}
            valid_parents = {r["metadata"].get("parent_conversation_id") or r["metadata"]["conversation_id"] for r in valid_recs}
            self.assertEqual(train_parents & valid_parents, set())

            # Single-prompt GRPO export does NOT emit synthetic continuation windows
            out_grpo = Path(tmpd) / "grpo_unsplit"
            rep_grpo = export_sft_dataset(
                [oversized_row, other_repo_row],
                output_dir=out_grpo,
                dataset_format="grpo",
                student_context=16384,
                split_long_sessions=True,
                valid_ratio=0.0,
            )
            self.assertEqual(rep_grpo["emitted_total"], 2)

    def test_frontier_teacher_model_classifier_and_corpus_results_sync(self) -> None:
        """Verify local/quantized student model filtering and `corpus-results.jsonl` ground-truth sync."""
        from src.db import is_local_student_model

        for local_m in ("GLM-5.3-Flash-EXL3", "glm-5.3", "litellm/qwen4-35b-a3b", "Qwen3.8-27B-4bit", "unknown", ""):
            self.assertTrue(is_local_student_model(local_m), f"expected local/excluded: {local_m}")

        for frontier_m in ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-5.6-sol", "gpt-6.1-sol", "openai-codex", "gemini-4-carbon-medium"):
            self.assertFalse(is_local_student_model(frontier_m), f"expected frontier teacher: {frontier_m}")

        with tempfile.TemporaryDirectory() as tmpd:
            cdir = os.path.join(tmpd, "claude")
            os.makedirs(cdir, exist_ok=True)
            sid = "38cf9e9c-13f6-4f31-84a5-c16b408ead5d"
            cc_p = os.path.join(cdir, f"{sid}.jsonl")
            with open(cc_p, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False, "sessionId": sid, "message": {"role": "user", "content": "Build expense tracker"}}) + "\n")
                fh.write(json.dumps({"type": "assistant", "uuid": "a1", "parentUuid": "u1", "isSidechain": False, "sessionId": sid, "message": {"id": "m1", "role": "assistant", "model": "claude-sonnet-5-5", "content": [{"type": "text", "text": "Implemented expense tracker endpoints and UI."}]}}) + "\n")

            cr_path = os.path.join(tmpd, "corpus-results.jsonl")
            with open(cr_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "id": "corpus-simple-expense-tracker",
                    "category": "Core CRUD & Search",
                    "session_id": sid,
                    "passed_verification": True,
                    "checks": {"dotnet_build": True, "dotnet_test": True, "web_tsc": True, "web_build": True},
                }) + "\n")

            os.environ["CORPUS_RESULTS_FILE"] = cr_path
            mstore = FakeMemoryStore()
            run_scan_cycle(mstore, roots={"claude-code": cdir}, concurrency=1)
            row = mstore.sessions[f"claude-code:{sid}"]
            self.assertTrue(row["has_verification"])
            self.assertEqual(row["heuristic_score"], 5)
            self.assertTrue(row["metadata"]["corpus_verification"]["passed"])

    def test_financial_ofx_gmail_quarantine_and_case_insensitive_org_scrub(self) -> None:
        """Verify `.ofx` bank statements, `<ACCTID>` tags, Google Drive folder IDs, and Gmail URLs
        scrub & force mandatory Quarantine, and multi-word `org_name` replacements match case-insensitively."""
        from src.privacy import apply_llm_pii_replacements, scrub_strings_with_replacements

        fw = SessionPrivacyFirewall(session_id="claude-code:fin-1")
        msgs = [
            {
                "role": "user",
                "content": "Reconcile https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz99 and https://mail.google.com/mail/u/0/#inbox for VAT GB123456789",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "ofx_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path":"/Users/jdoeuser/Downloads/STATEMENT987654.ofx"}'},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "ofx_1",
                "content": "<OFX><ACCTID>87654321\n<STMTTRN><NAME>SECRET CLIENT LTD",
            },
            {
                "role": "assistant",
                "content": "Parsed <OFX><ACCTID>87654321 and <NAME>SECRET CLIENT LTD.",
            },
        ]
        scrubbed = fw.scrub_messages(msgs)
        dumped = json.dumps(scrubbed)
        self.assertTrue(fw.audit.financial_records_detected)
        self.assertTrue(fw.audit.personal_mail_detected)
        self.assertTrue(fw.audit.privacy_quarantine)
        self.assertNotIn("1AbCdEfGhIjKlMnOpQrStUvWxYz99", dumped)
        self.assertNotIn("87654321", dumped)
        self.assertNotIn("GB123456789", dumped)
        self.assertIn("0000_example_doc_id", dumped)
        self.assertIn("GB000000000", dumped)
        self.assertEqual(verify_zero_leaks(dumped, host_user="jdoeuser"), [])
        self.assertIn("unredacted OFX bank account identifier", verify_zero_leaks("<ACCTID>87654321"))

        repls = [{"find": "ZephyrWidgets Software", "replace": "ExampleCorp Software", "category": "org_name"}]
        m_out, _, _, applied = apply_llm_pii_replacements(
            [{"role": "assistant", "content": "Paid ZEPHYRWIDGETS SOFTWARE and billed zephyrwidgets invoice #4."}],
            "ZephyrWidgets project",
            "src",
            repls,
        )
        out_txt = m_out[0]["content"]
        self.assertNotIn("zephyrwidgets", out_txt.lower())
        self.assertGreaterEqual(len(applied), 2)
        cleaned_findings = scrub_strings_with_replacements(
            ["Real client name (ZephyrWidgets Software) in invoice"],
            repls,
        )
        self.assertNotIn("zephyrwidgets", cleaned_findings[0].lower())

    def test_sparkshield_faker_vault_checksum_recognizers_and_chunked_judge(self) -> None:
        """Verify Presidio-style checksum recognizers (Luhn card, Mod-97 spaced IBAN, UK NI, Sort Code, Phone),
        HMAC-seeded `SyntheticEntityVault` collision-free surrogates, `non_coding` score capping, and
        Pass-2 full-coverage chunked LLM PII scanning across middle turns."""
        from unittest.mock import patch
        from src.curation import (
            JUDGE_SYSTEM,
            LEGACY_JUDGE_SYSTEM_V1,
            JudgeClient,
            build_pii_scan_chunks,
        )
        from src.db import mask_llm_config
        from src.privacy import apply_llm_pii_replacements

        # 1. Legacy V1 prompt auto-upgrades cleanly while preserving `is_custom_prompt == False`
        upgraded_cfg = mask_llm_config({"api_key": "", "system_prompt": LEGACY_JUDGE_SYSTEM_V1})
        self.assertEqual(upgraded_cfg["system_prompt"], JUDGE_SYSTEM)
        self.assertFalse(upgraded_cfg["is_custom_prompt"])

        # 2. Presidio-style checksum recognizers scrub valid Luhn cards, spaced Mod-97 IBANs, UK NI, Sort Code, SSN, and Phones
        #    without false-positiving on 13-digit Unix ms timestamps or git commit SHAs!
        fw = SessionPrivacyFirewall(session_id="claude-code:spark-1")
        unix_ms = "1734139200000"
        git_sha = "ab123456cd7890ef1234567890abcdef12345678"
        valid_visa = "4532" + "-0151" + "-1283" + "-0366"  # valid Luhn Visa test pattern
        valid_iban = "GB82 WEST 1234 5698 7654 32"          # valid ISO-13616 Mod-97 UK IBAN
        uk_ni = "QQ 99 88 77 A".replace("QQ", "JX")         # valid HMRC NI pattern
        raw_text = (
            f"Timestamp {unix_ms}, commit {git_sha}; card {valid_visa}, IBAN {valid_iban}, "
            f"NI {uk_ni}, Sort Code: 20-45-67, SSN: 123-45-6789, call +44 7911 123456 or 07812 654321."
        )
        scrubbed_txt = fw.scrub_text(raw_text)
        self.assertIn(unix_ms, scrubbed_txt)
        self.assertIn(git_sha, scrubbed_txt)
        self.assertNotIn("4532-0151", scrubbed_txt)
        self.assertIn("4111-1111-1111-1111", scrubbed_txt)
        self.assertNotIn("GB82 WEST", scrubbed_txt)
        self.assertIn("GB00EXAM00000000000000", scrubbed_txt)
        self.assertNotIn(uk_ni, scrubbed_txt)
        self.assertIn("QQ123456C", scrubbed_txt)
        self.assertNotIn("20-45-67", scrubbed_txt)
        self.assertIn("00-00-00", scrubbed_txt)
        self.assertNotIn("123-45-6789", scrubbed_txt)
        self.assertIn("000-00-0000", scrubbed_txt)
        self.assertNotIn("7911 123456", scrubbed_txt)
        self.assertNotIn("07812 654321", scrubbed_txt)
        self.assertIn("+44 1632 960", scrubbed_txt)
        self.assertTrue(fw.audit.financial_records_detected)

        # 3. HMAC-seeded `SyntheticEntityVault` produces distinct, session-consistent surrogates even when
        #    two different chunks send the same generic `"ExampleCorp"` placeholder, and protects `.NET + React` libraries!
        multi_chunk_repls = [
            {"find": "Silverstone Accounting Ltd", "replace": "ExampleCorp", "category": "org_name"},
            {"find": "Bramblewood Catering Ltd", "replace": "ExampleCorp", "category": "org_name"},
            {"find": "Merve", "replace": "", "category": "person_name"},
            {"find": "MediatR", "replace": "FakeLib", "category": "org_name"},
            {"find": "FluentValidation", "replace": "FakeLib2", "category": "org_name"},
        ]
        turn_msgs = [
            {"role": "user", "content": "Send invoice from Silverstone Accounting Ltd to Bramblewood Catering Ltd for Merve."},
            {"role": "assistant", "content": " wired MediatR + FluentValidation; confirmed SILVERSTONE ACCOUNTING LTD & Merve."},
        ]
        s_msgs, _, _, applied = apply_llm_pii_replacements(
            turn_msgs, "Task", "proj", multi_chunk_repls, session_id="claude-code:spark-1"
        )
        joined = json.dumps(s_msgs)
        self.assertNotIn("silverstone", joined.lower())
        self.assertNotIn("bramblewood", joined.lower())
        self.assertNotIn("merve", joined.lower())
        self.assertIn("MediatR", joined)
        self.assertIn("FluentValidation", joined)
        org_surrogates = [a["surrogate"] for a in applied if a["category"] == "org_name" and " " in a["surrogate"]]
        self.assertEqual(len(set(org_surrogates)), 2)  # Zero entity collision!

        # 4. Full-Coverage Chunked Judge catches PII hidden deep in middle turns (Turn 25 of 50) & caps `non_coding` score <= 2
        deep_msgs = [{"role": "user", "content": "Reconcile quarterly VAT folders"}]
        for idx in range(50):
            secret_mid = (
                " Middle-turn invoice from Hawthorne Advisory Ltd for client ClaraRealname."
                if idx == 25
                else ""
            )
            deep_msgs.append({"role": "assistant", "content": f"Step {idx}: " + ("accounting log entry " * 45) + secret_mid})
            deep_msgs.append({"role": "tool", "tool_call_id": f"t_{idx}", "content": ("ledger row output " * 50) + secret_mid})

        chunks, needs_multi = build_pii_scan_chunks(deep_msgs, chunk_chars=12000)
        self.assertTrue(needs_multi)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(any("Hawthorne Advisory Ltd" in c for c in chunks))

        def _fake_post_chat(payload: Dict[str, Any]) -> Dict[str, Any]:
            sys_txt = payload["messages"][0]["content"]
            usr_txt = payload["messages"][1]["content"]
            if "coding-SFT data-quality judge" in sys_txt:
                # Pass 1 holistic response (even if LLM originally tried score=4 on non_coding, parser caps to <=2!)
                reply_obj = {
                    "score": 4,
                    "completed": True,
                    "task_type": "non_coding",
                    "difficulty": "medium",
                    "sensitive_domain": True,
                    "topic": "Quarterly VAT reconciliation",
                    "reason": "Completed VAT accounting folder organization.",
                    "pii_clean": True,
                    "pii_findings": [],
                    "pii_replacements": [],
                }
            else:
                # Pass 2 chunk scanner: only the middle chunk containing Hawthorne Advisory Ltd triggers!
                if "Hawthorne Advisory Ltd" in usr_txt:
                    reply_obj = {
                        "pii_clean": False,
                        "sensitive_domain": True,
                        "pii_findings": ["Private advisory company and client name in middle accounting turn"],
                        "pii_replacements": [
                            {"find": "Hawthorne Advisory Ltd", "category": "org_name"},
                            {"find": "ClaraRealname", "category": "person_name"},
                        ],
                    }
                else:
                    reply_obj = {
                        "pii_clean": True,
                        "sensitive_domain": False,
                        "pii_findings": [],
                        "pii_replacements": [],
                    }
            return {"choices": [{"message": {"content": json.dumps(reply_obj)}}]}

        client = JudgeClient(max_chars=12000, enable_pii_audit=True)
        with patch.object(client, "_post_chat", side_effect=_fake_post_chat):
            verdict = client.judge_messages(deep_msgs, tool_error_count=0)

        self.assertIsNotNone(verdict)
        assert verdict is not None
        self.assertEqual(verdict["task_type"], "non_coding")
        self.assertLessEqual(verdict["score"], 2)  # Capped <= 2 so it never enters >=4* coding SFT!
        self.assertTrue(verdict["sensitive_domain"])
        self.assertFalse(verdict["pii_clean"])
        self.assertTrue(verdict["pii_full_coverage"])
        self.assertEqual(verdict["pii_chunks_scanned"], verdict["pii_chunks_total"])
        self.assertGreaterEqual(verdict["pii_chunks_scanned"], 3)
        found_targets = {r["find"] for r in verdict["pii_replacements"]}
        self.assertIn("Hawthorne Advisory Ltd", found_targets)
        self.assertIn("ClaraRealname", found_targets)

    def test_presidio_recognizers_dotnet_react_code_preservation_and_idempotent_rescan(self) -> None:
        """Ensure Presidio recognizers (IPv6, MAC, UK NHS Mod-11, Azure AccountKey/SAS, ADO.NET ConnectionStrings)
        scrub real PII/secrets while NEVER corrupting C#/React code identifiers, timestamps, `::` syntax,
        or JSON structure — and remain 100% idempotent when re-scanning an already-scrubbed session."""
        import base64
        from src.privacy import DUMMY_B64_ACCOUNT_KEY, apply_llm_pii_replacements

        fw = SessionPrivacyFirewall(session_id="claude-code:dotnet-preserve-1")

        csharp_and_react_code = (
            "using global::System.Text.Json;\n"
            "public sealed class RefreshTokenGrantHandler {\n"
            "    public const string Flow = GrantTypes.AuthorizationCode;\n"
            "    public int GracePeriodSeconds { get; init; } = 300;\n"
            "    public double ComputeTaylorSeries(double x) => x - (x * x * x) / 6.0;\n"
            "    public string LoopbackV6 => \"::1\";\n"
            "    public string LinkLocalV6 => \"fe80::1\";\n"
            "    public string LogTime => \"12:34:56\";\n"
            "    public string SdkVer => \"v10.0.100.2\";\n"
            "    public long EpochMs => 1734139200000;\n"
            "}\n"
            "// React 19 component: const [state, action] = useActionState(submitForm, { ok: true });\n"
        )
        appsettings_obj = {
            "ConnectionStrings": {
                "Postgres": "Host=100.88.77.66;Port=5432;Database=oidc_auth;Username=admin;Password=ProdPgSecret!2026;SSL Mode=Require",
                "AzureBlob": "DefaultEndpointsProtocol=https;AccountName=prodstore;AccountKey=RealAzureStorageKey9876543210abcdefghijklmn==;EndpointSuffix=core.windows.net",
            },
            "BlobSasUrl": "https://prodstore.blob.core.windows.net/exports/data.zip?sv=2024-11-04&ss=b&srt=sco&sig=RealSasHmacSignature9876543210%2Bxyz%3D",
        }

        messages = [
            {
                "role": "user",
                "content": (
                    "Check Tailscale IPv6 fd7a:115c:a1e0::42 and ISP IPv6 2a00:23c7:4d89:1201:abcd:ef01:2345:6789 "
                    "on NIC a4:83:e7:2b:91:c4 (ignore null MAC 00:00:00:00:00:00). "
                    "Valid patient record NHS: 943 476 5919 (invalid checksum NHS: 943 476 5918 stays untouched). "
                    "Reported by Taylor and Grant."
                ),
            },
            {
                "role": "assistant",
                "content": "Writing C# handler and appsettings.json safely.",
                "tool_calls": [
                    {
                        "id": "w_code",
                        "type": "function",
                        "function": {
                            "name": "Write",
                            "arguments": json.dumps({"file_path": "src/Auth/RefreshTokenGrantHandler.cs", "content": csharp_and_react_code}),
                        },
                    },
                    {
                        "id": "w_cfg",
                        "type": "function",
                        "function": {
                            "name": "Write",
                            "arguments": json.dumps({"file_path": "src/Api/appsettings.Development.json", "content": json.dumps(appsettings_obj)}),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "w_code", "content": "Wrote RefreshTokenGrantHandler.cs"},
            {"role": "tool", "tool_call_id": "w_cfg", "content": "Wrote appsettings.Development.json"},
            {"role": "assistant", "content": "Updated handler for Taylor; dotnet test passed 260/260."},
        ]

        # Pass 1: Deterministic firewall scrub
        scrubbed_once = fw.scrub_messages(messages)
        dumped_once = json.dumps(scrubbed_once)

        # Verify ALL real PII/secrets were scrubbed:
        self.assertNotIn("fd7a:115c:a1e0", dumped_once)
        self.assertNotIn("2a00:23c7:4d89", dumped_once)
        self.assertIn("2001:db8::a", dumped_once)
        self.assertIn("2001:db8::b", dumped_once)
        self.assertNotIn("a4:83:e7:2b:91:c4", dumped_once)
        self.assertIn("00:53:00:00:00:10", dumped_once)
        self.assertNotIn("943 476 5919", dumped_once)
        self.assertIn("NHS: 999 999 9999", dumped_once)
        # Invalid Mod-11 checksum was NOT falsely corrupted!
        self.assertIn("NHS: 943 476 5918", dumped_once)
        # .NET ADO.NET password, Azure AccountKey (valid base64!), and Azure SAS sig scrubbed:
        self.assertNotIn("ProdPgSecret!2026", dumped_once)
        self.assertNotIn("RealAzureStorageKey", dumped_once)
        self.assertNotIn("RealSasHmacSignature", dumped_once)
        self.assertIn(DUMMY_B64_ACCOUNT_KEY, dumped_once)
        self.assertGreaterEqual(len(base64.b64decode(DUMMY_B64_ACCOUNT_KEY)), 16)
        self.assertIn("sig=0000_example_sas_sig", dumped_once)

        # Pass 2: Simulate aggressive LLM semantic PII list containing short names that overlap C# substrings
        risky_llm_repls = [
            {"find": "Taylor", "category": "person_name"},
            {"find": "Grant", "category": "person_name"},
            {"find": "Grace", "category": "person_name"},
            {"find": "MediatR", "category": "org_name"},
        ]
        after_llm, _, _, _ = apply_llm_pii_replacements(
            scrubbed_once, "Fix handler for Taylor", "oidc-auth", risky_llm_repls, session_id="claude-code:dotnet-preserve-1"
        )

        # Verify C# + React source file inside Write tool call is 100.0% BYTE-FOR-BYTE IDENTICAL!
        code_tool_args = json.loads(after_llm[1]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(code_tool_args["content"], csharp_and_react_code)
        # Verify appsettings.json inside Write tool call is still 100% valid parseable JSON!
        cfg_tool_args = json.loads(after_llm[1]["tool_calls"][1]["function"]["arguments"])
        parsed_appsettings = json.loads(cfg_tool_args["content"])
        self.assertIn("SSL Mode=Require", parsed_appsettings["ConnectionStrings"]["Postgres"])
        self.assertIn("EndpointSuffix=core.windows.net", parsed_appsettings["ConnectionStrings"]["AzureBlob"])

        # Meanwhile, standalone prose name "Taylor" WAS cleanly replaced with a synthetic first name!
        self.assertNotIn("for Taylor", after_llm[4]["content"])
        self.assertIn("ComputeTaylorSeries", code_tool_args["content"])
        self.assertIn("RefreshTokenGrantHandler", code_tool_args["content"])
        self.assertIn("GrantTypes.AuthorizationCode", code_tool_args["content"])
        self.assertIn("GracePeriodSeconds", code_tool_args["content"])

        # Pass 3: Idempotency on full-corpus re-scan — re-running SessionPrivacyFirewall changes 0 bytes and records 0 new redactions!
        fw_rescan = SessionPrivacyFirewall(session_id="claude-code:dotnet-preserve-1")
        rescanned = fw_rescan.scrub_messages(after_llm)
        self.assertEqual(json.dumps(rescanned, sort_keys=True), json.dumps(after_llm, sort_keys=True))
        self.assertEqual(sum(fw_rescan.audit.counts.values()), 0)

        # Pass 4: Repeated Chrome DOM `[ref_123]` dumps deduplicate across turns while preserving 100% of unique lines
        from src.curation import build_pii_scan_chunks

        dom_msgs = [{"role": "user", "content": "Inspect browser"}]
        for click_i in range(25):
            dom_tree = "\n".join(
                f"[ref_{click_i * 100 + row_i}] generic 'Google Drive Navigation Sidebar Shared Folder Item'"
                for row_i in range(60)
            )
            unique_line = "\nUnique invoice row for OakhamClient Ltd" if click_i == 17 else ""
            dom_msgs.append({"role": "tool", "tool_call_id": f"dom_{click_i}", "content": dom_tree + unique_line})
        dom_chunks, _ = build_pii_scan_chunks(dom_msgs, chunk_chars=24000)
        self.assertEqual(len(dom_chunks), 1)  # 25 repeated 60-line DOM trees collapse into 1 chunk!
        self.assertIn("OakhamClient Ltd", dom_chunks[0])

    def test_dual_protocol_http_and_https_on_same_port(self) -> None:
        """Verify `DualProtocolHTTPServer` auto-detects TLS ClientHello (`0x16`) and serves BOTH
        `https://` (TLS 1.2/1.3) and `http://` cleanly via real `MSG_PEEK` + OpenSSL socket handshakes."""
        import socket
        import ssl
        import threading
        from http.server import BaseHTTPRequestHandler
        from src.server import DualProtocolHTTPServer, ensure_ssl_context

        class _PingHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                is_tls = isinstance(self.connection, ssl.SSLSocket)
                body = json.dumps({"ok": True, "tls": is_tls}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmpd:
            cdir = Path(tmpd) / "certs"
            server_ctx = ensure_ssl_context(cdir)
            self.assertIsNotNone(server_ctx)
            self.assertTrue((cdir / "ca.crt").is_file())
            self.assertTrue((cdir / "tls.crt").is_file())

            class _NoBindDualServer(DualProtocolHTTPServer):
                def server_bind(self) -> None:
                    self.server_name = "localhost"
                    self.server_port = 8430

                def server_activate(self) -> None:
                    pass

            srv = _NoBindDualServer(("127.0.0.1", 8430), _PingHandler, ssl_context=server_ctx)

            # 1. Plain HTTP over socketpair (first byte 'G' != 0x16 -> stays plain HTTP!)
            c_http, s_http = socket.socketpair()
            t1 = threading.Thread(target=srv.process_request_thread, args=(s_http, ("127.0.0.1", 50001)))
            t1.start()
            c_http.sendall(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            raw_http = b""
            while chunk := c_http.recv(4096):
                raw_http += chunk
            c_http.close()
            t1.join(timeout=5)
            data_http = json.loads(raw_http.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
            self.assertEqual(data_http, {"ok": True, "tls": False})

            # 2. Full TLS 1.3 HTTPS verified against generated Local Root CA (`ca.crt`) on the SAME server!
            c_raw, s_tls = socket.socketpair()
            t2 = threading.Thread(target=srv.process_request_thread, args=(s_tls, ("127.0.0.1", 50002)))
            t2.start()
            client_ctx = ssl.create_default_context(cafile=str(cdir / "ca.crt"))
            with client_ctx.wrap_socket(c_raw, server_hostname="localhost") as tls_client:
                tls_client.sendall(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                raw_tls = b""
                try:
                    while chunk := tls_client.recv(4096):
                        raw_tls += chunk
                except BrokenPipeError:
                    if b"\r\n\r\n" not in raw_tls:
                        raise
            t2.join(timeout=5)
            srv.server_close()
            data_tls = json.loads(raw_tls.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
            self.assertEqual(data_tls, {"ok": True, "tls": True})

    def test_compacted_machine_chunks_and_uncapped_single_rejudge(self) -> None:
        from src.curation import JudgeClient, build_pii_scan_chunks

        # 1. 70KB single-line minified JSON/JS dump with embedded PII signal in the middle
        filler_a = '{"idx":1,"val":42},' * 1800
        filler_b = '{"idx":2,"val":99},' * 1800
        huge_line = f'[{filler_a}{{"author":"Morgan Sterling","client_org":"Sterling Holdings Ltd"}},{filler_b}{{"ok":true}}]'
        msgs = [
            {"role": "user", "content": "Inspect bundle metadata"},
            {"role": "tool", "content": huge_line},
            {"role": "assistant", "content": "Inspected bundle cleanly."},
        ]
        chunks, _ = build_pii_scan_chunks(msgs, chunk_chars=28000)
        self.assertEqual(len(chunks), 1)
        self.assertIn("<MACHINE_BLOB_ELIDED>", chunks[0])
        self.assertIn("Morgan Sterling", chunks[0])
        self.assertIn("Sterling Holdings Ltd", chunks[0])

        # 2. Uncapped max_pii_chunks=0 -> 10000; default -> 128
        default_jc = JudgeClient.from_config({})
        self.assertEqual(default_jc.max_pii_chunks, 128)
        uncapped_jc = JudgeClient.from_config({"max_pii_chunks": 0})
        self.assertEqual(uncapped_jc.max_pii_chunks, 10000)

        # 3. Automatic 1-retry in scan_pii_chunk recovers transient malformed reply / error
        calls = {"n": 0}

        def _flaky_post(_payload: Any) -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                return {"choices": [{"message": {"content": "truncated non-json..."}}]}
            return {
                "choices": [{
                    "message": {
                        "content": '{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'
                    }
                }]
            }

        uncapped_jc._post_chat = _flaky_post  # type: ignore[method-assign]
        res = uncapped_jc.scan_pii_chunk("Clean coding lines", 0, 1)
        self.assertIsNotNone(res)
        self.assertTrue(res["pii_clean"])
        self.assertEqual(calls["n"], 2)

    def test_live_row_processing_chunk_progress_callbacks(self) -> None:
        from src.curation import JudgeClient

        jc = JudgeClient.from_config({"max_input_chars": 12000, "enable_pii_audit": True})
        progress_events: list[tuple[int, int]] = []

        def _fake_post(payload: Any) -> dict:
            sys_txt = payload["messages"][0]["content"]
            if "PII & Sensitive-Domain Auditor" in sys_txt:
                return {
                    "choices": [{
                        "message": {
                            "content": '{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'
                        }
                    }]
                }
            return {
                "choices": [{
                    "message": {
                        "content": '{"score": 5, "completed": true, "task_type": "feature", "difficulty": "medium", "topic": "Build API", "reason": "Verified tests.", "pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'
                    }
                }]
            }

        jc._post_chat = _fake_post  # type: ignore[method-assign]
        # Construct multi-chunk transcript (>15k unique coding lines)
        big_turns = [
            {"role": "user", "content": "Implement clean architecture endpoints"},
            {"role": "tool", "content": "\n".join(f"public record OrderDto_{k}(int Id, decimal Amount_{k});" for k in range(700))},
            {"role": "assistant", "content": "Implemented and verified with dotnet test."},
        ]
        verdict = jc.judge_messages(big_turns, progress_cb=lambda d, t: progress_events.append((d, t)))
        self.assertIsNotNone(verdict)
        self.assertGreaterEqual(len(progress_events), 3)
        self.assertEqual(progress_events[0][0], 0)
        self.assertEqual(progress_events[-1][0], progress_events[-1][1])


    def test_kilo_code_namespace_credential_guard_and_data_dir(self) -> None:
        secret = "sk-kilo-PLAINTEXT-provider-key-0123456789"
        with tempfile.TemporaryDirectory() as tmp:
            kilo_root = os.path.join(tmp, "kilo")
            oc_root = os.path.join(tmp, "opencode")
            os.makedirs(kilo_root)
            os.makedirs(oc_root)

            # Kilo keeps OpenCode's tables (session columns in a different order, plus extras) and adds a
            # `credential` table holding plaintext provider keys.
            kilo_db = os.path.join(kilo_root, "kilo.db")
            con = sqlite3.connect(kilo_db)
            con.executescript("""
                CREATE TABLE session (id TEXT PRIMARY KEY, title TEXT, directory TEXT, parent_id TEXT, share_url TEXT, model TEXT, time_created INT, time_updated INT, tokens_input INT, tokens_output INT, tokens_reasoning INT, tokens_cache_read INT, tokens_cache_write INT);
                CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE credential (id TEXT PRIMARY KEY, provider TEXT, key TEXT);
            """)
            con.execute("INSERT INTO credential VALUES ('c1', 'openrouter', ?)", (secret,))
            con.execute(
                "INSERT INTO session VALUES ('ses_k1', 'Kilo task', '/Users/jdoeuser/src/kilo-app', NULL, ?, ?, 1765000000000, 1765000060000, 120, 40, 10, 0, 0)",
                (f"https://share.example/{secret}", json.dumps({"id": "glm-5.3", "providerID": "kilo"})),
            )
            con.execute(
                "INSERT INTO session VALUES ('ses_k2', 'Sub task', '/Users/jdoeuser/src/kilo-app', 'ses_k1', NULL, 'glm-5.3', 1765000010000, 1765000020000, 10, 5, 0, 0, 0)"
            )
            for sid in ("ses_k1", "ses_k2"):
                con.execute("INSERT INTO message VALUES (?, ?, 1, ?)", (f"{sid}_m1", sid, json.dumps({"role": "user"})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, 1, ?)", (f"{sid}_p1", f"{sid}_m1", sid, json.dumps({"type": "text", "text": "Run the test suite"})))
                con.execute("INSERT INTO message VALUES (?, ?, 2, ?)", (f"{sid}_m2", sid, json.dumps({"role": "assistant", "modelID": "glm-5.3"})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, 2, ?)", (f"{sid}_p2", f"{sid}_m2", sid, json.dumps({"type": "tool", "tool": "bash", "callID": f"{sid}_c1", "state": {"status": "completed", "input": {"command": "pytest"}, "output": "4 passed"}})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, 3, ?)", (f"{sid}_p3", f"{sid}_m2", sid, json.dumps({"type": "step-finish"})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, 4, ?)", (f"{sid}_p4", f"{sid}_m2", sid, json.dumps({"type": "text", "text": "Ran pytest and all 4 tests passed."})))
            con.commit()
            con.close()

            # The same session id in OpenCode must stay a separate row.
            con = sqlite3.connect(os.path.join(oc_root, "opencode.db"))
            con.executescript("""
                CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, model TEXT, time_created INT, time_updated INT, tokens_input INT, tokens_output INT, tokens_reasoning INT, tokens_cache_read INT, tokens_cache_write INT);
                CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INT, data TEXT);
            """)
            con.execute("INSERT INTO session VALUES ('ses_k1', NULL, '/Users/jdoeuser/src/oc-app', 'OpenCode task', 'claude-opus-5-5', 1765000000000, 1765000060000, 10, 5, 0, 0, 0)")
            con.execute("INSERT INTO message VALUES ('om1', 'ses_k1', 1, ?)", (json.dumps({"role": "user"}),))
            con.execute("INSERT INTO part VALUES ('op1', 'om1', 'ses_k1', 1, ?)", (json.dumps({"type": "text", "text": "Explain the module"}),))
            con.execute("INSERT INTO message VALUES ('om2', 'ses_k1', 2, ?)", (json.dumps({"role": "assistant", "modelID": "claude-opus-5-5"}),))
            con.execute("INSERT INTO part VALUES ('op2', 'om2', 'ses_k1', 2, ?)", (json.dumps({"type": "text", "text": "The module wires storage to the HTTP layer."}),))
            con.commit()
            con.close()

            # Parser: kilo: namespace for ids and parents, JSON session.model reduced to its id, no credential leak.
            kilo_sessions = {s.id: s for s in parse_kilo_db(kilo_root)}
            self.assertEqual(set(kilo_sessions), {"kilo:ses_k1", "kilo:ses_k2"})
            self.assertEqual(kilo_sessions["kilo:ses_k1"].agent, "kilo")
            self.assertEqual(kilo_sessions["kilo:ses_k1"].primary_model, "glm-5.3")
            self.assertTrue(kilo_sessions["kilo:ses_k2"].is_subagent)
            self.assertEqual(kilo_sessions["kilo:ses_k2"].parent_session_id, "kilo:ses_k1")
            self.assertNotIn(secret, json.dumps([asdict(s) for s in kilo_sessions.values()], default=str))
            self.assertEqual(parse_opencode_db(kilo_root), [])  # opencode.db is not kilo.db

            # Authorizer: the credential table can't be read, neither from the immutable mount nor a WAL snapshot.
            ro_con, tmpdir = _open_readonly_sqlite(kilo_db)
            try:
                self.assertIsNone(tmpdir)
                with self.assertRaises(sqlite3.DatabaseError):
                    ro_con.execute("SELECT key FROM credential").fetchall()
            finally:
                ro_con.close()
            writer = sqlite3.connect(kilo_db)
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("UPDATE session SET title = 'Kilo task (renamed)' WHERE id = 'ses_k1'")
            writer.commit()
            try:
                self.assertGreater(os.path.getsize(kilo_db + "-wal"), 0)
                ro_con, tmpdir = _open_readonly_sqlite(kilo_db)
                try:
                    self.assertIsNotNone(tmpdir)
                    with self.assertRaises(sqlite3.DatabaseError):
                        ro_con.execute("SELECT key FROM credential").fetchall()
                finally:
                    ro_con.close()
                    shutil.rmtree(tmpdir, ignore_errors=True)
            finally:
                writer.close()

            # Worker: kilo and opencode are ingested side by side, then skipped while unchanged.
            store = FakeMemoryStore()
            roots = {"opencode": oc_root, "kilo": kilo_root}
            res1 = run_scan_cycle(store, roots=roots, concurrency=1)
            self.assertEqual(res1["errors"], 0)
            self.assertEqual(res1["files_ingested"], 2)
            self.assertEqual(set(store.sessions), {"kilo:ses_k1", "kilo:ses_k2", "opencode:ses_k1"})
            self.assertEqual(store.sources[kilo_db]["agent"], "kilo")
            res2 = run_scan_cycle(store, roots=roots, concurrency=1)
            self.assertEqual(res2["files_ingested"], 0)
            self.assertEqual(res2["files_skipped"], 2)

        # Data dir: ~/.local/share/kilo on macOS/Linux/Windows, $XDG_DATA_HOME/kilo when set, KILO_DIR wins.
        os.environ.pop("KILO_DIR", None)
        os.environ.pop("XDG_DATA_HOME", None)
        self.assertEqual(default_trace_roots()["kilo"], os.path.join("/Users/jdoeuser", ".local", "share", "kilo"))
        os.environ["XDG_DATA_HOME"] = "/Users/jdoeuser/.data"
        self.assertEqual(default_trace_roots()["kilo"], "/Users/jdoeuser/.data/kilo")
        os.environ["KILO_DIR"] = "/traces/kilo"
        self.assertEqual(default_trace_roots()["kilo"], "/traces/kilo")

    def test_antigravity_codex_and_kilo_subagent_capture(self) -> None:
        import sqlite3
        from src.parsers.antigravity import parse_antigravity_file
        from src.parsers.codex import parse_codex_file
        from src.parsers.kilo import parse_kilo_db
        from src.sft_pipeline import prepare_portable_record

        with tempfile.TemporaryDirectory() as td:
            # 1. Antigravity subagent (SYSTEM_MESSAGE prompt + sender=<parent_uuid> + coalesced task wakeups)
            agy_dir = os.path.join(td, "brain", "sub-uuid-9999", ".system_generated", "logs")
            os.makedirs(agy_dir, exist_ok=True)
            agy_log = os.path.join(agy_dir, "transcript_full.jsonl")
            agy_events = [
                {
                    "step_index": 0,
                    "type": "SYSTEM_MESSAGE",
                    "created_at": "2026-12-15T10:00:00Z",
                    "content": (
                        "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n"
                        "<SYSTEM_MESSAGE>\n"
                        "[Message] timestamp=2026-12-15T10:00:00Z sender=parent-uuid-1111 priority=MESSAGE_PRIORITY_HIGH "
                        "content=Run xUnit tests on OrderService and report results.\n"
                        "</SYSTEM_MESSAGE>"
                    ),
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-3.1-pro",
                    "created_at": "2026-12-15T10:00:05Z",
                    "thinking": "Running dotnet test.",
                    "content": "",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "dotnet test"}}],
                },
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "created_at": "2026-12-15T10:00:08Z",
                    "content": "Command exited with code 0.\nPassed! - Failed: 0, Passed: 18",
                },
                {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-3.1-pro",
                    "created_at": "2026-12-15T10:00:10Z",
                    "content": "All 18 OrderService xUnit tests passed cleanly.",
                },
            ]
            with open(agy_log, "w", encoding="utf-8") as fh:
                for ev in agy_events:
                    fh.write(json.dumps(ev) + "\n")
            agy_parsed = parse_antigravity_file(agy_log)
            self.assertEqual(len(agy_parsed), 1)
            self.assertEqual(agy_parsed[0].id, "antigravity:sub-uuid-9999")
            self.assertTrue(agy_parsed[0].is_subagent)
            self.assertEqual(agy_parsed[0].parent_session_id, "antigravity:parent-uuid-1111")
            self.assertIn("OrderService", agy_parsed[0].title)

            # 2. Codex multi-agent `thread_spawn` subagent (unique `payload.id` vs shared `payload.session_id` + `agent_message` NEW_TASK)
            cx_dir = os.path.join(td, "codex", "sessions", "2026", "12", "15")
            os.makedirs(cx_dir, exist_ok=True)
            cx_log = os.path.join(cx_dir, "rollout-2026-12-15T10-00-00-019f9c12-c5ab-7620-8179-35b8910911da.jsonl")
            cx_events = [
                {
                    "timestamp": "2026-12-15T10:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": "019f9c12-c5ab-7620-8179-35b8910911da",
                        "session_id": "019f9c11-97a9-7103-8f5d-857a24bd0dcd",
                        "parent_thread_id": "019f9c11-97a9-7103-8f5d-857a24bd0dcd",
                        "cwd": "/workspace/project",
                        "model": "gpt-5.4",
                        "thread_source": "subagent",
                        "agent_nickname": "Einstein",
                        "agent_path": "/root/core_data_sync_audit",
                        "source": {
                            "subagent": {
                                "thread_spawn": {
                                    "parent_thread_id": "019f9c11-97a9-7103-8f5d-857a24bd0dcd",
                                    "depth": 1,
                                    "agent_nickname": "Einstein",
                                    "agent_path": "/root/core_data_sync_audit",
                                }
                            }
                        },
                    },
                },
                {
                    "timestamp": "2026-12-15T10:00:01Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "<recommended_plugins>\nBoilerplate plugin catalog"}],
                    },
                },
                {
                    "timestamp": "2026-12-15T10:00:02Z",
                    "type": "response_item",
                    "payload": {
                        "type": "agent_message",
                        "author": "/root",
                        "recipient": "/root/core_data_sync_audit",
                        "content": [{"type": "input_text", "text": "Message Type: NEW_TASK\nAudit repository concurrency locks."}],
                    },
                },
                {
                    "timestamp": "2026-12-15T10:00:05Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Audited repository concurrency locks and verified thread safety."}],
                    },
                },
            ]
            with open(cx_log, "w", encoding="utf-8") as fh:
                for ev in cx_events:
                    fh.write(json.dumps(ev) + "\n")
            cx_parsed = parse_codex_file(cx_log)
            self.assertEqual(len(cx_parsed), 1)
            self.assertEqual(cx_parsed[0].id, "codex:019f9c12-c5ab-7620-8179-35b8910911da")
            self.assertTrue(cx_parsed[0].is_subagent)
            self.assertEqual(cx_parsed[0].parent_session_id, "codex:019f9c11-97a9-7103-8f5d-857a24bd0dcd")
            self.assertEqual(cx_parsed[0].metadata.get("agent_nickname"), "Einstein")

            # 3. Kilo `kilo/auto` router resolves to assistant teacher model, `subtask` prompt fallback, and `patchText` unified arg
            k_root = os.path.join(td, "kilo_router")
            os.makedirs(k_root, exist_ok=True)
            k_db = os.path.join(k_root, "kilo.db")
            con = sqlite3.connect(k_db)
            con.executescript(
                """
                CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, model TEXT, time_created INT, time_updated INT);
                CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INT, data TEXT);
                CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INT, data TEXT);
                """
            )
            con.execute(
                "INSERT INTO session VALUES ('ses_sub1', 'ses_parent1', '/workspace/app', 'Subtask fix', ?, 1000, 2000)",
                (json.dumps({"id": "kilo/auto", "providerID": "kilo"}),),
            )
            con.execute("INSERT INTO message VALUES ('m1', 'ses_sub1', 1, ?)", (json.dumps({"role": "user", "modelID": "kilo/auto"}),))
            con.execute("INSERT INTO part VALUES ('p1', 'm1', 'ses_sub1', 1, ?)", (json.dumps({"type": "subtask", "prompt": "Patch Program.cs CORS middleware"}),))
            con.execute(
                "INSERT INTO message VALUES ('m2', 'ses_sub1', 2, ?)",
                (json.dumps({"role": "assistant", "modelID": "anthropic/claude-opus-4.6", "tokens": {"input": 420, "output": 180}}),),
            )
            con.execute(
                "INSERT INTO part VALUES ('p2', 'm2', 'ses_sub1', 2, ?)",
                (json.dumps({
                    "type": "tool",
                    "callID": "call_patch_1",
                    "tool": "apply_patch",
                    "state": {"status": "completed", "input": {"filePath": "Program.cs", "patchText": "@@ -1 +1 @@\n+app.UseCors();"}, "output": "Patched"},
                }),),
            )
            con.execute("INSERT INTO part VALUES ('p3', 'm2', 'ses_sub1', 3, ?)", (json.dumps({"type": "text", "text": "Applied CORS middleware patch cleanly."}),))
            con.commit()
            con.close()

            ks = parse_kilo_db(k_root)
            self.assertEqual(len(ks), 1)
            self.assertEqual(ks[0].primary_model, "anthropic/claude-opus-4.6")
            self.assertTrue(ks[0].is_subagent)
            self.assertEqual(ks[0].parent_session_id, "kilo:ses_parent1")
            self.assertEqual(ks[0].input_tokens, 420)
            self.assertEqual(ks[0].output_tokens, 180)
            rec, errs = prepare_portable_record(asdict(ks[0]), tool_mode="unified")
            self.assertEqual(errs, [])
            assert rec is not None
            asst_tc = next(m["tool_calls"][0] for m in rec["messages"] if m.get("tool_calls"))
            self.assertEqual(asst_tc["function"]["name"], "edit_file")
            self.assertIn("patch", json.loads(asst_tc["function"]["arguments"]))

    def test_pass2_short_circuit_and_mid_run_skip_cancellation(self) -> None:
        from src.curation import JudgeClient

        # 1. Pass 1 marks trajectory `non_coding` (or `sensitive_domain=True`) -> Pass 2 skips all chunk calls!
        jc = JudgeClient.from_config({"max_input_chars": 12000, "enable_pii_audit": True})
        calls = {"pass1": 0, "pass2": 0}

        def _non_coding_post(payload: Any) -> dict:
            usr_txt = payload["messages"][1]["content"]
            if usr_txt.startswith("TRANSCRIPT CHUNK "):
                calls["pass2"] += 1
                return {"choices": [{"message": {"content": '{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'}}]}
            calls["pass1"] += 1
            return {
                "choices": [{
                    "message": {
                        "content": '{"score": 2, "completed": true, "task_type": "non_coding", "difficulty": "easy", "topic": "Media channel admin", "reason": "Not coding.", "pii_clean": true, "sensitive_domain": true, "pii_findings": [], "pii_replacements": []}'
                    }
                }]
            }

        jc._post_chat = _non_coding_post  # type: ignore[method-assign]
        huge_non_coding = [
            {"role": "user", "content": "Upload media batch"},
            *[
                {
                    "role": "tool",
                    "content": "\n".join(f"frame_asset_metadata_entry_{b}_{k} = {k * 17}" for k in range(350)),
                }
                for b in range(4)
            ],
            {"role": "assistant", "content": "Uploaded."},
        ]
        verdict = jc.judge_messages(huge_non_coding, skip_pass2_if_unusable=True)
        self.assertIsNotNone(verdict)
        self.assertEqual(calls["pass1"], 1)
        self.assertEqual(calls["pass2"], 0)
        self.assertEqual(verdict["pii_pass2_skipped"], "sensitive_domain")

        # 2. Mid-flight `cancel_check` (`✕ Skip` click) aborts remaining Pass-2 chunks immediately
        calls2 = {"pass2": 0}

        def _coding_post(payload: Any) -> dict:
            usr_txt = payload["messages"][1]["content"]
            if usr_txt.startswith("TRANSCRIPT CHUNK "):
                calls2["pass2"] += 1
                return {"choices": [{"message": {"content": '{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'}}]}
            return {
                "choices": [{
                    "message": {
                        "content": '{"score": 5, "completed": true, "task_type": "feature", "difficulty": "medium", "topic": "API", "reason": "OK", "pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'
                    }
                }]
            }

        jc._post_chat = _coding_post  # type: ignore[method-assign]
        verdict2 = jc.judge_messages(huge_non_coding, cancel_check=lambda: calls2["pass2"] >= 1)
        self.assertIsNotNone(verdict2)
        self.assertTrue(verdict2.get("pii_cancelled"))
        self.assertEqual(calls2["pass2"], 1)

    def test_whats_new_changelog_and_remote_update_detection(self) -> None:
        from src.server import build_version_payload, load_local_changelog, parse_semver_tuple

        loc = load_local_changelog()
        self.assertGreaterEqual(parse_semver_tuple(loc["version"]), (1, 6, 0))
        self.assertGreaterEqual(len(loc["releases"]), 3)
        self.assertGreater(parse_semver_tuple("1.10.0"), parse_semver_tuple("1.6.0"))

        up_to_date = build_version_payload(local_doc=loc, remote_doc=loc)
        self.assertFalse(up_to_date["update_available"])
        self.assertEqual(up_to_date["latest_version"], loc["version"])

        future_ver = f"{parse_semver_tuple(loc['version'])[0] + 1}.0.0"
        newer_remote = {
            "version": future_ver,
            "released_at": "2026-12-30",
            "releases": [
                {
                    "version": future_ver,
                    "date": "2026-12-30",
                    "title": "Multi-node fleet sync",
                    "highlights": [{"tag": "Sync", "title": "Fleet mirror", "desc": "Sync across workstations."}],
                },
                *loc["releases"],
            ],
        }
        has_upd = build_version_payload(local_doc=loc, remote_doc=newer_remote)
        self.assertTrue(has_upd["update_available"])
        self.assertEqual(has_upd["latest_version"], future_ver)
        self.assertEqual(len(has_upd["upstream_releases"]), 1)
        self.assertEqual(has_upd["upstream_releases"][0]["version"], future_ver)

    def test_dashboard_turn_format_toggle_and_xss_safety(self) -> None:
        import shutil
        import subprocess

        dash_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.html"
        html = dash_path.read_text(encoding="utf-8")
        self.assertIn('id="dFormatAllBtn"', html)
        self.assertIn("toggleTurnFormat(", html)
        self.assertIn("toggleFormatAllTurns()", html)
        self.assertIn("renderFormattedTurnInnerHtml(", html)
        self.assertIn("renderFormattedToolCall(", html)
        self.assertIn("renderFormattedToolResult(", html)

        node_bin = shutil.which("node")
        if node_bin:
            js_verify = (
                'const fs=require("fs"),vm=require("vm");'
                f'const h=fs.readFileSync({json.dumps(str(dash_path))},"utf8");'
                'const js=h.match(/<script>([\\s\\S]*?)<\\/script>/)[1];'
                'new vm.Script(js);'
                'const els={};'
                'const sb={console,setTimeout:()=>1,clearTimeout:()=>{},encodeURIComponent,decodeURIComponent,URLSearchParams,'
                'Option:function(){},navigator:{},localStorage:{getItem:()=>"",setItem:()=>{}},'
                'window:{innerWidth:1280,location:{protocol:"http:",host:"127.0.0.1:8430",pathname:"/",search:"",origin:"http://127.0.0.1:8430"},isSecureContext:false},'
                'fetch:async()=>({ok:true,json:async()=>({})}),'
                'document:{visibilityState:"visible",body:{style:{},appendChild:()=>{},removeChild:()=>{}},activeElement:null,'
                'addEventListener:()=>{},querySelectorAll:()=>[],querySelector:()=>({innerHTML:""}),'
                'createElement:()=>{let t="";return{set textContent(v){t=String(v||"");},get innerHTML(){return t.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");},style:{},setAttribute:()=>{},select:()=>{}};},'
                'getElementById:(id)=>els[id]||(els[id]={id,innerHTML:"",textContent:"",value:"archive",classList:{add(){},remove(){},toggle(){},contains(){return false;}},options:[],add(){},style:{}})}};'
                'vm.createContext(sb);vm.runInContext(js,sb);'
                'const md=sb.renderFormattedMarkdown("# Hi <script>alert(1)<\\/script>\\n[x](javascript:alert(1)) `foo_bar` a_b_c");'
                'if(md.includes("<script>")||md.includes("href=\\"javascript:")||md.includes("<em>b</em>"))process.exit(2);'
                'const tc=sb.renderFormattedToolCall({id:"c1",function:{name:"Edit",arguments:JSON.stringify({file_path:"a.py",old_string:"x=1",new_string:"x=2"})}});'
                'if(!tc.includes("fmt-diff-add")||!tc.includes("fmt-diff-del"))process.exit(3);'
                'const tr=sb.renderFormattedToolResult(JSON.stringify([{type:"input_text",text:"Showing lines 1-3 of 3\\n1: a\\n2: b\\n3: c"}]),{name:"Read"});'
                'if(!tr.includes("fmt-gutter-table"))process.exit(4);'
                'const xmlCard=sb.renderFormattedTurnInnerHtml({role:"user",content:"<task-notification>\\n<task-id>t1</task-id>\\n<status>completed</status>\\n<summary>Done &lt;img src=x onerror=alert(1)&gt;</summary>\\n</task-notification>"});'
                'if(!xmlCard.includes("fmt-xml-card")||!xmlCard.includes("task-id:")||!xmlCard.includes("✓ completed")||xmlCard.includes("<img"))process.exit(5);'
                'const mixed=sb.renderFormattedTurnInnerHtml({role:"tool",content:"<system-reminder>Note</system-reminder>\\n1\\tlet a = 1\\n2\\tlet b = 2\\n3\\tlet c = 3"});'
                'if(!mixed.includes("fmt-xml-card")||!mixed.includes("fmt-gutter-table"))process.exit(6);'
            )
            proc = subprocess.run([node_bin, "-e", js_verify], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_lazy_session_views_gzip_and_progressive_drawer(self) -> None:
        import gzip as gz_mod
        import shutil
        import socket
        import subprocess
        import threading
        from src.db import PostgresTraceStore
        from src.server import DualProtocolHTTPServer, create_handler

        big_content = "line of code = 42;\n" * 160
        sample_row = {
            "id": "claude-code:opt-1",
            "agent": "claude-code",
            "raw_session_id": "opt-1",
            "is_subagent": False,
            "cwd": "/workspace/project",
            "project": "demo-repo",
            "title": "Optimize drawer",
            "primary_model": "claude-opus-4-6",
            "has_verification": True,
            "outcome": "completed",
            "heuristic_score": 5,
            "effective_score": 5,
            "tool_definitions": [],
            "messages": [
                {"role": "user", "content": "Read file and fix bug"},
                {
                    "role": "assistant",
                    "reasoning_content": "Inspecting target file.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "type": "function",
                            "function": {"name": "Read", "arguments": json.dumps({"file_path": "app.py"})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "tc_1", "content": big_content},
                {"role": "assistant", "content": "Fixed and verified."},
            ],
            "metadata": {},
        }

        with tempfile.TemporaryDirectory() as tmpd:
            train_p = Path(tmpd) / "train.jsonl"
            raw_train_bytes = (json.dumps({"messages": sample_row["messages"]}) + "\n").encode("utf-8") * 5
            train_p.write_bytes(raw_train_bytes)

            class _FakeStore:
                def get_session(self, sid: str) -> Any:
                    return dict(sample_row) if sid == "claude-code:opt-1" else None

                def get_export_run(self, run_id: int) -> Any:
                    return {"id": 1, "name": "opt-ds", "output_dir": tmpd} if run_id == 1 else None

            class _NoBindServer(DualProtocolHTTPServer):
                def server_bind(self) -> None:
                    self.server_name = "localhost"
                    self.server_port = 8430

                def server_activate(self) -> None:
                    pass

            handler_cls = create_handler(_FakeStore())  # type: ignore[arg-type]
            handler_cls.log_message = lambda self, fmt, *a: None  # type: ignore[assignment]
            srv = _NoBindServer(("127.0.0.1", 8430), handler_cls, ssl_context=None)

            def _raw_get(path_qs: str, accept_enc: str = "gzip") -> tuple[str, bytes]:
                c_sock, s_sock = socket.socketpair()
                th = threading.Thread(target=srv.process_request_thread, args=(s_sock, ("127.0.0.1", 51000)))
                th.start()
                req = (
                    f"GET {path_qs} HTTP/1.1\r\n"
                    f"Host: localhost\r\n"
                    f"Accept-Encoding: {accept_enc}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("utf-8")
                c_sock.sendall(req)
                buf = b""
                while True:
                    chunk = c_sock.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                c_sock.close()
                th.join(timeout=5)
                hdr_bytes, body_bytes = buf.split(b"\r\n\r\n", 1)
                return hdr_bytes.decode("latin1"), body_bytes

            # 1. ?view=archive with gzip -> compressed, skips sft_preview
            h_arch, b_arch = _raw_get("/api/sessions/claude-code%3Aopt-1?view=archive", "gzip, deflate")
            self.assertIn("Content-Encoding: gzip", h_arch)
            d_arch = json.loads(gz_mod.decompress(b_arch).decode("utf-8"))
            self.assertIsNone(d_arch["sft_preview"])
            self.assertEqual(len(d_arch["session"]["messages"]), 4)

            # 2. ?view=sft with gzip -> compressed, omits duplicate session.messages, unifies tools
            h_sft, b_sft = _raw_get("/api/sessions/claude-code%3Aopt-1?view=sft&reasoning=inline&tool_mode=unified", "gzip")
            self.assertIn("Content-Encoding: gzip", h_sft)
            d_sft = json.loads(gz_mod.decompress(b_sft).decode("utf-8"))
            self.assertTrue(d_sft["session"].get("messages_omitted"))
            self.assertEqual(d_sft["session"]["messages"], [])
            self.assertIsNotNone(d_sft["sft_preview"])
            self.assertEqual(d_sft["sft_preview"]["messages"][2]["tool_calls"][0]["function"]["name"], "read_file")

            # 3. Default (view omitted) with gzip;q=0 -> uncompressed & backward-compatible (both present)
            h_both, b_both = _raw_get("/api/sessions/claude-code%3Aopt-1", "gzip;q=0")
            self.assertNotIn("Content-Encoding: gzip", h_both)
            d_both = json.loads(b_both.decode("utf-8"))
            self.assertEqual(len(d_both["session"]["messages"]), 4)
            self.assertIsNotNone(d_both["sft_preview"])

            # 4. /download binary attachment must NOT be auto-gzipped even when Accept-Encoding: gzip is sent
            h_dl, b_dl = _raw_get("/api/exports/1/download?file=train", "gzip")
            self.assertNotIn("Content-Encoding: gzip", h_dl)
            self.assertEqual(b_dl, raw_train_bytes)
            srv.server_close()

        # 5. Single-connection reuse inside PostgresTraceStore.get_dashboard_stats()
        class _FakeCursorResult:
            def __init__(self, one: Any = None, many: Any = None):
                self._one = one
                self._many = many if many is not None else []

            def fetchone(self) -> Any:
                return self._one

            def fetchall(self) -> Any:
                return self._many

        class _FakeConn:
            def __enter__(self) -> "_FakeConn":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> _FakeCursorResult:
                if "scan_interval_sec" in sql:
                    return _FakeCursorResult(one={"value": 1800})
                if "llm_config" in sql:
                    return _FakeCursorResult(one={"value": {"enabled": True, "model": "GLM-5.3"}})
                if "COUNT(*) AS c" in sql:
                    return _FakeCursorResult(one={"c": 0})
                if "COUNT(*) AS total_sessions" in sql:
                    return _FakeCursorResult(one={"total_sessions": 10})
                if "worker_heartbeats" in sql:
                    return _FakeCursorResult(one={"mode": "idle", "active_items": []})
                return _FakeCursorResult(many=[])

        conn_opens = {"n": 0}
        ps = PostgresTraceStore.__new__(PostgresTraceStore)

        def _counted_connect(autocommit: bool = False) -> _FakeConn:
            conn_opens["n"] += 1
            return _FakeConn()

        ps.connect = _counted_connect  # type: ignore[method-assign]
        st_out = ps.get_dashboard_stats()
        self.assertEqual(conn_opens["n"], 1)
        self.assertEqual(st_out["scan_interval_sec"], 1800)

        # 6. Progressive 500-turn drawer windowing in dashboard.html
        node_bin = shutil.which("node")
        if node_bin:
            dash_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.html"
            js_prog = (
                'const fs=require("fs"),vm=require("vm");'
                f'const h=fs.readFileSync({json.dumps(str(dash_path))},"utf8");'
                'const js=h.match(/<script>([\\s\\S]*?)<\\/script>/)[1];'
                'const els={};'
                'const sb={console,setTimeout:()=>1,clearTimeout:()=>{},encodeURIComponent,decodeURIComponent,URLSearchParams,'
                'Option:function(){},navigator:{},localStorage:{getItem:()=>"",setItem:()=>{}},'
                'window:{innerWidth:1280,location:{protocol:"http:",host:"127.0.0.1:8430",pathname:"/",search:"",origin:"http://127.0.0.1:8430"},isSecureContext:false},'
                'fetch:async()=>({ok:true,json:async()=>({})}),'
                'document:{visibilityState:"visible",body:{style:{},appendChild:()=>{},removeChild:()=>{}},activeElement:null,'
                'addEventListener:()=>{},querySelectorAll:()=>[],querySelector:()=>({innerHTML:""}),'
                'createElement:()=>{let t="";return{set textContent(v){t=String(v||"");},get innerHTML(){return t.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");},style:{},setAttribute:()=>{},select:()=>{}};},'
                'getElementById:(id)=>els[id]||(els[id]={id,innerHTML:"",textContent:"",value:"archive",scrollTop:0,scrollHeight:1000,clientHeight:500,'
                'insertAdjacentHTML(pos,s){this.innerHTML+=s;},remove(){},addEventListener(){},'
                'classList:{add(){},remove(){},toggle(){},contains(){return false;}},options:[],add:()=>{},style:{}})}};'
                'vm.createContext(sb);vm.runInContext(js,sb);'
                'vm.runInContext("activeDrawerMsgs=Array.from({length:500},(_,i)=>({role:i%2?\\"assistant\\":\\"user\\",content:\\"turn \\"+i}));renderedTurnStart=0;renderedTurnLimit=DRAWER_INITIAL_TURNS;",sb);'
                'const initHtml=vm.runInContext("renderAllDrawerTurnsHtml()",sb);'
                'const initCards=(initHtml.match(/id="turn-card-/g)||[]).length;'
                'if(initCards!==120||!initHtml.includes("dTurnsMoreBar"))process.exit(10);'
                'vm.runInContext("jumpToDrawerEnd()",sb);'
                'const tailHtml=vm.runInContext("renderAllDrawerTurnsHtml()",sb);'
                'const tailCards=(tailHtml.match(/id="turn-card-/g)||[]).length;'
                'if(tailCards!==150||!tailHtml.includes("dTurnsPrevBar")||!tailHtml.includes("turn-card-499"))process.exit(11);'
            )
            proc2 = subprocess.run([node_bin, "-e", js_prog], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr or proc2.stdout)

    def test_dataset_builder_context_budget_3way_split_hygiene_and_preview_api(self) -> None:
        import socket
        import threading
        from src.db import PostgresTraceStore
        from src.server import DualProtocolHTTPServer, create_handler
        from src.sft_pipeline import validate_record

        # 1. Parallel fan-out tool turn (14 parallel Write calls, ~140k chars total) + harness scaffolding + Codex JS exec
        parallel_calls = []
        parallel_results = []
        for k in range(14):
            cid = f"pw_{k}"
            blob = f"// module_{k}\n" + ("export const val_" + str(k) + " = 12345;\n") * 320
            parallel_calls.append({
                "id": cid,
                "type": "function",
                "function": {
                    "name": "Write",
                    "arguments": json.dumps({"file_path": f"/workspace/project/src/mod_{k}.ts", "content": blob}),
                },
            })
            parallel_results.append({
                "role": "tool",
                "tool_call_id": cid,
                "content": f"Wrote mod_{k}.ts\n<system-reminder>Internal reminder {k}</system-reminder>",
            })

        def _make_repo_session(idx: int, repo_name: str, big: bool = False) -> dict:
            msgs = [
                {
                    "role": "user",
                    "content": f"<system-reminder>Stale memory</system-reminder>\nImplement feature {idx} in {repo_name}",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"ts_{idx}", "type": "function", "function": {"name": "ToolSearch", "arguments": '{"query":"mcp"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": f"ts_{idx}", "content": "Loaded MCP schema"},
            ]
            if big:
                msgs.append({"role": "assistant", "reasoning_content": "Writing modules.", "content": "", "tool_calls": parallel_calls})
                msgs.extend(parallel_results)
            msgs.extend([
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"cx_{idx}",
                            "type": "function",
                            "function": {
                                "name": "exec",
                                "arguments": json.dumps({
                                    "input": 'text(await tools.exec_command({cmd: "pytest -q", workdir: "/workspace/project"}))'
                                }),
                            },
                        },
                        {
                            "id": f"wb_{idx}",
                            "type": "function",
                            "function": {
                                "name": "exec",
                                "arguments": json.dumps({
                                    "input": 'text(await tools.web__run({open: [{ref_id: "https://example.com"}]}))'
                                }),
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"cx_{idx}",
                    "content": json.dumps([{"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\n12 passed in 0.08s"}]),
                },
                {
                    "role": "tool",
                    "tool_call_id": f"wb_{idx}",
                    "content": "<persisted-output>\nOutput too large (40KB). Full output saved to: /workspace/.claude/tool-results/tmp1.txt\n\nPreview (first 2KB):\nExample Domain Docs</persisted-output>",
                },
                {"role": "assistant", "content": f"Feature {idx} completed and verified."},
            ])
            return {
                "id": f"codex:builder-{idx}",
                "agent": "codex",
                "raw_session_id": f"builder-{idx}",
                "project": repo_name,
                "cwd": "/workspace/project",
                "primary_model": "gpt-5.6-sol",
                "has_verification": True,
                "outcome": "success",
                "effective_score": 5,
                "messages": msgs,
            }

        sessions = [
            _make_repo_session(1, "repo-alpha", big=True),
            _make_repo_session(2, "repo-beta", big=True),
            _make_repo_session(3, "repo-gamma", big=False),
            _make_repo_session(4, "repo-delta", big=False),
            _make_repo_session(5, "repo-epsilon", big=False),
        ]

        with tempfile.TemporaryDirectory() as tmpd:
            out_dir = Path(tmpd) / "builder_v2"
            rep = export_sft_dataset(
                sessions,
                output_dir=out_dir,
                reasoning_mode="inline",
                student_context=16384,
                valid_ratio=0.20,
                test_ratio=0.20,
                split_strategy="repo_grouped",
                tool_mode="unified",
                split_long_sessions=True,
                strip_harness_scaffolding=True,
                trust_pre_scrubbed=True,
            )
            # Every single emitted window must fit <= 16384 student_context!
            self.assertLessEqual(rep["estimated_tokens"]["max"], 16384)
            self.assertTrue(rep["holdout_leak_check"]["zero_conversation_overlap"])
            self.assertTrue(rep["holdout_leak_check"]["zero_repo_overlap"])
            self.assertGreater(rep["transform_counts"].get("harness_reminders_stripped", 0), 0)
            self.assertGreater(rep["transform_counts"].get("harness_meta_tools_dropped", 0), 0)
            self.assertGreater(rep["transform_counts"].get("persisted_outputs_cleaned", 0), 0)
            self.assertGreater(rep["transform_counts"].get("codex_outputs_unwrapped", 0), 0)

            train_r = [json.loads(l) for l in (out_dir / "train.jsonl").read_text("utf-8").splitlines() if l.strip()]
            valid_r = [json.loads(l) for l in (out_dir / "valid.jsonl").read_text("utf-8").splitlines() if l.strip()]
            test_r = [json.loads(l) for l in (out_dir / "test.jsonl").read_text("utf-8").splitlines() if l.strip()]
            self.assertGreater(len(train_r), 0)
            self.assertGreater(len(valid_r), 0)
            self.assertGreater(len(test_r), 0)

            all_emitted = train_r + valid_r + test_r
            dumped_all = json.dumps(all_emitted)
            self.assertNotIn("<system-reminder>", dumped_all)
            self.assertNotIn("ToolSearch", dumped_all)
            self.assertNotIn("/.claude/tool-results/", dumped_all)
            self.assertNotIn("tools.exec_command", dumped_all)
            for rec in all_emitted:
                self.assertEqual(validate_record(rec), [])
                self.assertLessEqual(rec["metadata"]["token_estimate"]["payload_tokens"], 16384)

            # Verify non-shell Codex JS call `tools.web__run` stayed `exec` while shell call became `bash` (`pytest -q`)
            used_tool_names = {
                tc["function"]["name"]
                for r in all_emitted
                for m in r["messages"]
                for tc in (m.get("tool_calls") or [])
            }
            self.assertIn("bash", used_tool_names)
            self.assertIn("exec", used_tool_names)

            # 2. Verify DB SQL filters (`max_score`, `exclude_failed_outcomes`, comma-separated `task_type`)
            ps = PostgresTraceStore.__new__(PostgresTraceStore)
            w_sql, w_params = ps._build_session_where({
                "min_score": 1,
                "max_score": 2,
                "exclude_failed_outcomes": True,
                "task_type": "bugfix,feature",
            })
            self.assertIn("effective_score <= %s", w_sql)
            self.assertIn("COALESCE(outcome, '') <> 'failure'", w_sql)
            self.assertIn("task_type = ANY(%s)", w_sql)
            self.assertIn(["bugfix", "feature"], w_params)

            # 3. Verify `/api/exports/<id>/preview` and `/api/exports/<id>/delete`
            runs_mem = {
                7: {
                    "id": 7,
                    "name": "builder_v2",
                    "output_dir": str(out_dir),
                    "report": rep,
                    "train_records": len(train_r),
                    "valid_records": len(valid_r),
                }
            }

            class _PreviewStore:
                def get_export_run(self, rid: int) -> Any:
                    return runs_mem.get(rid)

                def delete_export_run(self, rid: int) -> Any:
                    return runs_mem.pop(rid, None)

            class _NoBindSrv(DualProtocolHTTPServer):
                def server_bind(self) -> None:
                    self.server_name = "localhost"
                    self.server_port = 8430

                def server_activate(self) -> None:
                    pass

            h_cls = create_handler(_PreviewStore())  # type: ignore[arg-type]
            h_cls.log_message = lambda self, fmt, *a: None  # type: ignore[assignment]
            srv = _NoBindSrv(("127.0.0.1", 8430), h_cls, ssl_context=None)
            try:
                c1, s1 = socket.socketpair()
                t1 = threading.Thread(target=srv.process_request_thread, args=(s1, ("127.0.0.1", 52001)))
                t1.start()
                c1.sendall(b"GET /api/exports/7/preview?file=train&limit=2&offset=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                raw1 = b""
                while True:
                    ch = c1.recv(65536)
                    if not ch:
                        break
                    raw1 += ch
                c1.close()
                t1.join(timeout=5)
                prev_json = json.loads(raw1.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
                self.assertEqual(len(prev_json["records"]), min(2, len(train_r)))
                self.assertTrue(prev_json["files_status"]["train"]["exists"])

                c2, s2 = socket.socketpair()
                t2 = threading.Thread(target=srv.process_request_thread, args=(s2, ("127.0.0.1", 52002)))
                t2.start()
                body_del = b'{"delete_files": false}'
                req_del = (
                    b"POST /api/exports/7/delete HTTP/1.1\r\nHost: localhost\r\n"
                    b"Content-Type: application/json\r\nContent-Length: "
                    + str(len(body_del)).encode()
                    + b"\r\nConnection: close\r\n\r\n"
                    + body_del
                )
                c2.sendall(req_del)
                raw2 = b""
                while True:
                    ch = c2.recv(65536)
                    if not ch:
                        break
                    raw2 += ch
                c2.close()
                t2.join(timeout=5)
                del_json = json.loads(raw2.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
                self.assertTrue(del_json["ok"])
                self.assertNotIn(7, runs_mem)
            finally:
                srv.server_close()

    def test_export_prep_v181_assistant_tail_bpe_budget_failure_detector_lf_order_and_streaming(self) -> None:
        import socket
        import threading
        from src.db import PostgresTraceStore, detect_tech_tags
        from src.server import DualProtocolHTTPServer, create_handler
        from src.sft_pipeline import (
            apply_reasoning_mode,
            estimate_messages_bpe_tokens,
            estimate_text_bpe_tokens,
            prepare_portable_record,
            validate_record,
        )

        # -1. Verify open-ended, stack-agnostic tech stack auto-discovery & multi-stack SQL filter
        tags_multi = detect_tech_tags(
            [
                {"role": "user", "content": "Port MLX model to Swift and check Scala helper"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"Sources/Model.swift"}'}},
                        {"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"tools/Runner.scala"}'}},
                        {"id": "t3", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pytest && cargo test"}'}},
                    ],
                },
            ],
            project="mlx-audio",
        )
        for expected_tag in ("swift", "mlx", "python", "rust", "scala"):
            self.assertIn(expected_tag, tags_multi)
        ps_stack = PostgresTraceStore.__new__(PostgresTraceStore)
        st_sql, st_params = ps_stack._build_session_where({"tech_stack": "swift, mlx"})
        self.assertIn("tech_tags", st_sql)
        self.assertIn(["swift", "mlx"], st_params)

        # 0. Verify 1-token-per-digit BPE calibration & truncated/orphaned base64 scrubbing
        self.assertGreaterEqual(estimate_text_bpe_tokens("0123456789" * 100), 1000)
        orphan_b64 = "AbCdEfGh12345678+/90ZyXwVuTsRqPoNmLkJiHg" * 12  # 480-char high-entropy base64 tail
        b64_rec, b64_errs = prepare_portable_record({
            "id": "codex:b64-tail",
            "agent": "codex",
            "raw_session_id": "b64-tail",
            "project": "odo-ios",
            "primary_model": "gpt-5.6-codex",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": f"Screenshot:\n[Truncated from 346240 to ~65536 chars]\n\n{orphan_b64}\nFix layout"},
                {"role": "assistant", "content": "Fixed layout padding."},
            ],
        })
        self.assertEqual(b64_errs, [])
        assert b64_rec is not None
        self.assertIn("[BASE64_BLOB_OMITTED]", b64_rec["messages"][1]["content"])
        self.assertNotIn(orphan_b64[:80], b64_rec["messages"][1]["content"])

        # 1. Fix 5: Inline <think> in `content` (with empty `reasoning_content`) + empty <think></think> cleanup
        inline_think_msgs = [
            {"role": "user", "content": "Check status"},
            {"role": "assistant", "content": "<think>\nInspecting config.\n</think>\nConfig looks clean."},
            {"role": "assistant", "content": "<think>\n   \n</think>\nNo empty think wrapper left."},
        ]
        dropped_msgs = apply_reasoning_mode(inline_think_msgs, "drop")
        self.assertNotIn("<think>", json.dumps(dropped_msgs))
        field_msgs = apply_reasoning_mode(inline_think_msgs, "field")
        self.assertNotIn("<think>", field_msgs[1]["content"])
        self.assertEqual(field_msgs[1].get("reasoning_content"), "Inspecting config.")
        inline_msgs = apply_reasoning_mode(inline_think_msgs, "inline")
        self.assertIn("<think>\nInspecting config.\n</think>", inline_msgs[1]["content"])
        self.assertNotIn("<think>", inline_msgs[2]["content"])

        # 2. Fix 6a: Unified `edit_file` multi-edit (`Edits` -> `edits`, 1-item `Edits` flattened)
        ag_edit_session = {
            "id": "ag:multi-edit-1",
            "agent": "antigravity",
            "raw_session_id": "multi-edit-1",
            "project": "repo-ui",
            "primary_model": "claude-opus-4-6",
            "has_verification": True,
            "outcome": "success",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Apply single and multi edits to view.ts"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "ed_single",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "Path": "src/view.ts",
                                    "Edits": [{"Target": "const a = 1;", "Replacement": "const a = 2;"}],
                                    "ArtifactMetadata": {"UserFacing": False},
                                }),
                            },
                        },
                        {
                            "id": "ed_multi",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "Path": "src/view.ts",
                                    "Edits": [
                                        {"Target": "foo()", "Replacement": "bar()"},
                                        {"Target": "baz()", "Replacement": "qux()"},
                                    ],
                                }),
                            },
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "ed_single", "content": "Edited 1 block"},
                {"role": "tool", "tool_call_id": "ed_multi", "content": "Edited 2 blocks"},
                {"role": "assistant", "content": "Updated view.ts cleanly."},
            ],
        }
        rec_ag, errs_ag = prepare_portable_record(ag_edit_session, tool_mode="unified")
        self.assertEqual(errs_ag, [])
        assert rec_ag is not None
        self.assertEqual(rec_ag["metadata"]["token_estimate"]["method"], "bpe_calibrated_v2")
        ag_tcs = rec_ag["messages"][2]["tool_calls"]
        self.assertEqual(
            json.loads(ag_tcs[0]["function"]["arguments"]),
            {"path": "src/view.ts", "old_string": "const a = 1;", "new_string": "const a = 2;"},
        )
        self.assertEqual(
            json.loads(ag_tcs[1]["function"]["arguments"]),
            {
                "path": "src/view.ts",
                "edits": [
                    {"old_string": "foo()", "new_string": "bar()"},
                    {"old_string": "baz()", "new_string": "qux()"},
                ],
            },
        )
        edit_schema_props = rec_ag["tools"][0]["function"]["parameters"]["properties"]
        self.assertIn("edits", edit_schema_props)

        # 3. Fix 1 & Fix 2: Single mammoth turn with dense code/symbols splits into windows where 100% end on `assistant`
        #    (never `tool`), pass `validate_record`, carry `- Latest tool result:`, and obey budget even unsplit
        dense_code = ("const map = { k1: [1, 2, 3], k2: 'a/b/c' }; // dense symbols\n") * 260
        mammoth_steps: list[dict] = [{"role": "user", "content": "Refactor 6 modules and run tests"}]
        for s_idx in range(6):
            cid = f"st_{s_idx}"
            mammoth_steps.append({
                "role": "assistant",
                "reasoning_content": f"Step {s_idx}: inspecting and updating module {s_idx}.",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": f"src/m{s_idx}.ts", "content": dense_code}),
                        },
                    }
                ],
            })
            mammoth_steps.append({
                "role": "tool",
                "tool_call_id": cid,
                "content": f"Exit code: 0\nWrote src/m{s_idx}.ts ({len(dense_code)} bytes)\n" + dense_code[:2400],
            })
        # Also test trailing unfollowed `tool` message at the very end of raw transcript
        mammoth_steps.append({
            "role": "assistant",
            "reasoning_content": "Running final test check.",
            "content": "",
            "tool_calls": [{"id": "st_final", "type": "function", "function": {"name": "bash", "arguments": '{"command":"npm test"}'}}],
        })
        mammoth_steps.append({"role": "tool", "tool_call_id": "st_final", "content": "Exit code: 0\nAll 6 suites pass"})

        mammoth_session = {
            "id": "codex:mammoth-1",
            "agent": "codex",
            "raw_session_id": "mammoth-1",
            "project": "repo-mammoth",
            "primary_model": "gpt-5.6-codex",
            "has_verification": True,
            "outcome": "success",
            "effective_score": 5,
            "messages": mammoth_steps,
        }

        # Verify `validate_record` explicitly rejects records ending on `role == "tool"`
        bad_tail_rec = {
            "schema_version": "opencode-sft/v2",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
            "tools": [{"type": "function", "function": {"name": "bash", "description": "sh", "parameters": {"type": "object", "properties": {}}}}],
        }
        self.assertIn("must_end_on_assistant", validate_record(bad_tail_rec))

        # 4. Fix 3 & Fix 4: False-positive guard on `Exit code: 0` & `read_file` with `"error"` vs real `Exit code: 1`,
        #    plus LLaMA-Factory causal `<think>` BEFORE `function_call`
        codex_mixed_session = {
            "id": "codex:pref-clean-and-err",
            "agent": "codex",
            "raw_session_id": "pref-clean-and-err",
            "project": "repo-errors",
            "primary_model": "gpt-5.6-codex",
            "has_verification": True,
            "outcome": "success",
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": "Inspect error_handler.py and run unit tests"},
                {
                    "role": "assistant",
                    "reasoning_content": "First read error_handler.py.",
                    "content": "",
                    "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"error_handler.py"}'}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "r1",
                    "content": 'File "error_handler.py"\nclass DomainError(Exception):\n    """warning and error wrapper"""\n    raise ValueError("sample")\n',
                },
                {
                    "role": "assistant",
                    "reasoning_content": "List directory via bash.",
                    "content": "",
                    "tool_calls": [{"id": "b_ok", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls -la"}'}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "b_ok",
                    "content": "Exit code: 0\nWall time: 0.2 seconds\nOutput:\nerror_handler.py\ntest_error_handler.py\n",
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Run wrong pytest target.",
                    "content": "",
                    "tool_calls": [{"id": "b_fail", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pytest missing_test.py"}'}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "b_fail",
                    "content": "Exit code: 1\nWall time: 0.4 seconds\nOutput:\nERROR: file or directory not found: missing_test.py\n",
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Run test_error_handler.py instead.",
                    "content": "",
                    "tool_calls": [{"id": "b_pass", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pytest test_error_handler.py"}'}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "b_pass",
                    "content": "Exit code: 0\nWall time: 0.3 seconds\nOutput:\n3 passed in 0.04s\n",
                },
                {"role": "assistant", "reasoning_content": "All tests green.", "content": "Verified error_handler.py passes all 3 tests."},
            ],
        }

        with tempfile.TemporaryDirectory() as tmpd:
            base = Path(tmpd)

            # Windowed SFT at 16k: 100% end on assistant, carry Latest tool result handoff, and stay <= 16384 BPE est
            out_win = base / "sft_win"
            # Pre-plant stale files to verify cleanup when valid_ratio=0.0 and format='sft'
            out_win.mkdir(parents=True, exist_ok=True)
            (out_win / "valid.jsonl").write_text("", encoding="utf-8")
            (out_win / "test.jsonl").write_text('{"stale":true}\n', encoding="utf-8")
            (out_win / "dataset_info.json").write_text('{"stale":true}\n', encoding="utf-8")

            rep_win = export_sft_dataset(
                [mammoth_session],
                output_dir=out_win,
                reasoning_mode="inline",
                student_context=16384,
                valid_ratio=0.0,
                test_ratio=0.0,
                tool_mode="unified",
                split_long_sessions=True,
                trust_pre_scrubbed=True,
            )
            self.assertGreaterEqual(rep_win["train_records"], 2)
            self.assertEqual(rep_win["valid_records"], 0)
            self.assertFalse((out_win / "valid.jsonl").exists())
            self.assertFalse((out_win / "test.jsonl").exists())
            self.assertFalse((out_win / "dataset_info.json").exists())
            self.assertNotIn("valid", rep_win["files"])

            win_rows = [json.loads(l) for l in (out_win / "train.jsonl").read_text("utf-8").splitlines() if l.strip()]
            for wr in win_rows:
                self.assertEqual(wr["messages"][-1]["role"], "assistant")
                self.assertEqual(validate_record(wr), [])
                bpe_est = estimate_messages_bpe_tokens(wr["messages"], wr["tools"])
                self.assertLessEqual(bpe_est, 16384)
                self.assertLessEqual(wr["metadata"]["token_estimate"]["payload_tokens"], 16384)
            self.assertTrue(any("Latest tool result:" in wr["messages"][1]["content"] for wr in win_rows[1:]))

            # Unsplit SFT (`split_long_sessions=False`): still strictly enforces <= 16384 budget & assistant tail!
            out_unsplit = base / "sft_unsplit"
            rep_unsplit = export_sft_dataset(
                [mammoth_session],
                output_dir=out_unsplit,
                reasoning_mode="inline",
                student_context=16384,
                valid_ratio=0.0,
                tool_mode="unified",
                split_long_sessions=False,
                trust_pre_scrubbed=True,
            )
            self.assertEqual(rep_unsplit["train_records"], 1)
            self.assertLessEqual(rep_unsplit["estimated_tokens"]["max"], 16384)
            unsplit_rec = json.loads((out_unsplit / "train.jsonl").read_text("utf-8").splitlines()[0])
            self.assertEqual(unsplit_rec["messages"][-1]["role"], "assistant")
            self.assertEqual(validate_record(unsplit_rec), [])

            # Preference & PRM: ONLY `b_fail` (`Exit code: 1`) is treated as failed — NOT `r1` (`read_file`) or `b_ok` (`Exit code: 0`)!
            out_pref = base / "pref_strict"
            rep_pref = export_sft_dataset(
                [codex_mixed_session],
                output_dir=out_pref,
                dataset_format="preference",
                reasoning_mode="inline",
                tool_mode="unified",
                valid_ratio=0.0,
                trust_pre_scrubbed=True,
            )
            self.assertEqual(rep_pref["train_records"], 1)
            only_pair = json.loads((out_pref / "train.jsonl").read_text("utf-8").splitlines()[0])
            self.assertIn("missing_test.py", only_pair["rejected"])
            self.assertIn("test_error_handler.py", only_pair["chosen"])

            out_prm = base / "prm_strict"
            export_sft_dataset(
                [codex_mixed_session],
                output_dir=out_prm,
                dataset_format="prm",
                reasoning_mode="inline",
                tool_mode="unified",
                valid_ratio=0.0,
                trust_pre_scrubbed=True,
            )
            prm_rec = json.loads((out_prm / "train.jsonl").read_text("utf-8").splitlines()[0])
            # Steps: [read_file -> True, ls (Exit code 0) -> True, pytest missing (Exit code 1) -> False, pytest ok -> True, final summary -> True]
            self.assertEqual(prm_rec["labels"], [True, True, False, True, True])

            # LLaMA-Factory: `<think>` is emitted BEFORE `function_call`, never after `observation`!
            out_lf = base / "lf_causal"
            export_sft_dataset(
                [codex_mixed_session],
                output_dir=out_lf,
                dataset_format="llama_factory",
                reasoning_mode="inline",
                tool_mode="unified",
                valid_ratio=0.0,
                trust_pre_scrubbed=True,
            )
            lf_rec = json.loads((out_lf / "train.jsonl").read_text("utf-8").splitlines()[0])
            lf_convs = lf_rec["conversations"]
            self.assertEqual(len(lf_convs) % 2, 0)
            think_idx = next(i for i, t in enumerate(lf_convs) if "First read error_handler.py." in t["value"])
            fc_idx = next(i for i, t in enumerate(lf_convs) if t["from"] == "function_call" and "error_handler.py" in t["value"])
            obs_idx = next(i for i, t in enumerate(lf_convs) if t["from"] == "observation" and "DomainError" in t["value"])
            self.assertLess(think_idx, fc_idx)
            self.assertLess(fc_idx, obs_idx)
            ds_info = json.loads((out_lf / "dataset_info.json").read_text("utf-8"))
            self.assertIn("lf_causal_train", ds_info)
            self.assertNotIn("lf_causal_valid", ds_info)

            # 5. Server streaming GET + HEAD `/api/exports/<id>/download`, 400 checks, and shared-dir delete guard
            train_bytes = (out_win / "train.jsonl").read_bytes()
            runs_db = {
                10: {"id": 10, "name": "sft_win_old", "output_dir": str(out_win), "report": rep_win, "train_records": len(win_rows), "valid_records": 0},
                11: {"id": 11, "name": "sft_win_new", "output_dir": str(out_win), "report": rep_win, "train_records": len(win_rows), "valid_records": 0},
            }

            class _StreamStore:
                seen_state = {"seen_version": "", "seen_remote_version": ""}

                def get_seen_version(self) -> Dict[str, str]:
                    return dict(self.seen_state)

                def set_seen_version(self, version: str, remote_version: str = "") -> Dict[str, str]:
                    if version:
                        self.seen_state["seen_version"] = version
                    if remote_version:
                        self.seen_state["seen_remote_version"] = remote_version
                    return dict(self.seen_state)

                def get_export_run(self, rid: int) -> Any:
                    return runs_db.get(rid)

                def delete_export_run(self, rid: int) -> Any:
                    popped = runs_db.pop(rid, None)
                    if not popped:
                        return None
                    rem = sum(1 for r in runs_db.values() if r.get("output_dir") == popped.get("output_dir"))
                    return {**popped, "shared_dir_remaining": rem}

            class _NoBind(DualProtocolHTTPServer):
                def server_bind(self) -> None:
                    self.server_name = "localhost"
                    self.server_port = 8430

                def server_activate(self) -> None:
                    pass

            def _raw_req(req_bytes: bytes) -> bytes:
                c, s = socket.socketpair()
                th = threading.Thread(target=srv2.process_request_thread, args=(s, ("127.0.0.1", 52100)))
                th.start()
                c.sendall(req_bytes)
                buf = b""
                while True:
                    chunk = c.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                c.close()
                th.join(timeout=5)
                return buf

            h_cls2 = create_handler(_StreamStore())  # type: ignore[arg-type]
            h_cls2.log_message = lambda self, fmt, *a: None  # type: ignore[assignment]
            srv2 = _NoBind(("127.0.0.1", 8430), h_cls2, ssl_context=None)
            try:
                # Invalid run ID & invalid file key -> 400
                r_bad_id = _raw_req(b"GET /api/exports/notanid/download?file=train HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                self.assertIn(b"HTTP/1.0 400", r_bad_id[:20].replace(b"HTTP/1.1", b"HTTP/1.0"))
                r_bad_file = _raw_req(b"GET /api/exports/11/download?file=bogus HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                self.assertIn(b"400", r_bad_file.splitlines()[0])

                # HEAD download -> 200, exact Content-Length, empty body
                r_head = _raw_req(b"HEAD /api/exports/11/download?file=train HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                head_hdrs, head_body = r_head.split(b"\r\n\r\n", 1)
                self.assertIn(b"200", head_hdrs.splitlines()[0])
                self.assertIn(f"Content-Length: {len(train_bytes)}".encode(), head_hdrs)
                self.assertEqual(head_body, b"")

                # Streaming GET download -> exact byte match
                r_get = _raw_req(b"GET /api/exports/11/download?file=train HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                _, get_body = r_get.split(b"\r\n\r\n", 1)
                self.assertEqual(get_body, train_bytes)

                # Deleting run #10 when run #11 still shares `out_win` MUST NOT delete `out_win` on disk!
                del_b = b'{"delete_files": true}'
                r_del10 = _raw_req(
                    b"POST /api/exports/10/delete HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(del_b)).encode()
                    + b"\r\nConnection: close\r\n\r\n"
                    + del_b
                )
                d10 = json.loads(r_del10.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
                self.assertTrue(d10["ok"])
                self.assertFalse(d10["files_deleted"])
                self.assertTrue((out_win / "train.jsonl").is_file())

                # Verify once-per-version server-side What's New seen persistence (`POST /api/version/seen` -> `GET /api/version`)
                seen_b = b'{"version": "1.8.1"}'
                r_seen = _raw_req(
                    b"POST /api/version/seen HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(seen_b)).encode()
                    + b"\r\nConnection: close\r\n\r\n"
                    + seen_b
                )
                d_seen = json.loads(r_seen.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
                self.assertTrue(d_seen["ok"])
                self.assertEqual(d_seen["seen_version"], "1.8.1")

                r_ver = _raw_req(b"GET /api/version HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                d_ver = json.loads(r_ver.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
                self.assertEqual(d_ver["seen_version"], "1.8.1")
            finally:
                srv2.server_close()

    def test_group1_parsers_pricing_signals_health_family_and_drawer_minimap(self) -> None:
        import shutil
        import socket
        import subprocess
        import threading
        from src.curation import detect_trajectory_signals, parse_verdict
        from src.db import PostgresTraceStore
        from src.parsers.claude_code import parse_claude_file
        from src.parsers.codex import parse_codex_file
        from src.pricing import estimate_session_cost
        from src.server import DualProtocolHTTPServer, create_handler
        from src.sft_pipeline import prepare_portable_record

        # 1. Pricing Engine: Claude uncached+cache vs Codex inclusive input_tokens vs Local $0 + >200k per-turn check
        local_cost = estimate_session_cost("GLM-5.3-Flash-EXL3", input_tokens=500_000, output_tokens=50_000)
        self.assertTrue(local_cost["is_local"])
        self.assertEqual(local_cost["estimated_cost_usd"], 0.0)
        free_cost = estimate_session_cost("nemotron-3.5-super-vl-free", input_tokens=500_000, output_tokens=50_000)
        self.assertTrue(free_cost["is_local"])
        self.assertEqual(free_cost["estimated_cost_usd"], 0.0)

        opus_cost = estimate_session_cost(
            "claude-opus-4-6",
            agent="claude-code",
            input_tokens=100_000,
            output_tokens=20_000,
            cache_read_tokens=900_000,
            cache_write_tokens=100_000,
            assistant_turn_count=20,
            usage_breakdown={"cache_creation_5m_tokens": 50_000, "cache_creation_1h_tokens": 50_000},
        )
        self.assertFalse(opus_cost["is_local"])
        self.assertGreater(opus_cost["estimated_cost_usd"], 1.0)
        self.assertGreater(opus_cost["cache_savings_usd"], 2.5)
        self.assertGreater(opus_cost["cache_hit_ratio"], 0.75)

        codex_cost = estimate_session_cost(
            "gpt-5.3-codex",
            agent="codex",
            input_tokens=1_000_000,  # OpenAI includes cached_tokens inside input_tokens!
            output_tokens=50_000,
            cache_read_tokens=800_000,
            assistant_turn_count=25,
        )
        # Uncached input = 200k ($0.35) + 800k cached ($0.14) + 50k out ($0.70) = $1.19 (vs $2.45 uncached -> ~$1.26 saved)
        self.assertAlmostEqual(codex_cost["estimated_cost_usd"], 1.19, places=2)
        self.assertGreater(codex_cost["cache_savings_usd"], 1.20)

        # 2. Deterministic Signals (`doom_loop`, `edit_without_read`, `unverified_edits`) + Multi-Axis Judge Verdict
        loop_msgs = [
            {"role": "user", "content": "Patch src/missing.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"src/missing.py","old_string":"a","new_string":"b"}'}}]},
            {"role": "tool", "tool_call_id": "e1", "is_error": True, "content": "Error: old_string not found"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "e2", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"src/missing.py","old_string":"a","new_string":"b"}'}}]},
            {"role": "tool", "tool_call_id": "e2", "is_error": True, "content": "Error: old_string not found"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "e3", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"src/missing.py","old_string":"a","new_string":"b"}'}}]},
            {"role": "tool", "tool_call_id": "e3", "is_error": True, "content": "Error: old_string not found"},
            {"role": "assistant", "content": "Tried editing."},
        ]
        sig_res = detect_trajectory_signals(loop_msgs)
        self.assertIn("doom_loop", sig_res["flags"])
        self.assertIn("edit_without_read", sig_res["flags"])
        self.assertIn("unverified_edits", sig_res["flags"])
        self.assertTrue(len(sig_res["doom_loop_turns"]) >= 3)

        multi_v = parse_verdict(json.dumps({
            "reason": "Completed after redundant reads and user nudge.",
            "score": 4,
            "completed": True,
            "task_type": "bugfix",
            "difficulty": "medium",
            "tool_efficiency": "low",
            "tool_correctness": "partial",
            "user_frustration": "resolved",
            "goal_completeness": "full",
            "topic": "Fix parser bug",
            "pii_clean": True,
            "pii_findings": [],
            "pii_replacements": [],
        }))
        assert multi_v is not None
        self.assertEqual(multi_v["tool_efficiency"], "low")
        self.assertEqual(multi_v["tool_correctness"], "partial")
        self.assertEqual(multi_v["user_frustration"], "resolved")
        self.assertEqual(multi_v["goal_completeness"], "full")

        # 3. Parser Hardening: Codex (`reasoning_text` + `mcp_call` + `local_shell_call` + `web_search_call` + `token_count`)
        #    & Claude Code (`redacted_thinking` + `server_tool_use` + `web_search_tool_result` + 5m/1h cache tiers)
        with tempfile.TemporaryDirectory() as tmpd:
            codex_fp = Path(tmpd) / "rollout-2026-12-20T01-00-00-cx99.jsonl"
            codex_events = [
                {"timestamp": "2026-12-20T01:00:00Z", "type": "session_meta", "payload": {"id": "cx99", "cwd": "/workspace/demo", "model": "gpt-5.3-codex"}},
                {"timestamp": "2026-12-20T01:00:01Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Search docs, query MCP, and run shell test"}]}},
                {"timestamp": "2026-12-20T01:00:02Z", "type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan steps"}], "content": [{"type": "reasoning_text", "text": "Detailed trace check"}]}},
                {"timestamp": "2026-12-20T01:00:03Z", "type": "response_item", "payload": {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"query": "mlx lora docs"}}},
                {"timestamp": "2026-12-20T01:00:04Z", "type": "response_item", "payload": {"type": "mcp_call", "id": "mcp_1", "server_label": "wiki", "name": "lookup", "arguments": '{"page":"mlx"}', "output": "MLX LoRA flags"}},
                {"timestamp": "2026-12-20T01:00:05Z", "type": "response_item", "payload": {"type": "local_shell_call", "call_id": "sh_1", "action": {"command": ["pytest", "-q"], "working_directory": "/workspace/demo"}}},
                {"timestamp": "2026-12-20T01:00:06Z", "type": "response_item", "payload": {"type": "local_shell_call_output", "call_id": "sh_1", "output": "5 passed in 0.1s"}},
                {"timestamp": "2026-12-20T01:00:07Z", "type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All 5 tests pass after checking docs."}]}},
                {"timestamp": "2026-12-20T01:00:08Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 12000, "cached_input_tokens": 9000, "output_tokens": 800, "reasoning_output_tokens": 300}}}},
            ]
            codex_fp.write_text("\n".join(json.dumps(e) for e in codex_events) + "\n", encoding="utf-8")
            cx_sessions = parse_codex_file(str(codex_fp))
            self.assertEqual(len(cx_sessions), 1)
            cx_s = cx_sessions[0]
            self.assertEqual(cx_s.input_tokens, 12000)
            self.assertEqual(cx_s.cache_read_tokens, 9000)
            self.assertEqual(cx_s.output_tokens, 800)
            self.assertIn("web_search", cx_s.tools_used)
            self.assertIn("mcp__wiki__lookup", cx_s.tools_used)
            self.assertIn("local_shell", cx_s.tools_used)
            self.assertIn("Detailed trace check", json.dumps(cx_s.messages))
            # Confirm `local_shell` unifies cleanly to `bash` in SFT export!
            cx_sft, cx_errs = prepare_portable_record(cx_s.__dict__, tool_mode="unified", reasoning_mode="inline")
            self.assertEqual(cx_errs, [])
            assert cx_sft is not None
            self.assertIn("bash", [t["function"]["name"] for t in cx_sft["tools"]])

            cc_fp = Path(tmpd) / "cc-websearch.jsonl"
            cc_events = [
                {"type": "user", "sessionId": "cc-ws-1", "cwd": "/workspace/ccapp", "timestamp": "2026-12-20T02:00:00Z", "message": {"role": "user", "content": "Check Swift 6 docs"}},
                {
                    "type": "assistant",
                    "sessionId": "cc-ws-1",
                    "cwd": "/workspace/ccapp",
                    "timestamp": "2026-12-20T02:00:02Z",
                    "message": {
                        "id": "msg_cc_1",
                        "role": "assistant",
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 2000,
                            "output_tokens": 400,
                            "cache_read_input_tokens": 15000,
                            "cache_creation_input_tokens": 3000,
                            "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000},
                        },
                        "content": [
                            {"type": "redacted_thinking", "data": "encrypted_blob"},
                            {"type": "server_tool_use", "id": "srv_ws_1", "name": "web_search", "input": {"query": "Swift 6 Sendable"}},
                            {"type": "web_search_tool_result", "tool_use_id": "srv_ws_1", "content": [{"type": "web_search_result", "title": "Swift Concurrency Guide", "url": "https://swift.org/concurrency"}]},
                            {"type": "text", "text": "Verified Swift 6 Sendable rules from swift.org."},
                        ],
                    },
                },
            ]
            cc_fp.write_text("\n".join(json.dumps(e) for e in cc_events) + "\n", encoding="utf-8")
            cc_sessions = parse_claude_file(str(cc_fp))
            self.assertEqual(len(cc_sessions), 1)
            cc_s = cc_sessions[0]
            self.assertTrue(cc_s.has_thinking)
            self.assertNotIn("Redacted thinking", json.dumps(cc_s.messages))
            self.assertIn("web_search", cc_s.tools_used)
            self.assertEqual(cc_s.metadata["usage_breakdown"]["cache_creation_1h_tokens"], 2000)

        # 4. DB SQL Signal Filters + `/api/health/checks` + `/api/sessions/<id>` `family`
        ps = PostgresTraceStore.__new__(PostgresTraceStore)
        sig_sql, sig_params = ps._build_session_where({
            "exclude_doom_loops": True,
            "exclude_frustrated": True,
            "signal": "edit_without_read",
            "min_tool_efficiency": "medium",
        })
        self.assertIn("doom_loop", sig_sql)
        self.assertIn("user_frustration", sig_sql)
        self.assertIn("tool_efficiency", sig_sql)
        self.assertIn("edit_without_read", sig_params)

        class _FamHealthStore:
            def get_corpus_health_checks(self) -> Dict[str, Any]:
                return {"status": "healthy", "checked_sessions": 42, "checks": [{"id": "worker_alive", "severity": "ok", "failing_count": 0}]}

            def get_session(self, sid: str) -> Any:
                if sid == "cc:parent-1":
                    return {
                        "id": "cc:parent-1",
                        "agent": "claude-code",
                        "raw_session_id": "parent-1",
                        "parent_session_id": None,
                        "project": "demo",
                        "primary_model": "claude-opus-4-6",
                        "messages": [{"role": "user", "content": "Spawn helper"}, {"role": "assistant", "content": "Done."}],
                    }
                return None

            def get_session_family(self, sid: str, parent_sid: Any = None) -> Dict[str, Any]:
                return {
                    "parent": None,
                    "children": [{"id": "cc:child-1", "agent": "claude-code", "title": "Subagent Worker", "effective_score": 5, "message_count": 12}],
                }

        class _NoBindFam(DualProtocolHTTPServer):
            def server_bind(self) -> None:
                self.server_name = "localhost"
                self.server_port = 8430

            def server_activate(self) -> None:
                pass

        h_fam = create_handler(_FamHealthStore())  # type: ignore[arg-type]
        h_fam.log_message = lambda self, fmt, *a: None  # type: ignore[assignment]
        srv_fam = _NoBindFam(("127.0.0.1", 8430), h_fam, ssl_context=None)
        try:
            for req_path, check_fn in [
                ("/api/health/checks", lambda d: self.assertEqual(d["status"], "healthy")),
                ("/api/sessions/cc%3Aparent-1?view=archive", lambda d: self.assertEqual(d["family"]["children"][0]["id"], "cc:child-1")),
            ]:
                c, s = socket.socketpair()
                th = threading.Thread(target=srv_fam.process_request_thread, args=(s, ("127.0.0.1", 52200)))
                th.start()
                c.sendall(f"GET {req_path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
                raw = b""
                while True:
                    ch = c.recv(65536)
                    if not ch:
                        break
                    raw += ch
                c.close()
                th.join(timeout=5)
                check_fn(json.loads(raw.split(b"\r\n\r\n", 1)[1].decode("utf-8")))
        finally:
            srv_fam.server_close()

        # 5. Dashboard JS VM Check: `fmtUsd` + 5,000-turn lazy in-drawer search & re-windowing jump
        node_bin = shutil.which("node")
        if node_bin:
            js_test = r"""
            const fs = require('fs');
            const vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            function mkEl() {
              return {
                style: {}, classList: { add(){}, remove(){}, toggle(){}, contains(){ return false; } },
                addEventListener(){}, removeEventListener(){}, querySelector(){ return mkEl(); },
                querySelectorAll(){ return []; },
                getContext(){ return { save(){}, scale(){}, restore(){}, clearRect(){}, fillRect(){}, strokeRect(){} }; },
                getBoundingClientRect(){ return { width: 600, height: 44, top: 0, left: 0 }; },
                scrollIntoView(){}, scrollTo(){}, setAttribute(){}, appendChild(){}, insertAdjacentHTML(){},
                scrollTop: 0, offsetHeight: 80, offsetWidth: 600, clientWidth: 600, width: 600, height: 44,
                innerHTML: '', textContent: '', value: '', options: [], dataset: {},
              };
            }
            const sandbox = {
              console, setTimeout: () => 1, clearTimeout(){}, setInterval: () => 1, clearInterval(){},
              fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
              URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
              localStorage: { getItem: () => '1.9.0', setItem(){} },
              history: { replaceState(){} },
              navigator: { clipboard: { writeText: () => Promise.resolve() } },
              window: { innerWidth: 1280, devicePixelRatio: 1, location: { search: '', hash: '', protocol: 'http:', host: 'localhost:8430', pathname: '/', origin: 'http://localhost:8430' }, addEventListener(){} },
              document: {
                cookie: '', body: mkEl(), activeElement: null,
                getElementById: id => (els[id] = els[id] || mkEl()),
                querySelector: () => mkEl(),
                querySelectorAll: () => [],
                addEventListener(){},
                createElement: () => mkEl(),
              },
            };
            vm.createContext(sandbox);
            vm.runInContext(script, sandbox);
            if (sandbox.fmtUsd(0) !== '$0.00') throw new Error('fmtUsd(0) failed: ' + sandbox.fmtUsd(0));
            if (sandbox.fmtUsd(12.345) !== '$12.35') throw new Error('fmtUsd(12.345) failed: ' + sandbox.fmtUsd(12.345));
            vm.runInContext(`
              activeSessionId = 'codex%3Abig';
              activeDrawerMsgs = Array.from({length: 5000}, (_, i) => ({
                role: i % 2 === 0 ? 'user' : 'assistant',
                content: i === 4321 ? 'UNIQUE_NEEDLE_TOKEN_XYZ fixed' : ('turn ' + i),
              }));
              renderedTurnStart = 0;
              renderedTurnLimit = 120;
              drawerTurnSearchTexts = null;
              buildDrawerTurnMeta(activeDrawerMsgs, { doom_loop_turns: [12, 13] });
              drawDrawerMinimap();
              runDrawerTurnSearch('unique_needle_token_xyz');
              if (drawerSearchMatches.length !== 1 || drawerSearchMatches[0] !== 4321) {
                throw new Error('Expected exact match at 4321, got ' + JSON.stringify(drawerSearchMatches));
              }
              if (renderedTurnStart > 4321 || renderedTurnLimit <= 4321) {
                throw new Error('Expected window to jump around turn 4321, got ' + renderedTurnStart + '..' + renderedTurnLimit);
              }
              const linHtml = renderSessionLineageHtml({
                parent: { id: 'antigravity:p1', title: 'Parent Goal', primary_model: 'gemini-3-pro', message_count: 40, effective_score: 5, estimated_cost_usd: 1.42 },
                children: [{ id: 'antigravity:c1', title: 'Child Scout', primary_model: 'gemini-3-flash', message_count: 10, effective_score: 4, estimated_cost_usd: 0.12 }],
              });
              if (!linHtml.includes('Parent Session:') || !linHtml.includes('Child Scout')) {
                throw new Error('Lineage HTML missing parent/child links');
              }
            `, sandbox);
            """
            proc_js = subprocess.run([node_bin, "-e", js_test], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc_js.returncode, 0, msg=proc_js.stderr or proc_js.stdout)

    def test_v1100_tech_stack_pins_apple_398d_tls_repair_and_mobileconfig(self) -> None:
        import plistlib
        import shutil
        import subprocess
        import threading
        import urllib.request
        from src.db import normalize_tech_tag
        from src.server import (
            DualProtocolHTTPServer,
            build_apple_ca_mobileconfig,
            create_handler,
            ensure_ssl_context,
            inspect_tls_certificate,
        )

        # 1. Tech tag normalization aliases (.NET / C# / Next.js / C++ / Tailwind CSS)
        self.assertEqual(normalize_tech_tag(".NET"), "dotnet")
        self.assertEqual(normalize_tech_tag("C#"), "dotnet")
        self.assertEqual(normalize_tech_tag("Next.js"), "nextjs")
        self.assertEqual(normalize_tech_tag("C++"), "cpp")
        self.assertEqual(normalize_tech_tag("Tailwind CSS"), "tailwind")
        self.assertEqual(normalize_tech_tag("SwiftUI"), "swiftui")
        self.assertIsNone(normalize_tech_tag("   "))

        # 2. Apple/Chrome 398-day TLS auto-repair preserving existing LAN + Tailscale SANs & identical Root CA
        openssl_bin = shutil.which("openssl")
        with tempfile.TemporaryDirectory() as tmpd:
            cdir = Path(tmpd) / "certs"
            cdir.mkdir(parents=True, exist_ok=True)
            if openssl_bin:
                # Mint a Local CA + oversized 825-day leaf cert with LAN & Tailscale SANs (simulating pre-v1.10.0)
                ca_key = cdir / "ca.key"
                ca_crt = cdir / "ca.crt"
                leaf_key = cdir / "tls.key"
                leaf_crt = cdir / "tls.crt"
                csr = cdir / "tls.csr"
                ext = cdir / "tls.ext"
                if self._shared_rsa_key_pem:
                    ca_key.write_bytes(self._shared_rsa_key_pem)
                else:
                    subprocess.run([openssl_bin, "genrsa", "-out", str(ca_key), "2048"], check=True, capture_output=True)
                subprocess.run(
                    [
                        openssl_bin, "req", "-x509", "-new", "-nodes", "-key", str(ca_key),
                        "-sha256", "-days", "3650",
                        "-subj", "/CN=Agent Trace Collector Local CA/O=Agent Trace Collector",
                        "-addext", "basicConstraints=critical,CA:TRUE",
                        "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                        "-out", str(ca_crt),
                    ],
                    check=True, capture_output=True,
                )
                orig_ca_bytes = ca_crt.read_bytes()
                ext.write_text(
                    "basicConstraints=CA:FALSE\n"
                    "subjectAltName=DNS:localhost,DNS:collector-box.local,DNS:collector.tailnet-demo.ts.net,IP:127.0.0.1,IP:192.168.1.50,IP:100.64.0.42\n"
                    "extendedKeyUsage=serverAuth\n"
                    "keyUsage=digitalSignature,keyEncipherment\n",
                    encoding="utf-8",
                )
                if self._shared_rsa_key_pem:
                    leaf_key.write_bytes(self._shared_rsa_key_pem)
                else:
                    subprocess.run([openssl_bin, "genrsa", "-out", str(leaf_key), "2048"], check=True, capture_output=True)
                subprocess.run([openssl_bin, "req", "-new", "-key", str(leaf_key), "-subj", "/CN=Agent Trace Collector", "-out", str(csr)], check=True, capture_output=True)
                subprocess.run(
                    [openssl_bin, "x509", "-req", "-in", str(csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(leaf_crt), "-days", "825", "-sha256", "-extfile", str(ext)],
                    check=True, capture_output=True,
                )
                before_info = inspect_tls_certificate(cdir)
                self.assertFalse(before_info["apple_398d_compliant"])
                self.assertGreater(before_info["validity_days"], 800)

                # Calling ensure_ssl_context must auto-reissue to <=397 days while preserving Root CA & all SANs!
                ctx = ensure_ssl_context(cdir)
                self.assertIsNotNone(ctx)
                self.assertEqual(ca_crt.read_bytes(), orig_ca_bytes)
                after_info = inspect_tls_certificate(cdir)
                self.assertTrue(after_info["apple_398d_compliant"])
                self.assertLessEqual(after_info["validity_days"], 397)
                self.assertIn("DNS:collector-box.local", after_info["sans"])
                self.assertIn("DNS:collector.tailnet-demo.ts.net", after_info["sans"])
                self.assertIn("IP:192.168.1.50", after_info["sans"])
                self.assertIn("IP:100.64.0.42", after_info["sans"])

                # 3. Validate Apple .mobileconfig profile XML & HTTP endpoints (/api/tls/status, /api/tls/ca.crt, /api/tls/ca.mobileconfig, POST /tech-tags)
                mc_bytes = build_apple_ca_mobileconfig(ca_crt.read_bytes())
                plist_doc = plistlib.loads(mc_bytes)
                self.assertEqual(plist_doc["PayloadType"], "Configuration")
                self.assertEqual(plist_doc["PayloadContent"][0]["PayloadType"], "com.apple.security.root")

                class _PinMockStore:
                    def __init__(self) -> None:
                        self.tags = ["python", "docker"]
                        self.pinned: list[str] = []

                    def get_dashboard_stats(self) -> dict:
                        return {
                            "totals": {"total_sessions": 1},
                            "by_agent": [], "by_model": [], "by_signal": {},
                            "by_tech": [{"tech": "dotnet", "tag": "dotnet", "sessions": 4, "top_level": 4, "high_quality": 3, "sft_tokens": 50000, "cost_usd": 1.25}],
                        }

                    def update_session_tech_tags(self, session_id: str, add_tags=None, remove_tags=None):
                        if session_id != "codex:pin-1":
                            return None
                        for t in (add_tags or []):
                            nt = normalize_tech_tag(t)
                            if nt and nt not in self.tags:
                                self.tags.append(nt)
                            if nt and nt not in self.pinned:
                                self.pinned.append(nt)
                        for t in (remove_tags or []):
                            nt = normalize_tech_tag(t)
                            if nt in self.tags:
                                self.tags.remove(nt)
                            if nt in self.pinned:
                                self.pinned.remove(nt)
                        return {"id": session_id, "tech_tags": sorted(self.tags), "pinned_tech_tags": sorted(self.pinned)}

                import src.server as srv_mod
                orig_certs_dir = srv_mod.CERTS_DIR
                srv_mod.CERTS_DIR = cdir
                httpd = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(_PinMockStore()), ssl_context=ctx, certs_dir=cdir)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tls/status", timeout=5) as r_tls:
                        tls_json = json.loads(r_tls.read().decode("utf-8"))
                        self.assertTrue(tls_json["apple_398d_compliant"])
                        self.assertEqual(tls_json["ca_crt_url"], "/api/tls/ca.crt")
                        self.assertEqual(tls_json["mobileconfig_url"], "/api/tls/ca.mobileconfig")
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tls/ca.crt", timeout=5) as r_ca:
                        self.assertIn("application/x-x509-ca-cert", r_ca.headers.get("Content-Type", ""))
                        self.assertIn(b"BEGIN CERTIFICATE", r_ca.read())
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tls/ca.mobileconfig", timeout=5) as r_mc:
                        self.assertIn("application/x-apple-aspen-config", r_mc.headers.get("Content-Type", ""))
                        self.assertEqual(plistlib.loads(r_mc.read())["PayloadType"], "Configuration")
                    # Plain HTTP GET / redirects 307 -> https://<host>/ when TLS is enabled (unless ?no_https=1)
                    class _NoFollowRedirect(urllib.request.HTTPRedirectHandler):
                        def redirect_request(self, req, fp, code, msg, headers, newurl):
                            return None

                    no_redir_opener = urllib.request.build_opener(_NoFollowRedirect)
                    with self.assertRaises(urllib.error.HTTPError) as redir_cm:
                        no_redir_opener.open(f"http://127.0.0.1:{port}/?tab=explorer", timeout=5)
                    self.assertEqual(redir_cm.exception.code, 307)
                    self.assertEqual(
                        redir_cm.exception.headers.get("Location"),
                        f"https://127.0.0.1:{port}/?tab=explorer",
                    )
                    redir_cm.exception.close()

                    with no_redir_opener.open(f"http://127.0.0.1:{port}/?no_https=1", timeout=5) as r_optout:
                        self.assertEqual(r_optout.status, 200)

                    # Tailscale IP (100.64.0.42) or MagicDNS short name (collector) redirects straight to *.ts.net SAN!
                    for ts_host_hdr in (f"100.64.0.42:{port}", f"collector:{port}"):
                        req_ts = urllib.request.Request(
                            f"http://127.0.0.1:{port}/?tab=llm",
                            headers={"Host": ts_host_hdr},
                        )
                        with self.assertRaises(urllib.error.HTTPError) as ts_cm:
                            no_redir_opener.open(req_ts, timeout=5)
                        self.assertEqual(ts_cm.exception.code, 307)
                        self.assertEqual(
                            ts_cm.exception.headers.get("Location"),
                            f"https://collector.tailnet-demo.ts.net:{port}/?tab=llm",
                        )
                        ts_cm.exception.close()
                    req_pin = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/sessions/codex%3Apin-1/tech-tags",
                        data=json.dumps({"add": [".NET", "React"]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_pin, timeout=5) as r_pin:
                        pin_res = json.loads(r_pin.read().decode("utf-8"))
                        self.assertTrue(pin_res["ok"])
                        self.assertIn("dotnet", pin_res["tech_tags"])
                        self.assertIn("react", pin_res["pinned_tech_tags"])
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    srv_mod.CERTS_DIR = orig_certs_dir

        # 4. Frontend Tech Stack Pins + Phone CSS + HTTPS/Phone Modal checks
        dash_html = (Path(__file__).resolve().parent.parent / "src" / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn("viewport-fit=cover", dash_html)
        self.assertIn("100dvh", dash_html)
        self.assertIn("touch-action: none", dash_html)
        self.assertIn("explorerTechPinBar", dash_html)
        self.assertIn("mobileFilterToggleBtn", dash_html)
        self.assertIn("sslModal", dash_html)
        self.assertIn("/api/tls/ca.mobileconfig", dash_html)
        node_bin = shutil.which("node")
        if node_bin:
            js_pin_test = r"""
            const fs = require('fs');
            const vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            function mkEl() {
              return {
                style: {}, classList: { add(){}, remove(){}, toggle(){}, contains(){ return false; } },
                addEventListener(){}, removeEventListener(){}, querySelector(){ return mkEl(); },
                querySelectorAll(){ return []; },
                getContext(){ return { save(){}, scale(){}, restore(){}, clearRect(){}, fillRect(){}, strokeRect(){} }; },
                getBoundingClientRect(){ return { width: 390, height: 44, top: 0, left: 0 }; },
                scrollIntoView(){}, scrollTo(){}, setAttribute(){}, appendChild(){}, insertAdjacentHTML(){},
                scrollTop: 0, offsetHeight: 80, offsetWidth: 390, clientWidth: 390, width: 390, height: 44,
                innerHTML: '', textContent: '', value: '', options: [], dataset: {},
              };
            }
            const docClasses = new Set();
            const docProps = {};
            const docEl = Object.assign(mkEl(), {
              classList: {
                add(c){ docClasses.add(c); },
                remove(c){ docClasses.delete(c); },
                toggle(c, b){ if (b === undefined) { if (docClasses.has(c)) docClasses.delete(c); else docClasses.add(c); } else if (b) docClasses.add(c); else docClasses.delete(c); },
                contains(c){ return docClasses.has(c); },
              },
              style: { setProperty(k, v){ docProps[k] = v; }, removeProperty(k){ delete docProps[k]; } },
            });
            const sandbox = {
              console, setTimeout: () => 1, clearTimeout(){}, setInterval: () => 1, clearInterval(){},
              fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
              URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
              localStorage: { getItem: () => null, setItem(){} },
              history: { replaceState(){} },
              screen: { width: 412, height: 915 },
              navigator: { userAgent: 'Mozilla/5.0 (X11; Linux x86_64) Chrome/136.0.0.0 Safari/537.36', maxTouchPoints: 5, clipboard: { writeText: () => Promise.resolve() } },
              window: { innerWidth: 980, devicePixelRatio: 3.5, visualViewport: { width: 412, addEventListener(){} }, location: { search: '', hash: '', protocol: 'http:', host: '100.64.0.42:8430', pathname: '/', origin: 'http://100.64.0.42:8430' }, addEventListener(){} },
              document: {
                cookie: '', body: mkEl(), documentElement: docEl, activeElement: null,
                getElementById: id => (els[id] = els[id] || mkEl()),
                querySelector: () => mkEl(),
                querySelectorAll: () => [],
                addEventListener(){},
                createElement: () => mkEl(),
              },
            };
            vm.createContext(sandbox);
            vm.runInContext(script, sandbox);
            if (!docClasses.has('is-mobile') || !docClasses.has('clamp-mobile-vw') || docProps['--mobile-vw'] !== '412px') {
              throw new Error('Expected S26 Ultra 980->412 clamp, got classes=' + Array.from(docClasses) + ' vw=' + docProps['--mobile-vw']);
            }
            const pinDotnet = sandbox.renderTechPin('dotnet');
            const pinReact = sandbox.renderTechPin('react');
            const pinXss = sandbox.renderTechPin('<img src=x onerror=1>');
            if (!pinDotnet.includes('.NET')) throw new Error('Expected .NET label in ' + pinDotnet);
            if (!pinReact.includes('React')) throw new Error('Expected React label in ' + pinReact);
            if (pinXss.includes('<img')) throw new Error('Unescaped XSS in renderTechPin: ' + pinXss);
            """
            proc_pin = subprocess.run([node_bin, "-e", js_pin_test], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc_pin.returncode, 0, msg=proc_pin.stderr or proc_pin.stdout)

    def test_v1102_drawer_tech_lens_minimap_and_line_navigation(self) -> None:
        import re
        import shutil
        import subprocess
        from src.db import _DYNAMIC_EXT_TO_TAG, _TECH_TAG_PATTERNS
        from src.server import load_local_changelog

        # 1. Verify changelog bump >= v1.10.2
        loc = load_local_changelog()
        self.assertEqual(loc["version"], "1.12.0")
        self.assertEqual(loc["released_at"], "2026-12-24")

        # Verify Sessions list sorts by most recent activity and displays updated_at
        db_src = (Path(__file__).resolve().parent.parent / "src" / "db.py").read_text(encoding="utf-8")
        self.assertIn("ORDER BY COALESCE(updated_at, started_at, ingested_at) DESC, id DESC", db_src)
        self.assertIn("idx_sessions_activity", db_src)

        # 2. Verify single <script> tag invariant & zero-CDN CSS/HTML markers
        dash_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.html"
        dash_html = dash_path.read_text(encoding="utf-8")
        scripts = re.findall(r"<script>([\s\S]*?)</script>", dash_html)
        self.assertEqual(len(scripts), 1, "dashboard.html must contain exactly one <script> block")
        self.assertIn(".tech-hit-mark", dash_html)
        self.assertIn(".tech-hit-mark.is-current", dash_html)
        self.assertIn("drawer-tech-lens-btn", dash_html)
        self.assertIn("onDrawerTechPinClick", dash_html)

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required to validate dashboard JS")
        assert node_bin is not None

        # 3. Syntax-check extracted <script> with `node --check`
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(scripts[0])
            tmp_js = Path(tf.name)
        try:
            chk = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True, timeout=15)
            self.assertEqual(chk.returncode, 0, msg=f"node --check failed:\n{chk.stderr}")
        finally:
            tmp_js.unlink(missing_ok=True)

        # 4. Headless Node VM verification: regexes, indexing, deep-turn cycling, minimap beacons & heatmap mode
        backend_tags = [tag for tag, _ in _TECH_TAG_PATTERNS] + sorted(set(_DYNAMIC_EXT_TO_TAG.values()))
        backend_tags_json = json.dumps(backend_tags)
        js_lens_test = f"""
        const fs = require('fs');
        const vm = require('vm');
        const html = fs.readFileSync('src/dashboard.html', 'utf8');
        const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
        const backendTags = {backend_tags_json};

        const els = {{}};
        const drawOps = [];
        const ctxMock = {{
          fillStyle: '',
          strokeStyle: '',
          lineWidth: 1,
          globalAlpha: 1,
          save(){{}},
          scale(){{}},
          restore(){{}},
          clearRect(){{}},
          strokeRect(){{}},
          fillRect(x, y, w, h) {{
            drawOps.push({{ x, y, w, h, fillStyle: this.fillStyle, globalAlpha: this.globalAlpha }});
          }},
        }};

        function mkEl(id) {{
          const cls = new Set();
          return {{
            id: id || '',
            style: {{ setProperty(){{}}, removeProperty(){{}} }},
            classList: {{
              add(c){{ cls.add(c); }},
              remove(c){{ cls.delete(c); }},
              toggle(c, b){{ if (b === undefined) {{ if (cls.has(c)) cls.delete(c); else cls.add(c); }} else if (b) cls.add(c); else cls.delete(c); }},
              contains(c){{ return cls.has(c); }},
            }},
            addEventListener(){{}}, removeEventListener(){{}},
            querySelector(){{ return mkEl(); }},
            querySelectorAll(){{ return []; }},
            closest(){{ return null; }},
            getContext(){{ return ctxMock; }},
            getBoundingClientRect(){{ return {{ width: 600, height: 44, top: 100, left: 0 }}; }},
            scrollIntoView(){{}}, scrollTo(){{}}, setAttribute(){{}}, appendChild(){{}}, insertAdjacentHTML(){{}},
            scrollTop: 0, scrollLeft: 0, scrollWidth: 600, clientHeight: 500, offsetHeight: 80, offsetWidth: 600, clientWidth: 600, width: 600, height: 44,
            innerHTML: '', outerHTML: '', textContent: '', value: '', options: [], dataset: {{}}, disabled: false,
          }};
        }}

        const sandbox = {{
          console, setTimeout: () => 1, clearTimeout(){{}}, setInterval: () => 1, clearInterval(){{}},
          fetch: () => Promise.resolve({{ ok: true, json: () => Promise.resolve({{}}) }}),
          URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
          localStorage: {{ getItem: () => null, setItem(){{}} }},
          history: {{ replaceState(){{}} }},
          navigator: {{ userAgent: 'Mozilla/5.0', maxTouchPoints: 0, clipboard: {{ writeText: () => Promise.resolve() }} }},
          window: {{ innerWidth: 1280, devicePixelRatio: 1, location: {{ search: '', hash: '', protocol: 'http:', host: 'localhost:8430', pathname: '/', origin: 'http://localhost:8430' }}, addEventListener(){{}} }},
          document: {{
            cookie: '', body: mkEl('body'), documentElement: mkEl('html'), activeElement: null,
            getElementById: id => (els[id] = els[id] || mkEl(id)),
            querySelector: () => mkEl(),
            querySelectorAll: () => [],
            addEventListener(){{}},
            createElement: tag => mkEl(tag),
          }},
        }};

        vm.createContext(sandbox);
        vm.runInContext(script, sandbox);

        // A. Backend pattern parity check
        const patterns = vm.runInContext('TECH_DETECTOR_PATTERNS', sandbox);
        for (const t of backendTags) {{
          if (!patterns[t]) {{
            throw new Error('Missing backend tag in TECH_DETECTOR_PATTERNS: ' + t);
          }}
        }}

        // B. getTechStackMatchRegex accuracy across built-ins, aliases, and custom manual pins
        const cases = [
          ['.NET', 'Run dotnet test on MyApp.csproj for .NET 8', true],
          ['dotnet', 'plain python script only', false],
          ['Go', 'Edited main.go and ran go test ./...', true],
          ['cpp-c', 'Updated CMakeLists.txt and renderer.cpp', true],
          ['React', 'Built Dashboard.tsx with React hooks', true],
          ['Python', 'Ran pytest on src/collector.py', true],
          ['blazor', 'Rendered Blazor WebAssembly component', true],
          ['ebpf', 'Attached eBPF kprobe program', true],
          ['avalonia', 'Updated Avalonia XAML view', true],
          ['<img src=x>', 'safe fallback <img src=x> test', true],
        ];
        for (const [slug, sample, expected] of cases) {{
          const rx = sandbox.getTechStackMatchRegex(slug);
          if (!rx) throw new Error('Null regex for slug: ' + slug);
          const got = rx.test(sample);
          if (got !== expected) {{
            throw new Error(`Regex mismatch for ${{slug}} on "${{sample}}": expected ${{expected}}, got ${{got}}`);
          }}
        }}

        // C. Multi-turn / multi-line indexing + per-turn cap on massive 200-line output
        const bigPyDump = Array.from({{ length: 200 }}, (_, i) => `file_${{i}}.py`).join('\\n');
        const sampleMsgs = [
          {{ role: 'user', content: 'Fix app.py and check main.go' }},
          {{ role: 'assistant', reasoning_content: 'Need to inspect src/db.py', content: 'Line 1 ok\\nRunning pytest now\\nAnd python3 script.py' }},
          {{ role: 'assistant', content: 'Listing files', tool_calls: [{{ id: 'tc1', function: {{ name: 'Bash', arguments: JSON.stringify({{ cmd: 'go test ./...' }}) }} }}] }},
          {{ role: 'tool', content: bigPyDump }},
        ];
        const pyHits = sandbox.computeDrawerTechHits(sampleMsgs, 'python');
        if (pyHits.turnSet.size !== 3 || !pyHits.turnSet.has(0) || !pyHits.turnSet.has(1) || !pyHits.turnSet.has(3)) {{
          throw new Error('Unexpected python turnSet: ' + JSON.stringify(Array.from(pyHits.turnSet)));
        }}
        const turn3Hits = pyHits.hits.filter(h => h.turnIdx === 3);
        if (turn3Hits.length !== 3) {{
          throw new Error('Expected 200-line .py dump to cap at 3 hits per turn, got ' + turn3Hits.length);
        }}
        const goHits = sandbox.computeDrawerTechHits(sampleMsgs, 'go');
        if (goHits.turnSet.size !== 2 || !goHits.turnSet.has(0) || !goHits.turnSet.has(2)) {{
          throw new Error('Expected go hits in turns 0 and 2, got ' + JSON.stringify(Array.from(goHits.turnSet)));
        }}
        if (goHits.hits[0].lineNum !== 1 || !/main\\.go|\\.go/i.test(goHits.hits[0].matchText)) {{
          throw new Error('Unexpected go hit metadata: ' + JSON.stringify(goHits.hits[0]));
        }}

        // D. 5,000-turn trajectory: onDrawerTechPinClick cycles 1/N -> 2/N -> deep turn 3200 + minimap beacons
        vm.runInContext(`
          activeSessionId = 'cc%3Adeep-tech';
          activeDrawerSession = {{ id: 'cc:deep-tech', tech_tags: ['go', 'python'], metadata: {{ pinned_tech_tags: ['blazor'] }} }};
          activeDrawerMsgs = Array.from({{ length: 5000 }}, (_, i) => {{
            if (i === 5) return {{ role: 'assistant', content: 'Intro line\\\\nCheck server.go\\\\nDone' }};
            if (i === 3200) return {{ role: 'tool', content: 'line1\\\\nline2\\\\nline3\\\\nRunning go test ./...\\\\nline5' }};
            return {{ role: i % 2 === 0 ? 'user' : 'assistant', content: 'plain turn ' + i }};
          }});
          renderedTurnStart = 0;
          renderedTurnLimit = 120;
          drawerTechIndexCache = null;
          drawerTechIndexMsgsRef = null;
          activeDrawerTechSlug = '';
          activeDrawerTechCursor = -1;
          drawerHeatmapMode = false;
          buildDrawerTurnMeta(activeDrawerMsgs, {{}});

          // Drawer pin HTML uses onDrawerTechPinClick + turn count (while Explorer pin keeps filterByTechPin)
          const drawerHtml = renderDrawerTechPinsSection(activeDrawerSession);
          if (!drawerHtml.includes("onDrawerTechPinClick('go', event)")) {{
            throw new Error('Drawer tech pin should invoke onDrawerTechPinClick: ' + drawerHtml);
          }}
          if (!drawerHtml.includes('<span class="tech-pin-cnt">2</span>')) {{
            throw new Error('Drawer tech pin missing matching turn count 2: ' + drawerHtml);
          }}
          const explorerPinHtml = renderTechPin('go');
          if (!explorerPinHtml.includes("filterByTechPin('go', event)")) {{
            throw new Error('Explorer tech pin must keep filterByTechPin: ' + explorerPinHtml);
          }}

          // Click 1: activates Go lens -> Hit 1/2 (Turn #6, Line 2)
          onDrawerTechPinClick('go');
          if (activeDrawerTechSlug !== 'go' || activeDrawerTechCursor !== 0 || activeJumpTurnIdx !== 5) {{
            throw new Error('Click 1 expected turn 5 cursor 0, got slug=' + activeDrawerTechSlug + ' cur=' + activeDrawerTechCursor + ' jump=' + activeJumpTurnIdx);
          }}
          const hov1 = document.getElementById('dMinimapHoverTxt').textContent;
          if (!hov1.includes('Go 1/2') || !hov1.includes('Turn #6, Line 2')) {{
            throw new Error('Unexpected click 1 hover text: ' + hov1);
          }}
          const pinsHostHtml = document.getElementById('dTechPinsHost').innerHTML;
          if (!pinsHostHtml.includes('Clear lens') || !pinsHostHtml.includes('Filter Explorer') || !pinsHostHtml.includes('1/2')) {{
            throw new Error('Active drawer tech strip missing lens controls/cursor: ' + pinsHostHtml);
          }}

          // Click 2: cycles to Hit 2/2 (Turn #3201, Line 4) & re-windows around 3200
          onDrawerTechPinClick('go');
          if (activeDrawerTechCursor !== 1 || activeJumpTurnIdx !== 3200) {{
            throw new Error('Click 2 expected turn 3200 cursor 1, got cur=' + activeDrawerTechCursor + ' jump=' + activeJumpTurnIdx);
          }}
          if (renderedTurnStart > 3200 || renderedTurnLimit <= 3200) {{
            throw new Error('Virtual window did not jump around turn 3200: ' + renderedTurnStart + '..' + renderedTurnLimit);
          }}
          const hov2 = document.getElementById('dMinimapHoverTxt').textContent;
          if (!hov2.includes('Go 2/2') || !hov2.includes('Turn #3201, Line 4')) {{
            throw new Error('Unexpected click 2 hover text: ' + hov2);
          }}

          // Step backward via sticky toolbar ↑ (stepDrawerSearch(-1)) returns to Hit 1/2 (Turn #6)
          stepDrawerSearch(-1);
          if (activeDrawerTechCursor !== 0 || activeJumpTurnIdx !== 5) {{
            throw new Error('stepDrawerSearch(-1) expected turn 5 cursor 0, got cur=' + activeDrawerTechCursor + ' jump=' + activeJumpTurnIdx);
          }}
        `, sandbox);

        // E. Verify minimap draws dimmed non-matching bins + tech-colored matching bins + 4.5px top beacon in BOTH Normal & Heatmap mode
        const goColor = sandbox.getTechPinMeta('go').color;
        for (const hm of [false, true]) {{
          drawOps.length = 0;
          vm.runInContext(`drawerHeatmapMode = ${{hm}}; drawDrawerMinimap();`, sandbox);
          const dimmed = drawOps.filter(op => op.globalAlpha === 0.24);
          const beacons = drawOps.filter(op => op.y === 0 && op.h === 4.5 && op.fillStyle === goColor && op.globalAlpha === 1);
          const litBars = drawOps.filter(op => op.y > 0 && op.fillStyle === goColor && op.globalAlpha === 1);
          if (dimmed.length < 10) {{
            throw new Error(`Expected dimmed non-matching bins (heatmap=${{hm}}), got ${{dimmed.length}}`);
          }}
          if (beacons.length < 2) {{
            throw new Error(`Expected >=2 top beacon bars in ${{goColor}} (heatmap=${{hm}}), got ${{beacons.length}}`);
          }}
          if (litBars.length < 2) {{
            throw new Error(`Expected >=2 lit tech bars in ${{goColor}} (heatmap=${{hm}}), got ${{litBars.length}}`);
          }}
        }}

        // F. Zero-hit metadata fallback toast + Typing a text search clears active tech lens cleanly
        vm.runInContext(`
          activeDrawerSession = Object.assign({{}}, activeDrawerSession, {{ project: 'blazor-demo', title: 'Blazor migration' }});
          onDrawerTechPinClick('blazor');
          const zeroTxt = document.getElementById('dMinimapHoverTxt').textContent;
          if (!zeroTxt.includes('0 literal turn lines')) {{
            throw new Error('Expected metadata-only zero-hit message, got: ' + zeroTxt);
          }}
          runDrawerTurnSearch('plain turn 10');
          if (activeDrawerTechSlug !== '' || activeDrawerTechCursor !== -1) {{
            throw new Error('Expected runDrawerTurnSearch to clear active tech lens');
          }}
        `, sandbox);

        // G. TreeWalker DOM highlight + auto-opening collapsed <details> ancestor
        const collapsedDetails = {{ tagName: 'DETAILS', open: false, parentElement: null }};
        const preNode = {{ tagName: 'PRE', parentElement: collapsedDetails, closest(){{ return null; }}, replaceChild(frag, oldNode) {{ this._replacedWith = frag; }} }};
        const textNode = {{ nodeValue: 'First check server.go then run go test ./...', parentElement: preNode, parentNode: preNode }};
        const turnCard5 = els['turn-card-5'] = mkEl('turn-card-5');
        collapsedDetails.parentElement = turnCard5;
        const createdMarks = [];
        sandbox.document.createTreeWalker = () => {{
          let idx = 0;
          const nodes = [textNode];
          return {{ nextNode: () => (idx < nodes.length ? nodes[idx++] : null) }};
        }};
        sandbox.document.createDocumentFragment = () => ({{ children: [], appendChild(ch) {{ this.children.push(ch); }} }});
        sandbox.document.createTextNode = txt => ({{ nodeType: 3, textContent: txt }});
        sandbox.document.createElement = tag => {{
          const el = mkEl(tag);
          el.tagName = String(tag || '').toUpperCase();
          el.parentElement = preNode;
          if (tag === 'mark') createdMarks.push(el);
          return el;
        }};
        const curMark = sandbox.highlightTurnTechMatch(5, 'go', 1);
        if (!curMark || createdMarks.length !== 2) {{
          throw new Error('Expected 2 <mark> elements for Go matches, got ' + createdMarks.length);
        }}
        if (!createdMarks[1].classList.contains('is-current') || createdMarks[0].classList.contains('is-current')) {{
          throw new Error('Expected targetOccInTurn=1 mark to have is-current class');
        }}
        if (collapsedDetails.open !== true) {{
          throw new Error('Expected collapsed ancestor <details> to auto-open on tech match');
        }}
        """
        proc = subprocess.run([node_bin, "-e", js_lens_test], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_tech_stack_detector_v2_precision_recall_and_sql_filters(self) -> None:
        import shutil
        import subprocess
        from src.db import PostgresTraceStore, _merge_pinned_and_hidden_tech_tags, detect_tech_tags

        # 1. URLs, TLDs, chained identifiers, method calls, and English verbs must NOT false-trigger stacks
        noisy_msgs = [
            {
                "role": "system",
                "content": "Available skills: swift-concurrency, mlx-development, jetpack-compose-m3, godot, rust, go",
            },
            {
                "role": "user",
                "content": (
                    "Make the UI react to events so other systems can react; do not post, react, or change anything on GitHub. "
                    "Do NOT touch src/dashboard.html or run docker compose. Run the P0-06 go/no-go test check against "
                    "http://localhost:8443/index.php?title=KB/Overview and https://themindstudio.cc/models."
                ),
            },
            {
                "role": "assistant",
                "content": "Checking status (`router.go(.expiry)` and `mx.metal.is_available()` and `CRATES[rule.ex]` and `return d.r;`).",
                "tool_calls": [
                    {
                        "id": "tc_probe",
                        "type": "function",
                        "function": {
                            "name": "exec_command",
                            "arguments": '{"cmd":"rg --files -g \'package.json\' -g \'Cargo.toml\' -g \'go.mod\' -g \'pyproject.toml\' -g \'*.xcodeproj\'"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc_probe",
                "content": (
                    "https://docs.rs/crate/foo/1.0 https://oxc.rs https://pkg.go.dev/net/http\n"
                    "homebrew-cask/blob/HEAD/Casks/d/dotnet-sdk.rb\n"
                    "[AVAudioFile.mm:289] [ERROR:base/process/process_mac.cc:45]\n"
                    "Blender.app Godot.app 'blender:connected' node .gitnexus/run.cjs\n"
                    "Runs locally on Ollama and llama.cpp."
                ),
            },
        ]
        self.assertEqual(detect_tech_tags(noisy_msgs), [])

        # 2. Inline `python3 -c` and `python3 - <<'EOF'` bash helpers inside a .NET + React repo must NOT tag `python`
        dotnet_react_msgs = [
            {"role": "user", "content": "Implement invoice endpoint in ASP.NET Core API and React TypeScript frontend."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"api/Program.cs","Replacement":"app.MapGet(...)"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"web/src/EntryForm.tsx","Replacement":"export function EntryForm() {}"}'}},
                    {"id": "c3", "type": "function", "function": {"name": "bash", "arguments": '{"command":"curl -s http://localhost:5000/api/invoices | python3 -c \'import sys,json; print(len(json.load(sys.stdin)))\'"}'}},
                    {"id": "c4", "type": "function", "function": {"name": "bash", "arguments": '{"command":"python3 - <<\'EOF\'\\np=\'api/Program.cs\'\\ns=open(p).read()\\nprint(len(s))\\nEOF"}'}},
                    {"id": "c5", "type": "function", "function": {"name": "bash", "arguments": '{"command":"dotnet test"}'}},
                ],
            },
        ]
        dr_tags = detect_tech_tags(dotnet_react_msgs, project="corpus-simple-invoice-tracker")
        self.assertIn("dotnet", dr_tags)
        self.assertIn("react", dr_tags)
        self.assertIn("typescript", dr_tags)
        self.assertNotIn("python", dr_tags)

        # 3. Polyglot catalog / regex-table reads in tool output must NOT pollute tags of the edited file
        polyglot_catalog_out = (
            "python .py swift .swift kotlin .kt java .java dotnet .csproj react .tsx "
            "rust Cargo.toml go go.mod cpp .cpp godot .gd ruby Gemfile php .php elixir mix.exs zig .zig"
        )
        collector_msgs = [
            {"role": "user", "content": "Clean up helper in collector backend."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/db.py"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "r1", "content": polyglot_catalog_out},
        ]
        self.assertEqual(detect_tech_tags(collector_msgs), ["python"])

        # 4. Improved true-positive recall: direct `.c`, vanilla `.js`, `.R`, fenced code blocks, and `-android` repo slugs
        self.assertIn(
            "cpp-c",
            detect_tech_tags([
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "edit_file", "arguments": '{"file_path":"c-ref/kern/h3limiter.c"}'}}]}
            ]),
        )
        js_game_tags = detect_tech_tags([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "j1", "function": {"name": "write_file", "arguments": '{"path":"games/snake/index.html"}'}},
                {"id": "j2", "function": {"name": "write_file", "arguments": '{"path":"games/snake/game.js"}'}},
            ]}
        ])
        self.assertEqual(set(js_game_tags), {"javascript", "web-html-css"})
        self.assertEqual(
            detect_tech_tags([
                {"role": "assistant", "content": "", "tool_calls": [{"id": "r", "function": {"name": "read_file", "arguments": '{"path":"analysis/fit_model.R"}'}}]}
            ]),
            ["r-lang"],
        )
        self.assertEqual(
            detect_tech_tags([
                {"role": "user", "content": "Show an idiomatic ownership example"},
                {"role": "assistant", "content": "Here is an example:\n```rust\nfn main() {}\n```"},
            ]),
            ["rust"],
        )
        self.assertIn(
            "android-kotlin",
            detect_tech_tags([{"role": "user", "content": "Fix layout padding"}], project="FilamentDepot/FilamentDepot-android"),
        )

        # 5. Preserve pinned & hidden tech tags helper
        merged_tags = _merge_pinned_and_hidden_tech_tags(["python", "react"], {"pinned_tech_tags": ["blazor"], "hidden_tech_tags": ["react"]})
        self.assertEqual(merged_tags, ["blazor", "python"])

        # 6. SQL `_build_session_where` must NOT emit substring `ILIKE '%go%'` / `ILIKE '%java%'` on known tags,
        #    must expand aliases (`C#` -> `dotnet`, `C++` -> `cpp-c`), and must word-bound custom tokens (`\mblazor\M`)
        ps = PostgresTraceStore.__new__(PostgresTraceStore)
        go_sql, go_params = ps._build_session_where({"tech_stack": "go, java"})
        self.assertIn("COALESCE(tech_tags, '[]'::jsonb) ?| %s::text[]", go_sql)
        self.assertNotIn("ILIKE", go_sql)
        self.assertNotIn("~*", go_sql)
        self.assertEqual(go_params, [["go", "java"]])

        alias_sql, alias_params = ps._build_session_where({"tech_stack": "C#, C++"})
        self.assertNotIn("ILIKE", alias_sql)
        self.assertIn("dotnet", alias_params[0])
        self.assertIn("cpp-c", alias_params[0])

        custom_sql, custom_params = ps._build_session_where({"tech_stack": "go, blazor"})
        self.assertIn("~*", custom_sql)
        self.assertEqual(custom_params[0], ["go", "blazor"])
        self.assertIn(r"\mblazor\M", custom_params)

        # 7. Verify frontend JS `getTechStackMatchRegex` parity on false-positive patterns
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        assert node_bin is not None
        js_fp_check = """
        const fs = require('fs');
        const vm = require('vm');
        const html = fs.readFileSync('src/dashboard.html', 'utf8');
        const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
        const mkEl = () => ({ style:{setProperty(){}}, classList:{add(){},remove(){},toggle(){},contains(){return false;}}, addEventListener(){}, querySelector(){return mkEl();}, querySelectorAll(){return [];} });
        const sandbox = {
          console, setTimeout:()=>1, clearTimeout(){}, setInterval:()=>1, clearInterval(){},
          fetch:()=>Promise.resolve({ok:true,json:()=>Promise.resolve({})}),
          URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
          localStorage:{getItem:()=>null,setItem(){}}, history:{replaceState(){}}, navigator:{userAgent:'',maxTouchPoints:0},
          window:{innerWidth:1280,devicePixelRatio:1,location:{search:'',hash:'',protocol:'http:',host:'localhost',pathname:'/',origin:'http://localhost'},addEventListener(){}},
          document:{cookie:'',body:mkEl(),documentElement:mkEl(),getElementById:()=>mkEl(),querySelector:()=>mkEl(),querySelectorAll:()=>[],addEventListener(){},createElement:()=>mkEl()},
        };
        vm.createContext(sandbox);
        vm.runInContext(script, sandbox);
        const checks = [
          ['go', 'router.go(.expiry) and https://pkg.go.dev/foo and go/no-go test', false],
          ['go', 'Updated cmd/server.go and ran go test ./...', true],
          ['shaders-gpu', 'mx.metal.is_available() and Avalonia.Metal.dll', false],
          ['shaders-gpu', 'Compiled shaders/lighting.metal and kernel.cu', true],
          ['php', 'curl http://localhost:8443/index.php?title=Main_Page', false],
          ['php', 'Edited app/Http/UserController.php', true],
          ['react', 'Make the game react to gifts so systems can react', false],
          ['react', 'Updated Dashboard.tsx and React state hooks', true],
          ['rust', 'See https://docs.rs/serde/latest and https://oxc.rs/', false],
          ['rust', 'Edited src/lib.rs and Cargo.toml', true],
          ['elixir', 'var ex = CRATES[rule.ex]; Microsoft.Extensions', false],
          ['elixir', 'Edited lib/app/router.ex and mix.exs', true],
        ];
        for (const [slug, txt, exp] of checks) {
          const rx = sandbox.getTechStackMatchRegex(slug);
          const got = rx.test(txt);
          if (got !== exp) throw new Error(`${slug} on "${txt}": expected ${exp}, got ${got}`);
        }
        """
        proc_fp = subprocess.run([node_bin, "-e", js_fp_check], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
        self.assertEqual(proc_fp.returncode, 0, msg=proc_fp.stderr or proc_fp.stdout)

        # 8. v3 outcome-correlated probes (`cat package.json 2>/dev/null`, failed `read_file`, incidental 1-file read, `node -e`)
        from src.curation import (
            JUDGE_SYSTEM,
            LEGACY_JUDGE_SYSTEM_V3,
            JudgeClient,
            condense_for_tech_verify,
            normalize_llm_tech_list,
            parse_tech_verify_verdict,
            parse_verdict,
        )
        from src.db import extract_tech_evidence, mask_llm_config

        empire_launch_msgs = [
            {"role": "user", "content": "start voxelrealms game"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "toolu_probe",
                        "type": "function",
                        "function": {
                            "name": "Bash",
                            "arguments": '{"command": "cat voxel-realms/README.md 2>/dev/null | head -60; cat voxel-realms/package.json 2>/dev/null | head -40"}',
                        },
                    },
                    {
                        "id": "toolu_missing_read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "voxel-realms/package.json"}'},
                    },
                    {
                        "id": "toolu_launch",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": '{"command": "godot --path ."}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_probe", "content": "== voxel-realms"},
            {"role": "tool", "tool_call_id": "toolu_missing_read", "content": "Error: ENOENT: no such file or directory", "is_error": True},
            {"role": "tool", "tool_call_id": "toolu_launch", "content": "Godot Engine v4.7.2"},
        ]
        self.assertNotIn("javascript", detect_tech_tags(empire_launch_msgs))
        ev_empire = extract_tech_evidence(empire_launch_msgs, project="src", title="Voxelrealms game")
        self.assertEqual(ev_empire["edited_files"], [])
        self.assertTrue(any("package.json" in fp for fp in ev_empire["failed_probes"]))

        # Incidental single read of `package.json` + `node -e` helper while mutating C# files must NOT tag `javascript`
        csharp_only_fix = [
            {"role": "user", "content": "Fix JWT alg=none validation bug in OIDC service."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "r_pkg", "function": {"name": "read_file", "arguments": '{"path":"web/package.json"}'}},
                    {"id": "e_cs", "function": {"name": "edit_file", "arguments": '{"path":"src/Auth/JwtValidator.cs","Replacement":"..."}'}},
                    {"id": "n_hlp", "function": {"name": "bash", "arguments": '{"command":"node -e \\"console.log(1+1)\\" && dotnet test"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "r_pkg", "content": '{"name":"web"}'},
            {"role": "tool", "tool_call_id": "e_cs", "content": "ok"},
            {"role": "tool", "tool_call_id": "n_hlp", "content": "Passed!"},
        ]
        self.assertEqual(detect_tech_tags(csharp_only_fix), ["dotnet"])

        # 9. LLM canonical slug normalizer, Pass-1 `tech_stacks` parsing, 1-shot `parse_tech_verify_verdict`, and V3 prompt upgrade
        self.assertEqual(
            normalize_llm_tech_list(["C#", "ASP.NET Core", "C++", "Kotlin", "PostgreSQL", "GDScript", "bash", "none"]),
            ["dotnet", "cpp-c", "android-kotlin", "sql-db", "godot"],
        )
        self.assertEqual(mask_llm_config({"api_key": "", "system_prompt": LEGACY_JUDGE_SYSTEM_V3})["system_prompt"], JUDGE_SYSTEM)
        self.assertEqual(JudgeClient.from_config({"system_prompt": LEGACY_JUDGE_SYSTEM_V3}).system_prompt, JUDGE_SYSTEM)

        v_empty = parse_verdict('{"reason":"App launch only","score":3,"completed":true,"task_type":"devops","difficulty":"easy","tech_stacks":[],"sensitive_domain":false,"topic":"Launch Godot game","pii_clean":true}')
        self.assertIsNotNone(v_empty)
        assert v_empty is not None
        self.assertEqual(v_empty["tech_stacks"], [])

        tv = parse_tech_verify_verdict('{"reason":"Only C# OIDC validator modified; frontend untouched","tech_stacks":["C#",".NET"]}', model_name="GLM-5.3-Flash-EXL3")
        self.assertIsNotNone(tv)
        assert tv is not None
        self.assertEqual(tv["tech_stacks"], ["dotnet"])

        digest_txt = condense_for_tech_verify(
            csharp_only_fix,
            project="oidc-auth",
            title="JWT alg=none fix",
            topic="JWT alg=none validation bugfix",
            judge_reason="Fixed C# JWT validator and verified with dotnet test.",
            task_type="bugfix",
            current_tags=["dotnet", "javascript"],
        )
        self.assertIn("src/Auth/JwtValidator.cs", digest_txt)
        self.assertIn("dotnet test", digest_txt)

    def test_ssl_setup_popup_and_rejection_preference(self) -> None:
        import shutil
        import subprocess
        import threading
        import urllib.request
        from src.server import (
            DualProtocolHTTPServer,
            create_handler,
            ensure_ssl_context,
            inspect_tls_certificate,
        )

        openssl_bin = shutil.which("openssl")
        if openssl_bin:
            # 1. Fresh empty certs dir -> ensure_ssl_context creates auto_fallback cert and does NOT 307-trap HTTP GET /
            with tempfile.TemporaryDirectory() as tmpd_fb:
                cdir_fb = Path(tmpd_fb) / "certs"
                ctx_fb = ensure_ssl_context(cdir_fb)
                self.assertIsNotNone(ctx_fb)
                fb_info = inspect_tls_certificate(cdir_fb)
                self.assertTrue(fb_info["present"])
                self.assertTrue(fb_info["auto_fallback"])
                self.assertFalse(fb_info["ssl_configured"])

                class _SslPrefMockStore:
                    def __init__(self) -> None:
                        self.rejected = False

                    def get_ssl_prompt_state(self) -> dict:
                        return {"rejected": self.rejected, "updated_at": "2026-12-21T12:30:00Z"}

                    def set_ssl_prompt_state(self, rejected: bool) -> dict:
                        self.rejected = bool(rejected)
                        return {"rejected": self.rejected, "updated_at": "2026-12-21T12:30:01Z"}

                class _NoFollowRedirect(urllib.request.HTTPRedirectHandler):
                    def redirect_request(self, req, fp, code, msg, headers, newurl):
                        return None

                no_redir = urllib.request.build_opener(_NoFollowRedirect)
                mock_store = _SslPrefMockStore()
                httpd_fb = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(mock_store), ssl_context=ctx_fb, certs_dir=cdir_fb)
                port_fb = httpd_fb.server_address[1]
                th_fb = threading.Thread(target=httpd_fb.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
                th_fb.start()
                try:
                    # Auto-fallback cert must serve 200 over HTTP so dashboard loads & opens SSL Setup Popup!
                    with no_redir.open(f"http://127.0.0.1:{port_fb}/", timeout=5) as r_home:
                        self.assertEqual(r_home.status, 200)
                    with urllib.request.urlopen(f"http://127.0.0.1:{port_fb}/api/tls/status", timeout=5) as r_st:
                        st_json = json.loads(r_st.read().decode("utf-8"))
                        self.assertTrue(st_json["auto_fallback"])
                        self.assertFalse(st_json["ssl_configured"])
                        self.assertFalse(st_json["https_redirect"])
                        self.assertFalse(st_json["ssl_prompt_rejected"])

                    # Simulate user running setup-trusted-ssl.sh (removes .autogenerated_untrusted marker)
                    (cdir_fb / ".autogenerated_untrusted").unlink()
                    httpd_fb.tls_info = inspect_tls_certificate(cdir_fb)
                    httpd_fb.tls_sans = list(httpd_fb.tls_info.get("sans") or [])

                    # Covered SAN host (127.0.0.1) now redirects 307 -> https://127.0.0.1:<port>/
                    with self.assertRaises(urllib.error.HTTPError) as cm_cov:
                        no_redir.open(f"http://127.0.0.1:{port_fb}/", timeout=5)
                    self.assertEqual(cm_cov.exception.code, 307)
                    cm_cov.exception.close()

                    # Uncovered SAN host (lan-box.local) must NOT redirect into ERR_CERT_COMMON_NAME_INVALID
                    req_uncov = urllib.request.Request(
                        f"http://127.0.0.1:{port_fb}/",
                        headers={"Host": f"lan-box.local:{port_fb}"},
                    )
                    with no_redir.open(req_uncov, timeout=5) as r_uncov:
                        self.assertEqual(r_uncov.status, 200)

                    # Rejecting SSL setup via POST /api/tls/prompt-preference sets cookie, persists state, and stops 307 redirects
                    req_rej = urllib.request.Request(
                        f"http://127.0.0.1:{port_fb}/api/tls/prompt-preference",
                        data=json.dumps({"rejected": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_rej, timeout=5) as r_rej:
                        rej_res = json.loads(r_rej.read().decode("utf-8"))
                        self.assertTrue(rej_res["ok"])
                        self.assertTrue(rej_res["rejected"])
                        self.assertIn("atc_ssl_rejected=1", r_rej.headers.get("Set-Cookie", ""))
                    self.assertTrue(mock_store.rejected)

                    with no_redir.open(f"http://127.0.0.1:{port_fb}/", timeout=5) as r_after_rej:
                        self.assertEqual(r_after_rej.status, 200)
                    with urllib.request.urlopen(f"http://127.0.0.1:{port_fb}/api/tls/status", timeout=5) as r_st2:
                        st2 = json.loads(r_st2.read().decode("utf-8"))
                        self.assertTrue(st2["ssl_prompt_rejected"])
                        self.assertFalse(st2["https_redirect"])
                finally:
                    httpd_fb.shutdown()
                    httpd_fb.server_close()

        # 2. Frontend Node-VM verification of SSL Setup Popup auto-open, What's New queueing, and Don't Ask Again rejection
        node_bin = shutil.which("node")
        if node_bin:
            js_ssl_popup_test = r"""
            const fs = require('fs');
            const vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            function mkClassList(initialHidden) {
              const set = new Set(initialHidden ? ['hidden'] : []);
              return {
                add(c){ set.add(c); },
                remove(c){ set.delete(c); },
                toggle(c, b){ if (b === undefined) { if (set.has(c)) set.delete(c); else set.add(c); } else if (b) set.add(c); else set.delete(c); },
                contains(c){ return set.has(c); },
              };
            }
            function mkEl(id) {
              const startHidden = id === 'sslModalBackdrop' || id === 'whatsNewBackdrop' || id === 'exportInspectorBackdrop' || id === 'miniToast';
              return {
                id: id || '',
                style: { setProperty(){}, removeProperty(){} },
                classList: mkClassList(startHidden),
                addEventListener(){}, removeEventListener(){},
                querySelector(){ return mkEl(''); }, querySelectorAll(){ return []; },
                getContext(){ return { save(){}, scale(){}, restore(){}, clearRect(){}, fillRect(){}, strokeRect(){} }; },
                getBoundingClientRect(){ return { width: 1200, height: 44, top: 0, left: 0 }; },
                scrollIntoView(){}, scrollTo(){}, setAttribute(){}, appendChild(){}, insertAdjacentHTML(){},
                innerHTML: '', textContent: '', value: '', options: [], dataset: {},
              };
            }
            const lsMap = new Map([['atc_seen_version', '1.10.3']]);
            const ssMap = new Map();
            const postCalls = [];
            let mockTlsStatus = {
              present: true,
              mode: 'local_ca',
              auto_fallback: true,
              ssl_configured: false,
              https_redirect: false,
              ssl_prompt_rejected: false,
              host_covered_by_san: true,
              apple_398d_compliant: true,
              validity_days: 365,
              sans: ['DNS:localhost', 'IP:127.0.0.1'],
            };
            const sandbox = {
              console,
              setTimeout: (fn) => { return 1; },
              clearTimeout(){}, setInterval: () => 1, clearInterval(){},
              fetch: (url, opts) => {
                if (String(url).includes('/api/tls/prompt-preference')) {
                  postCalls.push(JSON.parse(opts.body));
                  return Promise.resolve({ ok: true, json: () => Promise.resolve({ ok: true }) });
                }
                if (String(url).includes('/api/tls/status')) {
                  return Promise.resolve({ ok: true, json: () => Promise.resolve(Object.assign({}, mockTlsStatus)) });
                }
                if (String(url).includes('/api/version')) {
                  return Promise.resolve({ ok: true, json: () => Promise.resolve({ version: '1.10.3', seen_version: '1.10.3', releases: [] }) });
                }
                return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
              },
              URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
              localStorage: {
                getItem: k => (lsMap.has(k) ? lsMap.get(k) : null),
                setItem: (k, v) => lsMap.set(k, String(v)),
                removeItem: k => lsMap.delete(k),
              },
              sessionStorage: {
                getItem: k => (ssMap.has(k) ? ssMap.get(k) : null),
                setItem: (k, v) => ssMap.set(k, String(v)),
                removeItem: k => ssMap.delete(k),
              },
              history: { replaceState(){} },
              screen: { width: 1440, height: 900 },
              navigator: { userAgent: 'Mozilla/5.0 Macintosh', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
              window: {
                innerWidth: 1440, devicePixelRatio: 2,
                location: { search: '', hash: '', protocol: 'http:', hostname: 'localhost', port: '8430', host: 'localhost:8430', pathname: '/', origin: 'http://localhost:8430' },
                addEventListener(){},
              },
              document: {
                cookie: '', body: mkEl('body'), documentElement: mkEl('html'), activeElement: null,
                getElementById: id => (els[id] = els[id] || mkEl(id)),
                querySelector: () => mkEl(''),
                querySelectorAll: () => [],
                addEventListener(){},
                createElement: () => mkEl(''),
              },
            };
            vm.createContext(sandbox);
            vm.runInContext(script, sandbox);

            (async () => {
              await new Promise(r => setImmediate(r));
              await new Promise(r => setImmediate(r));

              // 1) Auto-popup must open automatically when SSL is unconfigured and user has not rejected
              const sslBd = els['sslModalBackdrop'];
              if (!sslBd || sslBd.classList.contains('hidden')) {
                throw new Error('Expected sslModalBackdrop to auto-open on unconfigured HTTP visit');
              }
              if (!els['sslModalFootLeft'].innerHTML.includes("Don't Ask Again")) {
                throw new Error('Expected reject button in SSL modal footer, got: ' + els['sslModalFootLeft'].innerHTML);
              }
              if (!els['sslModalBody'].innerHTML.includes('ssl-prompt-callout')) {
                throw new Error('Expected ssl-prompt-callout banner in SSL modal body');
              }

              // 2) Rejecting SSL setup closes modal, persists preference, and prevents future auto-popups
              sandbox.rejectSslSetupPrompt();
              if (!sslBd.classList.contains('hidden')) {
                throw new Error('Expected sslModalBackdrop to close on rejectSslSetupPrompt()');
              }
              if (lsMap.get('atc_ssl_prompt_rejected') !== '1') {
                throw new Error('Expected localStorage atc_ssl_prompt_rejected=1');
              }
              if (!postCalls.length || postCalls[0].rejected !== true) {
                throw new Error('Expected POST /api/tls/prompt-preference {rejected:true}');
              }
              if (!sandbox.isSslPromptRejected(mockTlsStatus)) {
                throw new Error('Expected isSslPromptRejected() === true after rejection');
              }

              // 3) Re-enabling SSL setup prompt clears rejection
              sandbox.enableSslSetupPrompt();
              if (sandbox.isSslPromptRejected({ ssl_prompt_rejected: false })) {
                throw new Error('Expected isSslPromptRejected() === false after enableSslSetupPrompt()');
              }

              // 4) Healthy HTTPS page covered by SAN does NOT need SSL setup prompt
              sandbox.window.location.protocol = 'https:';
              const healthyHttps = {
                present: true, mode: 'public_ca', auto_fallback: false,
                apple_398d_compliant: true, host_covered_by_san: true, is_tls_request: true,
              };
              if (sandbox.needsSslSetupPrompt(healthyHttps) !== false) {
                throw new Error('Expected needsSslSetupPrompt(healthyHttps) === false');
              }
            })().catch(err => { console.error(err); process.exit(1); });
            """
            proc_ssl = subprocess.run(
                [node_bin, "-e", js_ssl_popup_test],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_ssl.returncode, 0, msg=proc_ssl.stderr or proc_ssl.stdout)

    def test_no_llm_heuristic_mode_score_source_and_favicons(self) -> None:
        import socket
        import shutil
        import subprocess
        import threading
        import urllib.request
        from unittest import mock
        from src.curation import JudgeClient
        from src.db import PostgresTraceStore, default_llm_config
        from src.server import DualProtocolHTTPServer, create_handler
        from src.worker import run_llm_judge_batch, run_tech_tag_verification

        # 1. LLM_ENABLED=false and LLM_BASE_URL=none disable default LLM Judge cleanly
        with mock.patch.dict(os.environ, {"LLM_ENABLED": "false"}, clear=False):
            self.assertFalse(default_llm_config()["enabled"])
        with mock.patch.dict(os.environ, {"LLM_ENABLED": "", "LLM_BASE_URL": "none"}, clear=False):
            cfg_none = default_llm_config()
            self.assertFalse(cfg_none["enabled"])
            self.assertEqual(cfg_none["base_url"], "")

        # 2. _build_session_where supports score_source = effective | heuristic | llm_only
        dummy_store = PostgresTraceStore.__new__(PostgresTraceStore)
        w_eff, p_eff = dummy_store._build_session_where({"min_score": 4, "score_source": "effective"})
        self.assertIn("effective_score >= %s", w_eff)
        self.assertIn(4, p_eff)

        w_heur, p_heur = dummy_store._build_session_where({"min_score": 4, "score_source": "heuristic"})
        self.assertIn("heuristic_score >= %s", w_heur)
        self.assertNotIn("effective_score >=", w_heur)
        self.assertIn(4, p_heur)

        w_llm, p_llm = dummy_store._build_session_where({"min_score": 4, "score_source": "llm_only"})
        self.assertIn("llm_score IS NOT NULL", w_llm)
        self.assertIn("llm_score >= %s", w_llm)
        self.assertIn(4, p_llm)

        # 3. Pre-flight probe_reachable circuit-breaker when no LLM server is running
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_unused:
            s_unused.bind(("127.0.0.1", 0))
            closed_port = s_unused.getsockname()[1]

        dead_url = f"http://127.0.0.1:{closed_port}/v1"
        dead_client = JudgeClient.from_config({"base_url": dead_url, "model": "test-local-llm"})
        ok_reach, err_reach = dead_client.probe_reachable(timeout_sec=0.8)
        self.assertFalse(ok_reach)
        self.assertTrue(bool(err_reach))

        class _UnreachableMockStore:
            def __init__(self) -> None:
                self.reset_called = False

            def get_llm_config(self, mask_secret: bool = False):
                return {"enabled": True, "base_url": dead_url, "model": "test-local-llm", "batch_size": 10}

            def get_scan_interval(self, default: int = 3600) -> int:
                return default

            def fetch_unjudged_sessions(self, **kwargs):
                return [{"id": "claude-code:1", "messages": [{"role": "user", "content": "hi"}]}]

            def count_unverified_tech_tag_sessions(self, **kwargs) -> int:
                return 5

            def fetch_unverified_tech_tag_sessions(self, **kwargs):
                return [{"id": "claude-code:1", "messages": []}]

            def reset_tech_tag_verification(self) -> int:
                self.reset_called = True
                return 5

        u_store = _UnreachableMockStore()
        res_j = run_llm_judge_batch(u_store, force_run=True)
        self.assertEqual(res_j.get("unreachable"), 1)
        self.assertEqual(res_j.get("scored"), 0)

        res_tv = run_tech_tag_verification(u_store, force_all=True)
        self.assertEqual(res_tv.get("unreachable"), 1)
        self.assertFalse(u_store.reset_called, "Must not wipe tech_tags_verified_version when LLM endpoint is unreachable")

        # 4. Serve /favicon.svg, /favicon.ico, and /apple-touch-icon.png cleanly over HTTP
        app_src = Path(__file__).resolve().parent.parent / "src"
        if (app_src / "favicon.svg").is_file() and (app_src / "favicon.ico").is_file() and (app_src / "apple-touch-icon.png").is_file():
            httpd = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(u_store), ssl_context=None)
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            th.start()
            try:
                for route, expected_mime in (
                    ("/favicon.svg", "image/svg+xml"),
                    ("/favicon.ico", "image/x-icon"),
                    ("/apple-touch-icon.png", "image/png"),
                ):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as r_fav:
                        self.assertEqual(r_fav.status, 200)
                        self.assertIn(expected_mime, r_fav.headers.get("Content-Type", ""))
                        self.assertIn("max-age=86400", r_fav.headers.get("Cache-Control", ""))
                        self.assertGreater(len(r_fav.read()), 64)
            finally:
                httpd.shutdown()
                httpd.server_close()

        # 5. Frontend Heuristic-Only Mode UI + Score Source check via Node VM
        node_bin = shutil.which("node")
        if node_bin:
            js_heur_test = r"""
            const fs = require('fs');
            const vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            if (!html.includes('href="/favicon.svg"') || !html.includes('href="/favicon.ico"') || !html.includes('href="/apple-touch-icon.png"')) {
              throw new Error('Missing favicon <link> tags in dashboard.html <head>');
            }
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            function mkClassList() {
              const s = new Set(['hidden']);
              return {
                add(c){ s.add(c); }, remove(c){ s.delete(c); },
                toggle(c, b){ if (b === undefined) { if (s.has(c)) s.delete(c); else s.add(c); } else if (b) s.add(c); else s.delete(c); },
                contains(c){ return s.has(c); },
              };
            }
            const actionBtns = [{ disabled: false, title: '' }, { disabled: false, title: '' }];
            function mkEl(id) {
              const el = {
                id: id || '', style: { setProperty(){}, removeProperty(){} },
                classList: mkClassList(),
                addEventListener(){}, removeEventListener(){}, setAttribute(){},
                querySelector(){ return mkEl(''); }, querySelectorAll(){ return []; },
                getContext(){ return { save(){}, scale(){}, restore(){}, clearRect(){}, fillRect(){}, strokeRect(){} }; },
                getBoundingClientRect(){ return { width: 1200, height: 44, top: 0, left: 0 }; },
                scrollIntoView(){}, scrollTo(){}, appendChild(){}, insertAdjacentHTML(){},
                innerHTML: '', textContent: '', value: '', checked: true, disabled: false, options: [], dataset: {},
              };
              if (id === 'exScoreSource') el.value = 'heuristic';
              if (id === 'exMinScore') el.value = '4';
              if (id === 'exAgent' || id === 'exTaskType') el.value = 'all';
              return el;
            }
            const sandbox = {
              console, setTimeout: () => 1, clearTimeout(){}, setInterval: () => 1, clearInterval(){},
              fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({ llm_config: { enabled: false, model: '' } }) }),
              URLSearchParams, encodeURIComponent, decodeURIComponent, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Promise,
              localStorage: { getItem: () => '1.10.3', setItem(){}, removeItem(){} },
              sessionStorage: { getItem: () => '1', setItem(){}, removeItem(){} },
              history: { replaceState(){} },
              screen: { width: 1440, height: 900 },
              navigator: { userAgent: 'Mozilla/5.0 Macintosh', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
              window: { innerWidth: 1440, devicePixelRatio: 2, location: { search: '', hash: '', protocol: 'https:', hostname: 'localhost', port: '8430', host: 'localhost:8430', pathname: '/', origin: 'https://localhost:8430' }, addEventListener(){} },
              document: {
                cookie: '', body: mkEl('body'), documentElement: mkEl('html'), activeElement: null,
                getElementById: id => (els[id] = els[id] || mkEl(id)),
                querySelector: () => mkEl(''),
                querySelectorAll: sel => (sel === '.llm-action-only' ? actionBtns : []),
                addEventListener(){}, createElement: () => mkEl(''),
              },
            };
            vm.createContext(sandbox);
            vm.runInContext(script, sandbox);

            els['llmEnabled'] = mkEl('llmEnabled');
            els['llmEnabled'].checked = false;
            sandbox.syncCurationModeUi();
            if (!els['modeCardHeuristic'].classList.contains('active-heur')) {
              throw new Error('Expected modeCardHeuristic to have active-heur when llmEnabled=false');
            }
            if (els['heuristicModeInfoBanner'].classList.contains('hidden')) {
              throw new Error('Expected heuristicModeInfoBanner to be visible when llmEnabled=false');
            }
            if (!actionBtns.every(b => b.disabled === true)) {
              throw new Error('Expected .llm-action-only buttons to be disabled in Heuristic-Only Mode');
            }
            const bf = sandbox.getBuilderFilters();
            if (bf.score_source !== 'heuristic') {
              throw new Error('Expected getBuilderFilters().score_source === heuristic, got ' + bf.score_source);
            }
            """
            proc_h = subprocess.run([node_bin, "-e", js_heur_test], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc_h.returncode, 0, msg=proc_h.stderr or proc_h.stdout)

    def test_carbon_optimizations_backup_throttle_incremental_sqlite_chunk_memo_gzip_and_etag(self) -> None:
        """Verify Phase 1-5 optimizations: backup cooldown throttling, zero-TOAST clean verdicts,
        incremental OpenCode SQLite diffing, Pass-2 clean-chunk SHA-256 memoization, HTTP ETag/304,
        counts_only /api/sessions, gzip /api/ingest + chunked laptop pusher, opt-in gzip download, and lazy Drawer counts."""
        import gzip as _gzip
        import subprocess
        import threading
        import urllib.error
        import urllib.request
        from unittest.mock import patch

        from src.curation import JudgeClient
        from src.db import PostgresTraceStore
        from src.parsers import parse_iso_ts
        from src.server import DualProtocolHTTPServer, create_handler
        import src.server as srv_mod
        from src.worker import is_archive_backup_dirty

        # 1. Archive backup throttling respects min_age_sec & tracks dirty flag until force=True flush
        mstore = FakeMemoryStore()
        mstore.sessions["claude-code:s-bak"] = {"id": "claude-code:s-bak", "agent": "claude-code", "messages": []}
        with tempfile.TemporaryDirectory() as tmpd:
            bpath = os.path.join(tmpd, "_archive_backup", "sessions-latest.jsonl.gz")
            self.assertEqual(maybe_run_archive_backup(mstore, dirty=True, min_age_sec=3600, backup_path=bpath), 1)
            self.assertFalse(is_archive_backup_dirty())
            # Second call within cooldown must NOT rewrite the 100 MB archive, and marks dirty=True
            self.assertEqual(maybe_run_archive_backup(mstore, dirty=True, min_age_sec=3600, backup_path=bpath), 0)
            self.assertTrue(is_archive_backup_dirty())
            # Forced flush (e.g. SIGTERM / --backup-now) writes and clears dirty flag
            self.assertEqual(maybe_run_archive_backup(mstore, force=True, backup_path=bpath), 1)
            self.assertFalse(is_archive_backup_dirty())

        # 2. Zero-TOAST clean verdict in PostgresTraceStore.save_llm_verdict
        executed_sqls: list[str] = []

        class _NoToastCursor:
            def __init__(self, row: Any = None):
                self._row = row

            def fetchone(self) -> Any:
                return self._row

        class _NoToastConn:
            def __enter__(self) -> "_NoToastConn":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> _NoToastCursor:
                executed_sqls.append(sql)
                if "SELECT title, project" in sql:
                    return _NoToastCursor({
                        "title": "Fix bug",
                        "project": "demo",
                        "cwd": "/workspace",
                        "assistant_turn_count": 4,
                        "estimated_sft_tokens": 1200,
                        "privacy_quarantine": False,
                        "privacy_risk": "clean",
                        "metadata": {"privacy": {}},
                    })
                return _NoToastCursor(None)

            def commit(self) -> None:
                pass

        ps = PostgresTraceStore.__new__(PostgresTraceStore)
        ps._Jsonb = lambda x: x
        ps.connect = lambda autocommit=False, direct=False: _NoToastConn()  # type: ignore[method-assign]
        ok_clean = ps.save_llm_verdict(
            "codex:clean-1",
            {
                "score": 5,
                "completed": True,
                "task_type": "bugfix",
                "difficulty": "medium",
                "topic": "Fix SQLite incremental scan",
                "reason": "Clean verified fix.",
                "tech_stacks": ["python", "sql-db"],
                "pii_clean": True,
                "pii_findings": [],
                "pii_replacements": [],
                "pii_full_coverage": True,
                "pii_clean_chunk_hashes": ["abc123def456"],
            },
            judge_model="GLM-5.3",
        )
        self.assertTrue(ok_clean)
        self.assertFalse(any("SELECT messages FROM sessions" in s for s in executed_sqls))
        upd_sql = next(s for s in executed_sqls if "UPDATE sessions" in s)
        self.assertNotIn("messages = %s", upd_sql)

        # 3. Incremental OpenCode SQLite ingestion parses ONLY modified sessions
        with tempfile.TemporaryDirectory() as tmpd:
            db_path = os.path.join(tmpd, "opencode.db")
            con = sqlite3.connect(db_path)
            con.executescript(
                """
                CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, model TEXT, time_created INTEGER, time_updated INTEGER);
                CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);
                CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
                """
            )
            for idx, (sid, upd_ms) in enumerate([("s1", 1700000100000), ("s2", 1700000200000), ("s3", 1700000300000)], start=1):
                con.execute("INSERT INTO session VALUES (?, NULL, '/Users/jdoeuser/src/demo', ?, 'claude-opus-5-5', ?, ?)", (sid, f"Task {idx}", upd_ms - 1000, upd_ms))
                con.execute("INSERT INTO message VALUES (?, ?, ?, ?)", (f"u{idx}", sid, upd_ms - 500, json.dumps({"role": "user"})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)", (f"pu{idx}", f"u{idx}", sid, upd_ms - 500, json.dumps({"type": "text", "text": f"Fix issue {idx}"})))
                con.execute("INSERT INTO message VALUES (?, ?, ?, ?)", (f"a{idx}", sid, upd_ms, json.dumps({"role": "assistant", "modelID": "claude-opus-5-5"})))
                con.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)", (f"pa{idx}", f"a{idx}", sid, upd_ms, json.dumps({"type": "text", "text": f"Resolved issue {idx} and tests pass."})))
            con.commit()
            con.close()

            known = {
                "opencode:s1": (parse_iso_ts(1700000100000), 2),
                "opencode:s2": (parse_iso_ts(1700000200000), 2),
                "opencode:s3": (parse_iso_ts(1700000299000), 2),  # stale timestamp -> must re-parse!
            }
            inc_sessions = parse_opencode_db(tmpd, known_sessions=known)
            self.assertEqual([s.id for s in inc_sessions], ["opencode:s3"])

        # 4. Pass-2 clean-chunk SHA-256 memoization skips unchanged prefix chunks
        jc = JudgeClient.from_config({"max_input_chars": 12000, "enable_pii_audit": True})
        chunk_calls = {"n": 0}

        def _memo_post(payload: Any) -> dict:
            usr_txt = payload["messages"][1]["content"]
            if usr_txt.startswith("TRANSCRIPT CHUNK "):
                chunk_calls["n"] += 1
                return {"choices": [{"message": {"content": '{"pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'}}]}
            return {"choices": [{"message": {"content": '{"score": 5, "completed": true, "task_type": "feature", "difficulty": "medium", "topic": "API", "reason": "OK", "pii_clean": true, "sensitive_domain": false, "pii_findings": [], "pii_replacements": []}'}}]}

        jc._post_chat = _memo_post  # type: ignore[method-assign]
        long_msgs = [
            {"role": "user", "content": "Build service"},
            *[{"role": "tool", "content": "\n".join(f"rec_{b}_{k} = {k * 13}" for k in range(400))} for b in range(4)],
            {"role": "assistant", "content": "Built cleanly."},
        ]
        v1 = jc.judge_messages(long_msgs, chunk_workers=2)
        assert v1 is not None
        first_chunk_calls = chunk_calls["n"]
        self.assertGreaterEqual(first_chunk_calls, 2)
        saved_hashes = v1.get("pii_clean_chunk_hashes") or []
        self.assertEqual(len(saved_hashes), first_chunk_calls)

        # Re-judging the exact same chunks with known_clean_chunk_hashes performs 0 Pass-2 calls!
        chunk_calls["n"] = 0
        v2 = jc.judge_messages(long_msgs, chunk_workers=2, known_clean_chunk_hashes=saved_hashes)
        assert v2 is not None
        self.assertEqual(chunk_calls["n"], 0)
        self.assertTrue(v2["pii_full_coverage"])

        # 5. Server ETag/304, cached /api/tls/status, counts_only /api/sessions, gzip /api/ingest & laptop pusher, opt-in gzip download
        with tempfile.TemporaryDirectory() as tmpd:
            exp_dir = Path(tmpd) / "exp1"
            exp_dir.mkdir(parents=True, exist_ok=True)
            train_payload = (json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n").encode("utf-8") * 20
            (exp_dir / "train.jsonl").write_bytes(train_payload)

            ingested_batches: list[int] = []
            list_limits_seen: list[int] = []

            class _OptMockStore:
                def list_sessions(self, filters: dict, limit: int = 100, offset: int = 0) -> dict:
                    list_limits_seen.append(limit)
                    return {"total": 7, "total_estimated_sft_tokens": 42000, "sessions": [], "active_items": []}

                def get_export_run(self, rid: int) -> dict:
                    return {"id": rid, "name": "opt-exp", "output_dir": str(exp_dir)}

                def upsert_remote_sessions_batch(self, items: list) -> int:
                    ingested_batches.append(len(items))
                    return len(items)

            orig_tok = srv_mod.INGEST_TOKEN
            srv_mod.INGEST_TOKEN = "test-opt-token-123"
            httpd = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(_OptMockStore()), ssl_context=None, certs_dir=Path(tmpd))
            httpd.tls_info = {
                "present": False, "ca_present": False, "sans": [], "auto_fallback": False,
                "ssl_configured": False, "mode": "none", "apple_398d_compliant": True,
            }
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            th.start()
            try:
                # 5a. ETag & 304 Not Modified on GET /
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r1:
                    etag = r1.headers.get("ETag")
                    self.assertTrue(etag)
                    self.assertEqual(r1.headers.get("Cache-Control"), "no-cache")
                req_304 = urllib.request.Request(f"http://127.0.0.1:{port}/", headers={"If-None-Match": etag})
                with self.assertRaises(urllib.error.HTTPError) as cm304:
                    urllib.request.urlopen(req_304, timeout=5)
                self.assertEqual(cm304.exception.code, 304)
                cm304.exception.close()

                # 5b. Cached /api/tls/status never calls inspect_tls_certificate (0 openssl forks)
                with patch.object(srv_mod, "inspect_tls_certificate", side_effect=AssertionError("must use cached tls_info")):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tls/status", timeout=5) as r_tls:
                        self.assertEqual(r_tls.status, 200)

                # 5c. counts_only=1 passes limit=0
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions?counts_only=1&limit=1", timeout=5) as r_cnt:
                    cnt_doc = json.loads(r_cnt.read().decode("utf-8"))
                    self.assertEqual(cnt_doc["total"], 7)
                    self.assertEqual(list_limits_seen[-1], 0)

                # 5d. Opt-in streaming gzip on /api/exports/1/download?file=train&compress=gzip
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/exports/1/download?file=train&compress=gzip", timeout=5) as r_gz:
                    self.assertEqual(r_gz.headers.get("Content-Type"), "application/gzip")
                    self.assertEqual(_gzip.decompress(r_gz.read()), train_payload)

                # 5e. Chunked gzipped laptop/push_traces.py + state.json checkpointing
                import laptop.push_traces as pusher

                cc_dir = Path(tmpd) / "claude_proj" / "demo"
                (cc_dir / "ses-main" / "subagents").mkdir(parents=True, exist_ok=True)
                sample_lines = [
                    {"type": "user", "uuid": "u1", "parentUuid": None, "cwd": "/Users/jdoeuser/src/demo", "timestamp": "2026-12-20T10:00:00Z", "message": {"role": "user", "content": "Run pytest " + ("x" * 600)}},
                    {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-12-20T10:00:05Z", "message": {"id": "m1", "role": "assistant", "model": "claude-opus-5-5", "usage": {"input_tokens": 50, "output_tokens": 20}, "content": [{"type": "text", "text": "All tests pass cleanly."}]}},
                ]
                (cc_dir / "ses-main.jsonl").write_text("\n".join(json.dumps(x) for x in sample_lines) + "\n", encoding="utf-8")
                (cc_dir / "ses-main" / "subagents" / "agent-sub1.jsonl").write_text("\n".join(json.dumps(x) for x in sample_lines) + "\n", encoding="utf-8")
                st_file = os.path.join(tmpd, "push_state.json")
                rc1 = pusher.main([
                    "--url", f"http://127.0.0.1:{port}",
                    "--token", "test-opt-token-123",
                    "--device-id", "macbook",
                    "--claude-dir", str(Path(tmpd) / "claude_proj"),
                    "--state-path", st_file,
                    "--batch-sessions", "1",
                ])
                self.assertEqual(rc1, 0)
                self.assertEqual(ingested_batches, [1, 1])
                self.assertTrue(os.path.isfile(st_file))
                # Second run must push 0 sessions because state.json checkpointed both files
                ingested_batches.clear()
                rc2 = pusher.main([
                    "--url", f"http://127.0.0.1:{port}",
                    "--token", "test-opt-token-123",
                    "--device-id", "macbook",
                    "--claude-dir", str(Path(tmpd) / "claude_proj"),
                    "--state-path", st_file,
                    "--batch-sessions", "1",
                ])
                self.assertEqual(rc2, 0)
                self.assertEqual(ingested_batches, [])
            finally:
                srv_mod.INGEST_TOKEN = orig_tok
                httpd.shutdown()
                httpd.server_close()

        # 6. Frontend deferred tech-pin counts skip synchronous full-corpus regex scanning on first paint
        node_bin = shutil.which("node")
        if node_bin:
            js_defer = r"""
            const fs = require('fs'), vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            const mkEl = (id) => ({ id, innerHTML:'', textContent:'', value:'', classList:{add(){},remove(){},toggle(){},contains:()=>false}, style:{}, addEventListener(){}, options:[], add(){}, querySelectorAll:()=>[] });
            const sb = {
              console, setTimeout: () => 1, clearTimeout: () => {}, encodeURIComponent, decodeURIComponent, URLSearchParams,
              Option: function(){}, navigator: {}, localStorage: { getItem: () => '', setItem: () => {} },
              window: { innerWidth: 1280, location: { protocol: 'http:', host: '127.0.0.1:8430', pathname: '/', search: '', origin: 'http://127.0.0.1:8430' }, isSecureContext: false },
              fetch: async () => ({ ok: true, json: async () => ({}) }),
              document: { visibilityState: 'visible', cookie: '', body: mkEl('body'), activeElement: null, addEventListener(){}, querySelectorAll:()=>[], querySelector:()=>mkEl(''), createElement:()=>mkEl(''), getElementById: id => (els[id] = els[id] || mkEl(id)) },
            };
            vm.createContext(sb);
            vm.runInContext(script, sb);
            vm.runInContext(`
              activeDrawerSession = { id: 'codex:big', tech_tags: ['python', 'go', 'rust'], metadata: {} };
              activeDrawerMsgs = Array.from({length: 400}, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'turn ' + i + ' go test ./...' }));
              drawerTechIndexCache = null;
              drawerTechIndexMsgsRef = null;
              activeDrawerTechSlug = '';
              const hDeferred = renderDrawerTechPinsSection(activeDrawerSession, { deferCounts: true });
              if (!hDeferred.includes("onDrawerTechPinClick('go', event)")) throw new Error('Missing deferred pin');
              if (drawerTechIndexCache && drawerTechIndexCache.size > 0) throw new Error('Expected 0 sync regex indexes when deferCounts=true, got ' + drawerTechIndexCache.size);
            `, sb);
            """
            proc_d = subprocess.run([node_bin, "-e", js_defer], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc_d.returncode, 0, msg=proc_d.stderr or proc_d.stdout)

    def test_zero_dep_parquet_export_all_formats_and_download(self) -> None:
        """Verify zero-dependency pure-Python Apache Parquet export across all 9 dataset formats,
        streaming generator inputs, veRL auto-enable, /download?file=train_parquet, and PyArrow validation."""
        import threading
        import urllib.request

        from src.parquet_export import convert_jsonl_to_parquet
        from src.server import DualProtocolHTTPServer, create_handler
        from src.sft_pipeline import SUPPORTED_DATASET_FORMATS

        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None

        def _make_row(idx: int, score: int = 5, has_err_recovery: bool = False) -> dict:
            msgs = [
                {"role": "user", "content": f"Fix parser edge case #{idx} in repo_{idx}"},
                {
                    "role": "assistant",
                    "reasoning_content": f"Let me inspect and test module_{idx}.py",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{idx}_1",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": json.dumps({"command": f"pytest tests/test_{idx}.py"})},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{idx}_1",
                    "is_error": has_err_recovery,
                    "content": "AssertionError: boom" if has_err_recovery else "4 passed in 0.11s",
                },
            ]
            if has_err_recovery:
                msgs.extend([
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{idx}_2",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": json.dumps({"command": f"pytest tests/test_{idx}.py"})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": f"call_{idx}_2", "is_error": False, "content": "4 passed in 0.09s"},
                ])
            msgs.append({"role": "assistant", "content": f"Fixed parser edge case #{idx} and verified pytest passes cleanly."})
            return {
                "id": f"claude-code:pq-{idx}",
                "agent": "claude-code",
                "raw_session_id": f"pq-{idx}",
                "is_subagent": False,
                "cwd": f"/workspace/repo_{idx}",
                "project": f"repo_{idx}",
                "primary_model": "claude-opus-5-5",
                "has_verification": score >= 4,
                "outcome": "success" if score >= 4 else "failure",
                "heuristic_score": score,
                "llm_score": score,
                "effective_score": score,
                "task_type": "bugfix",
                "difficulty": "medium",
                "judge": {"score": score, "completed": score >= 4, "task_type": "bugfix", "difficulty": "medium", "topic": f"Fix #{idx}"},
                "privacy_quarantine": False,
                "privacy_approved": True,
                "tech_tags": ["python", "pytest"],
                "signals": [],
                "tool_definitions": [
                    {
                        "type": "function",
                        "function": {
                            "name": "Bash",
                            "description": "Run shell command",
                            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                        },
                    }
                ],
                "messages": msgs,
                "metadata": {"verification": {"has_verification": score >= 4, "methods": ["pytest"], "status": "passed"}},
            }

        pos_rows = [_make_row(i, score=5, has_err_recovery=(i % 2 == 0)) for i in range(1, 5)]
        neg_rows = [_make_row(100, score=2, has_err_recovery=False)]

        with tempfile.TemporaryDirectory() as tmpd:
            for fmt in SUPPORTED_DATASET_FORMATS:
                out_dir = Path(tmpd) / f"exp_{fmt}"
                # Pass a true streaming generator to verify generator-safe `input_sessions` counting too!
                gen_rows = (r for r in pos_rows)
                rep = export_sft_dataset(
                    gen_rows,
                    output_dir=out_dir,
                    dataset_format=fmt,
                    negative_rows=neg_rows,
                    reasoning_mode="inline",
                    valid_ratio=0.25,
                    test_ratio=0.0,
                    seed=42,
                    write_parquet=None if fmt == "verl" else True,
                )
                self.assertEqual(rep["input_sessions"], len(pos_rows), msg=f"format={fmt}")
                self.assertTrue(rep["parquet_exported"], msg=f"format={fmt} should emit Parquet")
                pq_train = out_dir / "train.parquet"
                self.assertTrue(pq_train.is_file(), msg=f"Missing train.parquet for {fmt}")
                raw_pq = pq_train.read_bytes()
                self.assertTrue(raw_pq.startswith(b"PAR1") and raw_pq.endswith(b"PAR1"))

                if pq is not None:
                    tbl = pq.read_table(str(pq_train))
                    self.assertEqual(tbl.num_rows, rep["train_records"], msg=f"PyArrow row count mismatch for {fmt}")
                    if fmt == "verl":
                        py_rows = tbl.to_pylist()
                        self.assertIsInstance(py_rows[0]["prompt"], list)
                        self.assertIn("role", py_rows[0]["prompt"][0])
                        self.assertIsInstance(py_rows[0]["reward_model"], dict)
                        self.assertIsInstance(py_rows[0]["extra_info"], dict)
                    if (out_dir / "valid.parquet").is_file():
                        vtbl = pq.read_table(str(out_dir / "valid.parquet"))
                        self.assertEqual(vtbl.num_rows, rep["valid_records"])

            # Verify convert_jsonl_to_parquet helper and HTTP /api/exports/1/download?file=train_parquet
            verl_dir = Path(tmpd) / "exp_verl"
            conv_pq = Path(tmpd) / "converted.parquet"
            conv_n = convert_jsonl_to_parquet(verl_dir / "train.jsonl", conv_pq)
            self.assertGreater(conv_n, 0)
            if pq is not None:
                self.assertEqual(pq.read_table(str(conv_pq)).num_rows, conv_n)

            class _PqMockStore:
                def get_export_run(self, rid: int) -> dict:
                    return {"id": rid, "name": "verl-run", "output_dir": str(verl_dir)}

            httpd = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(_PqMockStore()), ssl_context=None)
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/exports/1/download?file=train_parquet", timeout=5) as r_dl:
                    self.assertEqual(r_dl.status, 200)
                    self.assertIn("verl-run-train.parquet", r_dl.headers.get("Content-Disposition", ""))
                    dl_bytes = r_dl.read()
                    self.assertTrue(dl_bytes.startswith(b"PAR1") and dl_bytes.endswith(b"PAR1"))
                    self.assertEqual(dl_bytes, (verl_dir / "train.parquet").read_bytes())
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_mega_session_slice_api_and_partial_pii_rescan_route(self) -> None:
        """Verify auto_slice_over/turn_limit mega-session slicing and POST /api/llm/rescan-partial-coverage."""
        import threading
        import urllib.request

        from src.server import DualProtocolHTTPServer, create_handler

        huge_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(1500)]
        small_msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

        class _SliceMockStore:
            def __init__(self) -> None:
                self.rescan_calls = 0

            def get_session(self, sid: str) -> Optional[dict]:
                if sid == "codex:mega":
                    return {"id": sid, "agent": "codex", "messages": huge_msgs}
                if sid == "codex:small":
                    return {"id": sid, "agent": "codex", "messages": small_msgs}
                return None

            def queue_partial_pii_rescan(self) -> int:
                self.rescan_calls += 1
                return 58

        ms = _SliceMockStore()
        httpd = DualProtocolHTTPServer(("127.0.0.1", 0), create_handler(ms), ssl_context=None)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            # Mega session (>1200) gets sliced to 240 turns
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions/codex%3Amega?view=archive&auto_slice_over=1200&turn_limit=240", timeout=5) as r1:
                d1 = json.loads(r1.read().decode("utf-8"))
                self.assertTrue(d1["messages_sliced"])
                self.assertEqual(d1["messages_total"], 1500)
                self.assertEqual(len(d1["session"]["messages"]), 240)
            # Normal session (<=1200) stays unsliced
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions/codex%3Asmall?view=archive&auto_slice_over=1200&turn_limit=240", timeout=5) as r2:
                d2 = json.loads(r2.read().decode("utf-8"))
                self.assertFalse(d2["messages_sliced"])
                self.assertEqual(d2["messages_total"], 2)
                self.assertEqual(len(d2["session"]["messages"]), 2)
            # Partial-coverage rescan endpoint queues partial sessions
            req_p = urllib.request.Request(f"http://127.0.0.1:{port}/api/llm/rescan-partial-coverage", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_p, timeout=5) as r3:
                d3 = json.loads(r3.read().decode("utf-8"))
                self.assertTrue(d3["ok"])
                self.assertEqual(d3["queued"], 58)
                self.assertEqual(ms.rescan_calls, 1)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_runtime_optimizations_six_fixes(self) -> None:
        """Verify all 6 runtime performance optimizations:
        1) Linear-time privacy.py regexes (no backtracking on dot-heavy commands or large code blobs),
        2) No-op upsert WHERE guard + bounded backup cursor itersize + deferred daemon backup,
        3) Watermark-backed stats cache TTL > 8s + single-TOAST get_session_slice with SET LOCAL work_mem,
        4) Active-session settle cooldown on automatic LLM judge batches,
        5) Lazy message loading in auto-scrub / tech-tag verify + MALLOC_ARENA_MAX=2,
        6) Fast BPE token estimator equivalence & finditer smart_truncate + dashboard poll deduplication."""
        import shutil
        import subprocess
        import time as _time

        from src.db import PostgresTraceStore
        from src.privacy import BASH_SENSITIVE_READ_RE, SessionPrivacyFirewall
        from src.sft_pipeline import _BPE_DIGIT_CHARS, _BPE_PUNCT_CHARS, estimate_text_bpe_tokens, smart_truncate
        from src.worker import run_llm_judge_batch

        # 1. Privacy regex safety & linear-time speed (no catastrophic backtracking)
        self.assertIsNotNone(BASH_SENSITIVE_READ_RE.search("cat .env"))
        self.assertIsNotNone(BASH_SENSITIVE_READ_RE.search(". .env.local"))
        self.assertIsNotNone(BASH_SENSITIVE_READ_RE.search("head -n 20 ~/.ssh/id_rsa"))
        self.assertIsNotNone(BASH_SENSITIVE_READ_RE.search("cat /etc/ssl/server.pem"))
        self.assertIsNone(BASH_SENSITIVE_READ_RE.search("python3 -c 'print(self.foo.bar.baz)'"))

        dot_heavy_cmd = "python3 -c '" + ("self.alpha.beta.gamma.delta(); " * 3000) + "'"
        t0 = _time.monotonic()
        fw = SessionPrivacyFirewall(session_id="perf-test")
        sens_lbl, _ = fw._inspect_tool_call_sensitivity("Bash", {"command": dot_heavy_cmd})
        dt_bash = _time.monotonic() - t0
        self.assertIsNone(sens_lbl)
        self.assertLess(dt_bash, 0.25, f"BASH_SENSITIVE_READ_RE took too long: {dt_bash:.3f}s")

        # Large identifier-heavy text with 'key' should scrub real secret and stay fast
        big_code = ("for item_key in collection_items:\n    process_key(item_key)\n" * 3000) + "\nAPI_KEY=AbCdEfGhIjKlMnOpQrStUvWxYz123456\n"
        t1 = _time.monotonic()
        scrubbed_big = fw.scrub_text(big_code)
        dt_sec = _time.monotonic() - t1
        self.assertNotIn("AbCdEfGhIjKlMnOpQrStUvWxYz123456", scrubbed_big)
        self.assertIn("test_secret_", scrubbed_big)
        self.assertLess(dt_sec, 0.35, f"SECRET_ASSIGNMENT_RE took too long: {dt_sec:.3f}s")

        # IPv6 scrubbed, timestamps untouched
        ip_txt = "Time 12:34:56 peer 2606:4700:4700::1111 ok"
        ip_out = fw.scrub_text(ip_txt)
        self.assertIn("12:34:56", ip_out)
        self.assertNotIn("2606:4700:4700::1111", ip_out)
        self.assertIn("2001:db8::", ip_out)

        # 2. No-op upsert WHERE guard (rowcount=0 -> upserted=0, ingest_sources still records parsed session_count=1)
        upsert_sqls: list[tuple[str, Any]] = []

        class _NoopUpsertCur:
            def __init__(self) -> None:
                self.rowcount = 0

            def __enter__(self) -> "_NoopUpsertCur":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> None:
                upsert_sqls.append((sql, params))
                self.rowcount = 0 if "INSERT INTO sessions" in sql else 1

        class _NoopUpsertConn:
            def cursor(self) -> _NoopUpsertCur:
                return _NoopUpsertCur()

        ps_up = PostgresTraceStore.__new__(PostgresTraceStore)
        ps_up._Jsonb = lambda x: x
        s_noop = NormalizedSession(
            id="claude-code:noop-1",
            agent="claude-code",
            raw_session_id="noop-1",
            source_key="/tmp/noop.jsonl",
            project="demo",
            cwd="/workspace",
            title="Test",
            primary_model="claude-opus-4-6",
            message_count=2,
            user_turn_count=1,
            assistant_turn_count=1,
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        )
        up_cnt = ps_up._upsert_source_and_sessions_on_conn(
            _NoopUpsertConn(),
            source_key="/tmp/noop.jsonl",
            agent="claude-code",
            mtime_ns=999,
            size_bytes=500,
            sessions=[s_noop],
        )
        self.assertEqual(up_cnt, 0)
        sess_ins_sql = next(sql for sql, _ in upsert_sqls if "INSERT INTO sessions" in sql)
        self.assertIn("ON CONFLICT (id) DO UPDATE SET", sess_ins_sql)
        self.assertIn("WHERE (", sess_ins_sql)
        src_ins_params = next(p for sql, p in upsert_sqls if "INSERT INTO ingest_sources" in sql)
        self.assertEqual(src_ins_params[4], 1)  # parsed_session_count preserved

        # 3. Stats cache persists across >5s when wm_sig matches, and get_session_slice uses SET LOCAL work_mem
        stats_queries: list[str] = []

        class _StatsCur:
            def __init__(self, one: Any = None, many: Any = None):
                self._one = one
                self._many = many if many is not None else []

            def fetchone(self) -> Any:
                return self._one

            def fetchall(self) -> Any:
                return self._many

        class _StatsConn:
            def __enter__(self) -> "_StatsConn":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> _StatsCur:
                stats_queries.append(sql)
                if "wm_cnt" in sql:
                    return _StatsCur(one={"wm_cnt": 10, "wm_ing": "t1", "wm_upd": "t1", "wm_jud": "t1", "wm_llm": 9, "wm_app": 1, "wm_quar": 0, "wm_del": 0, "wm_sc": 40, "wm_tok": 1000, "wm_tags": 20})
                if "total_sessions" in sql:
                    return _StatsCur(one={"total_sessions": 10})
                if "scan_interval_sec" in sql:
                    return _StatsCur(one={"value": 3600})
                if "llm_config" in sql:
                    return _StatsCur(one={"value": {"enabled": True, "model": "GLM-5.3"}})
                if "COUNT(*) AS c" in sql:
                    return _StatsCur(one={"c": 0})
                if "worker_heartbeats" in sql:
                    return _StatsCur(one={"mode": "idle", "active_items": []})
                return _StatsCur(many=[])

        import threading
        ps_st = PostgresTraceStore.__new__(PostgresTraceStore)
        ps_st._stats_cache_lock = threading.Lock()
        ps_st._stats_cache = {"sig": None, "fetched_at": 0.0, "rollups": None}
        ps_st.connect = lambda autocommit=False, direct=False: _StatsConn()  # type: ignore[method-assign]
        ps_st.get_dashboard_stats()
        first_n = len(stats_queries)
        # Simulate 12 seconds elapsed (previously expired at 5s)
        ps_st._stats_cache["fetched_at"] = _time.monotonic() - 12.0
        stats_queries.clear()
        ps_st.get_dashboard_stats()
        self.assertLess(len(stats_queries), first_n)
        self.assertFalse(any("total_sessions" in q for q in stats_queries))
        # Explicit invalidation forces recompute
        ps_st._invalidate_stats_cache()
        stats_queries.clear()
        ps_st.get_dashboard_stats()
        self.assertTrue(any("total_sessions" in q for q in stats_queries))

        # get_session_slice uses SET LOCAL work_mem and single TOAST read
        slice_sqls: list[str] = []

        class _SliceConn:
            def __enter__(self) -> "_SliceConn":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> _StatsCur:
                slice_sqls.append(sql)
                if "SET LOCAL work_mem" in sql:
                    return _StatsCur()
                if "sliced_messages" in sql:
                    return _StatsCur(one={"total_msgs": 5000, "sliced_messages": [{"role": "user", "content": "hi"}]})
                return _StatsCur(one={"id": "codex:mega", "message_count": 5000})

            def commit(self) -> None:
                pass

        ps_sl = PostgresTraceStore.__new__(PostgresTraceStore)
        ps_sl.connect = lambda autocommit=False, direct=False: _SliceConn()  # type: ignore[method-assign]
        sl_out = ps_sl.get_session_slice("codex:mega", turn_offset=0, turn_limit=240, auto_slice_over=1200)
        self.assertIsNotNone(sl_out)
        assert sl_out is not None
        self.assertTrue(sl_out["messages_sliced"])
        self.assertEqual(sl_out["messages_total"], 5000)
        self.assertTrue(any("SET LOCAL work_mem = '96MB'" in q for q in slice_sqls))
        self.assertNotIn("jsonb_array_length", slice_sqls[0])

        # 4. Active-session settle cooldown SQL & worker wiring
        settle_sqls: list[tuple[str, Any]] = []

        class _SettleConn:
            def __enter__(self) -> "_SettleConn":
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def execute(self, sql: str, params: Any = None) -> _StatsCur:
                settle_sqls.append((sql, params))
                return _StatsCur(many=[])

        ps_set = PostgresTraceStore.__new__(PostgresTraceStore)
        ps_set.connect = lambda autocommit=False, direct=False: _SettleConn()  # type: ignore[method-assign]
        ps_set.fetch_unjudged_sessions(limit=10, settle_sec=600)
        self.assertIn("INTERVAL '1 second'", settle_sqls[0][0])
        self.assertIn(600, settle_sqls[0][1])

        seen_settle: list[int] = []

        class _SettleMockStore:
            def get_llm_config(self, mask_secret: bool = False) -> dict:
                return {"enabled": True, "base_url": "http://127.0.0.1:4000/v1", "model": "GLM-5.3"}

            def get_scan_interval(self, fallback: int = 3600) -> int:
                return fallback

            def fetch_unjudged_sessions(self, *, limit: int = 25, target_model: str = "", rejudge_outdated: bool = False, include_subagents: bool = False, include_messages: bool = True, settle_sec: int = 0) -> list:
                seen_settle.append(settle_sec)
                return []

            def update_heartbeat(self, **kwargs: Any) -> None:
                pass

        run_llm_judge_batch(_SettleMockStore(), force_run=False, run_backup=False)
        run_llm_judge_batch(_SettleMockStore(), force_run=True, run_backup=False)
        self.assertEqual(seen_settle, [600, 0])

        # 5. Dockerfile sets MALLOC_ARENA_MAX=2
        dockerfile_txt = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("MALLOC_ARENA_MAX=2", dockerfile_txt)

        # 6. Fast BPE estimator exact parity + smart_truncate important lines + dashboard poll sig dedup
        for sample in [
            "def foo(x: int) -> dict:\n    return {'a': 12345, 'b': 'hello world'}\n",
            "UTF-8 café 🚀 42 + 99 = 141 [ok]",
            "",
        ]:
            ref = 0 if not sample else int(
                len(sample) / 4.0
                + sum(sample.count(ch) for ch in _BPE_PUNCT_CHARS) * 0.44
                + sum(sample.count(ch) for ch in _BPE_DIGIT_CHARS) * 0.78
                + (len(sample.encode("utf-8", errors="ignore")) - len(sample)) * 0.55
            ) + 1
            self.assertEqual(estimate_text_bpe_tokens(sample), ref)

        big_out = ("ok line\n" * 400) + "Traceback (most recent call last):\n  File \"app.py\", line 12\nError: boom\n" + ("tail line\n" * 400)
        trunc = smart_truncate(big_out, 1200)
        self.assertIn("Traceback (most recent call last):", trunc)
        self.assertIn("Error: boom", trunc)

        node_bin = shutil.which("node")
        if node_bin:
            js_poll = r"""
            const fs = require('fs'), vm = require('vm');
            const html = fs.readFileSync('src/dashboard.html', 'utf8');
            const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
            const els = {};
            const mkEl = (id) => ({ id, innerHTML:'', textContent:'', value:'', checked:true, classList:{add(){},remove(){},toggle(){},contains:()=>false}, style:{}, addEventListener(){}, options:[], add(){}, querySelectorAll:()=>[] });
            const sb = {
              console, setTimeout: () => 1, clearTimeout: () => {}, encodeURIComponent, decodeURIComponent, URLSearchParams,
              Option: function(){}, navigator: {}, localStorage: { getItem: () => '', setItem: () => {} },
              window: { innerWidth: 1280, location: { protocol: 'http:', host: '127.0.0.1:8430', pathname: '/', search: '', origin: 'http://127.0.0.1:8430' }, isSecureContext: false },
              fetch: async () => ({ ok: true, json: async () => ({}) }),
              document: { visibilityState: 'visible', cookie: '', body: mkEl('body'), activeElement: null, addEventListener(){}, querySelectorAll:()=>[], querySelector:()=>mkEl(''), createElement:()=>mkEl(''), getElementById: id => (els[id] = els[id] || mkEl(id)) },
            };
            vm.createContext(sb);
            vm.runInContext(script, sb);
            const s1 = sb._computeStatsPollSig({ totals: { total_sessions: 10, total_sft_tokens: 500 }, worker: { mode: 'idle' }, worker_queue: { pending_total: 0, active_items: [] } });
            const s2 = sb._computeStatsPollSig({ totals: { total_sessions: 10, total_sft_tokens: 500 }, worker: { mode: 'idle' }, worker_queue: { pending_total: 0, active_items: [] } });
            const s3 = sb._computeStatsPollSig({ totals: { total_sessions: 11, total_sft_tokens: 550 }, worker: { mode: 'idle' }, worker_queue: { pending_total: 0, active_items: [] } });
            if (s1 !== s2 || s1 === s3) throw new Error('Unexpected poll sig comparison');
            """
            proc_p = subprocess.run([node_bin, "-e", js_poll], cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc_p.returncode, 0, msg=proc_p.stderr or proc_p.stdout)


if __name__ == "__main__":
    unittest.main()
