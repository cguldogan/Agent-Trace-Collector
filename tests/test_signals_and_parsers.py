"""Unit tests for Phase 3: Harness tool catalog, native system prompt/version/turn_metrics capture,
NeMo Compass-inspired signals (`invalid_tool_args`, `cache_busting`, `user_correction`),
and user-correction preference mining + NeMo Gym `corrected_turn_item_range`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.curation import (
    detect_cache_busting,
    detect_trajectory_signals,
    detect_user_corrections,
    validate_tool_call_args_against_schema,
)
from src.parsers import finalize_session
from src.parsers.claude_code import parse_claude_file
from src.parsers.codex import parse_codex_file
from src.parsers.tool_catalog import get_known_harness_tools
from src.sft_pipeline import export_sft_dataset


class Phase3SignalsAndParsersTests(unittest.TestCase):
    def test_tool_schema_validation_and_cache_busting_and_user_correction_signals(self):
        tools = get_known_harness_tools("claude-code")
        by_name = {t["function"]["name"]: t for t in tools}

        # Valid Bash call
        self.assertEqual(validate_tool_call_args_against_schema("Bash", {"command": "pytest -q"}, by_name), [])
        # Missing required `command` & wrong type on `timeout`
        viols = validate_tool_call_args_against_schema("Bash", {"timeout": "not-an-int"}, by_name)
        self.assertIn("missing_required:command", viols)
        self.assertIn("type_mismatch:timeout:integer", viols)
        # Unparseable raw args
        self.assertEqual(
            validate_tool_call_args_against_schema("Bash", {"__unparseable_arguments__": "{bad"}, by_name),
            ["unparseable_arguments"],
        )

        # Prompt-cache busting detection (>75% sudden cache_read drop on steady/growing context)
        tm = [
            {"input_tokens": 500, "cache_read_tokens": 8000},
            {"input_tokens": 600, "cache_read_tokens": 8400},
            {"input_tokens": 8800, "cache_read_tokens": 500},  # busted!
        ]
        cb = detect_cache_busting(tm)
        self.assertEqual(cb["cache_bust_count"], 1)
        self.assertEqual(cb["cache_bust_turns"], [2])

        # User-correction detection + combined detect_trajectory_signals
        msgs = [
            {"role": "user", "content": "Refactor src/app.py to use async handlers."},
            {
                "role": "assistant",
                "content": "I rewrote src/app.py using sync threads instead.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"timeout": "bad"})}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "user", "content": "No, don't use threads — that's wrong, use asyncio coroutines instead."},
            {"role": "assistant", "content": "Good catch — switched src/app.py to asyncio async def handlers and verified."},
        ]
        corrs = detect_user_corrections(msgs)
        self.assertEqual(len(corrs), 1)
        self.assertEqual(corrs[0]["rejected_assistant_idx"], 1)
        self.assertEqual(corrs[0]["correction_user_idx"], 3)
        self.assertEqual(corrs[0]["recovery_assistant_idx"], 4)

        sig = detect_trajectory_signals(msgs, {"c1": "completed"}, tool_definitions=tools, turn_metrics=tm)
        self.assertIn("invalid_tool_args", sig["flags"])
        self.assertIn("cache_busting", sig["flags"])
        self.assertIn("user_correction", sig["flags"])

    def test_claude_and_codex_parsers_capture_version_turn_metrics_system_and_catalog_schemas(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Claude Code JSONL with version + per-turn cache bust
            cpath = Path(td) / "claude-sess.jsonl"
            c_lines = [
                {
                    "type": "user", "uuid": "u1", "parentUuid": None, "cwd": "/tmp/demo",
                    "version": "2.1.91", "timestamp": "2026-12-20T10:00:00Z",
                    "message": {"role": "user", "content": "Run pytest on tests/"},
                },
                {
                    "type": "assistant", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-12-20T10:00:05Z",
                    "message": {
                        "id": "m1", "model": "claude-opus-4-6",
                        "usage": {"input_tokens": 500, "output_tokens": 100, "cache_read_input_tokens": 6000, "cache_creation_input_tokens": 0},
                        "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -q"}}],
                    },
                },
                {
                    "type": "user", "uuid": "u2", "parentUuid": "a1", "timestamp": "2026-12-20T10:00:07Z",
                    "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "5 passed"}]},
                },
                {
                    "type": "assistant", "uuid": "a2", "parentUuid": "u2", "timestamp": "2026-12-20T10:00:10Z",
                    "message": {
                        "id": "m2", "model": "claude-opus-4-6",
                        "usage": {"input_tokens": 6400, "output_tokens": 80, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 6000},
                        "content": [{"type": "text", "text": "All 5 tests pass cleanly."}],
                    },
                },
            ]
            cpath.write_text("\n".join(json.dumps(x) for x in c_lines), encoding="utf-8")
            csess = parse_claude_file(str(cpath))
            self.assertEqual(len(csess), 1)
            s = csess[0]
            self.assertEqual(s.metadata.get("harness_version"), "2.1.91")
            self.assertEqual(len(s.metadata.get("turn_metrics") or []), 2)
            self.assertIn("cache_busting", s.signals)
            # Known harness catalog gave `Bash` its `required: ["command"]` schema
            bash_def = next(t for t in s.tool_definitions if t["function"]["name"] == "Bash")
            self.assertEqual(bash_def["function"]["parameters"].get("required"), ["command"])

            # 2. Codex JSONL with cli_version + base_instructions
            xpath = Path(td) / "rollout-codex.jsonl"
            x_lines = [
                {
                    "type": "session_meta", "timestamp": "2026-12-20T11:00:00Z",
                    "payload": {
                        "id": "cx-1", "cwd": "/tmp/demo", "model": "gpt-5-codex",
                        "cli_version": "0.17.4",
                        "base_instructions": {"text": "You are Codex CLI running in /tmp/demo."},
                    },
                },
                {
                    "type": "response_item", "timestamp": "2026-12-20T11:00:01Z",
                    "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check python version."}]},
                },
                {
                    "type": "token_usage_record", "timestamp": "2026-12-20T11:00:02Z",
                    "payload": {"response_id": "r1", "usage": {"input_tokens": 400, "output_tokens": 50, "input_tokens_details": {"cached_tokens": 100}}},
                },
                {
                    "type": "response_item", "timestamp": "2026-12-20T11:00:03Z",
                    "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Python 3.12 is installed."}]},
                },
            ]
            xpath.write_text("\n".join(json.dumps(x) for x in x_lines), encoding="utf-8")
            xsess = parse_codex_file(str(xpath))
            self.assertEqual(len(xsess), 1)
            xs = xsess[0]
            self.assertEqual(xs.metadata.get("harness_version"), "0.17.4")
            self.assertIn("Codex CLI", xs.metadata.get("native_system_prompt", ""))
            self.assertEqual(len(xs.metadata.get("turn_metrics") or []), 1)

    def test_user_correction_mines_preference_and_turn_sim_steerability_range(self):
        norm = finalize_session(
            agent="claude-code",
            raw_session_id="uc-1",
            source_key="uc-1.jsonl",
            raw_cwd="/tmp/demo",
            models_counter={"claude-opus-4-6": 2},
            raw_messages=[
                {"role": "system", "content": "You are Claude Code."},
                {"role": "user", "content": "Add a retry helper in src/net.py using httpx."},
                {"role": "assistant", "content": "I added a retry helper using requests instead of httpx."},
                {"role": "user", "content": "No, don't use requests — that's wrong. Please use httpx as requested."},
                {"role": "assistant", "content": "Fixed: replaced requests with httpx async retry helper and verified tests."},
            ],
        )
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertIn("user_correction", norm.signals)
        self.assertTrue(norm.metadata.get("corrected_turns"))

        row = {
            "id": norm.id,
            "agent": norm.agent,
            "raw_session_id": norm.raw_session_id,
            "project": norm.project,
            "cwd": norm.cwd,
            "primary_model": norm.primary_model,
            "is_subagent": False,
            "has_verification": True,
            "outcome": "success",
            "effective_score": 4,
            "heuristic_score": 4,
            "messages": norm.messages,
            "tool_definitions": norm.tool_definitions,
            "metadata": norm.metadata,
            "judge": norm.judge,
        }
        with tempfile.TemporaryDirectory() as td:
            # Flat preference export mines Source #3 `user_correction`
            rep_p = export_sft_dataset([row], output_dir=Path(td) / "pref", dataset_format="preference", valid_ratio=0.0)
            self.assertEqual(rep_p["emitted_total"], 1)
            self.assertEqual(rep_p["transform_counts"].get("preference_user_correction_pairs"), 1)

            # NeMo RL structured preference export also mines `user_correction`
            rep_nrp = export_sft_dataset([row], output_dir=Path(td) / "nrp", dataset_format="nemo_rl_preference", valid_ratio=0.0)
            self.assertEqual(rep_nrp["emitted_total"], 1)
            self.assertEqual(rep_nrp["transform_counts"].get("nemo_rl_pref_user_correction"), 1)

            # NeMo Gym TurnSim attaches `corrected_turn_item_range.steerability`
            rep_ts = export_sft_dataset(
                [row],
                output_dir=Path(td) / "ts",
                dataset_format="nemo_gym_turn_sim",
                system_prompt_mode="preserve",
                valid_ratio=0.0,
            )
            ts_rows = [json.loads(ln) for ln in (Path(td) / "ts" / "train.jsonl").read_text().splitlines() if ln.strip()]
            has_steer = any("corrected_turn_item_range" in r["verifier_metadata"] for r in ts_rows)
            self.assertTrue(has_steer)


if __name__ == "__main__":
    unittest.main()
