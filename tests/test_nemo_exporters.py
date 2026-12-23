"""Unit tests for Phase 1 (loss masking, reasoning history, tool args, hygiene filters,
deterministic hash holdouts) and Phase 2 (NVIDIA-NeMo RL, Automodel, Gym PivotRL,
Gym Turn Simulation, ATIF v1.7, Megatron offline-packed, Tool Eval, Polar Trace, & config sidecars)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.sft_pipeline import (
    export_sft_dataset,
    prepare_portable_record,
    validate_record,
)


def _sample_session(
    *,
    sid: str = "sess-1",
    agent: str = "claude-code",
    project: str = "repo-alpha",
    user_text: str = "Fix the failing parser edge case in src/parser.py and run pytest to verify.",
    include_errored_step: bool = True,
    include_parallel_calls: bool = False,
    native_system: str = "You are Claude Code inside /workspace/project.",
    score: int = 5,
    extra_user_text: str = "",
) -> dict:
    msgs = []
    if native_system:
        msgs.append({"role": "system", "content": native_system})
    msgs.append({"role": "user", "content": user_text})
    if include_errored_step:
        msgs.extend([
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "First let's inspect the file at a wrong path.",
                "tool_calls": [
                    {
                        "id": "call_err_1",
                        "type": "function",
                        "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/missing.py"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_err_1",
                "is_error": True,
                "content": "Error: ENOENT no such file or directory: /workspace/project/missing.py",
            },
        ])
    if include_parallel_calls:
        msgs.extend([
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Read both files in parallel.",
                "tool_calls": [
                    {
                        "id": "call_p1",
                        "type": "function",
                        "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/src/parser.py"})},
                    },
                    {
                        "id": "call_p2",
                        "type": "function",
                        "function": {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/project/tests/test_parser.py"})},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_p1", "content": "def parse(x): return x.strip()"},
            {"role": "tool", "tool_call_id": "call_p2", "content": "assert parse('') == ''"},
        ])
    else:
        msgs.extend([
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let's read src/parser.py and run pytest.",
                "tool_calls": [
                    {
                        "id": "call_ok_1",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": json.dumps({"command": "pytest -q"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_ok_1", "content": "5 passed in 0.12s"},
        ])
    msgs.append({
        "role": "assistant",
        "reasoning_content": "All tests pass cleanly.",
        "content": "Fixed the parser edge case and verified all 5 pytest tests pass.",
    })
    if extra_user_text:
        msgs.extend([
            {"role": "user", "content": extra_user_text},
            {
                "role": "assistant",
                "reasoning_content": "Check git status before replying.",
                "content": "Confirmed git status is clean and ready to commit.",
            },
        ])
    return {
        "id": f"{agent}:{sid}",
        "agent": agent,
        "raw_session_id": sid,
        "project": project,
        "cwd": f"/workspace/{project}",
        "primary_model": "claude-opus-4-6",
        "is_subagent": False,
        "has_verification": True,
        "outcome": "success",
        "effective_score": score,
        "heuristic_score": score,
        "task_type": "bugfix",
        "difficulty": "medium",
        "input_tokens": 1200,
        "output_tokens": 350,
        "cache_read_tokens": 400,
        "estimated_cost_usd": 0.025,
        "messages": msgs,
        "tool_definitions": [],
        "metadata": {"harness_version": "2.1.90"},
    }


class NemoPhase1And2Tests(unittest.TestCase):
    def test_phase1_loss_mask_reasoning_history_tool_args_and_system_preserve(self):
        row = _sample_session(include_errored_step=True)
        rec, errs = prepare_portable_record(
            row,
            reasoning_mode="field",
            reasoning_history_mode="last_turn_only",
            tool_args_format="object",
            system_prompt_mode="preserve",
            emit_loss_mask=True,
            mask_errored_turns=True,
        )
        self.assertEqual(errs, [])
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(validate_record(rec), [])

        # System prompt preserved verbatim
        self.assertEqual(rec["messages"][0]["content"], "You are Claude Code inside /workspace/project.")

        # Tool arguments converted to dict objects
        asst_with_tc = [m for m in rec["messages"] if m.get("tool_calls")]
        self.assertTrue(asst_with_tc)
        for m in asst_with_tc:
            for tc in m["tool_calls"]:
                self.assertIsInstance(tc["function"]["arguments"], dict)

        # Reasoning kept ONLY on final assistant turn
        asst_msgs = [m for m in rec["messages"] if m.get("role") == "assistant"]
        self.assertGreaterEqual(len(asst_msgs), 3)
        for earlier in asst_msgs[:-1]:
            self.assertNotIn("reasoning_content", earlier)
        self.assertIn("reasoning_content", asst_msgs[-1])

        # message_loss_mask aligns 1:1 with messages, masks errored assistant turn as 0, clean turns as 1
        mlm = rec["message_loss_mask"]
        self.assertEqual(len(mlm), len(rec["messages"]))
        asst_masks = [mv for m, mv in zip(rec["messages"], mlm) if m.get("role") == "assistant"]
        self.assertEqual(asst_masks[0], 0)  # errored Read turn masked
        self.assertEqual(asst_masks[-1], 1)  # final recovery/answer supervised
        for m, mv in zip(rec["messages"], mlm):
            if m.get("role") != "assistant":
                self.assertEqual(mv, 0)

    def test_phase1_hygiene_filters_near_dup_session_cap_and_deterministic_hash_split(self):
        rows = [
            _sample_session(sid="clean-1", project="repo-a"),
            _sample_session(
                sid="absent-img",
                project="repo-b",
                user_text="Please inspect [Image #1] and fix the button alignment issue right away.",
            ),
            _sample_session(
                sid="redacted-target",
                project="repo-c",
                user_text="Look up the password for [REDACTED] and migrate the production key.",
            ),
            _sample_session(
                sid="near-dup-of-clean-1",
                project="repo-d",
                user_text="Fix the failing parser edge case in src/parser.py and run pytest to verify!",
                score=4,
            ),
            _sample_session(
                sid="clean-2",
                project="repo-e",
                user_text="Implement exponential backoff retry logic in src/http_client.py and add tests.",
            ),
            _sample_session(
                sid="clean-3",
                project="repo-f",
                user_text="Refactor database connection pool teardown in src/db.py to close cleanly.",
            ),
        ]

        with tempfile.TemporaryDirectory() as td:
            out_sft = Path(td) / "sft"
            rep_sft = export_sft_dataset(
                rows,
                output_dir=out_sft,
                reasoning_mode="field",
                split_strategy="deterministic_hash",
                valid_ratio=0.35,
                seed=7,
                drop_absent_inputs=True,
                drop_last_user_placeholders=True,
                drop_flattened_tool_history=True,
                deduplicate_near_duplicates=True,
            )
            self.assertEqual(rep_sft["transform_counts"].get("hygiene_absent_input_dropped"), 1)
            self.assertEqual(rep_sft["transform_counts"].get("hygiene_last_user_placeholder_dropped"), 1)
            self.assertEqual(rep_sft["transform_counts"].get("near_duplicates_dropped"), 1)
            self.assertEqual(rep_sft["emitted_total"], 3)
            self.assertEqual(rep_sft["effective_split_strategy"], "deterministic_hash")

            # Verify identical repos held out when exporting a second format (`grpo`) with same seed
            out_grpo = Path(td) / "grpo"
            rep_grpo = export_sft_dataset(
                rows,
                output_dir=out_grpo,
                reasoning_mode="field",
                dataset_format="grpo",
                split_strategy="deterministic_hash",
                valid_ratio=0.35,
                seed=7,
                drop_absent_inputs=True,
                drop_last_user_placeholders=True,
                deduplicate_near_duplicates=True,
            )
            sft_val_projs = {
                json.loads(ln)["metadata"]["project"]
                for ln in (out_sft / "valid.jsonl").read_text().splitlines()
                if ln.strip()
            } if (out_sft / "valid.jsonl").is_file() else set()
            grpo_val_projs = {
                json.loads(ln)["metadata"]["project"]
                for ln in (out_grpo / "valid.jsonl").read_text().splitlines()
                if ln.strip()
            } if (out_grpo / "valid.jsonl").is_file() else set()
            self.assertEqual(sft_val_projs, grpo_val_projs)
            # Verify `grpo` now carries `tools` & `datasource`
            grpo_first = json.loads((out_grpo / "train.jsonl").read_text().splitlines()[0])
            self.assertIn("tools", grpo_first)
            self.assertIn("datasource", grpo_first)

            # Verify sidecars written for SFT
            self.assertTrue((out_sft / "nemo_rl_sft.yaml").is_file())
            self.assertTrue((out_sft / "nemo_automodel_sft.yaml").is_file())
            self.assertIn("nemo_rl_config", rep_sft["files"])
            self.assertIn("nemo_automodel_config", rep_sft["files"])

    def test_phase2_all_modern_nemo_exporters(self):
        rows = [
            _sample_session(sid="s1", project="proj1", include_errored_step=True, include_parallel_calls=True, extra_user_text="Also verify git status is clean."),
            _sample_session(sid="s2", project="proj2", include_errored_step=True, include_parallel_calls=False),
            _sample_session(sid="s3", project="proj3", include_errored_step=False, include_parallel_calls=False),
        ]

        with tempfile.TemporaryDirectory() as td:
            # 1. nemo_rl_preference
            d_pref = Path(td) / "nrp"
            rep_pref = export_sft_dataset(rows, output_dir=d_pref, dataset_format="nemo_rl_preference", valid_ratio=0.0)
            self.assertGreaterEqual(rep_pref["emitted_total"], 2)
            self.assertTrue((d_pref / "nemo_rl_dpo.yaml").is_file())
            pref_rec = json.loads((d_pref / "train.jsonl").read_text().splitlines()[0])
            self.assertIsInstance(pref_rec["context"], list)
            self.assertEqual(len(pref_rec["completions"]), 2)
            self.assertEqual(pref_rec["completions"][0]["rank"], 0)
            self.assertEqual(pref_rec["completions"][1]["rank"], 1)
            self.assertIn("task_name", pref_rec)

            # 2. nemo_gym_pivot (including parallel function_call_batch + session cap)
            d_piv = Path(td) / "piv"
            rep_piv = export_sft_dataset(
                rows,
                output_dir=d_piv,
                dataset_format="nemo_gym_pivot",
                valid_ratio=0.0,
                max_rows_per_session=2,
            )
            self.assertGreaterEqual(rep_piv["emitted_total"], 3)
            self.assertTrue((d_piv / "nemo_rl_grpo_gym.yaml").is_file())
            piv_recs = [json.loads(ln) for ln in (d_piv / "train.jsonl").read_text().splitlines() if ln.strip()]
            action_types = {r["expected_action"]["type"] for r in piv_recs}
            self.assertTrue({"function_call", "function_call_batch", "message"} & action_types)
            self.assertIn("function_call_batch", action_types)
            for pr in piv_recs:
                self.assertIn("responses_create_params", pr)
                self.assertIn("input", pr["responses_create_params"])
                self.assertIn("tools", pr["responses_create_params"])
                # Flat tool format (no nested `function` wrapper)
                for t in pr["responses_create_params"]["tools"]:
                    self.assertEqual(t["type"], "function")
                    self.assertIn("name", t)
                    self.assertNotIn("function", t)

            # 3. nemo_gym_turn_sim
            d_ts = Path(td) / "ts"
            rep_ts = export_sft_dataset(
                rows,
                output_dir=d_ts,
                dataset_format="nemo_gym_turn_sim",
                system_prompt_mode="preserve",
                valid_ratio=0.0,
            )
            self.assertGreaterEqual(rep_ts["emitted_total"], 4)
            ts_rec = json.loads((d_ts / "train.jsonl").read_text().splitlines()[0])
            self.assertEqual(ts_rec["verifier_metadata"]["harness"], "claude_code")
            self.assertEqual(ts_rec["verifier_metadata"]["harness_version"], "2.1.90")
            self.assertEqual(ts_rec["verifier_metadata"]["record_kind"], "interactive")
            self.assertTrue(ts_rec["verifier_metadata"]["reference_turn"])
            self.assertEqual(ts_rec["agent_ref"]["name"], "agentic_turn_simulation_agent")
            # Reasoning items must use summary_text
            for item in ts_rec["verifier_metadata"]["reference_turn"]:
                if item.get("type") == "reasoning":
                    self.assertIn("summary", item)
                    self.assertNotIn("content", item)

            # 4. Strict ATIF-v1.7
            d_atif = Path(td) / "atif"
            rep_atif = export_sft_dataset(rows, output_dir=d_atif, dataset_format="atif", valid_ratio=0.34, split_strategy="repo_grouped")
            self.assertEqual(rep_atif["emitted_total"], 3)
            self.assertTrue((d_atif / "compass_config.yaml").is_file())
            atif_allowed_top = {
                "schema_version", "session_id", "trajectory_id", "agent",
                "steps", "notes", "final_metrics", "continued_trajectory_ref",
                "subagent_trajectories", "extra",
            }
            atif_rec = json.loads((d_atif / "train.jsonl").read_text().splitlines()[0])
            self.assertEqual(atif_rec["schema_version"], "ATIF-v1.7")
            self.assertTrue(set(atif_rec.keys()).issubset(atif_allowed_top))
            self.assertEqual(atif_rec["final_metrics"]["total_steps"], len(atif_rec["steps"]))
            for idx, st in enumerate(atif_rec["steps"]):
                self.assertEqual(st["step_id"], idx + 1)
                if st["source"] != "agent":
                    for f in ("model_name", "reasoning_content", "tool_calls", "metrics"):
                        self.assertNotIn(f, st)
                else:
                    call_ids = {tc["tool_call_id"] for tc in (st.get("tool_calls") or [])}
                    for tc in st.get("tool_calls") or []:
                        self.assertIsInstance(tc["arguments"], dict)
                    for obs in ((st.get("observation") or {}).get("results") or []):
                        self.assertIn(obs["source_call_id"], call_ids)

            # 5. megatron_packed (.jsonl.packed)
            d_mp = Path(td) / "mp"
            rep_mp = export_sft_dataset(rows, output_dir=d_mp, dataset_format="megatron_packed", student_context=32768, valid_ratio=0.0)
            self.assertEqual(rep_mp["emitted_total"], 1)  # all 3 small sessions pack into 1 bin!
            self.assertTrue((d_mp / "train.jsonl.packed").is_file())
            self.assertTrue((d_mp / "nemo_rl_megatron_packed.yaml").is_file())
            packed_line = json.loads((d_mp / "train.jsonl.packed").read_text().splitlines()[0])
            self.assertEqual(packed_line["messages"][0]["role"], "system")
            self.assertEqual(packed_line["messages"][-1]["role"], "assistant")
            sys_count = sum(1 for m in packed_line["messages"] if m["role"] == "system")
            self.assertEqual(sys_count, 3)

            # 6. tool_eval (NeMo Automodel make_agent_chat_eval_samples)
            d_te = Path(td) / "te"
            rep_te = export_sft_dataset(rows, output_dir=d_te, dataset_format="tool_eval", valid_ratio=0.0)
            self.assertGreaterEqual(rep_te["emitted_total"], 3)
            te_rec = json.loads((d_te / "train.jsonl").read_text().splitlines()[0])
            self.assertIn("prompt_messages", te_rec)
            self.assertIn("tools", te_rec)
            self.assertIsInstance(te_rec["gt_tool_calls"], list)
            self.assertIsInstance(te_rec["gt_tool_calls"][0]["arguments"], dict)

            # 7. polar_trace
            d_pol = Path(td) / "pol"
            rep_pol = export_sft_dataset(rows, output_dir=d_pol, dataset_format="polar_trace", valid_ratio=0.0)
            self.assertEqual(rep_pol["emitted_total"], 3)
            pol_rec = json.loads((d_pol / "train.jsonl").read_text().splitlines()[0])
            self.assertIn("prompt_ids", pol_rec)
            self.assertIn("response_ids", pol_rec)
            self.assertIn("loss_mask", pol_rec)
            self.assertEqual(pol_rec["reward"], 1.0)


if __name__ == "__main__":
    unittest.main()
