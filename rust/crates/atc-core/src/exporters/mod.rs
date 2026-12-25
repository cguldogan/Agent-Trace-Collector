//! Pure-Rust dataset export pipeline (`atc_core::exporters`).
//!
//! Supports all 17 canonical dataset formats (`sft`, `preference`, `grpo`, `online_rl`, `kto`,
//! `verl`, `llama_factory`, `prm`, `nemo_steerlm`, `nemo_rl_preference`, `nemo_gym_pivot`,
//! `nemo_gym_turn_sim`, `atif`, `megatron_packed`, `tool_eval`, `polar_trace`, `nemo_energon`),
//! native Apache Parquet v1 writing, and NVIDIA-NeMo YAML trainer config sidecars.

pub mod decontam;
pub mod nemo;
pub mod parquet;
pub mod sft_pipeline;

pub use decontam::{NgramDecontaminator, DEFAULT_DECONTAM_NGRAM};
pub use nemo::*;
pub use parquet::{
    convert_jsonl_to_parquet, write_records_to_parquet, DEFAULT_PARQUET_ROW_GROUP_SIZE,
};
pub use sft_pipeline::{
    build_grpo_record, compute_grpo_group_advantages, export_sft_dataset, prepare_portable_record,
    ExportConfig, ExportReport, HoldoutLeakCheck, TokenStats, ValidationSummary,
    PORTABLE_SCHEMA_VERSION, PORTABLE_SYSTEM_MESSAGE, SUPPORTED_DATASET_FORMATS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exporters::sft_pipeline::{
        deduplicate_near_duplicate_records, deduplicate_prefix_records, estimate_text_bpe_tokens,
        split_train_valid_test, validate_record,
    };
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("atc_exporters_{prefix}_{pid}_{n}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_rich_session(id: &str, project: &str, user_prompt: &str, score: i64) -> Value {
        json!({
            "id": id,
            "agent": "claude-code",
            "raw_session_id": format!("raw_{id}"),
            "project": project,
            "cwd": format!("/workspace/{project}"),
            "primary_model": "claude-sonnet-4-6",
            "outcome": "completed",
            "heuristic_score": score,
            "effective_score": score,
            "has_verification": true,
            "is_subagent": false,
            "task_type": "bugfix",
            "difficulty": "medium",
            "input_tokens": 1200,
            "output_tokens": 450,
            "cache_read_tokens": 800,
            "estimated_cost_usd": 0.012345,
            "metadata": {
                "harness_version": "1.2.3",
                "native_system_prompt": "Native harness prompt for testing.",
                "turn_metrics": [
                    {"input_tokens": 400, "output_tokens": 120, "cache_read_tokens": 200, "timestamp": "2026-12-20T10:00:00Z"},
                    {"input_tokens": 500, "output_tokens": 180, "cache_read_tokens": 300, "timestamp": "2026-12-20T10:01:00Z"},
                    {"input_tokens": 300, "output_tokens": 150, "cache_read_tokens": 300, "timestamp": "2026-12-20T10:02:00Z"}
                ]
            },
            "tool_definitions": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        }
                    }
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": user_prompt,
                    "timestamp": "2026-12-20T09:59:00Z"
                },
                {
                    "role": "assistant",
                    "reasoning_content": "First check the test suite.",
                    "content": "Running tests to reproduce the failure.",
                    "tool_calls": [{
                        "id": format!("call_err_{id}"),
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\": \"pytest tests/test_math.py\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": format!("call_err_{id}"),
                    "is_error": true,
                    "content": "FAILED tests/test_math.py::test_add - AssertionError: 2 != 3\nExit code: 1"
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Now read the source file and verify the fix.",
                    "content": "Inspecting src/math.py and running tests again.",
                    "tool_calls": [{
                        "id": format!("call_ok_{id}"),
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\": \"pytest tests/test_math.py -v\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": format!("call_ok_{id}"),
                    "is_error": false,
                    "content": "1 passed in 0.12s\nExit code: 0"
                },
                {
                    "role": "assistant",
                    "reasoning_content": "All tests pass cleanly.",
                    "content": "Fixed the off-by-one bug in src/math.py and verified with pytest (1 passed)."
                }
            ]
        })
    }

    #[test]
    fn test_all_17_formats_and_sidecars() {
        assert_eq!(SUPPORTED_DATASET_FORMATS.len(), 17);

        let rows = vec![
            make_rich_session(
                "s1",
                "repo-alpha",
                "Fix the off-by-one bug in the addition helper and run pytest to verify.",
                5,
            ),
            make_rich_session(
                "s2",
                "repo-beta",
                "Repair the parser error handling in src/parser.py and add regression tests.",
                4,
            ),
            make_rich_session(
                "s3",
                "repo-gamma",
                "Update the caching layer in src/cache.py so stale keys expire properly.",
                5,
            ),
        ];
        let neg_rows = vec![make_rich_session(
            "neg1",
            "repo-alpha",
            "Fix the off-by-one bug in the addition helper and run pytest to verify.",
            1,
        )];

        for &fmt in SUPPORTED_DATASET_FORMATS {
            let tmp = TempDirGuard::new(fmt);
            let cfg = ExportConfig {
                dataset_format: fmt.to_string(),
                valid_ratio: 0.25,
                test_ratio: 0.0,
                reasoning_mode: "field".to_string(),
                host_user: Some("testuser_unused".to_string()),
                ..ExportConfig::default()
            };
            let report = export_sft_dataset(&rows, &neg_rows, &tmp.path, &cfg)
                .unwrap_or_else(|e| panic!("export failed for {fmt}: {e}"));

            assert_eq!(report.dataset_format, fmt);
            assert_eq!(report.validation.errors, 0);
            assert!(report.validation.zero_leak_verified);
            assert!(
                report.emitted_total >= 1,
                "format {fmt} emitted 0 records (rejected: {:?})",
                report.rejected_details
            );
            assert!(tmp.path.join("train.jsonl").is_file(), "missing train.jsonl for {fmt}");
            assert!(tmp.path.join("report.json").is_file(), "missing report.json for {fmt}");

            // Every JSONL line must parse cleanly as valid JSON
            let train_txt = fs::read_to_string(tmp.path.join("train.jsonl")).unwrap();
            let lines: Vec<&str> = train_txt.lines().filter(|l| !l.trim().is_empty()).collect();
            assert_eq!(lines.len(), report.train_records, "line count mismatch for {fmt}");
            for line in &lines {
                let parsed: Value = serde_json::from_str(line)
                    .unwrap_or_else(|e| panic!("invalid JSONL in {fmt}: {e}"));
                if fmt == "atif" {
                    assert_eq!(parsed["schema_version"], "ATIF-v1.7");
                    assert!(parsed.get("metadata").is_none(), "ATIF must not have top-level metadata");
                    assert!(parsed.get("extra").is_some(), "ATIF must place metadata in extra");
                }
            }

            // Format-specific sidecars & artifacts
            match fmt {
                "sft" => {
                    assert!(tmp.path.join("nemo_rl_sft.yaml").is_file());
                    assert!(tmp.path.join("nemo_automodel_sft.yaml").is_file());
                    assert!(report.files.contains_key("nemo_rl_config"));
                    assert!(report.files.contains_key("nemo_automodel_config"));
                }
                "nemo_rl_preference" => {
                    assert!(tmp.path.join("nemo_rl_dpo.yaml").is_file());
                }
                "nemo_gym_pivot" | "nemo_gym_turn_sim" => {
                    assert!(tmp.path.join("nemo_rl_grpo_gym.yaml").is_file());
                }
                "megatron_packed" => {
                    assert!(tmp.path.join("nemo_rl_megatron_packed.yaml").is_file());
                    assert!(tmp.path.join("train.jsonl.packed").is_file());
                }
                "atif" => {
                    assert!(tmp.path.join("compass_config.yaml").is_file());
                }
                "llama_factory" => {
                    assert!(tmp.path.join("dataset_info.json").is_file());
                }
                "verl" => {
                    // Auto-enabled Parquet for veRL!
                    assert!(report.parquet_exported);
                    let pq = fs::read(tmp.path.join("train.parquet")).unwrap();
                    assert!(pq.starts_with(b"PAR1") && pq.ends_with(b"PAR1"));
                }
                _ => {}
            }
        }
    }

    #[test]
    fn test_loss_masking_reasoning_history_tool_args_and_system_prompt() {
        let row = make_rich_session(
            "mask1",
            "proj-mask",
            "Investigate and fix the failing unit test in src/math.py.",
            5,
        );
        let cfg = ExportConfig {
            reasoning_mode: "field".to_string(),
            reasoning_history_mode: "last_turn_only".to_string(),
            tool_args_format: "object".to_string(),
            system_prompt_mode: "preserve".to_string(),
            emit_loss_mask: true,
            mask_errored_turns: true,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let mut stats = BTreeMap::new();
        let (rec_opt, errs) = prepare_portable_record(&row, &cfg, Some(&mut stats));
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let rec = rec_opt.expect("record prepared");
        assert!(validate_record(&rec).is_empty());

        let msgs = rec["messages"].as_array().unwrap();
        // Preserved native system prompt
        assert_eq!(msgs[0]["content"], "Native harness prompt for testing.");

        // Loss mask: [sys=0, user=0, err_asst=0, err_tool=0, ok_asst=1, ok_tool=0, final_asst=1]
        let mask: Vec<u64> = rec["message_loss_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(mask, vec![0, 0, 0, 0, 1, 0, 1]);
        assert_eq!(stats.get("errored_assistant_turns_masked"), Some(&1));

        // reasoning_history_mode == last_turn_only: only final assistant has reasoning_content
        assert!(msgs[2].get("reasoning_content").is_none());
        assert!(msgs[4].get("reasoning_content").is_none());
        assert_eq!(
            msgs[6]["reasoning_content"].as_str(),
            Some("All tests pass cleanly.")
        );

        // tool_args_format == object: arguments is a JSON object
        assert!(msgs[2]["tool_calls"][0]["function"]["arguments"].is_object());
    }

    #[test]
    fn test_unparseable_args_standardization_and_hygiene_filters() {
        let row_unparseable = json!({
            "id": "unp1",
            "agent": "opencode",
            "raw_session_id": "raw_unp1",
            "project": "demo",
            "messages": [
                {"role": "user", "content": "Please run the linter on my code [Image #1]"},
                {
                    "role": "assistant",
                    "content": "Running bash",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{broken json"}
                    }]
                },
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "assistant", "content": "Done!"}
            ]
        });

        // Without hygiene drop, unparseable args get standardized and record validates
        let cfg_keep = ExportConfig {
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let (rec_opt, errs) = prepare_portable_record(&row_unparseable, &cfg_keep, None);
        assert!(errs.is_empty(), "errors: {errs:?}");
        let rec = rec_opt.unwrap();
        let args_str = rec["messages"][2]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap();
        let parsed: Value = serde_json::from_str(args_str).unwrap();
        assert_eq!(parsed["__unparseable_arguments__"], "{broken json");
        let flags: Vec<&str> = rec["metadata"]["hygiene_flags"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(flags.contains(&"absent_input"));

        // With drop_absent_inputs = true, rejected cleanly
        let cfg_drop = ExportConfig {
            drop_absent_inputs: true,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let (rec_opt2, errs2) = prepare_portable_record(&row_unparseable, &cfg_drop, None);
        assert!(rec_opt2.is_none());
        assert_eq!(errs2, vec!["hygiene:absent_input"]);
    }

    #[test]
    fn test_user_correction_preference_mining() {
        let row = json!({
            "id": "uc1",
            "agent": "claude-code",
            "raw_session_id": "raw_uc1",
            "project": "proj-uc",
            "primary_model": "claude-sonnet-4-6",
            "outcome": "completed",
            "heuristic_score": 4,
            "effective_score": 4,
            "messages": [
                {"role": "user", "content": "Update the server port to 8080 in config.py."},
                {"role": "assistant", "content": "I changed the port to 9090 in config.py."},
                {"role": "user", "content": "No, that's wrong! Please change it to 8080 instead of 9090."},
                {"role": "assistant", "content": "Apologies — I updated config.py so the server listens on port 8080."}
            ]
        });

        let tmp = TempDirGuard::new("user_corr");
        let cfg = ExportConfig {
            dataset_format: "preference".to_string(),
            valid_ratio: 0.0,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let report = export_sft_dataset(&[row], &[], &tmp.path, &cfg).unwrap();
        assert_eq!(
            report.transform_counts.get("preference_user_correction_pairs"),
            Some(&1)
        );
        assert_eq!(report.emitted_total, 1);
        let line = fs::read_to_string(tmp.path.join("train.jsonl")).unwrap();
        let rec: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(rec["metadata"]["pair_source"], "user_correction");
        assert!(rec["chosen"].as_str().unwrap().contains("8080"));
        assert!(rec["rejected"].as_str().unwrap().contains("9090"));
    }

    #[test]
    fn test_near_dedup_prefix_dedup_and_deterministic_3way_split() {
        let make_rec = |cid: &str, proj: &str, prompt: &str, score: i64, extra_turn: bool| {
            let mut msgs = vec![
                json!({"role": "system", "content": PORTABLE_SYSTEM_MESSAGE}),
                json!({"role": "user", "content": prompt}),
                json!({"role": "assistant", "content": "Step 1 done."}),
            ];
            if extra_turn {
                msgs.push(json!({"role": "user", "content": "Now finish step 2."}));
                msgs.push(json!({"role": "assistant", "content": "Step 2 complete."}));
            }
            json!({
                "schema_version": PORTABLE_SCHEMA_VERSION,
                "messages": msgs,
                "tools": [],
                "metadata": {
                    "conversation_id": cid,
                    "project": proj,
                    "message_count": msgs.len(),
                    "labels": {"quality_score": score}
                }
            })
        };

        // Prefix dedup: short trajectory is prefix of longer trajectory
        let short_r = make_rec("c1", "p1", "Refactor the authentication middleware for JWT support.", 4, false);
        let long_r = make_rec("c2", "p1", "Refactor the authentication middleware for JWT support.", 4, true);
        let mut stats = BTreeMap::new();
        let kept = deduplicate_prefix_records(&[short_r, long_r], Some(&mut stats));
        assert_eq!(kept, vec![1]);
        assert_eq!(stats.get("prefix_duplicates_dropped"), Some(&1));

        // Near dedup: 5-gram Jaccard >= 0.90 keeps higher-scored trajectory
        let nd1 = make_rec(
            "n1",
            "p1",
            "Implement a thread-safe LRU cache with TTL eviction in Rust for the core crate.",
            3,
            false,
        );
        let nd2 = make_rec(
            "n2",
            "p2",
            "Implement a thread-safe LRU cache with TTL eviction in Rust for the core crate!",
            5,
            false,
        );
        let nd3 = make_rec(
            "n3",
            "p3",
            "Completely unrelated task about writing a Kubernetes admission webhook in Go.",
            4,
            false,
        );
        let mut nd_stats = BTreeMap::new();
        let nd_kept = deduplicate_near_duplicate_records(&[nd1, nd2, nd3], 0.90, Some(&mut nd_stats));
        assert_eq!(nd_kept, vec![1, 2]);
        assert_eq!(nd_stats.get("near_duplicates_dropped"), Some(&1));

        // Deterministic SHA-256 3-way split produces identical splits across runs
        let pool: Vec<Value> = (0..30)
            .map(|i| {
                make_rec(
                    &format!("conv_{i}"),
                    &format!("repo_{i}"),
                    &format!("Task number {i} for deterministic split validation."),
                    4,
                    false,
                )
            })
            .collect();
        let (tr1, va1, te1, eff1) = split_train_valid_test(&pool, 0.2, 0.2, 42, "deterministic_hash");
        let (tr2, va2, te2, eff2) = split_train_valid_test(&pool, 0.2, 0.2, 42, "deterministic_hash");
        assert_eq!(eff1, "deterministic_hash");
        assert_eq!(eff1, eff2);
        assert_eq!(tr1, tr2);
        assert_eq!(va1, va2);
        assert_eq!(te1, te2);
        assert_eq!(tr1.len() + va1.len() + te1.len(), 30);
        assert!(!tr1.is_empty() && !va1.is_empty() && !te1.is_empty());
    }

    #[test]
    fn test_parquet_nested_schema_and_magic_bytes() {
        let tmp = TempDirGuard::new("parquet");
        let pq_path = tmp.path.join("sample.parquet");
        let records = vec![
            json!({
                "id": "row-1",
                "score": 5,
                "reward": 0.95,
                "verified": true,
                "messages": [
                    {"role": "user", "content": "Hello", "tool_calls": []},
                    {
                        "role": "assistant",
                        "content": "Calling tool",
                        "tool_calls": [{"id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}]
                    }
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "metadata": {"agent": "claude-code", "tags": ["rust", "parquet"]}
            }),
            json!({
                "id": "row-2",
                "score": 4,
                "reward": 0.5,
                "verified": false,
                "messages": [{"role": "user", "content": "Second row", "tool_calls": null}],
                "tools": [],
                "metadata": {"agent": "codex", "tags": []}
            }),
        ];
        let kvs = vec![("dataset_format".to_string(), "sft".to_string())];
        let written =
            write_records_to_parquet(&records, &pq_path, 1, "gzip", Some(&kvs)).unwrap();
        assert_eq!(written, 2);

        let raw = fs::read(&pq_path).unwrap();
        assert!(raw.len() > 64);
        assert_eq!(&raw[..4], b"PAR1");
        assert_eq!(&raw[raw.len() - 4..], b"PAR1");

        // If PyArrow is installed on this host, validate the Rust-written Parquet file end-to-end
        let py_probe = std::process::Command::new("python3")
            .args([
                "-c",
                "import sys\ntry:\n import pyarrow.parquet as pq\nexcept ImportError:\n sys.exit(42)\ntbl = pq.read_table(sys.argv[1])\nassert tbl.num_rows == 2, tbl.num_rows\nrows = tbl.to_pylist()\nassert rows[0]['id'] == 'row-1'\nassert rows[0]['score'] == 5\nassert abs(rows[0]['reward'] - 0.95) < 1e-9\nassert rows[0]['verified'] is True\nassert rows[0]['messages'][1]['tool_calls'][0]['name'] == 'bash'\nassert rows[0]['metadata']['tags'] == ['rust', 'parquet']\nassert rows[1]['messages'][0]['tool_calls'] is None\nassert rows[1]['metadata']['tags'] == []\nmd = tbl.schema.metadata or {}\nassert md.get(b'dataset_format') == b'sft'\n",
                pq_path.to_str().unwrap(),
            ])
            .output();
        if let Ok(out) = py_probe {
            if out.status.code() != Some(42) {
                assert!(
                    out.status.success(),
                    "PyArrow failed to read Rust Parquet file: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }

        // Also test uncompressed path & JSONL converter
        let jsonl_path = tmp.path.join("in.jsonl");
        let jsonl_str = records
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&jsonl_path, jsonl_str).unwrap();
        let pq2 = tmp.path.join("from_jsonl.parquet");
        let n2 = convert_jsonl_to_parquet(&jsonl_path, &pq2, 512, "uncompressed", None).unwrap();
        assert_eq!(n2, 2);
        let raw2 = fs::read(&pq2).unwrap();
        assert_eq!(&raw2[..4], b"PAR1");
        assert_eq!(&raw2[raw2.len() - 4..], b"PAR1");
    }

    #[test]
    fn test_zero_leak_gate_and_export_config_json_deser() {
        // ExportConfig deserializes from partial API JSON payload with exact defaults
        let cfg: ExportConfig =
            serde_json::from_str(r#"{"dataset_format": "verl", "emit_loss_mask": true}"#).unwrap();
        assert_eq!(cfg.dataset_format, "verl");
        assert!(cfg.emit_loss_mask);
        assert_eq!(cfg.student_context, 32768);
        assert_eq!(cfg.reasoning_mode, "drop");
        assert_eq!(cfg.tool_mode, "native");
        assert_eq!(cfg.split_strategy, "repo_grouped");
        assert!(cfg.mask_errored_turns);
        assert!(cfg.deduplicate_prefixes);
        assert!(cfg.split_long_sessions);
        assert!(cfg.write_parquet.is_none());
        assert!(cfg.exclude_infra_errors);
        assert!(!cfg.exclude_repetition_loops);
        assert_eq!(cfg.reasoning_fidelity_filter, "any");
        assert!(cfg.decontam_lockbox_paths.is_empty());
        assert_eq!(cfg.parquet_row_group_size, 250);

        // BPE estimator basic sanity
        assert!(estimate_text_bpe_tokens("fn main() { println!(\"hello 123\"); }") >= 10);

        // Hard zero-leak gate scrubs secrets before writing
        let secret_row = json!({
            "id": "sec1",
            "agent": "claude-code",
            "raw_session_id": "raw_sec1",
            "project": "demo",
            "messages": [
                {"role": "user", "content": "Help me debug my API client."},
                {"role": "assistant", "content": "Never hardcode sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890 in source files."}
            ]
        });
        let tmp = TempDirGuard::new("zero_leak");
        let report = export_sft_dataset(
            &[secret_row],
            &[],
            &tmp.path,
            &ExportConfig {
                valid_ratio: 0.0,
                host_user: Some("testuser_unused".to_string()),
                ..ExportConfig::default()
            },
        )
        .unwrap();
        assert!(report.validation.zero_leak_verified);
        let out_txt = fs::read_to_string(tmp.path.join("train.jsonl")).unwrap();
        assert!(!out_txt.contains("ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"));
    }

    #[test]
    fn test_context_window_splitting_and_energon_media() {
        // Build an oversized multi-turn session that must split under a tight student_context=1200
        let big_output = "line of verbose log output with details 1234567890\n".repeat(120);
        let mut msgs = Vec::new();
        for t in 0..5 {
            msgs.push(json!({
                "role": "user",
                "content": format!("Turn {t}: inspect module_{t}.py and verify behavior.")
            }));
            msgs.push(json!({
                "role": "assistant",
                "content": format!("Inspecting module_{t}.py now."),
                "tool_calls": [{
                    "id": format!("call_{t}"),
                    "type": "function",
                    "function": {"name": "read_file", "arguments": format!("{{\"path\":\"src/module_{t}.py\"}}")}
                }]
            }));
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{t}"),
                "content": big_output
            }));
            msgs.push(json!({
                "role": "assistant",
                "content": format!("Completed analysis and fix for module_{t}.py.")
            }));
        }
        let big_row = json!({
            "id": "big1",
            "agent": "opencode",
            "raw_session_id": "raw_big1",
            "project": "big-repo",
            "messages": msgs
        });
        let tmp = TempDirGuard::new("win_split");
        let cfg = ExportConfig {
            dataset_format: "sft".to_string(),
            student_context: 1200,
            valid_ratio: 0.0,
            split_long_sessions: true,
            max_rows_per_session: 2,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let report = export_sft_dataset(&[big_row], &[], &tmp.path, &cfg).unwrap();
        assert!(report.oversized_sessions_split >= 1);
        // max_rows_per_session = 2 caps emitted windows to <= 2
        assert!(report.emitted_total >= 1 && report.emitted_total <= 2);

        // Energon multimodal export copies referenced media file and emits structured content parts
        let tmp_m = TempDirGuard::new("energon_media");
        let media_root = tmp_m.path.join("_media");
        let sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
        let rel = format!("ab/{sha}.png");
        fs::create_dir_all(media_root.join("ab")).unwrap();
        fs::write(media_root.join(&rel), b"\x89PNG\r\n\x1a\nfake").unwrap();

        let media_row = json!({
            "id": "m1",
            "agent": "claude-code",
            "raw_session_id": "raw_m1",
            "project": "ui-app",
            "metadata": {
                "media_manifest": [{
                    "sha256": sha,
                    "media_ref": rel,
                    "media_type": "image/png",
                    "size_bytes": 12
                }]
            },
            "messages": [
                {"role": "user", "content": format!("Look at this screenshot [MEDIA_REF:{}] and fix alignment.", &sha[..16])},
                {"role": "assistant", "content": "Updated the CSS flexbox alignment to center the button."}
            ]
        });
        let out_dir = tmp_m.path.join("export");
        let m_cfg = ExportConfig {
            dataset_format: "nemo_energon".to_string(),
            valid_ratio: 0.0,
            include_media: true,
            media_root: Some(media_root),
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let m_rep = export_sft_dataset(&[media_row], &[], &out_dir, &m_cfg).unwrap();
        assert_eq!(m_rep.emitted_total, 1);
        assert!(out_dir.join("media").join(format!("{sha}.png")).is_file());
        let line = fs::read_to_string(out_dir.join("train.jsonl")).unwrap();
        let rec: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(rec["metadata"]["media_count"], 1);
        assert_eq!(rec["media"][0]["member"], format!("media/{sha}.png"));
        assert!(rec["messages"][1]["content"].is_array());
    }

    #[test]
    fn test_unified_tool_vocab_codex_unwrap_harness_strip_and_polar_tokens() {
        let row = json!({
            "id": "codex1",
            "agent": "codex",
            "raw_session_id": "raw_codex1",
            "project": "rust-app",
            "effective_score": 5,
            "has_verification": true,
            "metadata": {
                "token_capture": {
                    "traces": [{
                        "prompt_ids": [1, 2, 3, 4],
                        "response_ids": [5, 6, 7],
                        "loss_mask": [1, 1, 1],
                        "response_logprobs": [-0.1, -0.2, -0.05],
                        "prompt_messages": [{"role": "user", "content": "Run cargo test"}],
                        "response_messages": [{"role": "assistant", "content": "Done"}],
                        "finish_reason": "stop"
                    }]
                }
            },
            "messages": [
                {
                    "role": "user",
                    "content": "<system-reminder>Internal note</system-reminder>\nPlease run cargo test in the repo."
                },
                {
                    "role": "assistant",
                    "content": "Checking available tools.",
                    "tool_calls": [{
                        "id": "meta_1",
                        "type": "function",
                        "function": {"name": "ToolSearch", "arguments": "{\"query\":\"exec\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "meta_1", "content": "found exec"},
                {
                    "role": "assistant",
                    "content": "Running cargo test now.",
                    "tool_calls": [{
                        "id": "exec_1",
                        "type": "function",
                        "function": {
                            "name": "exec",
                            "arguments": "{\"input\": \"tools.exec_command({cmd: \\\"cargo test\\\", workdir: \\\"/workspace/project\\\"})\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "exec_1",
                    "content": "Script completed\nWall time 0.5s\nOutput:\ntest result: ok. 5 passed"
                },
                {"role": "assistant", "content": "All 5 tests passed cleanly."}
            ]
        });

        let mut stats = BTreeMap::new();
        let cfg = ExportConfig {
            tool_mode: "unified".to_string(),
            strip_harness_scaffolding: true,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let (rec_opt, errs) = prepare_portable_record(&row, &cfg, Some(&mut stats));
        assert!(errs.is_empty(), "errors: {errs:?}");
        let rec = rec_opt.unwrap();
        assert_eq!(stats.get("harness_meta_tools_dropped"), Some(&1));
        assert_eq!(stats.get("harness_reminders_stripped"), Some(&1));
        assert_eq!(stats.get("codex_exec_unwrapped"), Some(&1));
        assert_eq!(stats.get("codex_outputs_unwrapped"), Some(&1));

        let msgs = rec["messages"].as_array().unwrap();
        assert!(!msgs[1]["content"].as_str().unwrap().contains("system-reminder"));
        // Find the unified bash tool call
        let bash_tc = msgs
            .iter()
            .filter_map(|m| m.get("tool_calls").and_then(|v| v.as_array()))
            .flatten()
            .find(|tc| tc["function"]["name"] == "bash")
            .expect("unified bash call");
        let args: Value =
            serde_json::from_str(bash_tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["command"], "cargo test");
        assert_eq!(args["workdir"], "/workspace/project");

        // Polar trace preserves exact token_ids from metadata.token_capture.traces
        let polar = build_polar_trace_records(&rec, &row);
        assert_eq!(polar.len(), 1);
        assert_eq!(polar[0]["prompt_ids"], json!([1, 2, 3, 4]));
        assert_eq!(polar[0]["response_ids"], json!([5, 6, 7]));
        assert_eq!(polar[0]["metadata"]["has_token_ids"], json!(true));
        assert_eq!(polar[0]["metadata"]["token_estimate"]["method"], "exact_token_ids");
        assert_eq!(polar[0]["reward"], json!(1.0));
    }

    #[test]
    fn test_decontam_gate_fidelity_and_repetition_loop_filters() {
        let tmp = TempDirGuard::new("phase1_gates");
        let lockbox_path = tmp.path.join("lockbox.jsonl");
        fs::write(
            &lockbox_path,
            format!(
                "{}\n",
                json!({
                    "id": "bench_1",
                    "prompt": "Solve the exact shortest path in a directed acyclic graph with negative edge weights in linear topological time."
                })
            ),
        )
        .unwrap();

        let contaminated_row = json!({
            "id": "r_contam",
            "agent": "external",
            "raw_session_id": "raw_contam",
            "project": "bench",
            "primary_model": "antigravity/gemini-4-neon",
            "messages": [
                {"role": "user", "content": "Please solve the exact shortest path in a directed acyclic graph with negative edge weights in linear topological time."},
                {"role": "assistant", "content": "<think>We topologically sort the DAG first and relax edges in O(V+E).</think>Use Kahn's algorithm followed by single-pass DP relaxation."}
            ]
        });
        let loop_row = json!({
            "id": "r_loop",
            "agent": "external",
            "raw_session_id": "raw_loop",
            "project": "bench",
            "primary_model": "antigravity/gemini-4-neon",
            "messages": [
                {"role": "user", "content": "Write a custom lock-free MPSC queue in C++20."},
                {"role": "assistant", "content": "<think>\nChecking memory ordering carefully.\nChecking memory ordering carefully.\nChecking memory ordering carefully.\nChecking memory ordering carefully.\n</think>Here is an MPSC queue implementation."}
            ]
        });
        let summarized_row = json!({
            "id": "r_sum",
            "agent": "external",
            "raw_session_id": "raw_sum",
            "project": "bench",
            "primary_model": "anthropic/claude-opus-5-5",
            "messages": [
                {"role": "user", "content": "Explain how Raft leader election avoids split votes."},
                {"role": "assistant", "content": "<think>I'm trying to outline randomized election timeouts cleanly.</think>Raft uses randomized election timeouts per node."}
            ]
        });
        let clean_full_cot_row = json!({
            "id": "r_clean",
            "agent": "external",
            "raw_session_id": "raw_clean",
            "project": "bench",
            "primary_model": "antigravity/gemini-4-neon",
            "messages": [
                {"role": "user", "content": "Explain why B-trees are preferred over red-black trees for disk-backed databases."},
                {"role": "assistant", "content": "<think>Disk I/O reads fixed-size pages (4KB-16KB); high branching factor minimizes tree height and page faults.</think>B-trees maximize fanout per disk page, keeping height logarithmic with base B instead of 2."}
            ]
        });

        let out_dir = tmp.path.join("out");
        let cfg = ExportConfig {
            dataset_format: "sft".to_string(),
            valid_ratio: 0.0,
            reasoning_mode: "field".to_string(),
            exclude_repetition_loops: true,
            reasoning_fidelity_filter: "full_cot_only".to_string(),
            decontam_lockbox_paths: vec![lockbox_path.to_string_lossy().into_owned()],
            write_parquet: Some(true),
            parquet_row_group_size: 250,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };

        let report = export_sft_dataset(
            &[contaminated_row, loop_row, summarized_row, clean_full_cot_row],
            &[],
            &out_dir,
            &cfg,
        )
        .unwrap();

        assert_eq!(report.emitted_total, 1);
        assert_eq!(report.decontaminated_dropped, 1);
        assert_eq!(report.transform_counts.get("repetition_loops_dropped"), Some(&1));
        assert_eq!(report.transform_counts.get("reasoning_fidelity_filtered"), Some(&1));
        assert!(report.parquet_exported);
        assert!(out_dir.join("train.parquet").is_file());

        let train_txt = fs::read_to_string(out_dir.join("train.jsonl")).unwrap();
        let kept: Value = serde_json::from_str(train_txt.trim()).unwrap();
        assert_eq!(kept["metadata"]["reasoning_fidelity"], "full_cot");
        assert_eq!(kept["metadata"]["has_repetition_loop"], false);
        assert!(kept["messages"][1]["content"].as_str().unwrap().contains("B-trees"));
    }

    #[test]
    fn test_preference_excludes_infra_errors_and_grpo_3valued_rewards() {
        // 1. Preference export skips ModuleNotFoundError infra failure by default
        let infra_row = json!({
            "id": "inf1",
            "agent": "claude-code",
            "raw_session_id": "raw_inf1",
            "project": "proj-inf",
            "messages": [
                {"role": "user", "content": "Run the scipy curve fitting script and report the result."},
                {
                    "role": "assistant",
                    "content": "Running python script.",
                    "tool_calls": [{
                        "id": "c_inf",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"python3 fit.py\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "c_inf",
                    "is_error": true,
                    "content": "Traceback (most recent call last):\n  File \"fit.py\", line 1\nModuleNotFoundError: No module named 'scipy'\nExit code: 1"
                },
                {"role": "assistant", "content": "The sandbox does not have scipy installed; switching to pure Python math."}
            ]
        });
        let real_err_row = make_rich_session(
            "real1",
            "proj-real",
            "Fix the off-by-one bug in src/math.py and verify with pytest.",
            5,
        );

        let tmp = TempDirGuard::new("pref_infra");
        let pref_cfg = ExportConfig {
            dataset_format: "preference".to_string(),
            valid_ratio: 0.0,
            exclude_infra_errors: true,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let pref_rep = export_sft_dataset(&[infra_row, real_err_row], &[], &tmp.path, &pref_cfg).unwrap();
        assert_eq!(pref_rep.transform_counts.get("preference_infra_errors_skipped"), Some(&1));
        assert_eq!(pref_rep.emitted_total, 1);

        // 2. GRPO 3-valued rewards (-0.5, 0.0, 1.0) + group_id + standardized advantage
        let shared_prompt = "Implement a fused Triton kernel for RMSNorm along the hidden dimension.";
        let r_pass = json!({
            "id": "g_pass",
            "group_id": "grp_rmsnorm_1",
            "agent": "external",
            "raw_session_id": "raw_g_pass",
            "project": "kernels",
            "outcome": "success",
            "has_verification": true,
            "effective_score": 5,
            "messages": [
                {"role": "user", "content": shared_prompt},
                {"role": "assistant", "content": "Verified Triton RMSNorm kernel with passing tolerance check."}
            ]
        });
        let r_fail = json!({
            "id": "g_fail",
            "group_id": "grp_rmsnorm_1",
            "agent": "external",
            "raw_session_id": "raw_g_fail",
            "project": "kernels",
            "outcome": "failure",
            "has_verification": false,
            "effective_score": 2,
            "messages": [
                {"role": "user", "content": shared_prompt},
                {"role": "assistant", "content": "Attempted RMSNorm kernel with wrong eps scaling."}
            ]
        });
        let r_loop = json!({
            "id": "g_loop",
            "group_id": "grp_rmsnorm_1",
            "agent": "external",
            "raw_session_id": "raw_g_loop",
            "project": "kernels",
            "outcome": "failure",
            "has_repetition_loop": true,
            "effective_score": 1,
            "messages": [
                {"role": "user", "content": shared_prompt},
                {"role": "assistant", "content": "Looping RMSNorm kernel draft."}
            ]
        });

        let tmp_g = TempDirGuard::new("grpo_3val");
        let grpo_cfg = ExportConfig {
            dataset_format: "grpo".to_string(),
            valid_ratio: 0.0,
            deduplicate_prefixes: false,
            host_user: Some("testuser_unused".to_string()),
            ..ExportConfig::default()
        };
        let grpo_rep = export_sft_dataset(&[r_pass, r_fail, r_loop], &[], &tmp_g.path, &grpo_cfg).unwrap();
        assert_eq!(grpo_rep.emitted_total, 3);

        let lines: Vec<Value> = fs::read_to_string(tmp_g.path.join("train.jsonl"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        let mut rewards: Vec<f64> = lines.iter().map(|r| r["reward"].as_f64().unwrap()).collect();
        rewards.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(rewards, vec![-0.5, 0.0, 1.0]);
        for rec in &lines {
            assert_eq!(rec["group_id"], "grp_rmsnorm_1");
        }
        let adv_sum: f64 = lines.iter().map(|r| r["advantage"].as_f64().unwrap()).sum();
        assert!(adv_sum.abs() < 1e-3, "advantages should be zero-mean, got sum={adv_sum}");
        let pass_adv = lines
            .iter()
            .find(|r| r["reward"].as_f64() == Some(1.0))
            .unwrap()["advantage"]
            .as_f64()
            .unwrap();
        let loop_adv = lines
            .iter()
            .find(|r| r["reward"].as_f64() == Some(-0.5))
            .unwrap()["advantage"]
            .as_f64()
            .unwrap();
        assert!(pass_adv > 1.0 && loop_adv < -1.0);
    }
}
