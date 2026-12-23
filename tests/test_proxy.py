"""Unit tests for Phase 4: Token-First Capture Proxy (OpenAI non-streaming & SSE streaming,
Anthropic Messages, prefix-merging vs context-compaction root splitting, Polar trace export,
and ATIF-v1.7 external ingestion)."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

from src.proxy import (
    CaptureProxyStore,
    CapturedModelCall,
    ProxyConfig,
    _extract_anthropic_call,
    _extract_openai_chat_call,
    assemble_openai_sse_response,
    build_polar_traces_from_calls,
    forward_proxy_http_request,
    parse_atif_trajectory,
)
from src.sft_pipeline import export_sft_dataset


class _MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        if self.path.endswith("/chat/completions"):
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"id": "cmpl-sse1", "model": "qwen3-coder", "prompt_token_ids": [1, 2, 3], "choices": [{"index": 0, "delta": {"reasoning_content": "Thinking..."}, "token_ids": [10]}]},
                    {"id": "cmpl-sse1", "model": "qwen3-coder", "choices": [{"index": 0, "delta": {"content": "Fixed it!"}, "token_ids": [11, 12], "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 3}},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                resp = {
                    "id": "cmpl-1",
                    "model": "qwen3-coder",
                    "prompt_token_ids": [1, 2, 3, 4],
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "token_ids": [10, 11],
                        "logprobs": {"content": [{"token": "a", "logprob": -0.15}, {"token": "b", "logprob": -0.25}]},
                        "message": {"role": "assistant", "content": "Done!", "reasoning_content": "Plan."},
                    }],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 2}},
                    "nvext": {"engine_data": {"weight_version": 7}},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        elif self.path.endswith("/messages"):
            resp = {
                "id": "msg-ant-1",
                "model": "claude-sonnet-4-6",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Let me inspect."},
                    {"type": "text", "text": "All clear."},
                ],
                "usage": {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 10},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)


class Phase4ProxyTests(unittest.TestCase):
    def test_prefix_merging_and_compaction_root_splitting(self):
        # Call 1: prompt [1,2,3], completion [10,11]
        c1 = CapturedModelCall(
            call_id="c1", timestamp="2026-12-20T00:00:00Z", dialect="openai_chat", model="qwen3",
            request_messages=[{"role": "user", "content": "Hello"}],
            response_message={"role": "assistant", "content": "Step 1"},
            prompt_token_ids=[1, 2, 3], completion_token_ids=[10, 11], logprobs=[-0.1, -0.2],
            engine_data={"weight_version": 1},
        )
        # Call 2: append-only! prompt starts with [1,2,3,10,11] + interstitial tool tokens [20,21]
        c2 = CapturedModelCall(
            call_id="c2", timestamp="2026-12-20T00:00:05Z", dialect="openai_chat", model="qwen3",
            request_messages=[{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Step 1"}, {"role": "tool", "content": "ok"}],
            response_message={"role": "assistant", "content": "Step 2"},
            prompt_token_ids=[1, 2, 3, 10, 11, 20, 21], completion_token_ids=[30, 31], logprobs=[-0.3, -0.4],
            engine_data={"weight_version": 2},
        )
        # Call 3: context compaction rewrote history -> new prompt [99, 100] breaks prefix!
        c3 = CapturedModelCall(
            call_id="c3", timestamp="2026-12-20T00:00:10Z", dialect="openai_chat", model="qwen3",
            request_messages=[{"role": "user", "content": "[Compacted summary]"}],
            response_message={"role": "assistant", "content": "Final"},
            prompt_token_ids=[99, 100], completion_token_ids=[40], logprobs=[-0.05],
            engine_data={"weight_version": 2},
        )

        traces = build_polar_traces_from_calls([c1, c2, c3])
        self.assertEqual(len(traces), 2)
        # Trace 0 merged c1 + c2 with aligned interstitial mask=0 and logprobs=0.0
        self.assertEqual(traces[0]["prompt_ids"], [1, 2, 3])
        self.assertEqual(traces[0]["response_ids"], [10, 11, 20, 21, 30, 31])
        self.assertEqual(traces[0]["loss_mask"], [1, 1, 0, 0, 1, 1])
        self.assertEqual(traces[0]["response_logprobs"], [-0.1, -0.2, 0.0, 0.0, -0.3, -0.4])
        self.assertFalse(traces[0]["is_compaction_root"])
        # Trace 1 started a fresh compaction root
        self.assertTrue(traces[1]["is_compaction_root"])
        self.assertEqual(traces[1]["prompt_ids"], [99, 100])
        self.assertEqual(traces[1]["response_ids"], [40])

    def test_live_proxy_forwarding_non_stream_sse_anthropic_and_polar_export(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cfg = ProxyConfig(enabled=True, upstream_url=f"http://127.0.0.1:{port}/v1")
            persisted = []
            pstore = CaptureProxyStore(upsert_callback=lambda s: persisted.append(s))

            # 1. Non-streaming OpenAI chat
            req1 = {
                "model": "qwen3-coder",
                "messages": [{"role": "user", "content": "Fix bug in /Users/alice/app.py"}],
                "tools": [{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
            }
            st, _rh, rbody, ttft, tot = forward_proxy_http_request(
                config=cfg, method="POST", upstream_subpath="chat/completions", headers={}, raw_body=json.dumps(req1).encode()
            )
            self.assertEqual(st, 200)
            self.assertIsNotNone(ttft)
            c1 = _extract_openai_chat_call(req1, json.loads(rbody), ttft_ms=ttft, total_ms=tot)
            norm = pstore.record_call("px-sess-1", c1, harness="opencode")
            self.assertIsNotNone(norm)
            assert norm is not None
            self.assertEqual(len(persisted), 1)
            # Privacy scrubbed /Users/alice before DB storage!
            self.assertNotIn("/Users/alice", json.dumps(norm.messages))
            self.assertTrue(norm.metadata["token_capture"]["has_token_ids"])

            # Verify polar_trace export uses exact captured token IDs!
            row = {
                "id": norm.id, "agent": norm.agent, "raw_session_id": norm.raw_session_id,
                "project": "demo", "cwd": norm.cwd, "primary_model": norm.primary_model,
                "is_subagent": False, "has_verification": True, "outcome": "success",
                "effective_score": 5, "heuristic_score": 5,
                "messages": norm.messages, "tool_definitions": norm.tool_definitions, "metadata": norm.metadata,
            }
            with tempfile.TemporaryDirectory() as td:
                rep = export_sft_dataset([row], output_dir=Path(td) / "pol", dataset_format="polar_trace", valid_ratio=0.0)
                self.assertEqual(rep["emitted_total"], 1)
                tr = json.loads((Path(td) / "pol" / "train.jsonl").read_text().splitlines()[0])
                self.assertEqual(tr["prompt_ids"], [1, 2, 3, 4])
                self.assertEqual(tr["response_ids"], [10, 11])
                self.assertEqual(tr["response_logprobs"], [-0.15, -0.25])

            # 2. SSE streaming OpenAI chat
            req2 = {"model": "qwen3-coder", "stream": True, "messages": [{"role": "user", "content": "Hi"}]}
            streamed_chunks = []
            st2, _rh2, rbody2, ttft2, tot2 = forward_proxy_http_request(
                config=cfg, method="POST", upstream_subpath="chat/completions", headers={},
                raw_body=json.dumps(req2).encode(),
                write_chunk_cb=lambda _s, _h, ch: streamed_chunks.append(ch),
            )
            self.assertEqual(st2, 200)
            self.assertTrue(streamed_chunks)
            assembled = assemble_openai_sse_response(rbody2)
            self.assertEqual(assembled["choices"][0]["message"]["content"], "Fixed it!")
            self.assertEqual(assembled["choices"][0]["message"]["reasoning_content"], "Thinking...")
            self.assertEqual(assembled["prompt_token_ids"], [1, 2, 3])
            self.assertEqual(assembled["choices"][0]["token_ids"], [10, 11, 12])

            # 3. Anthropic Messages API
            req3 = {
                "model": "claude-sonnet-4-6",
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "Status?"}],
            }
            st3, _rh3, rbody3, ttft3, tot3 = forward_proxy_http_request(
                config=cfg, method="POST", upstream_subpath="messages", headers={}, raw_body=json.dumps(req3).encode()
            )
            self.assertEqual(st3, 200)
            c3 = _extract_anthropic_call(req3, json.loads(rbody3), ttft_ms=ttft3, total_ms=tot3)
            self.assertEqual(c3.response_message["content"], "All clear.")
            self.assertEqual(c3.response_message["reasoning_content"], "Let me inspect.")
            self.assertEqual(c3.cache_read_tokens, 10)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_atif_v1_7_roundtrip_ingest_and_export(self):
        atif_in = {
            "schema_version": "ATIF-v1.7",
            "session_id": "gym-sess-99",
            "trajectory_id": "atif-gym-99",
            "agent": {
                "name": "claude-code",
                "version": "2.1.90",
                "model_name": "claude-opus-4-6",
                "tool_definitions": [
                    {"type": "function", "function": {"name": "Bash", "description": "Run cmd", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
                ],
            },
            "steps": [
                {"step_id": 1, "source": "user", "message": "Run tests in /Users/bob/proj"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "",
                    "reasoning_content": "Run pytest.",
                    "tool_calls": [{"tool_call_id": "tc1", "function_name": "Bash", "arguments": {"command": "pytest -q"}}],
                    "observation": {"results": [{"source_call_id": "tc1", "content": "3 passed"}]},
                    "metrics": {"prompt_tokens": 50, "completion_tokens": 12, "cached_tokens": 20, "prompt_token_ids": [1, 2], "completion_token_ids": [3, 4], "logprobs": [-0.1, -0.2]},
                },
                {"step_id": 3, "source": "agent", "message": "All 3 tests pass."},
            ],
            "final_metrics": {"total_prompt_tokens": 50, "total_completion_tokens": 12, "total_cached_tokens": 20, "total_steps": 3},
        }
        norm = parse_atif_trajectory(atif_in)
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertNotIn("/Users/bob", json.dumps(norm.messages))
        self.assertEqual(norm.metadata.get("harness_version"), "2.1.90")
        self.assertTrue(norm.metadata["token_capture"]["has_token_ids"])

        # Re-export as ATIF-v1.7 and verify token IDs survive intact!
        row = {
            "id": norm.id, "agent": norm.agent, "raw_session_id": norm.raw_session_id,
            "project": "demo", "cwd": norm.cwd, "primary_model": norm.primary_model,
            "is_subagent": False, "has_verification": True, "outcome": "success",
            "effective_score": 5, "heuristic_score": 5,
            "input_tokens": norm.input_tokens, "output_tokens": norm.output_tokens, "cache_read_tokens": norm.cache_read_tokens,
            "messages": norm.messages, "tool_definitions": norm.tool_definitions, "metadata": norm.metadata,
        }
        with tempfile.TemporaryDirectory() as td:
            rep = export_sft_dataset([row], output_dir=Path(td) / "atif", dataset_format="atif", valid_ratio=0.0)
            self.assertEqual(rep["emitted_total"], 1)
            re_atif = json.loads((Path(td) / "atif" / "train.jsonl").read_text().splitlines()[0])
            agent_steps = [s for s in re_atif["steps"] if s["source"] == "agent"]
            self.assertEqual(agent_steps[0]["metrics"]["prompt_token_ids"], [1, 2])
            self.assertEqual(agent_steps[0]["metrics"]["completion_token_ids"], [3, 4])


if __name__ == "__main__":
    unittest.main()
