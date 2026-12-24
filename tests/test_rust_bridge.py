"""Differential parity & integration tests for the Phase 1 Rust PyO3 bridge (`atc-core` / `_atc_rust`)."""

from __future__ import annotations

import json
import os
import struct
import unittest
from unittest import mock

from src import rust_bridge
from src.db import detect_tech_tags
from src.media import detect_image_mime, strip_image_metadata
from src.pricing import estimate_session_cost
from src.privacy import SessionPrivacyFirewall, verify_zero_leaks


def _make_png_chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + ctype + data + b"\x00\x00\x00\x00"


class RustBridgeParityTests(unittest.TestCase):
    def test_rust_status_and_off_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATC_RUST_MODE", None)
            os.environ.pop("ATC_RUST_PRIVACY", None)
            st = rust_bridge.rust_status()
            self.assertIn("available", st)
            self.assertEqual(st["modes"]["privacy"], "off")

    @unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
    def test_privacy_firewall_full_parity_python_vs_rust(self) -> None:
        messages = [
            {
                "role": "user",
                "content": (
                    "Investigate /Users/alice/src/acme/app.py for alice@corp.io and bob@corp.io.\n"
                    "Server IPv4 192.168.10.25, loopback 127.0.0.1, IPv6 2606:4700:4700::1111, "
                    "MAC aa:bb:cc:dd:ee:ff, card 4532-0151-1283-0366, invalid card 4532-0151-1283-0367,\n"
                    "IBAN GB82 WEST 1234 5698 7654 32, Sort Code: 20-40-60, SSN: 123-45-6789,\n"
                    "NHS No: 943 476 5919, VAT GB123456789, UK NI AB 12 34 56 C, Phone +44 7700 900123,\n"
                    "Drive https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/view\n"
                    "DB postgres://admin:SuperSecretPass99@db.internal:5432/prod\n"
                    "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456\n"
                    "API_KEY=z9X8c7V6b5N4m3K2j1H0 and ?sig=AbCdEfGhIjKlMnOpQrStUvWxYz012345\n"
                    "Vendor sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 and AKIAIOSFODNN7EXAMPLE"
                ),
            },
            {
                "role": "assistant",
                "content": "Checking .env and key files now.",
                "reasoning_content": "Path /Users/alice/src/acme/.env belongs to alice",
                "tool_calls": [
                    {
                        "id": "call_env",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps({"file_path": "/Users/alice/src/acme/.env"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_env",
                "content": "SECRET_KEY=topsecret1234567890",
            },
            {
                "role": "assistant",
                "content": "Done! Updated config safely with uuid 123e4567-e89b-12d3-a456-426614174000.",
            },
        ]

        kwargs = dict(
            session_id="parity-sess-1",
            cwd="/Users/alice/src/acme",
            extra_roots=["/Users/alice/extra"],
            host_home="/Users/alice",
            host_user="alice",
            salt="parity-salt",
        )

        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off"}):
            py_fw = SessionPrivacyFirewall(**kwargs)
            py_msgs = py_fw.scrub_messages(messages)
            py_audit = py_fw.audit.to_dict()

        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on"}):
            rs_fw = SessionPrivacyFirewall(**kwargs)
            rs_msgs = rs_fw.scrub_messages(messages)
            rs_audit = rs_fw.audit.to_dict()

        self.assertEqual(rs_audit, py_audit)
        # Compare tool_calls JSON semantically (serde_json omits spaces after colons/commas vs Python json.dumps)
        self.assertEqual(len(rs_msgs), len(py_msgs))
        for pm, rm in zip(py_msgs, rs_msgs):
            self.assertEqual(rm.get("role"), pm.get("role"))
            self.assertEqual(rm.get("content"), pm.get("content"))
            self.assertEqual(rm.get("reasoning_content"), pm.get("reasoning_content"))
            if "tool_calls" in pm:
                for ptc, rtc in zip(pm["tool_calls"], rm["tool_calls"]):
                    self.assertEqual(json.loads(rtc["function"]["arguments"]), json.loads(ptc["function"]["arguments"]))

        # Verify zero-leak gate parity (both clean and dirty strings)
        clean_ser = json.dumps(rs_msgs)
        dirty_ser = 'token sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 in /Users/alice and <ACCTID>99887766'
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off"}):
            py_clean_leaks = verify_zero_leaks(clean_ser, host_user="alice")
            py_dirty_leaks = verify_zero_leaks(dirty_ser, host_user="alice")
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on"}):
            rs_clean_leaks = verify_zero_leaks(clean_ser, host_user="alice")
            rs_dirty_leaks = verify_zero_leaks(dirty_ser, host_user="alice")
        self.assertEqual(py_clean_leaks, [])
        self.assertEqual(rs_clean_leaks, [])
        self.assertEqual(rs_dirty_leaks, py_dirty_leaks)

    @unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
    def test_tech_tags_parity_python_vs_rust(self) -> None:
        scenarios = [
            (
                "rust-with-py-oneliner",
                [
                    {"role": "user", "content": "Refactor Cargo.toml and src/lib.rs. Do not touch Swift or React."},
                    {
                        "role": "assistant",
                        "content": "Running cargo test now.",
                        "tool_calls": [
                            {"id": "1", "function": {"name": "Edit", "arguments": '{"file_path":"src/lib.rs"}'}},
                            {"id": "2", "function": {"name": "Bash", "arguments": '{"command":"python3 -c \'print(1)\' && cargo test"}'}},
                            {"id": "3", "function": {"name": "Read", "arguments": '{"file_path":"missing.swift"}'}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "3", "is_error": True, "content": "ENOENT: no such file"},
                ],
                "my-rust-app",
                "Refactor rust core",
            ),
            (
                "dotnet-and-react",
                [
                    {"role": "user", "content": "Fix ASP.NET Core Program.cs and src/App.tsx component"},
                    {
                        "role": "assistant",
                        "content": "```csharp\nvar app = builder.Build();\n```\n```tsx\nexport function App() { return <div/>; }\n```",
                        "tool_calls": [
                            {"id": "1", "function": {"name": "Edit", "arguments": '{"file_path":"src/Program.cs"}'}},
                            {"id": "2", "function": {"name": "Edit", "arguments": '{"file_path":"web/src/App.tsx"}'}},
                            {"id": "3", "function": {"name": "Bash", "arguments": '{"command":"dotnet test && npm run build"}'}},
                        ],
                    },
                ],
                "portal",
                "Fix API and UI",
            ),
            (
                "tool-output-file-promotion",
                [
                    {"role": "user", "content": "List the files in this repo"},
                    {"role": "assistant", "content": "Checking git status."},
                    {"role": "tool", "tool_call_id": "1", "content": "cmd/server/main.go\npkg/store/db.go\ngo.mod\n"},
                ],
                "service",
                "Inspect repo",
            ),
        ]

        for name, msgs, proj, title in scenarios:
            with mock.patch.dict(os.environ, {"ATC_RUST_TECH_TAGS": "off"}):
                py_tags = detect_tech_tags(msgs, project=proj, title=title, cwd="/workspace/project")
            with mock.patch.dict(os.environ, {"ATC_RUST_TECH_TAGS": "on"}):
                rs_tags = detect_tech_tags(msgs, project=proj, title=title, cwd="/workspace/project")
            self.assertEqual(rs_tags, py_tags, f"tech_tags mismatch on scenario {name}")

    @unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
    def test_pricing_and_media_parity_python_vs_rust(self) -> None:
        cases = [
            dict(model_name="claude-opus-4-6", agent="claude-code", input_tokens=12_000, output_tokens=3_400, cache_read_tokens=180_000, cache_write_tokens=25_000, assistant_turn_count=6, usage_breakdown={"cache_creation_1h_tokens": 5_000}),
            dict(model_name="claude-sonnet-4-6", agent="claude-code", input_tokens=260_000, output_tokens=4_000, cache_read_tokens=50_000, cache_write_tokens=10_000, assistant_turn_count=1),
            dict(model_name="gpt-6.3-astra", agent="codex", input_tokens=95_000, output_tokens=2_200, cache_read_tokens=80_000, cache_write_tokens=0, assistant_turn_count=3, usage_breakdown={"service_tier": "priority"}),
            dict(model_name="gemini-2.5-pro", agent="antigravity", input_tokens=300_000, output_tokens=5_000, cache_read_tokens=200_000, cache_write_tokens=0, assistant_turn_count=2),
            dict(model_name="GLM-5.3-Flash-EXL3", agent="claude-code", input_tokens=50_000, output_tokens=1_000),
            dict(model_name="custom-frontier", agent="", input_tokens=10_000, output_tokens=2_000, overrides={"custom-.*": {"in_rate": 4.0, "out_rate": 12.0, "tier": "custom"}}),
        ]
        for c in cases:
            with mock.patch.dict(os.environ, {"ATC_RUST_PRICING": "off"}):
                py_est = estimate_session_cost(**c)
            with mock.patch.dict(os.environ, {"ATC_RUST_PRICING": "on"}):
                rs_est = estimate_session_cost(**c)
            self.assertEqual(rs_est, py_est, f"pricing mismatch on {c['model_name']}")

        # Media PNG + JPEG EXIF stripping parity
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _make_png_chunk(b"IHDR", b"\x00" * 13)
            + _make_png_chunk(b"tEXt", b"Author\x00AliceSecret")
            + _make_png_chunk(b"IEND", b"")
        )
        jpg = b"\xff\xd8\xff\xe1\x00\x0cExifSecret\xff\xda\x00\x04\x11\x22\xff\xd9"
        for blob, expected_mime in ((png, "image/png"), (jpg, "image/jpeg")):
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "off"}):
                py_m = detect_image_mime(blob)
                py_s = strip_image_metadata(blob, expected_mime)
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "on"}):
                rs_m = detect_image_mime(blob)
                rs_s = strip_image_metadata(blob, expected_mime)
            self.assertEqual(rs_m, py_m)
            self.assertEqual(rs_s, py_s)


if __name__ == "__main__":
    unittest.main()
