"""Exhaustive, adversarial Python-to-Rust differential parity test suite.

Proves bit-for-bit behavioral parity between the pure-Python implementation and
the compiled PyO3 Rust bridge (`src/_atc_rust.so` / `atc-core`) across:
  1. Privacy Firewall (`ATC_RUST_PRIVACY=off` vs `on`) + `verify_zero_leaks`
  2. Tech-Stack Detector (`ATC_RUST_TECH_TAGS=off` vs `on`)
  3. Pricing Estimator (`ATC_RUST_PRICING=off` vs `on`)
  4. Media Magic-Byte & EXIF/Text Stripper (`ATC_RUST_MEDIA=off` vs `on`)
  5. Shadow Mode (`ATC_RUST_MODE=shadow`) zero-diff warning verification
  6. Multi-threaded Concurrency under GIL release (`ThreadPoolExecutor`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import struct
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

from src import rust_bridge
from src.db import detect_tech_tags
from src.media import detect_image_mime, strip_image_metadata
from src.pricing import LOCAL_MODEL_SUBSTRINGS, PRICING_TABLE, estimate_session_cost
from src.privacy import (
    DUMMY_B64_ACCOUNT_KEY,
    DUMMY_PEM_BLOCK,
    SessionPrivacyFirewall,
    is_valid_iban_mod97,
    is_valid_luhn,
    is_valid_uk_nhs_mod11,
    verify_zero_leaks,
)


def _make_png_chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + ctype + data + b"\x00\x00\x00\x00"


def _make_jpeg_seg(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
class ExhaustivePrivacyParityTests(unittest.TestCase):
    """Adversarial differential tests for SessionPrivacyFirewall and verify_zero_leaks."""

    def _run_privacy_pair(
        self,
        messages: List[Dict[str, Any]],
        *,
        session_id: str = "exh-sess-1",
        cwd: Optional[str] = "/Users/alice/src/acme",
        extra_roots: Tuple[str, ...] = (),
        host_home: Optional[str] = "/Users/alice",
        host_user: Optional[str] = "alice",
        salt: str = "exh-salt-42",
        strict_json: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        kwargs: Dict[str, Any] = dict(
            session_id=session_id,
            cwd=cwd,
            extra_roots=extra_roots,
            host_home=host_home,
            host_user=host_user,
            salt=salt,
            ner_scanner=None,
        )
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off", "LOCAL_NER_PII_ENABLED": "false"}):
            py_fw = SessionPrivacyFirewall(**kwargs)
            py_msgs = py_fw.scrub_messages(messages)
            py_audit = py_fw.audit.to_dict()

        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on", "LOCAL_NER_PII_ENABLED": "false"}):
            rs_fw = SessionPrivacyFirewall(**kwargs)
            rs_msgs = rs_fw.scrub_messages(messages)
            rs_audit = rs_fw.audit.to_dict()

        self.assertEqual(rs_audit, py_audit, f"Audit mismatch for {session_id}")
        if strict_json:
            self.assertEqual(rs_msgs, py_msgs, f"Strict message mismatch for {session_id}")
        else:
            self.assertEqual(len(rs_msgs), len(py_msgs))
            for pm, rm in zip(py_msgs, rs_msgs):
                self.assertEqual(rm.get("role"), pm.get("role"))
                self.assertEqual(rm.get("content"), pm.get("content"))
                self.assertEqual(rm.get("reasoning_content"), pm.get("reasoning_content"))
        return rs_msgs, rs_audit

    def test_all_18_vendor_tokens_parity_and_idempotency(self) -> None:
        vendor_samples = [
            ("anthropic_key", "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
            ("openai_key", "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
            ("openai_key", "sk-svcacct-ABCDEFGHIJKLMNOPQRSTUVWXYZ99"),
            ("openai_key", "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ8888"),
            ("openai_key", "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
            ("github_pat", "github_pat_11ABCDEFG0123456789_ABCDEFGHIJ"),
            ("github_token", "ghp_ABCDEFGHIJ1234567890abcd"),
            ("github_token", "gho_ABCDEFGHIJ1234567890abcd"),
            ("github_token", "ghu_ABCDEFGHIJ1234567890abcd"),
            ("github_token", "ghs_ABCDEFGHIJ1234567890abcd"),
            ("github_token", "ghr_ABCDEFGHIJ1234567890abcd"),
            ("gitlab_pat", "glpat-ABCDEFGHIJ12345678"),
            ("hf_token", "hf_ABCDEFGHIJ1234567890abcd"),
            ("aws_access_key", "AKIAIOSFODNN7EXAMPLE"),
            ("aws_access_key", "ASIAIOSFODNN7EXAMPLE"),
            ("google_api_key", "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"),
            ("google_oauth", "ya29.a0AfH6SMBxYz1234567890abcdefghij"),
            ("slack_token", "xoxb-123456789012-123456789012-AbCdEf"),
            ("slack_token", "xoxp-123456789012-987654321098-XyZaBc"),
            ("stripe_key", "sk_live_51AbCdEfGhIjKlMnOpQr"),
            ("stripe_key", "rk_test_51AbCdEfGhIjKlMnOpQr"),
            ("tailscale_key", "tskey-auth-k1234567890CNTRL-abcdefgh"),
            ("tailscale_key", "tskey-client-k9999999999CNTRL-ijklmnop"),
            ("npm_token", "npm_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234"),
            ("pypi_token", "pypi-AgEIcHlwaS5vcmcCJGYzNjY2NjY2LTIy"),
            ("docker_pat", "dckr_pat_AbCdEfGhIjKlMnOpQrStUv"),
            (
                "jwt",
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
                "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
            ),
            ("private_nuget", "https://pkgs.dev.azure.com/myorg/_packaging/myfeed/nuget/v3/index.json"),
            ("corp_feed_id", "TGB_ProdFeed.v2 and EDP_Analytics-123"),
        ]

        expected_families = {fam for fam, _ in vendor_samples}
        self.assertEqual(len(expected_families), 18)

        body = "\n".join(f"sample {idx} ({fam}): {tok}" for idx, (fam, tok) in enumerate(vendor_samples))
        msgs = [{"role": "user", "content": body}]
        scrubbed, audit = self._run_privacy_pair(msgs, session_id="vendor-18")

        for fam in expected_families:
            self.assertGreaterEqual(audit["redaction_counts"].get(fam, 0), 1, f"Missing redaction for {fam}")

        # Idempotency: re-scrubbing already scrubbed output yields ZERO new redactions on both Python & Rust
        rescrubbed, reaudit = self._run_privacy_pair(scrubbed, session_id="vendor-18-rerun")
        self.assertEqual(reaudit["total_redactions"], 0, f"Re-scrub was not idempotent: {reaudit}")
        self.assertEqual(rescrubbed, scrubbed)

        # verify_zero_leaks must report zero leaks on scrubbed output
        ser_clean = json.dumps(scrubbed, ensure_ascii=False)
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off"}):
            py_leaks = verify_zero_leaks(ser_clean, host_user="alice")
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on"}):
            rs_leaks = verify_zero_leaks(ser_clean, host_user="alice")
        self.assertEqual(py_leaks, [])
        self.assertEqual(rs_leaks, [])

    def test_checksum_validators_direct_and_end_to_end(self) -> None:
        mod = rust_bridge.get_native_module()

        luhn_cases = [
            "4532-0151-1283-0366",  # Visa valid
            "4532015112830366",     # Visa compact valid
            "4532-0151-1283-0367",  # Visa invalid
            "5425-2334-3010-9903",  # MC valid
            "5425233430109904",     # MC invalid
            "3782-822463-10005",    # Amex valid
            "3782-822463-10006",    # Amex invalid
            "6011-1111-1111-1117",  # Discover valid
            "6011111111111118",     # Discover invalid
            "4111-1111-1111-1111",  # Dummy card excluded
            "4111111111111111",     # Dummy compact excluded
            "4444-4444-4444-4444",  # All-same excluded
            "123456789012",         # Too short (<13)
            "12345678901234567890", # Too long (>19)
        ]
        for s in luhn_cases:
            self.assertEqual(mod.is_valid_luhn(s), is_valid_luhn(s), f"Luhn diff on {s}")

        iban_cases = [
            "GB82 WEST 1234 5698 7654 32",
            "GB82 WEST 1234 5698 7654 33",
            "DE89370400440532013000",
            "DE89 3704 0044 0532 0130 00",
            "FR76 3000 6000 0112 3456 7890 189",
            "GB00EXAM00000000000000",
            "GB00 EXAM 0000 0000 0000 00",
            "XX99 ABCD 1234 5678 9012",
            "GB12 SHORT",
            "12AB 3456 7890 1234 5678",
        ]
        for s in iban_cases:
            self.assertEqual(mod.is_valid_iban_mod97(s), is_valid_iban_mod97(s), f"IBAN diff on {s}")

        nhs_cases = [
            "943 476 5919",  # Valid (check=9)
            "943-476-5919",  # Valid dashed
            "9434765919",    # Valid compact
            "943 476 5900",  # Valid (rem=0 -> check=0)
            "943 476 5918",  # Invalid check digit
            "943 476 5960",  # Invalid (rem=1 -> check=10 disallowed)
            "999 999 9999",  # All-same excluded
            "123 456 789",   # Too short
        ]
        for s in nhs_cases:
            self.assertEqual(mod.is_valid_uk_nhs_mod11(s), is_valid_uk_nhs_mod11(s), f"NHS diff on {s}")

        text = "\n".join([
            # Credit cards: valid vs invalid vs dummy
            "Visa 4532-0151-1283-0366 and 4532015112830366 bad 4532-0151-1283-0367 dummy 4111-1111-1111-1111 4111111111111111",
            "MC 5425-2334-3010-9903 bad 5425233430109904",
            "Amex 3782-822463-10005 and 378282246310005 bad 3782-822463-10006",
            "Discover 6011-1111-1111-1117 and 6011111111111117 bad 6011111111111118",
            # IBANs
            "IBAN1 GB82 WEST 1234 5698 7654 32 IBAN2 DE89370400440532013000 IBAN3 DE89 3704 0044 0532 0130 00",
            "IBAN_BAD GB82 WEST 1234 5698 7654 33 IBAN_SURR GB00EXAM00000000000000",
            # UK NHS
            "NHS No: 943 476 5919, nhs id=943-476-5900, NHS: 943 476 5918, NHS: 943 476 5960, NHS: 999 999 9999",
            # UK NI: valid + excluded prefixes + hex false positives
            "NI_VALID: AB 12 34 56 C, JX 12 34 56 D, JX123456D, PA987654A",
            "NI_EXCL: BG 12 34 56 C, GB 12 34 56 C, NK 12 34 56 C, KN 12 34 56 C, TN 12 34 56 C, NT 12 34 56 C, ZZ 12 34 56 C, QQ 12 34 56 C, QQ123456C",
            "NI_HEX_FP: AB123456C DE987654A FA112233B",
            # Sort code & SSN & VAT
            "Sort Code: 20-40-60, sort_code=12-34-56, Sort Code: 00-00-00",
            "SSN: 123-45-6789, Social Security Number: 987-65-4321, SSN: 000-00-0000",
            "VAT GB123456789 GB 987 6543 21 dummy GB000000000",
            # Phones + Ofcom drama range exclusion + session consistency
            "Phones: +44 7700 900123, +44-7700-900123, +1 (415) 555-2671, +49 30 12345678, 07911 123456",
            "Phones_Excl: +44 1632 960123, +44 1632 960999, 07700 900123, +44 12345",
            # IPv4
            "IPv4: 127.0.0.1 0.0.0.0 255.255.255.255 10.10.0.15 v1.2.3.4 999.1.2.3 192.168.1.5 192.168.1.5 8.8.8.8 100.64.0.1",
            # IPv6
            "IPv6: ::1 0:0:0:0:0:0:0:1 fe80::1 ff02::1 2001:db8::1 2001:0db8:0000:0000:0000:0000:0000:0042 2606:4700:4700::1111 2606:4700:4700:0:0:0:0:1111 2001:4860:4860::8888",
            # MAC
            "MAC: 00:00:00:00:00:00 ff:ff:ff:ff:ff:ff FF:FF:FF:FF:FF:FF 00:53:00:00:00:10 aa:bb:cc:dd:ee:ff AA:BB:CC:DD:EE:FF 12:34:56:78:9a:bc",
            # Emails
            "Emails: alice@corp.io ALICE@CORP.IO dev@example.com noreply@users.noreply.github.com help@anthropic.com sub@foo.example.com",
        ])
        scrubbed, audit = self._run_privacy_pair([{"role": "user", "content": text}], session_id="pii-all")
        out = scrubbed[0]["content"]
        # Sanity checks on exclusions
        self.assertIn("4532-0151-1283-0367", out)
        self.assertIn("4111-1111-1111-1111", out)
        self.assertIn("AB123456C", out)
        self.assertIn("BG 12 34 56 C", out)
        self.assertIn("+44 1632 960123", out)
        self.assertIn("127.0.0.1", out)
        self.assertIn("10.10.0.15", out)
        self.assertIn("fe80::1", out)
        self.assertIn("2001:db8::1", out)
        self.assertIn("00:00:00:00:00:00", out)
        self.assertIn("00:53:00:00:00:10", out)
        self.assertNotIn("aa:bb:cc:dd:ee:ff", out.lower())
        self.assertNotIn("2606:4700:4700::1111", out)
        self.assertEqual(audit["redaction_counts"]["uk_ni_number"], 4)
        self.assertEqual(audit["redaction_counts"]["uk_nhs_number"], 2)
        self.assertTrue(audit["financial_records_detected"])

    def test_host_username_length_boundaries(self) -> None:
        text = "user bob, bobby, kabob, bob_123, 123bob, BOB, id_ed25519_alice, alice_key, root, al"
        # Short username (3 chars): boundary-guarded
        msgs_short, audit_short = self._run_privacy_pair(
            [{"role": "user", "content": text}],
            session_id="user-short",
            host_user="bob",
            host_home="/Users/bob",
            cwd=None,
        )
        self.assertIn("bobby", msgs_short[0]["content"])
        self.assertIn("kabob", msgs_short[0]["content"])
        self.assertIn("dev_123", msgs_short[0]["content"])
        self.assertIn("123dev", msgs_short[0]["content"])
        self.assertEqual(audit_short["redaction_counts"]["username"], 4)

        # 4-char username: still boundary-guarded
        self._run_privacy_pair(
            [{"role": "user", "content": "john johnny myjohn john_01"}],
            session_id="user-4char",
            host_user="john",
            host_home="/Users/john",
            cwd=None,
        )

        # >=5-char username: substring match
        msgs_long, audit_long = self._run_privacy_pair(
            [{"role": "user", "content": text}],
            session_id="user-long",
            host_user="alice",
            host_home="/Users/alice",
            cwd=None,
        )
        self.assertIn("id_ed25519_dev", msgs_long[0]["content"])
        self.assertIn("dev_key", msgs_long[0]["content"])
        self.assertEqual(audit_long["redaction_counts"]["username"], 2)

        # root and 2-char username: ignored
        for ignored_user in ("root", "al", ""):
            _, audit_ign = self._run_privacy_pair(
                [{"role": "user", "content": "root al text"}],
                session_id=f"user-ign-{ignored_user}",
                host_user=ignored_user,
                host_home="/tmp/none",
                cwd=None,
            )
            self.assertEqual(audit_ign["redaction_counts"].get("username", 0), 0)

    def test_pem_large_multiline_assignments_safe_values_and_utf8_nulls(self) -> None:
        pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7Mhgw9xexample\n"
            "-----END RSA PRIVATE KEY-----\n"
            "and already dummy:\n"
            f"{DUMMY_PEM_BLOCK}"
        )
        # Build >1024-byte multi-line text with secret assignments, safe values, AccountKey, UTF-8 & null bytes
        filler = "\n".join(f"line {i}: normal code logging 🚀 café naïve 日本語" for i in range(40))
        large_text = "\n".join([
            pem,
            filler,
            "API_KEY=z9X8c7V6b5N4m3K2j1H0",
            "--client-secret SuperSecretClientVal9988",
            "AccountKey=AbCdEfGhIjKlMnOpQrStUvWxYz0123456789==",
            "SharedAccessKey=ZzYyXxWwVvUuTtSsRrQqPpOoNnMmLlKk==",
            "PASSWORD=123e4567-e89b-12d3-a456-426614174000",
            "SECRET_KEY=sha256:abcdef0123456789abcdef0123456789",
            "DB_PASS=local_dev_pw",
            "API_KEY=changeme",
            "TOKEN=placeholder_value",
            "AUTH_TOKEN=$MY_ENV_TOKEN",
            "PRIVATE_KEY=/etc/ssl/private.pem",
            "PASSWORD=aaaaaaaaaa",        # low entropy & len 10 (<14) -> kept
            "PASSWORD=aaaaaaaaaaaaaa",    # low entropy but len 14 (>=14) -> scrubbed
            "PASSWORD=éééé",              # 4 chars (8 UTF-8 bytes) -> safe (<8 chars)!
            "Auth: Authorization: Basic dXNlcjpzdXBlcnNlY3JldHBhc3M=",
            "Auth2: Authorization: Bearer raw_bearer_token_9876543210abcdef",
            "URI1: postgres://admin:RealPass1234@db.internal:5432/app",
            "URI2: postgres://admin:local_dev_pw@db.internal:5432/app",
            "URI3: postgres://admin:$DB_PASS@db.internal:5432/app",
            "NullByte\x00Hidden\x00Secret sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ9999",
        ])
        self.assertGreater(len(large_text), 1024)

        msgs = [
            {
                "role": "user",
                "content": large_text,
            },
            {
                "role": "assistant",
                "content": "Checking 🚀 café \x00 done.",
                "reasoning_content": "Internal note: key=AbCdEfGhIjKlMnOpQrStUvWxYz",
                "tool_calls": [
                    {
                        "id": "tc_multi",
                        "type": "function",
                        "function": {
                            "name": "RunTool",
                            "arguments": json.dumps(
                                {"z_path": "/Users/alice/src/acme/foo.py", "a_note": "alice@corp.io", "nested": ["é", "🚀"]},
                                ensure_ascii=False,
                            ),
                        },
                    },
                    {
                        "id": "tc_raw_bad_json",
                        "type": "function",
                        "function": {
                            "name": "RunTool",
                            "arguments": "{not valid json alice@corp.io /Users/alice/src/acme/bar.py",
                        },
                    },
                ],
            },
        ]
        scrubbed, audit = self._run_privacy_pair(msgs, session_id="large-utf8-null")
        out = scrubbed[0]["content"]
        self.assertNotIn("\x00", out)
        self.assertIn(DUMMY_B64_ACCOUNT_KEY, out)
        self.assertIn("123e4567-e89b-12d3-a456-426614174000", out)
        self.assertIn("sha256:abcdef0123456789abcdef0123456789", out)
        self.assertIn("PASSWORD=aaaaaaaaaa", out)
        self.assertNotIn("PASSWORD=aaaaaaaaaaaaaa", out)
        self.assertIn("PASSWORD=éééé", out)
        self.assertIn("Basic dGVzdDp0ZXN0", out)
        self.assertGreaterEqual(audit["redaction_counts"]["private_key_pem"], 1)

    def test_ofx_gmail_sensitive_files_and_bash_commands(self) -> None:
        # 1. OFX tags + idempotency
        ofx = (
            "<OFX><BANKMSGSRSV1><ACCTID>88776655</ACCTID><BANKID>204060</BANKID>"
            "<NAME>ACME CORP</NAME><MEMO>PAYROLL</MEMO><FITID>TXN12345</FITID></BANKMSGSRSV1></OFX>"
        )
        scrubbed_ofx, audit_ofx = self._run_privacy_pair(
            [{"role": "user", "content": ofx}], session_id="ofx-test"
        )
        self.assertTrue(audit_ofx["financial_records_detected"])
        self.assertTrue(audit_ofx["privacy_quarantine"])
        self.assertEqual(audit_ofx["redaction_counts"]["ofx_bank_field"], 5)
        # Re-scrub OFX must have 0 new ofx_bank_field redactions
        _, reaudit_ofx = self._run_privacy_pair(scrubbed_ofx, session_id="ofx-rerun")
        self.assertEqual(reaudit_ofx["redaction_counts"].get("ofx_bank_field", 0), 0)

        # 2. Personal Gmail URL -> personal_mail_detected & quarantined
        _, audit_mail = self._run_privacy_pair(
            [{"role": "user", "content": "See https://mail.google.com/mail/u/0/#inbox/FMfcgzGtw123"}],
            session_id="gmail-test",
        )
        self.assertTrue(audit_mail["personal_mail_detected"])
        self.assertTrue(audit_mail["privacy_quarantine"])

        # 3. Sensitive file read blanking vs .env.example allowed vs bash sensitive read vs bash .env.example allowed
        read_msgs = [
            {
                "role": "assistant",
                "content": "Reading files",
                "tool_calls": [
                    {"id": "c_env", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/app/.env"})}},
                    {"id": "c_example", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/app/.env.example"})}},
                    {"id": "c_ssh", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "/home/u/.ssh/config"})}},
                    {"id": "c_bash_env", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "cat .env"})}},
                    {"id": "c_bash_dot", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": ". .env"})}},
                    {"id": "c_bash_ex", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "cat .env.example"})}},
                ],
            },
            {"role": "tool", "tool_call_id": "c_env", "content": "DB_PASS=supersecret999"},
            {"role": "tool", "tool_call_id": "c_example", "content": "DB_PASS=example_placeholder_val"},
            {"role": "tool", "tool_call_id": "c_ssh", "content": "Host prod\n IdentityFile ~/.ssh/id_ed25519"},
            {"role": "tool", "tool_call_id": "c_bash_env", "content": "SECRET=topsecret12345"},
            {"role": "tool", "tool_call_id": "c_bash_dot", "content": "EXPORTED=1"},
            {"role": "tool", "tool_call_id": "c_bash_ex", "content": "PUBLIC_SETTING=enabled"},
        ]
        scrubbed_r, audit_r = self._run_privacy_pair(read_msgs, session_id="sens-reads")
        self.assertFalse(audit_r["privacy_quarantine"])
        self.assertEqual(audit_r["privacy_risk"], "scrubbed")
        self.assertEqual(audit_r["redaction_counts"]["sensitive_file_blanked"], 4)
        self.assertIn("PUBLIC_SETTING=enabled", scrubbed_r[6]["content"])
        self.assertIn("example_placeholder_val", scrubbed_r[2]["content"])

        # 4. Sensitive file WRITE -> quarantine!
        write_msgs = [
            {
                "role": "assistant",
                "content": "Writing .env",
                "tool_calls": [
                    {"id": "c_w", "type": "function", "function": {"name": "Write", "arguments": json.dumps({"file_path": "/app/.env", "content": "A=1"})}},
                ],
            },
            {"role": "tool", "tool_call_id": "c_w", "content": "ok"},
        ]
        _, audit_w = self._run_privacy_pair(write_msgs, session_id="sens-write")
        self.assertTrue(audit_w["privacy_quarantine"])
        self.assertEqual(audit_w["sensitive_files_written"], [".env"])

    def test_assistant_secret_turn_ratio_quarantine_thresholds(self) -> None:
        secret_msg = {"role": "assistant", "content": "Use token ghp_ABCDEFGHIJ1234567890abcd"}
        clean_msg = {"role": "assistant", "content": "All tests passed cleanly."}

        # Case A: <=2 turns & >=1 secret hit -> quarantined
        _, a1 = self._run_privacy_pair([secret_msg, clean_msg], session_id="ratio-short")
        self.assertTrue(a1["privacy_quarantine"])
        self.assertEqual(a1["assistant_turn_count"], 2)
        self.assertEqual(a1["assistant_secret_turns"], 1)

        # Case B: 10 turns, 2 secret turns (20%, <3 turns) -> NOT quarantined
        _, a2 = self._run_privacy_pair([secret_msg] * 2 + [clean_msg] * 8, session_id="ratio-2of10")
        self.assertFalse(a2["privacy_quarantine"])
        self.assertEqual(a2["privacy_risk"], "scrubbed")

        # Case C: 10 turns, 3 secret turns (exact 30.0%, NOT > 0.30) -> NOT quarantined
        _, a3 = self._run_privacy_pair([secret_msg] * 3 + [clean_msg] * 7, session_id="ratio-3of10")
        self.assertFalse(a3["privacy_quarantine"])

        # Case D: 9 turns, 3 secret turns (33.3% > 0.30 & >=3 turns) -> quarantined
        _, a4 = self._run_privacy_pair([secret_msg] * 3 + [clean_msg] * 6, session_id="ratio-3of9")
        self.assertTrue(a4["privacy_quarantine"])

    def test_persistent_multicall_session_consistency_parity(self) -> None:
        m1 = [{"role": "user", "content": "Email alice@corp.io from 192.168.1.10"}]
        m2 = [{"role": "assistant", "content": "CC bob@corp.io and alice@corp.io on 192.168.1.20"}]
        title = "Ticket for carol@corp.io / bob@corp.io at 192.168.1.10"

        kwargs: Dict[str, Any] = dict(
            session_id="persist-multi-1",
            cwd="/Users/alice/src/acme",
            host_home="/Users/alice",
            host_user="alice",
            salt="persist-salt",
            ner_scanner=None,
        )
        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off", "LOCAL_NER_PII_ENABLED": "false"}):
            py_fw = SessionPrivacyFirewall(**kwargs)
            py_r1 = py_fw.scrub_messages(m1)
            py_r2 = py_fw.scrub_messages(m2)
            py_t = py_fw.scrub_text(title)
            py_audit = py_fw.audit.to_dict()

        with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on", "LOCAL_NER_PII_ENABLED": "false"}):
            rs_fw = SessionPrivacyFirewall(**kwargs)
            rs_r1 = rs_fw.scrub_messages(m1)
            rs_r2 = rs_fw.scrub_messages(m2)
            rs_t = rs_fw.scrub_text(title)
            rs_audit = rs_fw.audit.to_dict()

        self.assertEqual(rs_r1, py_r1)
        self.assertEqual(rs_r2, py_r2)
        self.assertEqual(rs_t, py_t)
        self.assertEqual(rs_audit, py_audit)
        self.assertIn("dev1@example.com", rs_r1[0]["content"])
        self.assertIn("dev2@example.com", rs_r2[0]["content"])
        self.assertIn("dev1@example.com", rs_r2[0]["content"])
        self.assertIn("dev3@example.com", rs_t)
        self.assertIn("dev2@example.com", rs_t)
        self.assertIn("10.10.0.10", rs_t)

    def test_verify_zero_leaks_all_leak_types_parity(self) -> None:
        cases = [
            ("clean_surrogates", (
                f"/workspace/project/app.py {DUMMY_PEM_BLOCK} <ACCTID>00000000 "
                "sk-ant-test0000abcdef12345678 sk-test-0000abcdef12345678 "
                "github_pat_0000abcdef12345678 ghp_0000abcdef12345678 "
                "AKIA0000000012345678 AIzaSy0000abcdef12345678 "
                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZXYifQ.sig0000"
            ), "alice"),
            ("users_path", '{"p": "/Users/bob/src/app.py"}', None),
            ("short_host_user_hit", '{"msg": "hello bob!"}', "bob"),
            ("short_host_user_boundary_miss", '{"msg": "hello bobby!"}', "bob"),
            ("long_host_user_substring", '{"msg": "id_ed25519_alice"}', "alice"),
            ("pem_leak", '{"k": "-----BEGIN EC PRIVATE KEY-----\\nREALKEY\\n-----END EC PRIVATE KEY-----"}', None),
            ("ofx_acctid_upper", '{"x": "<ACCTID>99887766"}', None),
            ("ofx_acctid_lower", '{"x": "<acctid>99887766"}', None),
            ("vendor_anthropic", "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456", None),
            ("vendor_openai", "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456", None),
            ("vendor_github_pat", "github_pat_11ABCDEFG0123456789_ABCDEFGHIJ", None),
            ("vendor_github_tok", "ghp_ABCDEFGHIJ1234567890abcd", None),
            ("vendor_gitlab", "glpat-ABCDEFGHIJ12345678", None),
            ("vendor_hf", "hf_ABCDEFGHIJ1234567890abcd", None),
            ("vendor_aws", "AKIAIOSFODNN7EXAMPLE", None),
            ("vendor_gapi", "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe", None),
            ("vendor_goauth", "ya29.a0AfH6SMBxYz1234567890abcdefghij", None),
            ("vendor_slack", "xoxb-123456789012-123456789012-AbCdEf", None),
            ("vendor_stripe", "sk_live_51AbCdEfGhIjKlMnOpQr", None),
            ("vendor_tailscale", "tskey-auth-k1234567890CNTRL-abcdefgh", None),
            ("vendor_npm", "npm_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234", None),
            ("vendor_pypi", "pypi-AgEIcHlwaS5vcmcCJGYzNjY2NjY2LTIy", None),
            ("vendor_docker", "dckr_pat_AbCdEfGhIjKlMnOpQrStUv", None),
            ("vendor_jwt", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", None),
            ("vendor_nuget", "https://pkgs.dev.azure.com/org/_packaging/feed/nuget/v3/index.json", None),
            ("vendor_corp_feed", "TGB_ProdFeed.v2", None),
        ]
        for label, payload, user in cases:
            with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "off"}):
                py_l = verify_zero_leaks(payload, host_user=user)
            with mock.patch.dict(os.environ, {"ATC_RUST_PRIVACY": "on"}):
                rs_l = verify_zero_leaks(payload, host_user=user)
            self.assertEqual(rs_l, py_l, f"verify_zero_leaks mismatch on {label}")
            if label in ("clean_surrogates", "short_host_user_boundary_miss"):
                self.assertEqual(rs_l, [], f"Expected clean on {label}")
            else:
                self.assertGreaterEqual(len(rs_l), 1, f"Expected leak on {label}")


@unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
class ExhaustiveTechTagsParityTests(unittest.TestCase):
    """Adversarial differential tests for detect_tech_tags()."""

    def _assert_tags_parity(
        self,
        label: str,
        messages: List[Dict[str, Any]],
        *,
        project: str = "",
        title: str = "",
        cwd: str = "",
        topic: str = "",
    ) -> List[str]:
        with mock.patch.dict(os.environ, {"ATC_RUST_TECH_TAGS": "off"}):
            py_tags = detect_tech_tags(messages, project=project, title=title, cwd=cwd, topic=topic)
        with mock.patch.dict(os.environ, {"ATC_RUST_TECH_TAGS": "on"}):
            rs_tags = detect_tech_tags(messages, project=project, title=title, cwd=cwd, topic=topic)
        self.assertEqual(rs_tags, py_tags, f"Tech tags mismatch on '{label}'")
        return rs_tags

    def test_polyglot_suppression_3_and_5_families(self) -> None:
        # 3+ families in weak_chunks suppressed while legitimate edit survives
        msgs_weak_poly = [
            {
                "role": "assistant",
                "content": "Scanning repository.",
                "tool_calls": [
                    {"id": "e1", "function": {"name": "Edit", "arguments": '{"file_path":"src/main.rs"}'}},
                    {
                        "id": "s1",
                        "function": {
                            "name": "Grep",
                            "arguments": '{"pattern":"foo.py bar.go baz.java qux.rb"}',
                        },
                    },
                ],
            },
        ]
        tags = self._assert_tags_parity("polyglot-weak-3", msgs_weak_poly)
        self.assertEqual(tags, ["rust"])

        # 5+ families in a single user prompt / tool output suppressed (e.g. language comparison table)
        polyglot_doc = (
            "Supported languages: app.py, main.rs, server.go, App.java, Program.cs, "
            "index.ts, main.cpp, script.rb, index.php, main.zig"
        )
        msgs_5fam = [
            {"role": "user", "content": polyglot_doc},
            {"role": "assistant", "content": polyglot_doc},
            {"role": "tool", "tool_call_id": "t1", "content": polyglot_doc},
        ]
        tags5 = self._assert_tags_parity("polyglot-5-families", msgs_5fam)
        self.assertEqual(tags5, [])

    def test_utf8_multibyte_boundary_clipping(self) -> None:
        # Exceed 2800 chars with emojis & accented chars right around 2400..2800 boundary
        prefix = ("café 🚀 über naïve 日本語 " * 115)  # ~2760 chars, >4500 bytes
        suffix = " tail_marker src/hidden_after_clip.rs Cargo.toml"
        msgs = [
            {"role": "user", "content": prefix + "\n" + "x" * 60 + suffix},
            {"role": "assistant", "content": ("é🚀 " * 740) + "\n" + "src/also_clipped.go go.mod"},
            {"role": "tool", "tool_call_id": "t1", "content": ("ü✨ " * 670) + " src/a.zig src/b.zig"},
        ]
        self._assert_tags_parity("utf8-boundary-clip", msgs, project="café-🚀", title="ü" * 2100 + " Cargo.toml")

    def test_read_only_audit_vs_mixed_mutation_and_failed_tools(self) -> None:
        # Pure read-only audit: 1 real file qualifies (+3.25)
        ro_msgs = [
            {
                "role": "assistant",
                "content": "Inspecting code.",
                "tool_calls": [
                    {"id": "r1", "function": {"name": "Read", "arguments": '{"file_path":"src/server.go"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "r1", "content": "package main"},
        ]
        tags_ro = self._assert_tags_parity("read-only-single", ro_msgs)
        self.assertIn("go", tags_ro)

        # Mixed mutation + 1 incidental read: Go shouldn't false-tag (+1.75), Rust does (+4.0)
        mixed_1 = [
            {
                "role": "assistant",
                "content": "Editing Rust, peeking at 1 Go file.",
                "tool_calls": [
                    {"id": "e1", "function": {"name": "Edit", "arguments": '{"file_path":"src/lib.rs"}'}},
                    {"id": "r1", "function": {"name": "Read", "arguments": '{"file_path":"ref/client.go"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "r1", "content": "ok"},
        ]
        tags_m1 = self._assert_tags_parity("mixed-1-read", mixed_1)
        self.assertIn("rust", tags_m1)
        self.assertNotIn("go", tags_m1)

        # Mixed mutation + 2 distinct reads: Go DOES qualify (+3.5)
        mixed_2 = [
            {
                "role": "assistant",
                "content": "Editing Rust and reading 2 Go files.",
                "tool_calls": [
                    {"id": "e1", "function": {"name": "Edit", "arguments": '{"file_path":"src/lib.rs"}'}},
                    {"id": "r1", "function": {"name": "Read", "arguments": '{"file_path":"ref/a.go"}'}},
                    {"id": "r2", "function": {"name": "Read", "arguments": '{"file_path":"ref/b.go"}'}},
                ],
            },
        ]
        tags_m2 = self._assert_tags_parity("mixed-2-reads", mixed_2)
        self.assertIn("rust", tags_m2)
        self.assertIn("go", tags_m2)

        # Failed tool calls (is_error=True AND ENOENT text) must NOT tag
        failed_msgs = [
            {
                "role": "assistant",
                "content": "Checking optional files.",
                "tool_calls": [
                    {"id": "f1", "function": {"name": "Read", "arguments": '{"file_path":"src/App.swift"}'}},
                    {"id": "f2", "function": {"name": "Read", "arguments": '{"file_path":"src/Main.kt"}'}},
                    {"id": "f3", "function": {"name": "mcp__blender__scene", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "f1", "is_error": True, "content": "error"},
            {"role": "tool", "tool_call_id": "f2", "content": "ENOENT: no such file or directory"},
            {"role": "tool", "tool_call_id": "f3", "is_error": True, "content": "disconnected"},
        ]
        tags_f = self._assert_tags_parity("failed-tools", failed_msgs)
        self.assertEqual(tags_f, [])

    def test_silenced_probes_inline_helpers_patches_redirects_and_neg_scope(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": (
                    "Work on our Zig build. Do not touch SwiftUI or Program.cs. "
                    "Never edit Cargo.toml and avoid modifying pom.xml."
                ),
            },
            {
                "role": "assistant",
                "content": "Running helper probes and updating files.",
                "tool_calls": [
                    {
                        "id": "b1",
                        "function": {
                            "name": "Bash",
                            "arguments": json.dumps({
                                "command": (
                                    "cat foo.py 2>/dev/null; ls *.rb 2> /dev/null; "
                                    "python3 -c 'import json; print(1)' && "
                                    "python3 - <<'EOF'\nimport os\nprint(os.getcwd())\nEOF\n"
                                    "node -e 'console.log(1)' && ruby -e 'puts 1' && php -r 'echo 1;' && "
                                    "cat > src/engine.zig"
                                )
                            }),
                        },
                    },
                    {
                        "id": "p1",
                        "function": {
                            "name": "apply_patch",
                            "arguments": "*** Begin Patch\n*** Update File: build.zig\n@@\n+const x = 1;\n*** End Patch",
                        },
                    },
                    {
                        "id": "b2",
                        "function": {
                            "name": "Bash",
                            "arguments": {
                                "command": "apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: shaders/ray.wgsl\n*** End Patch\nEOF"
                            },
                        },
                    },
                ],
            },
        ]
        tags = self._assert_tags_parity("silenced-inline-patch-neg", msgs)
        self.assertIn("zig", tags)
        self.assertIn("shaders-gpu", tags)
        for excluded in ("python", "javascript", "ruby", "php", "swift", "dotnet", "rust", "java"):
            self.assertNotIn(excluded, tags, f"Should not tag {excluded}")

    def test_all_dynamic_tags_and_r_case_sensitivity(self) -> None:
        dyn_cases = [
            ("scala", "src/Main.scala", "scala"),
            ("clojure", "src/core.clj", "clojure"),
            ("haskell", "src/Lib.hs", "haskell"),
            ("julia", "src/sim.jl", "julia"),
            ("solidity", "contracts/Vault.sol", "solidity"),
            ("astro", "src/pages/index.astro", "astro"),
            ("svelte", "src/App.svelte", "svelte"),
            ("vue", "src/App.vue", "vue"),
            ("r-lang-upper", "analysis/model.R", "r-lang"),
            ("nim", "src/fast.nim", "nim"),
            ("ocaml", "lib/parser.ml", "ocaml"),
        ]
        for label, fpath, expected in dyn_cases:
            msgs = [
                {
                    "role": "assistant",
                    "content": f"Editing {fpath}",
                    "tool_calls": [
                        {"id": "1", "function": {"name": "Edit", "arguments": json.dumps({"file_path": fpath})}}
                    ],
                }
            ]
            tags = self._assert_tags_parity(f"dyn-{label}", msgs)
            self.assertIn(expected, tags, f"Missing dynamic tag {expected}")

        # Lowercase `.r` and short `a.R` must NOT trigger r-lang
        lower_r_msgs = [
            {
                "role": "assistant",
                "content": "Checking foo.r and a.R",
                "tool_calls": [
                    {"id": "1", "function": {"name": "Edit", "arguments": '{"file_path":"foo.r"}'}},
                    {"id": "2", "function": {"name": "Edit", "arguments": '{"file_path":"a.R"}'}},
                ],
            }
        ]
        tags_lr = self._assert_tags_parity("r-lowercase-ignored", lower_r_msgs)
        self.assertNotIn("r-lang", tags_lr)

    def test_project_cwd_mobile_heuristics_and_noise_stripping(self) -> None:
        # iOS / Android heuristics active
        t_ios = self._assert_tags_parity("proj-ios", [{"role": "user", "content": "Fix layout"}], project="my-ios-app")
        self.assertIn("swift", t_ios)

        t_and = self._assert_tags_parity("cwd-android", [{"role": "user", "content": "Fix layout"}], cwd="/workspace/android-client")
        self.assertIn("android-kotlin", t_and)

        # Suppressed when flutter / react-native / godot in project/cwd
        for framework in ("flutter", "react-native", "godot"):
            t_sup = self._assert_tags_parity(
                f"mobile-suppressed-{framework}",
                [{"role": "user", "content": "Build release"}],
                project=f"{framework}-ios-android",
            )
            self.assertNotIn("swift", t_sup)
            self.assertNotIn("android-kotlin", t_sup)

        # Noise stripping: llama.cpp, Blender.app, Homebrew Formula .rb, URLs, English "react to"
        noise_msgs = [
            {
                "role": "user",
                "content": (
                    "Check llama.cpp and whisper.cpp inside /Applications/Blender.app "
                    "and /opt/homebrew/Library/Taps/homebrew/homebrew-core/Formula/foo/bar.rb "
                    "and https://example.com/script.py. The app can react to events gracefully."
                ),
            },
            {
                "role": "assistant",
                "content": "Also checked .gitnexus/run.cjs, AVAudioEngineGraph.mm, base/process/process_posix.cc, modules/enet/enet.cpp.",
            },
        ]
        tags_noise = self._assert_tags_parity("noise-stripping", noise_msgs)
        self.assertEqual(tags_noise, [])

    def test_tool_output_unicode_filenames_and_large_message_windows(self) -> None:
        # Tool-output promotion with Unicode filenames
        uni_msgs = [
            {"role": "user", "content": "List rust files"},
            {"role": "tool", "tool_call_id": "1", "content": "src/café.rs\nsrc/über.rs\n"},
        ]
        self._assert_tags_parity("tool-out-unicode-files", uni_msgs)

        # >400 messages to exercise prose_set (0..120 & last 30) and tc_set (0..280 & last 120)
        big_msgs: List[Dict[str, Any]] = []
        for i in range(430):
            if i == 150:
                # Middle prose (outside prose_set, inside tc_set)
                big_msgs.append({"role": "user", "content": "Mentioning Cargo.toml and rustc in middle"})
            elif i == 300:
                # Middle tool call (outside tc_set!)
                big_msgs.append({
                    "role": "assistant",
                    "content": "mid",
                    "tool_calls": [{"id": "mid", "function": {"name": "Edit", "arguments": '{"file_path":"src/ignored.rb"}'}}],
                })
            elif i == 420:
                # Tail tool call (inside tc_set)
                big_msgs.append({
                    "role": "assistant",
                    "content": "tail",
                    "tool_calls": [{"id": "tail", "function": {"name": "Edit", "arguments": '{"file_path":"src/main.ex"}'}}],
                })
            else:
                big_msgs.append({"role": "assistant", "content": f"step {i}"})
        tags_big = self._assert_tags_parity("large-430-msg-window", big_msgs)
        self.assertIn("elixir", tags_big)
        self.assertNotIn("ruby", tags_big)
        self.assertNotIn("rust", tags_big)


@unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
class ExhaustivePricingAndMediaParityTests(unittest.TestCase):
    """Adversarial differential tests for pricing.py and media.py."""

    def _assert_pricing_parity(self, label: str, **kwargs: Any) -> Dict[str, Any]:
        with mock.patch.dict(os.environ, {"ATC_RUST_PRICING": "off"}):
            py_res = estimate_session_cost(**kwargs)
        with mock.patch.dict(os.environ, {"ATC_RUST_PRICING": "on"}):
            rs_res = estimate_session_cost(**kwargs)
        self.assertEqual(rs_res, py_res, f"Pricing mismatch on '{label}'")
        return rs_res

    def test_all_pricing_table_tiers_local_models_and_fallback(self) -> None:
        tier_models = [
            ("claude-opus-4.5", "claude-opus-4-6"),
            ("claude-opus-4", "claude-opus-4-1"),
            ("claude-sonnet", "claude-sonnet-4-6"),
            ("claude-haiku-4", "claude-haiku-4-5"),
            ("claude-haiku", "claude-3-5-haiku"),
            ("gpt-5-mini", "gpt-5-mini-2026"),
            ("gpt-5", "gpt-5.4-codex"),
            ("gpt-4.1-mini", "gpt-4.1-mini"),
            ("gpt-4.1", "gpt-4o-2024-11-20"),
            ("o4-mini", "o4-mini"),
            ("o3", "o3"),
            ("gemini-pro", "gemini-2.5-pro"),
            ("gemini-flash", "gemini-2.5-flash"),
            ("deepseek", "deepseek-r1"),
            ("qwen-cloud", "qwen3-max"),
            ("frontier-fallback", "mystery-frontier-xl"),
        ]
        # Verify we cover every single tier in PRICING_TABLE
        table_tiers = {entry["tier"] for entry in PRICING_TABLE}
        self.assertTrue(table_tiers.issubset({t for t, _ in tier_models}))

        for expected_tier, model in tier_models:
            res = self._assert_pricing_parity(
                f"tier-{expected_tier}",
                model_name=model,
                agent="claude-code",
                input_tokens=15_321,
                output_tokens=4_123,
                cache_read_tokens=88_765,
                cache_write_tokens=12_345,
                assistant_turn_count=3,
            )
            self.assertEqual(res["pricing_tier"], expected_tier)

        # above_200k boundary tests (exact 200_000 is NOT above_200k; 200_001 IS!)
        for model in ("claude-sonnet-4-6", "gemini-2.5-pro"):
            r_eq = self._assert_pricing_parity(
                f"{model}-eq-200k", model_name=model, input_tokens=200_000, output_tokens=100, assistant_turn_count=1
            )
            self.assertFalse(r_eq["above_200k"])
            r_gt = self._assert_pricing_parity(
                f"{model}-gt-200k", model_name=model, input_tokens=200_001, output_tokens=100, assistant_turn_count=1
            )
            self.assertTrue(r_gt["above_200k"])

        # All local model patterns
        for local_name in ["", "unknown", "litellm/custom-model"] + [f"model-{sub}" for sub in LOCAL_MODEL_SUBSTRINGS]:
            res = self._assert_pricing_parity(
                f"local-{local_name}",
                model_name=local_name,
                input_tokens=10_000,
                output_tokens=2_000,
                cache_read_tokens=5_000,
            )
            self.assertTrue(res["is_local"])
            self.assertEqual(res["estimated_cost_usd"], 0.0)

    def test_cache_splits_service_tiers_overrides_and_tie_to_even_rounding(self) -> None:
        # 5m/1h cache split permutations
        split_cases = [
            ("only-1h", 20_000, {"cache_creation_1h_tokens": 7_000}),
            ("1h-exceeds-cw", 5_000, {"cache_creation_1h_tokens": 9_000}),
            ("both-cw-zero", 0, {"cache_creation_1h_tokens": 3_000, "cache_creation_5m_tokens": 4_000}),
            ("both-cw-larger", 20_000, {"cache_creation_1h_tokens": 3_000, "cache_creation_5m_tokens": 4_000}),
            ("only-5m", 10_000, {"cache_creation_5m_tokens": 6_000}),
        ]
        for label, cw, ub in split_cases:
            self._assert_pricing_parity(
                f"split-{label}",
                model_name="claude-opus-4-6",
                agent="claude-code",
                input_tokens=10_000,
                output_tokens=1_000,
                cache_read_tokens=50_000,
                cache_write_tokens=cw,
                usage_breakdown=ub,
            )

        # Service tiers
        for tier in ("", "standard", "flex", "priority", "fast", "batch"):
            self._assert_pricing_parity(
                f"service-tier-{tier}",
                model_name="gpt-5.4",
                agent="codex",
                input_tokens=100_000,
                output_tokens=5_000,
                cache_read_tokens=75_000,
                usage_breakdown={"service_tier": tier},
            )

        # OpenAI accounting edge cases
        for agent, cw, inp, cr in [
            ("codex", 0, 10_000, 8_000),
            ("copilot-cli", 0, 5_000, 8_000),  # cr > inp clamping
            ("", 0, 10_000, 8_000),            # auto-detect openai includes cache_read
            ("", 0, 5_000, 8_000),             # inp < cr -> does NOT include cache_read
            ("", 1_000, 10_000, 8_000),        # cw > 0 -> does NOT include cache_read
        ]:
            self._assert_pricing_parity(
                f"acct-{agent}-{cw}-{inp}-{cr}",
                model_name="gpt-5",
                agent=agent,
                input_tokens=inp,
                output_tokens=500,
                cache_read_tokens=cr,
                cache_write_tokens=cw,
            )

        # Overrides: flat, exact, regex, invalid regex skipped, above_200k, is_local
        override_cases = [
            ("flat", "any-model", {"in_rate": 3.5, "out_rate": 14.5, "tier": "flat-ov"}),
            ("exact", "MyModel-X", {"mymodel-x": {"in_rate": 7.0, "out_rate": 21.0, "tier": "exact"}}),
            ("regex-and-bad", "acme-v2", {"[invalid": {"in_rate": 1.0}, "acme-v\\d+": {"in_rate": 4.2, "out_rate": 8.4}}),
            ("local-ov", "claude-opus-4-6", {"claude-.*": {"is_local": True}}),
            ("above200k-ov", "my-long-ctx", {
                "my-long-.*": {
                    "tier": "long-ov",
                    "in_rate": 2.0,
                    "out_rate": 8.0,
                    "above_200k": {
                        "in_rate": 5.0,
                        "out_rate": 20.0,
                        "cache_read_rate": 0.5,
                        "cache_write_5m_rate": 5.0,
                        "cache_write_1h_rate": 5.0,
                    },
                }
            }),
        ]
        for label, model, ov in override_cases:
            self._assert_pricing_parity(
                f"ov-{label}",
                model_name=model,
                input_tokens=250_000,
                output_tokens=1_500,
                cache_read_tokens=10_000,
                assistant_turn_count=1,
                overrides=ov,
            )

        # Tie-to-even rounding edge cases (both cache_hit_ratio at 4dp and costs at 6dp)
        rounding_cases = [
            # cache_hit_ratio exact halves at 4dp: 1/20000 = 0.00005 -> 0.0, 3/20000 = 0.00015 -> 0.0002
            ("ratio-00005", "claude-haiku-4", 19_999, 0, 1, 0),
            ("ratio-00015", "claude-haiku-4", 19_997, 0, 3, 0),
            ("ratio-00025", "claude-haiku-4", 19_995, 0, 5, 0),
            ("ratio-00035", "claude-haiku-4", 19_993, 0, 7, 0),
            # 6dp cost halves: gpt-5-mini in_rate=0.25 -> 2 tokens = 0.0000005, 6 tokens = 0.0000015
            ("cost-half-even-0", "gpt-5-mini", 2, 0, 0, 0),
            ("cost-half-odd-1", "gpt-5-mini", 6, 0, 0, 0),
            ("cost-half-even-2", "gpt-5-mini", 10, 0, 0, 0),
            ("cost-half-odd-3", "gpt-5-mini", 14, 0, 0, 0),
            # claude-opus-4.5 cache_write_5m_rate=6.25 -> 1 token = 0.00000625, 2 tokens = 0.0000125
            ("cost-cw5m-1", "claude-opus-4-6", 0, 0, 0, 1),
            ("cost-cw5m-2", "claude-opus-4-6", 0, 0, 0, 2),
            ("cost-cw5m-3", "claude-opus-4-6", 1, 1, 1, 3),
            # gpt-5 in_rate=1.75, cache_read=0.175
            ("cost-gpt5-odd", "gpt-5", 3, 1, 7, 0),
            ("cost-deepseek", "deepseek-v3", 17, 29, 31, 0),
        ]
        for label, model, inp, outp, cr, cw in rounding_cases:
            self._assert_pricing_parity(
                f"round-{label}",
                model_name=model,
                agent="claude-code",
                input_tokens=inp,
                output_tokens=outp,
                cache_read_tokens=cr,
                cache_write_tokens=cw,
            )

        # Deterministic fuzz sweep of 150 token/rate combinations for IEEE-754 decimal rounding parity
        fuzz_models = ["claude-opus-4-6", "claude-sonnet-4-6", "gpt-5", "gpt-5-mini", "deepseek-v3", "mystery-frontier"]
        for step in range(150):
            model = fuzz_models[step % len(fuzz_models)]
            self._assert_pricing_parity(
                f"round-fuzz-{step}",
                model_name=model,
                agent="claude-code" if step % 2 == 0 else "codex",
                input_tokens=step * 137 + 1,
                output_tokens=step * 53 + 3,
                cache_read_tokens=step * 211,
                cache_write_tokens=(step * 17) if step % 3 == 0 else 0,
                assistant_turn_count=(step % 5) + 1,
            )

    def test_media_png_jpeg_webp_gif_and_malformed_parity(self) -> None:
        # PNG with all 5 droppable metadata chunks + preserved chunks + trailing bytes after IEND
        png_full = (
            b"\x89PNG\r\n\x1a\n"
            + _make_png_chunk(b"IHDR", b"\x00" * 13)
            + _make_png_chunk(b"tEXt", b"Author\x00AliceSecret")
            + _make_png_chunk(b"zTXt", b"Comment\x00\x00compressed")
            + _make_png_chunk(b"iTXt", b"XML\x00\x00\x00\x00\x00secret")
            + _make_png_chunk(b"eXIf", b"MM\x00*\x00\x00\x00\x08")
            + _make_png_chunk(b"tIME", b"\x07\xea\x0c\x18\x0f\x00\x00")
            + _make_png_chunk(b"IDAT", b"\x78\x9c\x63\x00\x00\x00\x02\x00\x01")
            + _make_png_chunk(b"IEND", b"")
            + b"TRAILING_GARBAGE"
        )
        # Malformed truncated PNG chunk
        png_truncated = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 999) + b"tEXtshort"
        # PNG with u32::MAX length (tests overflow guard)
        png_overflow = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 0xFFFFFFFF) + b"IHDR" + b"\x00" * 8

        # JPEG with APP0 (keep), APP1..APP15 (drop), COM (drop), DQT (keep), RST0 (keep), SOS (keep)
        jpeg_parts = [
            b"\xff\xd8",
            _make_jpeg_seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"),
            _make_jpeg_seg(0xDB, b"\x00" + b"\x10" * 8),
        ]
        for app_marker in range(0xE1, 0xF0):
            jpeg_parts.append(_make_jpeg_seg(app_marker, f"APP_{app_marker:02x}_SECRET".encode()))
        jpeg_parts.append(_make_jpeg_seg(0xFE, b"JPEG_COMMENT_SECRET"))
        jpeg_parts.append(b"\xff\xd0")  # standalone RST0
        jpeg_parts.append(b"\xff\x01")  # standalone TEM
        jpeg_parts.append(b"\xff\xda\x00\x04\x11\x22SCAN_PAYLOAD\xff\xd9")
        jpeg_full = b"".join(jpeg_parts)

        # Malformed JPEGs
        jpeg_bad_marker = b"\xff\xd8\x00\x00notamarker\xff\xd9"
        jpeg_short_len = b"\xff\xd8\xff\xe1\x00\x01"  # seg_len < 2
        jpeg_trunc_seg = b"\xff\xd8\xff\xe1\x00\x50short"
        jpeg_eoi_only = b"\xff\xd8\xff\xd9"

        # WebP & GIF
        webp_blob = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        gif87 = b"GIF87a\x01\x00\x01\x00\x00\x00\x00;"
        gif89 = b"GIF89a\x01\x00\x01\x00\x00\x00\x00;"

        # Non-image magic bytes
        invalid_blobs = [
            b"",
            b"short",
            b"12345678901",  # 11 bytes (<12)
            b"%PDF-1.7\n1 0 obj\n",
            b"<html><body>not an image</body></html>",
            b"<svg xmlns='http://www.w3.org/2000/svg'/>",
            b"RIFF\x18\x00\x00\x00AVI LIST\x00\x00\x00\x00",
            b"\x00" * 32,
        ]

        valid_cases = [
            ("png_full", png_full, "image/png"),
            ("png_truncated", png_truncated, "image/png"),
            ("png_overflow", png_overflow, "image/png"),
            ("jpeg_full", jpeg_full, "image/jpeg"),
            ("jpeg_bad_marker", jpeg_bad_marker, "image/jpeg"),
            ("jpeg_short_len", jpeg_short_len, "image/jpeg"),
            ("jpeg_trunc_seg", jpeg_trunc_seg, "image/jpeg"),
            ("jpeg_eoi_only", jpeg_eoi_only, "image/jpeg"),
            ("webp", webp_blob, "image/webp"),
            ("gif87", gif87, "image/gif"),
            ("gif89", gif89, "image/gif"),
        ]

        for label, blob, expected_mime in valid_cases:
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "off"}):
                py_mime = detect_image_mime(blob)
                py_stripped = strip_image_metadata(blob, expected_mime)
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "on"}):
                rs_mime = detect_image_mime(blob)
                rs_stripped = strip_image_metadata(blob, expected_mime)
            self.assertEqual(rs_mime, py_mime, f"detect_image_mime mismatch on {label}")
            self.assertEqual(rs_stripped, py_stripped, f"strip_image_metadata mismatch on {label}")

        # Verify dropped chunks are actually absent & preserved chunks kept
        with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "on"}):
            s_png = strip_image_metadata(png_full, "image/png")
            for dropped in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME", b"AliceSecret", b"TRAILING_GARBAGE"):
                self.assertNotIn(dropped, s_png)
            for kept in (b"IHDR", b"IDAT", b"IEND"):
                self.assertIn(kept, s_png)
            self.assertEqual(strip_image_metadata(png_truncated, "image/png"), png_truncated)
            self.assertEqual(strip_image_metadata(png_overflow, "image/png"), png_overflow)

            s_jpg = strip_image_metadata(jpeg_full, "image/jpeg")
            self.assertIn(b"JFIF", s_jpg)
            self.assertIn(b"SCAN_PAYLOAD", s_jpg)
            self.assertNotIn(b"JPEG_COMMENT_SECRET", s_jpg)
            self.assertNotIn(b"APP_e1_SECRET", s_jpg)
            self.assertNotIn(b"APP_ef_SECRET", s_jpg)

        for idx, bad in enumerate(invalid_blobs):
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "off"}):
                py_m = detect_image_mime(bad)
            with mock.patch.dict(os.environ, {"ATC_RUST_MEDIA": "on"}):
                rs_m = detect_image_mime(bad)
            self.assertIsNone(py_m, f"Python accepted invalid blob #{idx}")
            self.assertIsNone(rs_m, f"Rust accepted invalid blob #{idx}")


@unittest.skipUnless(rust_bridge.rust_available(), "src/_atc_rust.so not built")
class ShadowModeAndConcurrencyTests(unittest.TestCase):
    """Verify shadow mode emits ZERO warning logs and multi-threaded calls are thread-safe."""

    def test_shadow_mode_emits_zero_warnings(self) -> None:
        handler = _ListLogHandler()
        rust_bridge.log.addHandler(handler)
        try:
            with mock.patch.dict(
                os.environ,
                {
                    "ATC_RUST_MODE": "shadow",
                    "LOCAL_NER_PII_ENABLED": "false",
                },
                clear=False,
            ):
                for k in ("ATC_RUST_PRIVACY", "ATC_RUST_TECH_TAGS", "ATC_RUST_PRICING", "ATC_RUST_MEDIA"):
                    os.environ.pop(k, None)

                msgs = [
                    {
                        "role": "user",
                        "content": "Fix /Users/alice/src/acme/lib.rs for alice@corp.io using sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
                    },
                    {
                        "role": "assistant",
                        "content": "Editing lib.rs and checking .env.",
                        "reasoning_content": "Path /Users/alice/src/acme/.env",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "type": "function",
                                "function": {
                                    "name": "Edit",
                                    "arguments": json.dumps({"file_path": "/Users/alice/src/acme/src/lib.rs", "old_str": "a", "new_str": "b"}),
                                },
                            },
                            {
                                "id": "tc2",
                                "type": "function",
                                "function": {
                                    "name": "Read",
                                    "arguments": json.dumps({"file_path": "/Users/alice/src/acme/.env"}),
                                },
                            },
                        ],
                    },
                    {"role": "tool", "tool_call_id": "tc2", "content": "SECRET=topsecret999999"},
                ]

                fw = SessionPrivacyFirewall(
                    session_id="shadow-sess",
                    cwd="/Users/alice/src/acme",
                    host_home="/Users/alice",
                    host_user="alice",
                    salt="shadow-salt",
                    ner_scanner=None,
                )
                cleaned = fw.scrub_messages(msgs)
                # Verify persistent state across multiple calls on the same SessionPrivacyFirewall
                cleaned2 = fw.scrub_messages([{"role": "user", "content": "Follow-up from bob@corp.io and alice@corp.io at 192.168.1.9"}])
                title_clean = fw.scrub_text("Investigate carol@corp.io in /Users/alice/src/acme")
                self.assertIn("dev2@example.com", cleaned2[0]["content"])
                self.assertIn("dev1@example.com", cleaned2[0]["content"])
                self.assertIn("dev3@example.com", title_clean)
                leaks = verify_zero_leaks(json.dumps(cleaned + cleaned2) + title_clean, host_user="alice")
                self.assertEqual(leaks, [])

                tags = detect_tech_tags(msgs, project="acme", title="Fix rust lib", cwd="/Users/alice/src/acme")
                self.assertIn("rust", tags)

                est = estimate_session_cost(
                    "claude-opus-4-6",
                    agent="claude-code",
                    input_tokens=15_000,
                    output_tokens=3_000,
                    cache_read_tokens=120_000,
                    cache_write_tokens=10_000,
                    assistant_turn_count=4,
                    usage_breakdown={"cache_creation_1h_tokens": 2_500},
                )
                self.assertEqual(est["pricing_tier"], "claude-opus-4.5")

            warnings = [r.getMessage() for r in handler.records]
            self.assertEqual(warnings, [], f"Shadow mode emitted unexpected warnings: {warnings}")
        finally:
            rust_bridge.log.removeHandler(handler)

    def test_multithreaded_rust_concurrency_and_determinism(self) -> None:
        # Compute pure-Python golden outputs first for 8 distinct sessions
        work_items = []
        for i in range(8):
            sid = f"mt-sess-{i}"
            msgs = [
                {
                    "role": "user",
                    "content": (
                        f"Session {i}: user{i}@corp.io IP 192.168.{i}.10 "
                        f"token sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ{i:06d} "
                        f"card 4532-0151-1283-0366 /Users/alice/src/proj{i}/main.rs"
                    ),
                },
                {
                    "role": "assistant",
                    "content": f"Editing src/mod_{i}.rs with cargo test",
                    "tool_calls": [
                        {
                            "id": f"c_{i}",
                            "type": "function",
                            "function": {
                                "name": "Edit",
                                "arguments": json.dumps({"file_path": f"/Users/alice/src/proj{i}/src/mod_{i}.rs"}),
                            },
                        }
                    ],
                },
            ]
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "off", "LOCAL_NER_PII_ENABLED": "false"}):
                fw = SessionPrivacyFirewall(
                    session_id=sid,
                    cwd=f"/Users/alice/src/proj{i}",
                    host_home="/Users/alice",
                    host_user="alice",
                    salt="mt-salt",
                    ner_scanner=None,
                )
                py_msgs = fw.scrub_messages(msgs)
                py_audit = fw.audit.to_dict()
                py_tags = detect_tech_tags(msgs, project=f"proj{i}", cwd=f"/Users/alice/src/proj{i}")
            work_items.append((sid, msgs, py_msgs, py_audit, py_tags))

        def _worker(idx: int) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any], List[str]]:
            sid, msgs, _, _, _ = work_items[idx % len(work_items)]
            fw = SessionPrivacyFirewall(
                session_id=sid,
                cwd=f"/Users/alice/src/proj{idx % len(work_items)}",
                host_home="/Users/alice",
                host_user="alice",
                salt="mt-salt",
                ner_scanner=None,
            )
            rs_msgs = fw.scrub_messages(msgs)
            rs_audit = fw.audit.to_dict()
            rs_tags = detect_tech_tags(msgs, project=f"proj{idx % len(work_items)}", cwd=f"/Users/alice/src/proj{idx % len(work_items)}")
            return idx % len(work_items), rs_msgs, rs_audit, rs_tags

        with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "on", "LOCAL_NER_PII_ENABLED": "false"}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_worker, range(64)))

        for slot, rs_msgs, rs_audit, rs_tags in results:
            _, _, py_msgs, py_audit, py_tags = work_items[slot]
            self.assertEqual(rs_msgs, py_msgs, f"Concurrent privacy mismatch on slot {slot}")
            self.assertEqual(rs_audit, py_audit, f"Concurrent audit mismatch on slot {slot}")
            self.assertEqual(rs_tags, py_tags, f"Concurrent tech_tags mismatch on slot {slot}")

    def test_spaced_exam_iban_and_tab_uk_ni_parity(self) -> None:
        """Regression test for real-corpus parity diff: spaced `GB00 EXAM 0000 ...` vs compact surrogate,
        plus tab-separated A-F prefixed UK NI numbers."""
        samples = [
            'assert!(!is_valid_iban_mod97("GB00 EXAM 0000 0000 0000 00"));',
            "Already scrubbed surrogate GB00EXAM00000000000000 stays untouched.",
            "Spaced compact-shaped DE00 EXAM 0000 0000 0000 00 and real GB82 WEST 1234 5698 7654 32.",
            "Tab-separated UK NI: AB\t12\t34\t56\tA vs hex-like AB123456A.",
        ]
        for idx, text in enumerate(samples):
            sid = f"reg-iban-ni-{idx}"
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "off", "LOCAL_NER_PII_ENABLED": "false"}):
                fw_py = SessionPrivacyFirewall(session_id=sid, host_home="/Users/alice", host_user="alice", salt="s", ner_scanner=None)
                out_py_1 = fw_py.scrub_text(text)
                out_py_2 = fw_py.scrub_text(out_py_1)
                aud_py = fw_py.audit.to_dict()
            with mock.patch.dict(os.environ, {"ATC_RUST_MODE": "on", "LOCAL_NER_PII_ENABLED": "false"}):
                fw_rs = SessionPrivacyFirewall(session_id=sid, host_home="/Users/alice", host_user="alice", salt="s", ner_scanner=None)
                out_rs_1 = fw_rs.scrub_text(text)
                out_rs_2 = fw_rs.scrub_text(out_rs_1)
                aud_rs = fw_rs.audit.to_dict()
            self.assertEqual(out_rs_1, out_py_1, f"Pass 1 mismatch on sample {idx}")
            self.assertEqual(out_rs_2, out_py_2, f"Pass 2 idempotency mismatch on sample {idx}")
            self.assertEqual(aud_rs, aud_py, f"Audit mismatch on sample {idx}")


if __name__ == "__main__":
    unittest.main()
