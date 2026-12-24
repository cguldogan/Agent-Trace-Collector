#!/usr/bin/env python3
"""Differential parity & speedup benchmark: Python vs Rust (`atc-core` via PyO3).

Strictly read-only — never modifies PostgreSQL or any trace files.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import rust_bridge
from src.db import detect_tech_tags
from src.media import strip_image_metadata
from src.pricing import estimate_session_cost
from src.privacy import SessionPrivacyFirewall, verify_zero_leaks


def build_synthetic_mega_session(turns: int = 300) -> list[dict]:
    msgs: list[dict] = []
    for i in range(turns):
        msgs.append({
            "role": "user",
            "content": (
                f"Turn {i}: Check /Users/alice/src/myrepo/src/mod_{i}.rs and Cargo.toml. "
                f"Contact dev{i % 5}@company.org at 192.168.1.{(i % 200) + 10} "
                f"with key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ{i:06d} and "
                f"postgres://admin:SecretPass{i}@db.internal:5432/app. "
                "Do not touch Swift or Java files.\n" + ("fn helper() -> usize { 42 }\n" * 12)
            ),
        })
        msgs.append({
            "role": "assistant",
            "content": (
                f"Inspecting mod_{i}.rs (uuid 123e4567-e89b-12d3-a456-426614174000).\n"
                "```rust\npub fn run(x: usize) -> usize { x + 1 }\n```\n"
                + ("// verifying ownership and lifetimes across crate boundaries\n" * 10)
            ),
            "tool_calls": [
                {
                    "id": f"tc_{i}",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps({
                            "file_path": f"/Users/alice/src/myrepo/src/mod_{i}.rs",
                            "content": f"pub const N: usize = {i}; // 192.168.1.50",
                        }),
                    },
                }
            ],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": f"tc_{i}",
            "content": f"Edited /Users/alice/src/myrepo/src/mod_{i}.rs successfully.\n" + ("ok line\n" * 10),
        })
    return msgs


def bench(label: str, fn_py, fn_rs, iters: int = 5) -> None:
    # Warmup
    out_py = fn_py()
    out_rs = fn_rs()
    t0 = time.perf_counter()
    for _ in range(iters):
        out_py = fn_py()
    py_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        out_rs = fn_rs()
    rs_ms = (time.perf_counter() - t0) * 1000.0 / iters

    speedup = py_ms / rs_ms if rs_ms > 0 else float("inf")
    parity = "EXACT" if out_py == out_rs else "DIFF!"
    print(f"{label:34s} | Py: {py_ms:8.2f} ms | Rust: {rs_ms:7.2f} ms | {speedup:6.2f}x | Parity: {parity}")


def main() -> int:
    if not rust_bridge.rust_available():
        print("ERROR: src/_atc_rust.so is not built. Run ./scripts/build_rust_bridge.sh first.", file=sys.stderr)
        return 1

    mod = rust_bridge.get_native_module()
    msgs = build_synthetic_mega_session(300)
    msgs_json = json.dumps(msgs, ensure_ascii=False)
    print(f"Benchmark payload: {len(msgs)} messages, {len(msgs_json) / 1024:.1f} KiB JSON\n")

    # 1. Privacy Firewall (scrub_messages)
    def py_priv():
        os.environ["ATC_RUST_PRIVACY"] = "off"
        fw = SessionPrivacyFirewall("bench-1", cwd="/Users/alice/src/myrepo", host_home="/Users/alice", host_user="alice", salt="bench")
        fw.scrub_messages(msgs)
        return fw.audit.to_dict()

    def rs_priv():
        os.environ["ATC_RUST_PRIVACY"] = "on"
        fw = SessionPrivacyFirewall("bench-1", cwd="/Users/alice/src/myrepo", host_home="/Users/alice", host_user="alice", salt="bench")
        fw.scrub_messages(msgs)
        return fw.audit.to_dict()

    def rs_priv_direct():
        rfw = mod.RustPrivacyFirewall("bench-1", "/Users/alice/src/myrepo", [], "/Users/alice", "alice", "bench")
        _, audit_j = rfw.scrub_messages_json(msgs_json)
        return json.loads(audit_j)

    bench("Privacy scrub (via Py bridge)", py_priv, rs_priv, iters=5)
    bench("Privacy scrub (pre-serialized)", py_priv, rs_priv_direct, iters=5)

    # 2. Zero-leak verifier
    clean_json = msgs_json.replace("/Users/alice", "/workspace/project").replace("sk-proj-", "sk-test-0000")
    bench(
        "verify_zero_leaks (~900 KiB)",
        lambda: (os.environ.__setitem__("ATC_RUST_PRIVACY", "off"), verify_zero_leaks(clean_json, "alice"))[1],
        lambda: (os.environ.__setitem__("ATC_RUST_PRIVACY", "on"), verify_zero_leaks(clean_json, "alice"))[1],
        iters=10,
    )

    # 3. Tech-tag detector
    bench(
        "detect_tech_tags (via Py bridge)",
        lambda: (os.environ.__setitem__("ATC_RUST_TECH_TAGS", "off"), detect_tech_tags(msgs, project="myrepo", title="Fix Rust", cwd="/workspace/project"))[1],
        lambda: (os.environ.__setitem__("ATC_RUST_TECH_TAGS", "on"), detect_tech_tags(msgs, project="myrepo", title="Fix Rust", cwd="/workspace/project"))[1],
        iters=5,
    )
    bench(
        "detect_tech_tags (pre-serialized)",
        lambda: (os.environ.__setitem__("ATC_RUST_TECH_TAGS", "off"), detect_tech_tags(msgs, project="myrepo", title="Fix Rust", cwd="/workspace/project"))[1],
        lambda: list(mod.detect_tech_tags_json(msgs_json, "myrepo", "Fix Rust", "/workspace/project", "")),
        iters=5,
    )

    # 4. Pricing (1000 calls)
    def py_price():
        os.environ["ATC_RUST_PRICING"] = "off"
        return [estimate_session_cost("claude-opus-4-6", agent="claude-code", input_tokens=10_000, output_tokens=2_000, cache_read_tokens=100_000, cache_write_tokens=15_000) for _ in range(500)]

    def rs_price():
        os.environ["ATC_RUST_PRICING"] = "on"
        return [estimate_session_cost("claude-opus-4-6", agent="claude-code", input_tokens=10_000, output_tokens=2_000, cache_read_tokens=100_000, cache_write_tokens=15_000) for _ in range(500)]

    bench("estimate_session_cost (500x)", py_price, rs_price, iters=3)

    # 5. Media EXIF stripping (1 MiB synthetic PNG)
    import struct
    big_png = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13) + b"IHDR" + b"\x00" * 13 + b"\x00\x00\x00\x00"
        + struct.pack(">I", 4096) + b"tEXt" + b"Secret" * 682 + b"xx" + b"\x00\x00\x00\x00"
        + struct.pack(">I", 1_000_000) + b"IDAT" + b"\x42" * 1_000_000 + b"\x00\x00\x00\x00"
        + struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    )
    bench(
        "strip_image_metadata (1 MB PNG)",
        lambda: (os.environ.__setitem__("ATC_RUST_MEDIA", "off"), strip_image_metadata(big_png, "image/png"))[1],
        lambda: (os.environ.__setitem__("ATC_RUST_MEDIA", "on"), strip_image_metadata(big_png, "image/png"))[1],
        iters=20,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
