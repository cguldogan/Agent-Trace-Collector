"""Unit tests for Phase 5: Multimodal media sidecar (EXIF stripping, content-addressed storage,
NeMo RL Energon multimodal export) and optional Local NER PII plugin for Heuristic-Only Mode."""

from __future__ import annotations

import base64
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from src.media import (
    build_nemo_energon_record,
    detect_image_mime,
    extract_media_from_messages,
    strip_image_metadata,
)
from src.privacy import SessionPrivacyFirewall
from src.privacy_ner import LocalNerPiiScanner, is_safe_code_or_surrogate_span
from src.sft_pipeline import export_sft_dataset


def _make_png_with_text_chunk(secret_comment: bytes = b"Author\x00John RealName") -> bytes:
    """Build a valid 1x1 PNG containing a `tEXt` metadata chunk to verify EXIF/text stripping."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    text = _chunk(b"tEXt", secret_comment)
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
    iend = _chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + ihdr + text + idat + iend


def _make_jpeg_with_exif(exif_payload: bytes = b"Exif\x00\x00GPS:51.5074N") -> bytes:
    """Build a minimal JPEG with an APP1 EXIF segment to verify EXIF removal."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    app1 = b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload
    sos = b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\x11\x22\xff\xd9"
    return b"\xff\xd8" + app0 + app1 + sos


class Phase5MediaAndNerTests(unittest.TestCase):
    def test_png_and_jpeg_metadata_stripping_and_sidecar_energon_export(self):
        png_raw = _make_png_with_text_chunk(b"Author\x00Secret Person")
        self.assertEqual(detect_image_mime(png_raw), "image/png")
        cleaned_png = strip_image_metadata(png_raw, "image/png")
        self.assertNotIn(b"Secret Person", cleaned_png)
        self.assertEqual(detect_image_mime(cleaned_png), "image/png")
        self.assertIn(b"IDAT", cleaned_png)

        jpg_raw = _make_jpeg_with_exif(b"Exif\x00\x00GPS:51.5074N")
        self.assertEqual(detect_image_mime(jpg_raw), "image/jpeg")
        cleaned_jpg = strip_image_metadata(jpg_raw, "image/jpeg")
        self.assertNotIn(b"GPS:51.5074N", cleaned_jpg)
        self.assertIn(b"JFIF", cleaned_jpg)

        b64_png = base64.b64encode(png_raw).decode("ascii")
        msgs = [
            {"role": "user", "content": f"Look at this screenshot:\ndata:image/png;base64,{b64_png}\nFix the navbar."},
            {"role": "assistant", "content": "Updated navbar padding in src/Nav.tsx and verified."},
        ]

        with tempfile.TemporaryDirectory() as td:
            media_root = Path(td) / "_media"
            out_dir = Path(td) / "energon_out"
            updated_msgs, manifest = extract_media_from_messages(msgs, media_root=media_root)
            self.assertEqual(len(manifest), 1)
            self.assertIn("[MEDIA_REF:", updated_msgs[0]["content"])
            self.assertNotIn("base64,", updated_msgs[0]["content"])
            stored_blob = media_root / manifest[0]["media_ref"]
            self.assertTrue(stored_blob.is_file())
            self.assertNotIn(b"Secret Person", stored_blob.read_bytes())

            row = {
                "id": "claude-code:vlm-1",
                "agent": "claude-code",
                "raw_session_id": "vlm-1",
                "project": "web-ui",
                "cwd": "/workspace/web-ui",
                "primary_model": "claude-opus-4-6",
                "is_subagent": False,
                "has_verification": True,
                "outcome": "success",
                "effective_score": 5,
                "heuristic_score": 5,
                "messages": updated_msgs,
                "tool_definitions": [],
                "metadata": {"media_manifest": manifest},
            }
            rep = export_sft_dataset(
                [row],
                output_dir=out_dir,
                dataset_format="nemo_energon",
                valid_ratio=0.0,
                include_media=True,
                media_root=media_root,
            )
            self.assertEqual(rep["emitted_total"], 1)
            rec = json.loads((out_dir / "train.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(rec["media"]), 1)
            copied_img = out_dir / rec["media"][0]["member"]
            self.assertTrue(copied_img.is_file())
            user_msg = next(m for m in rec["messages"] if m["role"] == "user")
            self.assertIsInstance(user_msg["content"], list)
            self.assertTrue(any(p.get("type") == "image" and p.get("media_index") == 0 for p in user_msg["content"]))

    def test_local_ner_pii_scanner_code_allowlist_and_firewall_integration(self):
        # Code identifiers and OSS names must never be redacted by NER
        self.assertTrue(is_safe_code_or_surrogate_span("my_snake_var"))
        self.assertTrue(is_safe_code_or_surrogate_span("SessionPrivacyFirewall"))
        self.assertTrue(is_safe_code_or_surrogate_span("PyTorch"))
        self.assertFalse(is_safe_code_or_surrogate_span("Elena Vance"))
        self.assertFalse(is_safe_code_or_surrogate_span("Meridian Holdings"))

        def _fake_gliner(text: str):
            found = []
            for span, lbl in (
                ("Elena Vance", "person"),
                ("Meridian Holdings", "organization"),
                ("SessionPrivacyFirewall", "organization"),  # should be ignored by code allowlist!
            ):
                if span in text:
                    found.append({"text": span, "label": lbl, "score": 0.92})
            return found

        scanner = LocalNerPiiScanner(custom_detector=_fake_gliner)
        fw = SessionPrivacyFirewall(session_id="ner-test-1", ner_scanner=scanner)
        scrubbed1 = fw.scrub_text("Client Elena Vance at Meridian Holdings reported a bug in SessionPrivacyFirewall.")
        scrubbed2 = fw.scrub_text("Follow-up from Elena Vance regarding Meridian Holdings.")

        # Real person & org replaced consistently across turns, while PascalCase class name stays untouched!
        self.assertNotIn("Elena Vance", scrubbed1)
        self.assertNotIn("Meridian Holdings", scrubbed1)
        self.assertIn("SessionPrivacyFirewall", scrubbed1)
        self.assertNotIn("Elena Vance", scrubbed2)
        self.assertGreaterEqual(fw.audit.counts["ner_person_name"], 2)
        self.assertGreaterEqual(fw.audit.counts["ner_org_name"], 2)
        # Same surrogate reused across turns
        surrogate_person = next(v for k, v in fw._ner_vault.items() if k.startswith("person_name:"))
        self.assertIn(surrogate_person, scrubbed1)
        self.assertIn(surrogate_person, scrubbed2)


if __name__ == "__main__":
    unittest.main()
