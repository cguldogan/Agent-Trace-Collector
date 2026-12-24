"""Opt-in Multimodal / Screenshot Sidecar Manager (`src/media.py`).

Disabled by default (`MEDIA_CAPTURE_ENABLED=false`) so existing text-only archives
and storage footprint remain 100% untouched.

When enabled:
- Extracts inline `data:image/...;base64,...` blocks from coding-agent traces
  (Playwright / browser / iOS Simulator / UI debugging).
- Validates image magic bytes (`png`, `jpeg`, `webp`, `gif`), strips EXIF/text
  metadata chunks using pure Python (zero Pillow dependency), and writes
  content-addressed blobs under `<EXPORTS_DIR>/_media/<sha[:2]>/<sha>.<ext>`.
- Replaces multi-MB base64 strings in PostgreSQL with compact `media_manifest`
  entries so Postgres TOAST stays lean while unlocking `NeMo RL` Energon,
  `NeMo Automodel` VLM, `labs-molt` VLM, and `ATIF-v1.7` image exports.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_MEDIA_BYTES_DEFAULT = 4 * 1024 * 1024  # 4 MiB per screenshot

DATA_IMAGE_URI_RE = re.compile(
    r"data:(image/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=]{24,})",
    re.IGNORECASE,
)
MEDIA_REF_TOKEN_RE = re.compile(r"\[MEDIA_REF:([a-f0-9]{12,64})\]")

_MIME_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}


def media_capture_enabled() -> bool:
    return str(os.environ.get("MEDIA_CAPTURE_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on")


def default_media_root() -> Path:
    exports_dir = Path(os.environ.get("EXPORTS_DIR", "/app/exports"))
    return exports_dir / "_media"


def detect_image_mime(raw: bytes) -> Optional[str]:
    """Validate image magic bytes strictly so arbitrary binaries are never stored as images."""
    from .rust_bridge import get_native_module, get_rust_mode

    if get_rust_mode("ATC_RUST_MEDIA") == "on":
        return get_native_module().detect_image_mime(raw)
    if len(raw) < 12:
        return None
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def strip_image_metadata(raw: bytes, mime: str) -> bytes:
    """Pure-Python EXIF/text metadata stripper for PNG and JPEG (zero external deps)."""
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    rust_mode = get_rust_mode("ATC_RUST_MEDIA")
    if rust_mode == "on":
        return bytes(get_native_module().strip_image_metadata(raw, mime))

    if mime == "image/png" and raw[:8] == b"\x89PNG\r\n\x1a\n":
        out = bytearray(raw[:8])
        pos = 8
        n = len(raw)
        drop_chunks = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
        while pos + 12 <= n:
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            ctype = raw[pos + 4 : pos + 8]
            chunk_end = pos + 12 + length
            if chunk_end > n:
                return raw  # malformed chunk; return unmodified
            if ctype not in drop_chunks:
                out.extend(raw[pos:chunk_end])
            pos = chunk_end
            if ctype == b"IEND":
                break
        return bytes(out)

    if mime == "image/jpeg" and raw[:2] == b"\xff\xd8":
        out = bytearray(b"\xff\xd8")
        pos = 2
        n = len(raw)
        while pos + 2 <= n:
            if raw[pos] != 0xFF:
                return raw
            marker = raw[pos + 1]
            # SOS (0xDA) starts entropy-coded scan data through EOI
            if marker == 0xDA:
                out.extend(raw[pos:])
                break
            if marker == 0xD9:  # EOI
                out.extend(raw[pos : pos + 2])
                break
            if marker == 0x01 or (0xD0 <= marker <= 0xD7):  # standalone RST/TEM markers
                out.extend(raw[pos : pos + 2])
                pos += 2
                continue
            if pos + 4 > n:
                return raw
            seg_len = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
            seg_end = pos + 2 + seg_len
            if seg_len < 2 or seg_end > n:
                return raw
            # Drop APP1..APP15 (EXIF, XMP, IPTC, ICC) and COM (0xFE); keep APP0 (JFIF) and all coding tables
            if not (0xE1 <= marker <= 0xEF or marker == 0xFE):
                out.extend(raw[pos:seg_end])
            pos = seg_end
        return bytes(out)

    return raw


def store_image_blob(
    raw: bytes,
    *,
    media_root: Optional[Path] = None,
    max_bytes: int = MAX_MEDIA_BYTES_DEFAULT,
) -> Optional[Dict[str, Any]]:
    """Validate, EXIF-strip, and content-address store an image blob. Returns manifest entry or None."""
    if not raw or len(raw) > max_bytes:
        return None
    mime = detect_image_mime(raw)
    if not mime:
        return None
    cleaned = strip_image_metadata(raw, mime)
    digest = hashlib.sha256(cleaned).hexdigest()
    ext = _MIME_TO_EXT.get(mime, "bin")
    rel_path = f"{digest[:2]}/{digest}.{ext}"
    root = media_root or default_media_root()
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        tmp = target.with_suffix(f".{ext}.tmp")
        tmp.write_bytes(cleaned)
        tmp.replace(target)
    return {
        "sha256": digest,
        "media_ref": rel_path,
        "media_type": mime,
        "size_bytes": len(cleaned),
    }


def extract_media_from_messages(
    messages: List[Dict[str, Any]],
    *,
    media_root: Optional[Path] = None,
    max_bytes: int = MAX_MEDIA_BYTES_DEFAULT,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan `messages` for inline `data:image/...;base64,...` URIs, store EXIF-stripped blobs
    in content-addressed sidecar storage, and replace URIs with `[MEDIA_REF:<sha[:16]>]` tokens.
    Returns `(updated_messages, media_manifest)`."""
    manifest: List[Dict[str, Any]] = []
    seen_sha: Dict[str, Dict[str, Any]] = {}
    out_msgs: List[Dict[str, Any]] = []

    def _repl_uri(match: re.Match[str]) -> str:
        b64_payload = re.sub(r"\s+", "", match.group(2))
        try:
            raw = base64.b64decode(b64_payload, validate=False)
        except Exception:
            return "[DATA_URI_OMITTED]"
        entry = store_image_blob(raw, media_root=media_root, max_bytes=max_bytes)
        if entry is None:
            return "[DATA_URI_OMITTED]"
        sha = entry["sha256"]
        if sha not in seen_sha:
            seen_sha[sha] = entry
            manifest.append(entry)
        return f"[MEDIA_REF:{sha[:16]}]"

    for m in messages:
        mc = dict(m)
        content = mc.get("content")
        if isinstance(content, str) and "data:image/" in content.lower():
            mc["content"] = DATA_IMAGE_URI_RE.sub(_repl_uri, content)
        out_msgs.append(mc)

    return out_msgs, manifest


def build_nemo_energon_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    *,
    output_dir: Optional[Path] = None,
    media_root: Optional[Path] = None,
    include_media: bool = False,
) -> Dict[str, Any]:
    """Build a `NeMo RL` Energon multimodal SFT record (`RL/docs/guides/sft.md#energon-multimodal-datasets`):
    `{"messages": [...], "media": [{"type": "image", "member": "media/<sha>.png"}], "tools": ...}`.

    When `include_media=True` and `media_manifest` references exist on disk under `media_root`,
    copies each referenced image into `<output_dir>/media/` and converts `[MEDIA_REF:<prefix>]`
    into structured `[{"type": "image", "media_index": idx}, {"type": "text", "text": ...}]` parts."""
    msgs = list(sft_rec.get("messages") or [])
    row_meta = session_row.get("metadata") if isinstance(session_row.get("metadata"), dict) else {}
    manifest = row_meta.get("media_manifest") if isinstance(row_meta.get("media_manifest"), list) else []
    by_prefix: Dict[str, Dict[str, Any]] = {}
    for entry in manifest:
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
            by_prefix[entry["sha256"][:16]] = entry
            by_prefix[entry["sha256"]] = entry

    media_list: List[Dict[str, Any]] = []
    out_msgs: List[Dict[str, Any]] = []
    src_root = media_root or default_media_root()

    for m in msgs:
        mc = dict(m)
        content = mc.get("content")
        if include_media and isinstance(content, str) and "[MEDIA_REF:" in content and by_prefix:
            parts: List[Dict[str, Any]] = []
            last_end = 0
            for match in MEDIA_REF_TOKEN_RE.finditer(content):
                prefix = content[last_end : match.start()]
                if prefix.strip():
                    parts.append({"type": "text", "text": prefix})
                ref_key = match.group(1)
                entry = by_prefix.get(ref_key)
                if entry and entry.get("media_ref"):
                    m_idx = len(media_list)
                    fname = Path(entry["media_ref"]).name
                    member_rel = f"media/{fname}"
                    if output_dir is not None:
                        src_file = src_root / entry["media_ref"]
                        if src_file.is_file():
                            dst_file = output_dir / member_rel
                            dst_file.parent.mkdir(parents=True, exist_ok=True)
                            if not dst_file.is_file():
                                shutil.copy2(src_file, dst_file)
                    media_list.append({
                        "type": "image",
                        "member": member_rel,
                        "media_type": entry.get("media_type") or "image/png",
                    })
                    parts.append({"type": "image", "media_index": m_idx})
                last_end = match.end()
            tail = content[last_end:]
            if tail.strip():
                parts.append({"type": "text", "text": tail})
            if parts:
                mc["content"] = parts
        out_msgs.append(mc)

    return {
        "messages": out_msgs,
        "media": media_list,
        "tools": sft_rec.get("tools") or None,
        "metadata": {
            **(sft_rec.get("metadata") or {}),
            "dataset_format": "nemo_energon",
            "media_count": len(media_list),
        },
    }
