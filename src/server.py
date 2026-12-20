"""HTTP API & Single-File Dark-Mode Dashboard Server (`agent-trace-web`)."""

from __future__ import annotations

import gzip
import hmac
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .curation import DEFAULT_BASE_URL, JudgeClient
from .db import PostgresTraceStore
from .parsers import finalize_session
from .sft_pipeline import SUPPORTED_DATASET_FORMATS, export_sft_dataset, prepare_portable_record

log = logging.getLogger("trace_web")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8430"))
EXPORTS_DIR = Path(os.environ.get("EXPORTS_DIR", "/app/exports"))
CERTS_DIR = Path(os.environ.get("CERTS_DIR", "/app/certs"))
INGEST_TOKEN = os.environ.get("INGEST_TOKEN", "")
MAX_POST_BODY_BYTES = int(os.environ.get("MAX_POST_BODY_BYTES", str(64 * 1024 * 1024)))
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
CHANGELOG_PATH = os.path.join(APP_DIR, "changelog.json")
_REMOTE_CHANGELOG_LOCK = threading.Lock()
_REMOTE_CHANGELOG_CACHE: Dict[str, Any] = {"fetched_at": 0.0, "data": None}
_DASHBOARD_CACHE_LOCK = threading.Lock()
_DASHBOARD_CACHE: Dict[str, Any] = {"sig": None, "raw": b"", "gz": b""}


def _accepts_gzip(accept_encoding: Optional[str]) -> bool:
    if not accept_encoding:
        return False
    for part in accept_encoding.lower().split(","):
        tokens = [t.strip() for t in part.split(";")]
        if not tokens or tokens[0] != "gzip":
            continue
        q_val = 1.0
        for param in tokens[1:]:
            if param.startswith("q="):
                try:
                    q_val = float(param[2:].strip())
                except ValueError:
                    q_val = 1.0
        return q_val > 0.0
    return False


def _get_dashboard_html_cached(html_path: str) -> tuple[bytes, bytes]:
    st = os.stat(html_path)
    sig = (st.st_mtime_ns, st.st_size)
    with _DASHBOARD_CACHE_LOCK:
        if _DASHBOARD_CACHE["sig"] == sig:
            return _DASHBOARD_CACHE["raw"], _DASHBOARD_CACHE["gz"]
    with open(html_path, "rb") as fh:
        raw = fh.read()
    gz = gzip.compress(raw, compresslevel=5)
    with _DASHBOARD_CACHE_LOCK:
        _DASHBOARD_CACHE["sig"] = sig
        _DASHBOARD_CACHE["raw"] = raw
        _DASHBOARD_CACHE["gz"] = gz
    return raw, gz


def _resolve_remote_urls() -> tuple[str, str]:
    explicit = os.environ.get("CHANGELOG_REMOTE_URL", "").strip()
    owner = (os.environ.get("GITHUB_OWNER") or os.environ.get("HOST_USER") or "").strip()
    repo_name = (os.environ.get("GITHUB_REPO_NAME") or "Agent-Trace-Collector").strip()
    repo_url = f"https://github.com/{owner}/{repo_name}" if owner else ""
    if explicit:
        return explicit, repo_url
    if owner:
        return f"https://raw.githubusercontent.com/{owner}/{repo_name}/main/src/changelog.json", repo_url
    return "", ""


def parse_semver_tuple(ver: Any) -> tuple[int, int, int]:
    s = str(ver or "0.0.0").strip().lstrip("vV").split("-", 1)[0]
    parts = [int(p) if p.isdigit() else 0 for p in (s.split(".") + ["0", "0", "0"])[:3]]
    return (parts[0], parts[1], parts[2])


def _sanitize_changelog_doc(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or not isinstance(raw.get("version"), str):
        return None
    releases_out = []
    for rel in (raw.get("releases") or [])[:20]:
        if not isinstance(rel, dict) or not rel.get("version"):
            continue
        highlights_out = []
        for h in (rel.get("highlights") or [])[:12]:
            if isinstance(h, dict) and h.get("title"):
                highlights_out.append({
                    "tag": str(h.get("tag") or "New")[:24],
                    "title": str(h.get("title") or "")[:140],
                    "desc": str(h.get("desc") or "")[:420],
                })
        releases_out.append({
            "version": str(rel.get("version") or "")[:24],
            "date": str(rel.get("date") or "")[:24],
            "title": str(rel.get("title") or "")[:160],
            "highlights": highlights_out,
        })
    return {
        "version": str(raw["version"])[:24],
        "released_at": str(raw.get("released_at") or "")[:24],
        "repo_url": str(raw.get("repo_url") or "")[:200],
        "releases": releases_out,
    }


def load_local_changelog(path: str = CHANGELOG_PATH) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = _sanitize_changelog_doc(json.loads(fh.read()))
            if doc:
                return doc
    except Exception as exc:
        log.warning("Failed to read changelog from %s: %s", path, exc)
    return {"version": "1.0.0", "released_at": "", "repo_url": "", "releases": []}


def fetch_remote_changelog(force: bool = False, ttl_sec: int = 1800) -> Optional[Dict[str, Any]]:
    remote_url, _ = _resolve_remote_urls()
    if _parse_bool(os.environ.get("DISABLE_UPDATE_CHECK"), False) or not remote_url:
        return None
    now = time.monotonic()
    with _REMOTE_CHANGELOG_LOCK:
        if not force and _REMOTE_CHANGELOG_CACHE["fetched_at"] > 0 and (now - _REMOTE_CHANGELOG_CACHE["fetched_at"]) < ttl_sec:
            return _REMOTE_CHANGELOG_CACHE["data"]
    fetched_doc: Optional[Dict[str, Any]] = None
    try:
        req = urllib.request.Request(
            remote_url,
            headers={"User-Agent": "Agent-Trace-Collector-VersionCheck/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            raw_bytes = resp.read(131072)
        fetched_doc = _sanitize_changelog_doc(json.loads(raw_bytes.decode("utf-8")))
    except Exception:
        fetched_doc = None
    with _REMOTE_CHANGELOG_LOCK:
        _REMOTE_CHANGELOG_CACHE["fetched_at"] = now
        _REMOTE_CHANGELOG_CACHE["data"] = fetched_doc
    return fetched_doc


def build_version_payload(
    *,
    check_remote: bool = False,
    force_remote: bool = False,
    local_doc: Optional[Dict[str, Any]] = None,
    remote_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    loc = local_doc or load_local_changelog()
    cur_ver = loc.get("version") or "1.0.0"
    cur_tup = parse_semver_tuple(cur_ver)
    rem = remote_doc if remote_doc is not None else (fetch_remote_changelog(force=force_remote) if check_remote else None)

    latest_ver = cur_ver
    update_available = False
    upstream_releases = []
    if isinstance(rem, dict) and rem.get("version"):
        rem_ver = rem["version"]
        if parse_semver_tuple(rem_ver) > cur_tup:
            update_available = True
            latest_ver = rem_ver
            upstream_releases = [
                r for r in (rem.get("releases") or [])
                if parse_semver_tuple(r.get("version")) > cur_tup
            ]

    _, default_repo_url = _resolve_remote_urls()
    return {
        "version": cur_ver,
        "released_at": loc.get("released_at") or "",
        "repo_url": loc.get("repo_url") or default_repo_url,
        "releases": loc.get("releases") or [],
        "latest_version": latest_ver,
        "update_available": update_available,
        "upstream_releases": upstream_releases,
        "remote_checked": rem is not None,
        "upgrade_command": "git pull origin main && docker compose up -d --build",
    }


def ensure_ssl_context(certs_dir: Path) -> Optional[ssl.SSLContext]:
    """Load `tls.crt` + `tls.key` from `certs_dir` (auto-generating a fallback Local Root CA + SAN cert
    via `openssl` if absent) and return a TLS 1.2+ server `SSLContext`."""
    cert_path = certs_dir / "tls.crt"
    key_path = certs_dir / "tls.key"
    ca_path = certs_dir / "ca.crt"
    ca_key_path = certs_dir / "ca.key"

    if not (cert_path.is_file() and key_path.is_file()):
        openssl_bin = shutil.which("openssl")
        if openssl_bin:
            try:
                certs_dir.mkdir(parents=True, exist_ok=True)
                if not (ca_path.is_file() and ca_key_path.is_file()):
                    subprocess.run(
                        [openssl_bin, "genrsa", "-out", str(ca_key_path), "2048"],
                        check=True, capture_output=True, timeout=10,
                    )
                    subprocess.run(
                        [
                            openssl_bin, "req", "-x509", "-new", "-nodes",
                            "-key", str(ca_key_path), "-sha256", "-days", "3650",
                            "-subj", "/CN=Agent Trace Collector Local CA/O=Agent Trace Collector",
                            "-addext", "basicConstraints=critical,CA:TRUE",
                            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                            "-addext", "subjectKeyIdentifier=hash",
                            "-addext", "authorityKeyIdentifier=keyid:always,issuer",
                            "-out", str(ca_path),
                        ],
                        check=True, capture_output=True, timeout=10,
                    )
                csr_path = certs_dir / "tls.csr"
                ext_path = certs_dir / "tls.ext"
                ext_path.write_text(
                    "basicConstraints=CA:FALSE\n"
                    "subjectKeyIdentifier=hash\n"
                    "authorityKeyIdentifier=keyid,issuer\n"
                    "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:::1\n"
                    "extendedKeyUsage=serverAuth\n"
                    "keyUsage=digitalSignature,keyEncipherment\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [openssl_bin, "genrsa", "-out", str(key_path), "2048"],
                    check=True, capture_output=True, timeout=10,
                )
                subprocess.run(
                    [
                        openssl_bin, "req", "-new", "-key", str(key_path),
                        "-subj", "/CN=Agent Trace Collector/O=Agent Trace Collector",
                        "-out", str(csr_path),
                    ],
                    check=True, capture_output=True, timeout=10,
                )
                subprocess.run(
                    [
                        openssl_bin, "x509", "-req", "-in", str(csr_path),
                        "-CA", str(ca_path), "-CAkey", str(ca_key_path), "-CAcreateserial",
                        "-out", str(cert_path), "-days", "825", "-sha256", "-extfile", str(ext_path),
                    ],
                    check=True, capture_output=True, timeout=10,
                )
                for tmp_f in (csr_path, ext_path, certs_dir / "ca.srl"):
                    if tmp_f.exists():
                        tmp_f.unlink()
            except Exception as exc:
                log.warning("Auto-generation of fallback SSL cert failed: %s", exc)

    if not (cert_path.is_file() and key_path.is_file()):
        return None

    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        return ctx
    except Exception as exc:
        log.warning("Failed to load SSL context from %s: %s", certs_dir, exc)
        return None


class DualProtocolHTTPServer(ThreadingHTTPServer):
    """Serves BOTH native TLS/HTTPS and plain HTTP on the same port by peeking the first byte
    of each accepted TCP connection (0x16 = TLS ClientHello handshake)."""

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: Any,
        ssl_context: Optional[ssl.SSLContext] = None,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass)
        self.ssl_context = ssl_context

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        if self.ssl_context is not None:
            try:
                request.settimeout(5.0)
                first_byte = request.recv(1, socket.MSG_PEEK)
                request.settimeout(None)
                if first_byte == b"\x16":
                    request = self.ssl_context.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError):
                self.shutdown_request(request)
                return
        super().process_request_thread(request, client_address)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _to_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, default=_json_default, ensure_ascii=False).encode("utf-8")


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).lower() in ("1", "true", "yes", "on")


def _query_to_filters(qs: Dict[str, Any]) -> Dict[str, Any]:
    def first(k: str, default: Any = None) -> Any:
        v = qs.get(k)
        return v[0] if isinstance(v, list) and v else default

    filters: Dict[str, Any] = {}
    if first("agent"):
        filters["agent"] = first("agent")
    if first("model"):
        filters["model"] = first("model")
    if first("model_prefix"):
        filters["model_prefix"] = first("model_prefix")
    if first("min_score") not in (None, "", "all"):
        filters["min_score"] = int(first("min_score"))
    if first("max_score") not in (None, "", "all"):
        filters["max_score"] = int(first("max_score"))
    if first("outcome"):
        filters["outcome"] = first("outcome")
    raw_tts_vals = qs.get("task_types") or []
    if raw_tts_vals:
        tt_list = [t.strip() for v in raw_tts_vals for t in str(v).split(",") if t.strip() and t.strip() != "all"]
        if tt_list:
            filters["task_types"] = tt_list
    elif first("task_type"):
        raw_tt = str(first("task_type"))
        if "," in raw_tt:
            tt_list = [t.strip() for t in raw_tt.split(",") if t.strip() and t.strip() != "all"]
            if tt_list:
                filters["task_types"] = tt_list
        else:
            filters["task_type"] = raw_tt
    if first("tool"):
        filters["tool"] = first("tool")
    raw_stack_vals = qs.get("tech_tags") or []
    if raw_stack_vals:
        st_list = [s.strip().lower() for v in raw_stack_vals for s in str(v).split(",") if s.strip() and s.strip().lower() != "all"]
        if st_list:
            filters["tech_tags"] = st_list
    elif first("tech_stack"):
        raw_st = str(first("tech_stack")).strip()
        if raw_st and raw_st.lower() != "all":
            filters["tech_stack"] = raw_st
    if first("min_tool_calls") not in (None, ""):
        filters["min_tool_calls"] = int(first("min_tool_calls"))
    if first("q"):
        filters["q"] = first("q")
    filters["include_subagents"] = _parse_bool(first("include_subagents"), False)
    filters["only_rescued"] = _parse_bool(first("only_rescued"), False)
    filters["only_quarantined"] = _parse_bool(first("only_quarantined"), False)
    filters["exclude_quarantined"] = _parse_bool(first("exclude_quarantined"), False)
    filters["exclude_local_models"] = _parse_bool(first("exclude_local_models"), False)
    filters["exclude_non_coding"] = _parse_bool(first("exclude_non_coding"), False)
    filters["exclude_failed_outcomes"] = _parse_bool(first("exclude_failed_outcomes"), False)
    filters["exclude_doom_loops"] = _parse_bool(first("exclude_doom_loops"), False)
    filters["exclude_frustrated"] = _parse_bool(first("exclude_frustrated"), False)
    if first("signal") not in (None, "", "all"):
        filters["signal"] = str(first("signal")).strip()
    if first("min_tool_efficiency") not in (None, "", "all"):
        filters["min_tool_efficiency"] = str(first("min_tool_efficiency")).strip().lower()
    if first("has_thinking") in ("1", "true"):
        filters["has_thinking"] = True
    if first("has_verification") in ("1", "true"):
        filters["has_verification"] = True
    return filters


def create_handler(store: PostgresTraceStore):
    sync_lock = threading.Lock()
    sync_active_map: Dict[str, Dict[str, Any]] = {}

    def _merge_active_items(db_items: Any) -> list[Dict[str, Any]]:
        merged_by_id: Dict[str, Dict[str, Any]] = {}
        anon_items: list[Dict[str, Any]] = []
        for it in (db_items if isinstance(db_items, list) else []):
            if not isinstance(it, dict):
                continue
            sid_k = str(it.get("id") or "")
            if sid_k:
                merged_by_id[sid_k] = dict(it)
            else:
                anon_items.append(dict(it))
        with sync_lock:
            for sid_k, sit in sync_active_map.items():
                merged_by_id[sid_k] = dict(sit)
        return list(merged_by_id.values()) + anon_items

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, body: bytes, ctype: str = "application/json", extra_headers: Dict[str, str] | None = None) -> None:
            headers = dict(extra_headers) if extra_headers else {}
            has_content_encoding = any(k.lower() == "content-encoding" for k in headers)
            ctype_low = (ctype or "").lower()
            compressible = ctype_low.startswith(("application/json", "text/html", "text/plain"))
            if not has_content_encoding and compressible and len(body) >= 1024:
                if not any(k.lower() == "vary" for k in headers):
                    headers["Vary"] = "Accept-Encoding"
                if _accepts_gzip(self.headers.get("Accept-Encoding")):
                    body = gzip.compress(body, compresslevel=5)
                    headers["Content-Encoding"] = "gzip"
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for hk, hv in headers.items():
                self.send_header(hk, hv)
            self.end_headers()
            if not getattr(self, "_head_only", False):
                self.wfile.write(body)

        def _stream_file(
            self,
            fpath: Path,
            content_type: str,
            extra_headers: Optional[Dict[str, str]] = None,
            head_only: bool = False,
        ) -> None:
            headers = dict(extra_headers) if extra_headers else {}
            send_body = not (head_only or getattr(self, "_head_only", False))
            if not send_body:
                st = fpath.stat()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(st.st_size))
                self.send_header("Cache-Control", "no-store")
                for hk, hv in headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                return
            with fpath.open("rb") as fh:
                st = os.fstat(fh.fileno())
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(st.st_size))
                self.send_header("Cache-Control", "no-store")
                for hk, hv in headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                try:
                    shutil.copyfileobj(fh, self.wfile, length=262144)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _send_json(self, code: int, payload: Any) -> None:
            self._send(code, _to_json_bytes(payload), "application/json; charset=utf-8")

        def do_HEAD(self) -> None:
            self._head_only = True
            try:
                self.do_GET()
            finally:
                self._head_only = False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    html_path = os.path.join(APP_DIR, "dashboard.html")
                    raw_html, gz_html = _get_dashboard_html_cached(html_path)
                    if _accepts_gzip(self.headers.get("Accept-Encoding")):
                        self._send(
                            200,
                            gz_html,
                            "text/html; charset=utf-8",
                            {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
                        )
                    else:
                        self._send(
                            200,
                            raw_html,
                            "text/html; charset=utf-8",
                            {"Vary": "Accept-Encoding"},
                        )
                    return

                if path == "/healthz":
                    with store.connect() as conn:
                        conn.execute("SELECT 1").fetchone()
                    self._send(200, b"ok", "text/plain")
                    return

                if path == "/api/health/checks":
                    chk_fn = getattr(store, "get_corpus_health_checks", None)
                    payload = chk_fn() if callable(chk_fn) else {"status": "healthy", "checks": []}
                    self._send_json(200, payload)
                    return

                if path == "/api/version":
                    chk_rem = _parse_bool((qs.get("check_remote") or ["0"])[0], False)
                    frc_rem = _parse_bool((qs.get("force") or ["0"])[0], False)
                    ver_payload = build_version_payload(check_remote=chk_rem, force_remote=frc_rem)
                    get_seen_fn = getattr(store, "get_seen_version", None)
                    if callable(get_seen_fn):
                        try:
                            ver_payload.update(get_seen_fn())
                        except Exception:
                            pass
                    self._send_json(200, ver_payload)
                    return

                if path == "/api/ssl/status":
                    has_tls = getattr(self.server, "ssl_context", None) is not None
                    ca_file = CERTS_DIR / "ca.crt"
                    self._send_json(200, {
                        "https_available": has_tls,
                        "is_tls_request": isinstance(self.connection, ssl.SSLSocket),
                        "has_local_ca": ca_file.is_file(),
                    })
                    return

                if path == "/api/ssl/ca.crt":
                    ca_file = CERTS_DIR / "ca.crt"
                    if not ca_file.is_file():
                        self._send_json(404, {"error": "Local Root CA not present (using external/Tailscale cert)"})
                        return
                    self._send(
                        200,
                        ca_file.read_bytes(),
                        "application/x-x509-ca-cert",
                        {"Content-Disposition": 'attachment; filename="Agent-Trace-Collector-Root-CA.crt"'},
                    )
                    return

                if path == "/api/stats":
                    stats = store.get_dashboard_stats()
                    wq = dict(stats.get("worker_queue") or {})
                    wq["active_items"] = _merge_active_items(wq.get("active_items"))
                    stats["worker_queue"] = wq
                    for exp_item in stats.get("recent_exports") or []:
                        if isinstance(exp_item, dict):
                            out_d = str(exp_item.get("output_dir") or "").strip()
                            exp_item["files_on_disk"] = bool(out_d and (Path(out_d) / "train.jsonl").is_file())
                            exp_item["valid_on_disk"] = bool(out_d and (Path(out_d) / "valid.jsonl").is_file())
                    with sync_lock:
                        has_sync = bool(sync_active_map)
                    if has_sync and isinstance(stats.get("worker"), dict) and stats["worker"].get("mode") == "idle":
                        stats["worker"] = {**stats["worker"], "mode": "judging", "current_agent": "Sync Re-Judge"}
                    self._send_json(200, stats)
                    return

                if path == "/api/llm/config":
                    self._send_json(200, store.get_llm_config(mask_secret=True))
                    return

                if path == "/api/llm/models":
                    cfg = store.get_llm_config(mask_secret=False)
                    models = JudgeClient.from_config(cfg).list_models()
                    self._send_json(200, {"models": models, "active_model": cfg.get("model")})
                    return

                if path == "/api/sessions":
                    filters = _query_to_filters(qs)
                    limit = min(500, max(1, int((qs.get("limit") or ["100"])[0])))
                    offset = max(0, int((qs.get("offset") or ["0"])[0]))
                    payload = store.list_sessions(filters, limit=limit, offset=offset)
                    payload["active_items"] = _merge_active_items(payload.get("active_items"))
                    self._send_json(200, payload)
                    return

                if path.startswith("/api/sessions/"):
                    sid = unquote(path[len("/api/sessions/") :])
                    row = store.get_session(sid)
                    if not row:
                        self._send_json(404, {"error": "session not found"})
                        return
                    fam_fn = getattr(store, "get_session_family", None)
                    family = (
                        fam_fn(sid, row.get("parent_session_id"))
                        if callable(fam_fn)
                        else {"parent": None, "children": []}
                    )
                    view = (qs.get("view") or ["both"])[0].strip().lower()
                    if view == "archive":
                        self._send_json(200, {
                            "session": row,
                            "family": family,
                            "sft_preview": None,
                            "sft_validation_errors": [],
                        })
                        return
                    reasoning = (qs.get("reasoning") or ["inline"])[0]
                    tool_mode = (qs.get("tool_mode") or ["native"])[0]
                    if tool_mode not in ("native", "unified"):
                        tool_mode = "native"
                    if view == "sft":
                        sft_preview, sft_errors = prepare_portable_record(
                            row,
                            reasoning_mode=reasoning,
                            tool_mode=tool_mode,
                            fast_preview=True,
                        )
                        if sft_preview is not None:
                            lean_session = {**row, "messages": [], "tool_definitions": [], "messages_omitted": True}
                        else:
                            lean_session = row
                        self._send_json(200, {
                            "session": lean_session,
                            "family": family,
                            "sft_preview": sft_preview,
                            "sft_validation_errors": sft_errors,
                        })
                        return
                    sft_preview, sft_errors = prepare_portable_record(
                        row,
                        reasoning_mode=reasoning,
                        tool_mode=tool_mode,
                        fast_preview=False,
                    )
                    self._send_json(200, {
                        "session": row,
                        "family": family,
                        "sft_preview": sft_preview,
                        "sft_validation_errors": sft_errors,
                    })
                    return

                if path.startswith("/api/exports/") and path.endswith("/preview"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4 or not parts[2].isdigit():
                        self._send_json(400, {"error": "invalid export run id"})
                        return
                    run_id = int(parts[2])
                    which = (qs.get("file") or ["train"])[0].strip().lower()
                    if which not in ("train", "valid", "test"):
                        which = "train"
                    limit = min(20, max(1, int((qs.get("limit") or ["5"])[0])))
                    offset = max(0, int((qs.get("offset") or ["0"])[0]))
                    run = store.get_export_run(run_id)
                    if not run:
                        self._send_json(404, {"error": "export run not found"})
                        return
                    fname_map = {
                        "train": "train.jsonl",
                        "valid": "valid.jsonl",
                        "test": "test.jsonl",
                        "dataset_info": "dataset_info.json",
                        "report": "report.json",
                    }
                    out_dir_str = str(run.get("output_dir") or "").strip()
                    out_dir_path = Path(out_dir_str) if out_dir_str else None
                    files_status: Dict[str, Dict[str, Any]] = {}
                    for fkey, fname in fname_map.items():
                        fp = (out_dir_path / fname) if out_dir_path else None
                        exists = bool(fp and fp.is_file())
                        files_status[fkey] = {
                            "exists": exists,
                            "size_bytes": fp.stat().st_size if (exists and fp is not None) else 0,
                        }
                    records: list[Any] = []
                    target_fp = (out_dir_path / fname_map[which]) if out_dir_path else None
                    if target_fp and target_fp.is_file():
                        with target_fp.open("r", encoding="utf-8", errors="replace") as fh:
                            seen_idx = 0
                            for raw_line in fh:
                                raw_line = raw_line.strip()
                                if not raw_line:
                                    continue
                                if seen_idx < offset:
                                    seen_idx += 1
                                    continue
                                if len(records) >= limit:
                                    break
                                try:
                                    records.append(json.loads(raw_line))
                                except json.JSONDecodeError:
                                    records.append({"_raw": raw_line[:2000]})
                                seen_idx += 1
                    report_obj = run.get("report") if isinstance(run.get("report"), dict) else {}
                    total_in_file = int(
                        report_obj.get(f"{which}_records")
                        if report_obj.get(f"{which}_records") is not None
                        else (run.get(f"{which}_records") or 0)
                    )
                    self._send_json(200, {
                        "export_run": {k: v for k, v in run.items() if k != "report"},
                        "report": report_obj,
                        "files_status": files_status,
                        "file": which,
                        "offset": offset,
                        "limit": limit,
                        "total": total_in_file,
                        "records": records,
                    })
                    return

                if path.startswith("/api/exports/") and path.endswith("/download"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4 or not parts[2].isdigit():
                        self._send_json(400, {"error": "invalid export run id"})
                        return
                    run_id = int(parts[2])
                    which = (qs.get("file") or ["train"])[0].strip().lower()
                    fname_map = {
                        "train": "train.jsonl",
                        "valid": "valid.jsonl",
                        "test": "test.jsonl",
                        "dataset_info": "dataset_info.json",
                        "report": "report.json",
                    }
                    if which not in fname_map:
                        self._send_json(400, {"error": f"invalid export file key: {which}"})
                        return
                    run = store.get_export_run(run_id)
                    if not run:
                        self._send_json(404, {"error": "export run not found"})
                        return
                    fname = fname_map[which]
                    out_dir_str = str(run.get("output_dir") or "").strip()
                    if not out_dir_str:
                        self._send_json(404, {"error": f"{fname} not found on disk"})
                        return
                    base_dir = Path(out_dir_str).resolve()
                    fpath = (base_dir / fname).resolve()
                    if not fpath.is_relative_to(base_dir) or not fpath.is_file():
                        self._send_json(404, {"error": f"{fname} not found on disk"})
                        return
                    dl_name = f"{run['name']}-{fname}"
                    self._stream_file(
                        fpath,
                        "application/octet-stream",
                        {"Content-Disposition": f'attachment; filename="{dl_name}"'},
                        head_only=getattr(self, "_head_only", False),
                    )
                    return

                self._send_json(404, {"error": "not found"})
            except Exception as exc:
                log.exception("GET %s failed: %s", path, exc)
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                length = 0
            if length > MAX_POST_BODY_BYTES:
                self._send_json(413, {"error": f"request payload exceeds {MAX_POST_BODY_BYTES} bytes"})
                return
            raw_body = self.rfile.read(length) if length > 0 else b""

            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON body: {exc}"})
                return

            try:
                if path in ("/api/wake", "/api/refresh"):
                    reason = "force_scan" if body.get("force") else "manual_scan"
                    store.notify_wake(reason=reason)
                    self._send_json(200, {"ok": True, "notified": reason})
                    return

                if path == "/api/worker/config":
                    interval = int(body.get("scan_interval_sec") or 3600)
                    saved = store.set_scan_interval(interval)
                    self._send_json(200, {"ok": True, "scan_interval_sec": saved})
                    return

                if path == "/api/version/seen":
                    ver_str = str(body.get("version") or "").strip()
                    rem_str = str(body.get("remote_version") or "").strip()
                    set_seen_fn = getattr(store, "set_seen_version", None)
                    saved_seen = (
                        set_seen_fn(ver_str, rem_str)
                        if callable(set_seen_fn)
                        else {"seen_version": ver_str, "seen_remote_version": rem_str}
                    )
                    self._send_json(200, {"ok": True, **saved_seen})
                    return

                if path == "/api/llm/config":
                    saved_cfg = store.set_llm_config(body)
                    self._send_json(200, {"ok": True, "llm_config": saved_cfg})
                    return

                if path == "/api/llm/models":
                    stored = store.get_llm_config(mask_secret=False)
                    merged = {
                        **stored,
                        "base_url": body.get("base_url") or stored["base_url"],
                        "api_key": body.get("api_key") if (isinstance(body.get("api_key"), str) and body["api_key"].strip()) else stored["api_key"],
                    }
                    models = JudgeClient.from_config(merged).list_models()
                    self._send_json(200, {"ok": True, "models": models})
                    return

                if path == "/api/llm/test":
                    stored = store.get_llm_config(mask_secret=False)
                    merged = {
                        **stored,
                        **{k: v for k, v in body.items() if v is not None and k != "api_key"},
                        "api_key": body.get("api_key") if (isinstance(body.get("api_key"), str) and body["api_key"].strip()) else stored["api_key"],
                    }
                    res = JudgeClient.from_config(merged).test_connection()
                    self._send_json(200, res)
                    return

                if path == "/api/llm/run":
                    if body.get("config") and isinstance(body["config"], dict):
                        store.set_llm_config(body["config"])
                    store.notify_wake(reason="run_llm_judge")
                    self._send_json(200, {"ok": True, "notified": "run_llm_judge"})
                    return

                if path == "/api/privacy/rescan-all":
                    store.notify_wake(reason="rescan_privacy_all")
                    self._send_json(200, {"ok": True, "notified": "rescan_privacy_all"})
                    return

                if path == "/api/privacy/auto-scrub":
                    store.notify_wake(reason="auto_scrub_quarantined")
                    self._send_json(200, {"ok": True, "notified": "auto_scrub_quarantined"})
                    return

                if path == "/api/privacy/rescan-partial":
                    exclude_ids = body.get("exclude_ids") if isinstance(body.get("exclude_ids"), list) else []
                    include_sub = bool(body.get("include_subagents", False))
                    q_res = store.queue_partial_coverage_sessions(exclude_ids=exclude_ids, include_subagents=include_sub)
                    if q_res["queued_count"] > 0:
                        store.notify_wake(reason="run_llm_judge")
                    self._send_json(200, {"ok": True, **q_res})
                    return

                if path.startswith("/api/sessions/") and path.endswith("/skip-judge"):
                    sid = unquote(path[len("/api/sessions/") : -len("/skip-judge")])
                    skipped = bool(body.get("skipped", True))
                    ok = store.set_session_judge_skip(sid, skipped)
                    if not ok:
                        self._send_json(404, {"error": "session not found"})
                        return
                    self._send_json(200, {"ok": True, "id": sid, "judge_skipped": skipped})
                    return

                if path.startswith("/api/sessions/") and path.endswith("/queue-judge"):
                    sid = unquote(path[len("/api/sessions/") : -len("/queue-judge")])
                    ok = store.queue_single_session_rejudge(sid)
                    if not ok:
                        self._send_json(404, {"error": "session not found"})
                        return
                    store.notify_wake(reason="run_llm_judge")
                    self._send_json(200, {"ok": True, "id": sid, "queued": True})
                    return

                if path.startswith("/api/sessions/") and path.endswith("/judge"):
                    sid = unquote(path[len("/api/sessions/") : -len("/judge")])
                    row = store.get_session(sid)
                    if not row:
                        self._send_json(404, {"error": "session not found"})
                        return
                    cfg = store.get_llm_config(mask_secret=False)
                    client = JudgeClient.from_config({**cfg, "enable_pii_audit": True, "max_pii_chunks": 0})
                    base_title = (row.get("title") or sid)[:78]
                    with sync_lock:
                        sync_active_map[sid] = {
                            "id": sid,
                            "agent": row.get("agent") or "",
                            "project": row.get("project") or "",
                            "title": base_title,
                            "base_title": base_title,
                            "primary_model": row.get("primary_model") or "",
                            "message_count": len(row.get("messages") or []),
                            "phase": "judging",
                            "chunk_done": 0,
                            "chunk_total": 0,
                        }

                    def _on_sync_chunk(done_c: int, tot_c: int) -> None:
                        if tot_c <= 1:
                            return
                        with sync_lock:
                            if sid in sync_active_map:
                                sync_active_map[sid]["phase"] = "pii_chunks"
                                sync_active_map[sid]["chunk_done"] = int(done_c)
                                sync_active_map[sid]["chunk_total"] = int(tot_c)
                                sync_active_map[sid]["title"] = f"[Chunk {done_c}/{tot_c}] {base_title}"

                    try:
                        verdict = client.judge_messages(
                            row["messages"] or [],
                            tool_error_count=int(row.get("tool_error_count") or 0),
                            chunk_workers=max(1, min(4, int(cfg.get("concurrency") or 2))),
                            progress_cb=_on_sync_chunk,
                        )
                    finally:
                        with sync_lock:
                            sync_active_map.pop(sid, None)
                    if not verdict:
                        self._send_json(502, {"error": "LLM Judge returned empty or invalid JSON verdict"})
                        return
                    now_clean = store.save_llm_verdict(
                        sid,
                        verdict,
                        judge_model=str(cfg.get("model") or "llm"),
                        quarantine_on_pii=bool(cfg.get("quarantine_on_llm_pii", True)),
                        auto_scrub_pii=bool(cfg.get("auto_scrub_pii", True)),
                        allow_regex_promotion=True,
                    )
                    updated = store.get_session(sid) or {}
                    self._send_json(200, {
                        "ok": True,
                        "id": sid,
                        "now_clean": now_clean,
                        "judge": updated.get("judge"),
                        "privacy_risk": updated.get("privacy_risk"),
                        "privacy_quarantine": updated.get("privacy_quarantine"),
                        "task_type": updated.get("task_type"),
                        "llm_score": updated.get("llm_score"),
                    })
                    return

                if path.startswith("/api/sessions/") and path.endswith("/privacy"):
                    sid = unquote(path[len("/api/sessions/") : -len("/privacy")])
                    approved = bool(body.get("approved", False))
                    ok = store.set_privacy_approval(sid, approved)
                    if not ok:
                        self._send_json(404, {"error": "session not found"})
                        return
                    self._send_json(200, {"ok": True, "id": sid, "privacy_approved": approved})
                    return

                if path.startswith("/api/exports/") and path.endswith("/delete"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4 or not parts[2].isdigit():
                        self._send_json(400, {"error": "invalid export run id"})
                        return
                    run_id = int(parts[2])
                    deleted = store.delete_export_run(run_id)
                    if not deleted:
                        self._send_json(404, {"error": "export run not found"})
                        return
                    files_deleted = False
                    if (
                        bool(body.get("delete_files", True))
                        and deleted.get("output_dir")
                        and int(deleted.get("shared_dir_remaining") or 0) == 0
                    ):
                        try:
                            target_dir = Path(str(deleted["output_dir"])).resolve()
                            exports_root = EXPORTS_DIR.resolve()
                            if target_dir.is_relative_to(exports_root) and target_dir != exports_root and target_dir.exists():
                                shutil.rmtree(target_dir, ignore_errors=True)
                                files_deleted = not target_dir.exists()
                        except Exception as rm_exc:
                            log.warning("Failed to delete export directory for run %s: %s", run_id, rm_exc)
                    self._send_json(200, {"ok": True, "deleted_id": run_id, "files_deleted": files_deleted})
                    return

                if path == "/api/export":
                    filters = dict(body.get("filters")) if isinstance(body.get("filters"), dict) else {}
                    # Exclude quarantined sessions by default unless user explicitly unchecked it
                    if "exclude_quarantined" not in filters:
                        filters["exclude_quarantined"] = True
                    exclude_failed_outcomes = bool(
                        filters.get("exclude_failed_outcomes", body.get("exclude_failed_outcomes", False))
                    )
                    if exclude_failed_outcomes:
                        filters["exclude_failed_outcomes"] = True
                    if _parse_bool(filters.get("exclude_doom_loops", body.get("exclude_doom_loops", False)), False):
                        filters["exclude_doom_loops"] = True
                    elif "exclude_doom_loops" in filters:
                        filters["exclude_doom_loops"] = False
                    if _parse_bool(filters.get("exclude_frustrated", body.get("exclude_frustrated", False)), False):
                        filters["exclude_frustrated"] = True
                    elif "exclude_frustrated" in filters:
                        filters["exclude_frustrated"] = False
                    raw_sig = str(filters.get("signal", body.get("signal") or "") or "").strip()
                    if raw_sig and raw_sig != "all":
                        filters["signal"] = raw_sig
                    else:
                        filters.pop("signal", None)
                    raw_eff = str(filters.get("min_tool_efficiency", body.get("min_tool_efficiency") or "") or "").strip().lower()
                    if raw_eff in ("high", "medium"):
                        filters["min_tool_efficiency"] = raw_eff
                    else:
                        filters.pop("min_tool_efficiency", None)
                    dataset_format = str(body.get("dataset_format") or "sft")
                    if dataset_format not in SUPPORTED_DATASET_FORMATS:
                        dataset_format = "sft"
                    reasoning = str(body.get("reasoning_mode") or "drop")
                    if reasoning not in ("drop", "inline", "field"):
                        reasoning = "drop"
                    tool_mode = str(body.get("tool_mode") or "native")
                    if tool_mode not in ("native", "unified"):
                        tool_mode = "native"
                    split_strategy = str(body.get("split_strategy") or "repo_grouped")
                    if split_strategy not in ("repo_grouped", "random"):
                        split_strategy = "repo_grouped"
                    deduplicate_prefixes = bool(body.get("deduplicate_prefixes", True))
                    split_long_sessions = bool(body.get("split_long_sessions", True))
                    strip_harness_scaffolding = bool(body.get("strip_harness_scaffolding", True))
                    student_context = int(body.get("student_context") or 32768)
                    valid_ratio = float(body.get("valid_ratio") if body.get("valid_ratio") is not None else 0.05)
                    test_ratio = float(body.get("test_ratio") if body.get("test_ratio") is not None else 0.0)
                    seed = int(body.get("seed") or 42)
                    system_prompt = body.get("system_prompt") or None

                    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                    raw_name = str(body.get("name") or f"{dataset_format}-{ts_slug}").strip()
                    safe_name = SAFE_NAME_RE.sub("-", raw_name).strip("-") or f"{dataset_format}-{ts_slug}"
                    out_dir = EXPORTS_DIR / safe_name

                    rows = store.fetch_sessions_for_export(filters)
                    negative_rows = []
                    if dataset_format in ("preference", "kto"):
                        neg_filters = {
                            **filters,
                            "min_score": 1,
                            "max_score": 2,
                            "min_tool_calls": 0,
                        }
                        neg_filters.pop("exclude_failed_outcomes", None)
                        neg_filters.pop("has_verification", None)
                        neg_filters.pop("exclude_doom_loops", None)
                        neg_filters.pop("exclude_frustrated", None)
                        neg_filters.pop("min_tool_efficiency", None)
                        negative_rows = store.fetch_sessions_for_export(neg_filters)

                    report = export_sft_dataset(
                        rows,
                        output_dir=out_dir,
                        reasoning_mode=reasoning,
                        student_context=student_context,
                        valid_ratio=valid_ratio,
                        seed=seed,
                        system_prompt=system_prompt,
                        tool_mode=tool_mode,
                        split_strategy=split_strategy,
                        deduplicate_prefixes=deduplicate_prefixes,
                        dataset_format=dataset_format,
                        negative_rows=negative_rows,
                        test_ratio=test_ratio,
                        split_long_sessions=split_long_sessions,
                        trust_pre_scrubbed=True,
                        strip_harness_scaffolding=strip_harness_scaffolding,
                    )
                    run_row = store.record_export_run(
                        name=safe_name,
                        filters=filters,
                        options={
                            "dataset_format": dataset_format,
                            "reasoning_mode": reasoning,
                            "tool_mode": tool_mode,
                            "split_strategy": split_strategy,
                            "deduplicate_prefixes": deduplicate_prefixes,
                            "split_long_sessions": split_long_sessions,
                            "strip_harness_scaffolding": strip_harness_scaffolding,
                            "student_context": student_context,
                            "valid_ratio": valid_ratio,
                            "test_ratio": test_ratio,
                            "seed": seed,
                        },
                        report=report,
                        output_dir=str(out_dir),
                    )
                    self._send_json(200, {"ok": True, "export_run": run_row, "report": report})
                    return

                if path == "/api/judge":
                    filters = body.get("filters") if isinstance(body.get("filters"), dict) else {}
                    limit = min(100, max(1, int(body.get("limit") or 20)))
                    client = JudgeClient(
                        base_url=str(body.get("base_url") or DEFAULT_BASE_URL),
                        model=str(body.get("model") or "qwen3-coder-30b"),
                        api_key=body.get("api_key") or os.environ.get("LITELLM_MASTER_KEY") or os.environ.get("OPENAI_API_KEY"),
                    )
                    rows = store.fetch_sessions_for_export(filters, limit=limit)
                    scored = 0
                    failed = 0
                    for r in rows:
                        try:
                            verdict = client.judge_messages(
                                r["messages"],
                                tool_error_count=int((r.get("metadata") or {}).get("tool_error_count") or 0),
                            )
                            if verdict:
                                store.save_llm_verdict(r["id"], verdict)
                                scored += 1
                            else:
                                failed += 1
                        except Exception as jexc:
                            log.warning("LLM judge failed for %s: %s", r["id"], jexc)
                            failed += 1
                    self._send_json(200, {"ok": True, "scored": scored, "failed": failed})
                    return

                if path == "/api/ingest":
                    if not INGEST_TOKEN:
                        self._send_json(403, {"error": "ingest disabled: set INGEST_TOKEN"})
                        return
                    auth = self.headers.get("Authorization", "")
                    expected_auth = f"Bearer {INGEST_TOKEN}"
                    if not hmac.compare_digest(auth.encode("utf-8"), expected_auth.encode("utf-8")):
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    incoming = body.get("sessions") or []
                    if not isinstance(incoming, list):
                        raise ValueError("sessions must be an array")
                    batch_device_id = SAFE_NAME_RE.sub("-", str(body.get("device_id") or "")).strip("-")
                    accepted = 0
                    for item in incoming:
                        if not isinstance(item, dict):
                            continue
                        agent = str(item.get("agent") or "remote")
                        raw_sid = str(item.get("raw_session_id") or item.get("session_id") or "")
                        msgs = item.get("messages") or []
                        if not raw_sid or not isinstance(msgs, list):
                            continue
                        dev_id = SAFE_NAME_RE.sub("-", str(item.get("device_id") or batch_device_id or "")).strip("-")
                        src_key = f"remote:{dev_id}:{agent}:{raw_sid}" if dev_id else f"remote:{agent}:{raw_sid}"
                        scoped_raw_sid = f"{dev_id}:{raw_sid}" if (dev_id and not raw_sid.startswith(f"{dev_id}:")) else raw_sid
                        raw_parent = item.get("parent_session_id")
                        parent_sid: Optional[str] = None
                        if isinstance(raw_parent, str) and raw_parent.strip():
                            p_val = raw_parent.strip()
                            if ":" in p_val:
                                p_ag, p_rest = p_val.split(":", 1)
                                parent_sid = f"{p_ag}:{dev_id}:{p_rest}" if (dev_id and not p_rest.startswith(f"{dev_id}:")) else p_val
                            else:
                                parent_sid = f"{agent}:{dev_id}:{p_val}" if dev_id else f"{agent}:{p_val}"
                        extra_meta = {"device_id": dev_id} if dev_id else None
                        norm = finalize_session(
                            agent=agent,
                            raw_session_id=scoped_raw_sid,
                            source_key=src_key,
                            raw_messages=msgs,
                            parent_session_id=parent_sid,
                            is_subagent=bool(item.get("is_subagent", False) or parent_sid),
                            raw_cwd=str(item.get("cwd") or ""),
                            raw_title=str(item.get("title") or ""),
                            models_counter={str(item.get("model") or "unknown"): 1},
                            started_at=item.get("started_at"),
                            updated_at=item.get("updated_at"),
                            input_tokens=int(item.get("input_tokens") or 0),
                            output_tokens=int(item.get("output_tokens") or 0),
                            extra_metadata=extra_meta,
                        )
                        if norm:
                            store.upsert_source_and_sessions(
                                source_key=norm.source_key,
                                agent=agent,
                                mtime_ns=int(datetime.now(timezone.utc).timestamp() * 1e9),
                                size_bytes=len(json.dumps(msgs)),
                                sessions=[norm],
                            )
                            accepted += 1
                    self._send_json(200, {"ok": True, "accepted": accepted})
                    return

                self._send_json(404, {"error": "not found"})
            except Exception as exc:
                log.exception("POST %s failed: %s", path, exc)
                self._send_json(500, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    return Handler


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = PostgresTraceStore()
    store.init_schema(default_interval_sec=int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
    backfill_fn = getattr(store, "backfill_session_enrichment", None) or getattr(store, "backfill_missing_tech_tags", None)
    if callable(backfill_fn):
        threading.Thread(target=backfill_fn, daemon=True, name="session-enrichment-backfill").start()
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ssl_ctx = ensure_ssl_context(CERTS_DIR)
    server = DualProtocolHTTPServer(("0.0.0.0", PORT), create_handler(store), ssl_context=ssl_ctx)
    proto_desc = "http+https (TLS enabled)" if ssl_ctx else "http"
    log.info("agent-trace-web listening on 0.0.0.0:%d [%s]", PORT, proto_desc)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
