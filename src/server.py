"""HTTP API & Single-File Dark-Mode Dashboard Server (`agent-trace-web`)."""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from .curation import DEFAULT_BASE_URL, JudgeClient
from .db import PostgresTraceStore, normalize_tech_tag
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
_VALID_HOST_HEADER_RE = re.compile(r"^(?:[A-Za-z0-9._-]+|\[[0-9A-Fa-f:]+\])(?::\d{1,5})?$")
_TAILSCALE_IPV4_NET = ipaddress.ip_network("100.64.0.0/10")
_TAILSCALE_IPV6_NET = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_HTTP_BOOTSTRAP_EXEMPT_PATHS = frozenset({
    "/healthz",
    "/ping",
    "/api/tls/ca.crt",
    "/api/ssl/ca.crt",
    "/api/tls/ca.mobileconfig",
    "/api/tls/status",
    "/api/ssl/status",
})


def _split_host_and_port(raw_host: str) -> tuple[str, Optional[int]]:
    h = (raw_host or "").strip()
    if not h:
        return "", None
    if h.startswith("["):
        end_b = h.find("]")
        if end_b != -1:
            host_only = h[1:end_b]
            rest = h[end_b + 1 :]
            if rest.startswith(":") and rest[1:].isdigit():
                return host_only, int(rest[1:])
            return host_only, None
    if ":" in h:
        host_only, port_s = h.rsplit(":", 1)
        if port_s.isdigit():
            return host_only, int(port_s)
    return h, None


def _extract_tailscale_dns_san(sans: Sequence[str]) -> str:
    for entry in sans or ():
        s = str(entry or "").strip()
        if s.upper().startswith("DNS:"):
            dns_val = s[4:].strip().rstrip(".")
            if dns_val.lower().endswith(".ts.net") and not dns_val.startswith("*."):
                return dns_val
    return ""


def _is_tailscale_host_alias(hostname: str, ts_dns_san: str) -> bool:
    clean = (hostname or "").strip().rstrip(".")
    if not clean:
        return False
    try:
        ip_obj = ipaddress.ip_address(clean)
        if ip_obj.version == 4 and ip_obj in _TAILSCALE_IPV4_NET:
            return True
        if ip_obj.version == 6 and ip_obj in _TAILSCALE_IPV6_NET:
            return True
        return False
    except ValueError:
        pass
    if ts_dns_san:
        short_prefix = ts_dns_san.lower().split(".", 1)[0]
        if short_prefix and clean.lower() == short_prefix:
            return True
    return False


def _resolve_canonical_https_host(raw_host: str, sans: Sequence[str], default_port: int) -> str:
    """Resolve the best HTTPS `Host[:port]` for redirects:
    - Honors explicit `HTTPS_REDIRECT_HOST` override if set.
    - When the active TLS certificate includes a Tailscale MagicDNS SAN (`*.ts.net`, e.g. `mac-mini.billfish-mora.ts.net`)
      and the client connected via a raw Tailscale IP (`100.64.0.0/10` / `fd7a:115c:a1e0::/48`) or short MagicDNS name
      (`mac-mini`), rewrites the redirect target to `<host>.<tailnet>.ts.net[:port]` so Let's Encrypt HTTPS validates cleanly."""
    hostname, port = _split_host_and_port(raw_host)
    eff_port = port if port is not None else default_port

    env_override = os.environ.get("HTTPS_REDIRECT_HOST", "").strip()
    if env_override and _VALID_HOST_HEADER_RE.match(env_override):
        ov_host, ov_port = _split_host_and_port(env_override)
        final_p = ov_port if ov_port is not None else port
        if final_p and final_p not in (80, 443):
            fmt_h = f"[{ov_host}]" if ":" in ov_host else ov_host
            return f"{fmt_h}:{final_p}"
        return env_override

    ts_san = _extract_tailscale_dns_san(sans)
    if ts_san and _is_tailscale_host_alias(hostname, ts_san):
        return f"{ts_san}:{eff_port}" if (port is not None and eff_port not in (80, 443)) else ts_san

    return raw_host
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


_OPENSSL_MONTHS: Dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_OPENSSL_DATE_RE = re.compile(
    r"^([A-Za-z]{3})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})\s+(\d{4})(?:\s+\S+)?$"
)
_SAN_DNS_VALID_RE = re.compile(
    r"^(?:\*\.)?[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
_APPLE_MAX_LEAF_VALIDITY_DAYS = 397
_DEFAULT_LEAF_VALIDITY_DAYS = 365


def _parse_openssl_date(raw: str) -> Optional[datetime]:
    s = re.sub(r"\s+", " ", (raw or "").strip())
    m = _OPENSSL_DATE_RE.match(s)
    if not m:
        return None
    mon = _OPENSSL_MONTHS.get(m.group(1).lower())
    if not mon:
        return None
    try:
        return datetime(
            int(m.group(6)), mon, int(m.group(2)),
            int(m.group(3)), int(m.group(4)), int(m.group(5)),
            tzinfo=timezone.utc,
        )
    except ValueError:
        return None


def _normalize_dn(raw: str) -> str:
    s = (raw or "").strip()
    for prefix in ("subject=", "issuer="):
        if s.lower().startswith(prefix):
            s = s[len(prefix) :].strip()
    s = re.sub(r"\s*=\s*", "=", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return s


def _normalize_san_entry(raw: str) -> Optional[str]:
    s = (raw or "").strip()
    if not s:
        return None
    low = s.lower()
    if low.startswith("ip address:"):
        cand = s[len("ip address:") :].strip()
        try:
            return f"IP:{ipaddress.ip_address(cand)}"
        except ValueError:
            return None
    if low.startswith("ip:"):
        cand = s[3:].strip()
        try:
            return f"IP:{ipaddress.ip_address(cand)}"
        except ValueError:
            return None
    if low.startswith("dns:"):
        host = s[4:].strip().rstrip(".")
        if host and _SAN_DNS_VALID_RE.match(host):
            return f"DNS:{host}"
        return None
    # Bare IP or DNS hostname (e.g. from TLS_EXTRA_SANS)
    try:
        return f"IP:{ipaddress.ip_address(s)}"
    except ValueError:
        host = s.rstrip(".")
        if host and _SAN_DNS_VALID_RE.match(host):
            return f"DNS:{host}"
        return None


def _collect_san_list(
    existing_sans: Sequence[str] = (),
    extra_env: Optional[str] = None,
) -> List[str]:
    seen_keys: set[str] = set()
    ordered: List[str] = []

    def _add(entry: str) -> None:
        norm = _normalize_san_entry(entry)
        if not norm:
            return
        dedupe_key = norm.lower()
        if dedupe_key not in seen_keys:
            seen_keys.add(dedupe_key)
            ordered.append(norm)

    for base_entry in ("DNS:localhost", "IP:127.0.0.1", "IP:::1"):
        _add(base_entry)
    for ex in existing_sans:
        _add(ex)
    raw_extra = os.environ.get("TLS_EXTRA_SANS", "") if extra_env is None else extra_env
    for part in (raw_extra or "").split(","):
        if part.strip():
            _add(part)
    return ordered


def _read_cert_subject_via_openssl(cert_path: Path, openssl_bin: str) -> str:
    try:
        r = subprocess.run(
            [openssl_bin, "x509", "-in", str(cert_path), "-noout", "-subject"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        for line in r.stdout.splitlines():
            if line.strip().lower().startswith("subject="):
                return _normalize_dn(line)
    except Exception:
        pass
    return ""


def inspect_tls_certificate(certs_dir: Path) -> Dict[str, Any]:
    """Inspect `tls.crt` and `ca.crt` in `certs_dir` via `openssl x509` (with graceful fallback)
    and report validity window, Apple/Chrome 398-day compliance, SANs, and trust mode."""
    cert_path = certs_dir / "tls.crt"
    key_path = certs_dir / "tls.key"
    ca_path = certs_dir / "ca.crt"
    present = cert_path.is_file() and key_path.is_file()
    ca_present = ca_path.is_file()

    result: Dict[str, Any] = {
        "present": present,
        "subject": "",
        "issuer": "",
        "not_before": "",
        "not_after": "",
        "validity_days": 0,
        "days_remaining": 0,
        "apple_398d_compliant": False,
        "sans": [],
        "ca_present": ca_present,
        "mode": "none" if not present else ("local_ca" if ca_present else "public_ca"),
    }
    if not present:
        return result

    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        return result

    stdout = ""
    try:
        r = subprocess.run(
            [
                openssl_bin, "x509", "-in", str(cert_path), "-noout",
                "-subject", "-issuer", "-dates", "-ext", "subjectAltName",
            ],
            check=True, capture_output=True, text=True, timeout=5,
        )
        stdout = r.stdout
    except Exception:
        try:
            r = subprocess.run(
                [
                    openssl_bin, "x509", "-in", str(cert_path), "-noout",
                    "-subject", "-issuer", "-dates", "-text",
                ],
                check=True, capture_output=True, text=True, timeout=5,
            )
            stdout = r.stdout
        except Exception as exc:
            log.warning("Failed to inspect TLS certificate %s: %s", cert_path, exc)
            return result

    nb_dt: Optional[datetime] = None
    na_dt: Optional[datetime] = None
    sans_out: List[str] = []
    seen_sans: set[str] = set()
    lines = stdout.splitlines()
    in_san_block = False
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("subject=") and not result["subject"]:
            result["subject"] = _normalize_dn(stripped)
            in_san_block = False
            continue
        if low.startswith("issuer=") and not result["issuer"]:
            result["issuer"] = _normalize_dn(stripped)
            in_san_block = False
            continue
        if low.startswith("notbefore=") and not result["not_before"]:
            raw_nb = stripped.split("=", 1)[1].strip()
            nb_dt = _parse_openssl_date(raw_nb)
            result["not_before"] = nb_dt.isoformat() if nb_dt else raw_nb
            in_san_block = False
            continue
        if low.startswith("notafter=") and not result["not_after"]:
            raw_na = stripped.split("=", 1)[1].strip()
            na_dt = _parse_openssl_date(raw_na)
            result["not_after"] = na_dt.isoformat() if na_dt else raw_na
            in_san_block = False
            continue
        if "x509v3 subject alternative name" in low:
            in_san_block = True
            after_colon = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            if after_colon:
                for tok in after_colon.split(","):
                    norm = _normalize_san_entry(tok)
                    if norm and norm.lower() not in seen_sans:
                        seen_sans.add(norm.lower())
                        sans_out.append(norm)
            continue
        if in_san_block:
            if stripped and (":" in stripped) and any(
                p in low for p in ("dns:", "ip address:", "ip:")
            ):
                for tok in stripped.split(","):
                    norm = _normalize_san_entry(tok)
                    if norm and norm.lower() not in seen_sans:
                        seen_sans.add(norm.lower())
                        sans_out.append(norm)
            else:
                in_san_block = False

    result["sans"] = sans_out
    if nb_dt and na_dt:
        span_sec = max(0.0, (na_dt - nb_dt).total_seconds())
        validity_days = int(math.ceil(span_sec / 86400.0))
        now_utc = datetime.now(timezone.utc)
        days_rem = int((na_dt - now_utc).total_seconds() // 86400)
        result["validity_days"] = validity_days
        result["days_remaining"] = days_rem
        result["apple_398d_compliant"] = 0 < validity_days <= _APPLE_MAX_LEAF_VALIDITY_DAYS

    subj_norm = result["subject"]
    iss_norm = result["issuer"]
    iss_low = iss_norm.lower()
    ca_subj = _read_cert_subject_via_openssl(ca_path, openssl_bin) if ca_present else ""
    if subj_norm and iss_norm and subj_norm == iss_norm:
        result["mode"] = "self_signed"
    elif (
        "agent trace collector local ca" in iss_low
        or "mkcert" in iss_low
        or (ca_present and ca_subj and ca_subj == iss_norm)
    ):
        result["mode"] = "local_ca"
    else:
        result["mode"] = "public_ca"

    return result


def build_apple_ca_mobileconfig(ca_pem_bytes: bytes) -> bytes:
    """Build a valid Apple Configuration Profile (`.mobileconfig`) containing `com.apple.security.root`
    for one-tap Local Root CA installation on iOS, iPadOS, and macOS."""
    pem_text = ca_pem_bytes.decode("ascii", errors="ignore")
    m = re.search(
        r"-----BEGIN CERTIFICATE-----\s*([A-Za-z0-9+/=\s]+?)\s*-----END CERTIFICATE-----",
        pem_text,
    )
    if not m:
        raise ValueError("Invalid PEM certificate: missing CERTIFICATE block")
    b64_compact = re.sub(r"\s+", "", m.group(1))
    der_bytes = base64.b64decode(b64_compact, validate=True)
    b64_clean = base64.b64encode(der_bytes).decode("ascii")
    b64_lines = "\n".join(
        f"        {b64_clean[i : i + 64]}" for i in range(0, len(b64_clean), 64)
    )
    cert_fp = hashlib.sha256(der_bytes).hexdigest()[:16]
    profile_uuid = str(
        uuid.uuid5(uuid.NAMESPACE_DNS, f"agent-trace-collector.profile.{cert_fp}")
    ).upper()
    cert_uuid = str(
        uuid.uuid5(uuid.NAMESPACE_DNS, f"agent-trace-collector.root-ca.{cert_fp}")
    ).upper()

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>PayloadContent</key>\n"
        "  <array>\n"
        "    <dict>\n"
        "      <key>PayloadCertificateFileName</key>\n"
        "      <string>agent-trace-collector-ca.cer</string>\n"
        "      <key>PayloadContent</key>\n"
        "      <data>\n"
        f"{b64_lines}\n"
        "      </data>\n"
        "      <key>PayloadDescription</key>\n"
        "      <string>Adds the Agent Trace Collector Local Root CA certificate for trusted HTTPS on LAN and Tailscale.</string>\n"
        "      <key>PayloadDisplayName</key>\n"
        "      <string>Agent Trace Collector Local CA</string>\n"
        "      <key>PayloadIdentifier</key>\n"
        "      <string>com.agent-trace-collector.root-ca</string>\n"
        "      <key>PayloadType</key>\n"
        "      <string>com.apple.security.root</string>\n"
        "      <key>PayloadUUID</key>\n"
        f"      <string>{cert_uuid}</string>\n"
        "      <key>PayloadVersion</key>\n"
        "      <integer>1</integer>\n"
        "    </dict>\n"
        "  </array>\n"
        "  <key>PayloadDescription</key>\n"
        "  <string>Installs the Agent Trace Collector Local Root CA so Safari and Chrome trust HTTPS connections to your collector dashboard.</string>\n"
        "  <key>PayloadDisplayName</key>\n"
        "  <string>Agent Trace Collector Local CA</string>\n"
        "  <key>PayloadIdentifier</key>\n"
        "  <string>com.agent-trace-collector.profile</string>\n"
        "  <key>PayloadOrganization</key>\n"
        "  <string>Agent Trace Collector</string>\n"
        "  <key>PayloadRemovalDisallowed</key>\n"
        "  <false/>\n"
        "  <key>PayloadType</key>\n"
        "  <string>Configuration</string>\n"
        "  <key>PayloadUUID</key>\n"
        f"  <string>{profile_uuid}</string>\n"
        "  <key>PayloadVersion</key>\n"
        "  <integer>1</integer>\n"
        "</dict>\n"
        "</plist>\n"
    )
    return xml.encode("utf-8")


def _issue_local_ca_leaf_cert(
    certs_dir: Path,
    openssl_bin: str,
    san_list: Sequence[str],
    days: int = _DEFAULT_LEAF_VALIDITY_DAYS,
) -> None:
    """Create or reuse Local Root CA in `certs_dir` and atomically issue an Apple/Chrome-compliant
    leaf certificate (default 365 days <= 398-day limit) covering `san_list`."""
    certs_dir.mkdir(parents=True, exist_ok=True)
    cert_path = certs_dir / "tls.crt"
    key_path = certs_dir / "tls.key"
    ca_path = certs_dir / "ca.crt"
    ca_key_path = certs_dir / "ca.key"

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
    tmp_cert_path = certs_dir / "tls.crt.tmp"
    san_csv = ",".join(san_list) if san_list else "DNS:localhost,IP:127.0.0.1,IP:::1"
    try:
        ext_path.write_text(
            "basicConstraints=CA:FALSE\n"
            "subjectKeyIdentifier=hash\n"
            "authorityKeyIdentifier=keyid,issuer\n"
            f"subjectAltName={san_csv}\n"
            "extendedKeyUsage=serverAuth\n"
            "keyUsage=digitalSignature,keyEncipherment\n",
            encoding="utf-8",
        )
        if not key_path.is_file():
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
                "-out", str(tmp_cert_path), "-days", str(int(days)), "-sha256",
                "-extfile", str(ext_path),
            ],
            check=True, capture_output=True, timeout=10,
        )
        os.replace(tmp_cert_path, cert_path)
    finally:
        for tmp_f in (csr_path, ext_path, tmp_cert_path, certs_dir / "ca.srl"):
            if tmp_f.exists():
                try:
                    tmp_f.unlink()
                except OSError:
                    pass


def ensure_ssl_context(certs_dir: Path) -> Optional[ssl.SSLContext]:
    """Load `tls.crt` + `tls.key` from `certs_dir` (auto-generating a fallback Local Root CA + 365-day
    SAN cert via `openssl` if absent, and auto-repairing Local CA leaf certs whose validity exceeds
    Apple/Chrome's 398-day cap or expires within 14 days while preserving all existing SANs) and return
    a TLS 1.2+ server `SSLContext`."""
    cert_path = certs_dir / "tls.crt"
    key_path = certs_dir / "tls.key"
    ca_path = certs_dir / "ca.crt"
    ca_key_path = certs_dir / "ca.key"
    openssl_bin = shutil.which("openssl")

    if not (cert_path.is_file() and key_path.is_file()):
        if openssl_bin:
            try:
                san_list = _collect_san_list()
                _issue_local_ca_leaf_cert(
                    certs_dir, openssl_bin, san_list, days=_DEFAULT_LEAF_VALIDITY_DAYS
                )
            except Exception as exc:
                log.warning("Auto-generation of fallback SSL cert failed: %s", exc)
    elif ca_path.is_file() and ca_key_path.is_file() and openssl_bin:
        try:
            info = inspect_tls_certificate(certs_dir)
            ca_subj = _read_cert_subject_via_openssl(ca_path, openssl_bin)
            iss_norm = info.get("issuer") or ""
            is_managed_local_ca = bool(
                iss_norm
                and (
                    (ca_subj and iss_norm == ca_subj)
                    or "agent trace collector local ca" in iss_norm.lower()
                )
            )
            needs_repair = (
                info.get("validity_days", 0) > _APPLE_MAX_LEAF_VALIDITY_DAYS
                or (info.get("validity_days", 0) > 0 and info.get("days_remaining", 999) < 14)
            )
            if is_managed_local_ca and needs_repair:
                san_list = _collect_san_list(existing_sans=info.get("sans") or ())
                _issue_local_ca_leaf_cert(
                    certs_dir, openssl_bin, san_list, days=_DEFAULT_LEAF_VALIDITY_DAYS
                )
                log.info(
                    "Auto-reissued Local CA leaf cert in %s for %d days (previous validity=%dd, remaining=%dd, %d SANs preserved)",
                    certs_dir,
                    _DEFAULT_LEAF_VALIDITY_DAYS,
                    info.get("validity_days", 0),
                    info.get("days_remaining", 0),
                    len(san_list),
                )
        except Exception as exc:
            log.warning("Auto-repair check of existing Local CA TLS cert failed: %s", exc)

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
    of each accepted TCP connection (0x16 = TLS ClientHello handshake).
    Supports zero-downtime hot-reload when `tls.crt` / `tls.key` change on disk."""

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: Any,
        ssl_context: Optional[ssl.SSLContext] = None,
        certs_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass)
        self.ssl_context = ssl_context
        self.certs_dir: Optional[Path] = Path(certs_dir) if certs_dir is not None else None
        self._tls_reload_lock = threading.Lock()
        self._tls_last_check: float = 0.0
        self._tls_sig: Optional[tuple[int, int]] = self._read_tls_sig()
        self.tls_sans: List[str] = self._read_tls_sans()

    def _read_tls_sans(self) -> List[str]:
        if self.certs_dir is None:
            return []
        try:
            return list(inspect_tls_certificate(self.certs_dir).get("sans") or [])
        except Exception:
            return []

    def _read_tls_sig(self) -> Optional[tuple[int, int]]:
        if self.certs_dir is None:
            return None
        cert_path = self.certs_dir / "tls.crt"
        key_path = self.certs_dir / "tls.key"
        try:
            return (cert_path.stat().st_mtime_ns, key_path.stat().st_mtime_ns)
        except OSError:
            return None

    def _maybe_reload_ssl_context(self) -> Optional[ssl.SSLContext]:
        if self.certs_dir is None:
            return self.ssl_context
        now = time.monotonic()
        if (now - self._tls_last_check) < 2.0:
            return self.ssl_context
        with self._tls_reload_lock:
            now = time.monotonic()
            if (now - self._tls_last_check) < 2.0:
                return self.ssl_context
            self._tls_last_check = now
            cur_sig = self._read_tls_sig()
            if cur_sig is not None and cur_sig != self._tls_sig:
                cert_path = self.certs_dir / "tls.crt"
                key_path = self.certs_dir / "tls.key"
                try:
                    fresh_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    fresh_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                    fresh_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
                    self.ssl_context = fresh_ctx
                    self._tls_sig = cur_sig
                    self.tls_sans = self._read_tls_sans()
                    log.info("Hot-reloaded TLS certificate from %s", self.certs_dir)
                except Exception as exc:
                    log.warning("TLS hot-reload skipped (keeping active context): %s", exc)
        return self.ssl_context

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        ctx = self._maybe_reload_ssl_context()
        if ctx is not None:
            try:
                request.settimeout(5.0)
                first_byte = request.recv(1, socket.MSG_PEEK)
                request.settimeout(None)
                if first_byte == b"\x16":
                    request = ctx.wrap_socket(request, server_side=True)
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
    elif first("tech_stack") or first("tech"):
        raw_st = str(first("tech_stack") or first("tech")).strip()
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

        def _is_tls_request(self) -> bool:
            if isinstance(self.connection, ssl.SSLSocket):
                return True
            xfp = (self.headers.get("X-Forwarded-Proto") or "").split(",", 1)[0].strip().lower()
            return xfp == "https"

        def _maybe_redirect_to_https(self, path: str, qs: Dict[str, Any]) -> bool:
            """Redirect plain-HTTP browser/dashboard requests (and raw Tailscale-IP HTTPS requests when a
            `*.ts.net` certificate SAN is active) to `https://<canonical_host><path>` (`307`), while preserving
            plain-HTTP access for `/healthz`, Root CA bootstrap downloads (`/api/tls/ca.*`), and CLI hooks."""
            if getattr(self.server, "ssl_context", None) is None:
                return False
            if not _parse_bool(os.environ.get("HTTPS_REDIRECT"), True):
                return False
            if path in _HTTP_BOOTSTRAP_EXEMPT_PATHS:
                return False
            if _parse_bool((qs.get("no_https") or ["0"])[0], False):
                return False

            srv_addr = getattr(self.server, "server_address", ("localhost", PORT))
            srv_port = int(srv_addr[1]) if isinstance(srv_addr, tuple) and len(srv_addr) > 1 else PORT
            raw_host = (self.headers.get("Host") or "").strip()
            if not raw_host or not _VALID_HOST_HEADER_RE.match(raw_host):
                raw_host = f"localhost:{srv_port}" if srv_port not in (80, 443) else "localhost"

            cert_sans = getattr(self.server, "tls_sans", None) or ()
            target_host = _resolve_canonical_https_host(raw_host, cert_sans, srv_port)
            is_tls = self._is_tls_request()
            if is_tls and target_host.lower() == raw_host.lower():
                return False

            is_ui_or_nav = (
                path in ("/", "/index.html")
                or not path.startswith("/api/")
                or (self.headers.get("Sec-Fetch-Mode") or "").strip().lower() == "navigate"
                or "text/html" in (self.headers.get("Accept") or "").lower()
            )
            redirect_api = (not is_tls) and _parse_bool(os.environ.get("HTTPS_REDIRECT_API"), False) and path not in ("/api/wake", "/api/ingest")
            if not (is_ui_or_nav or redirect_api):
                return False

            safe_rel = "/" + (self.path or "/").lstrip("/")
            location = f"https://{target_host}{safe_rel}"
            body = (
                f'<!doctype html><html><head><meta http-equiv="refresh" content="0;url={location}"></head>'
                f'<body>Redirecting to <a href="{location}">{location}</a></body></html>'
            ).encode("utf-8")
            self.send_response(307, "Temporary Redirect")
            self.send_header("Location", location)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not getattr(self, "_head_only", False):
                self.wfile.write(body)
            return True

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
                if self._maybe_redirect_to_https(path, qs):
                    return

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

                if path in ("/api/tls/status", "/api/ssl/status"):
                    active_certs_dir = getattr(self.server, "certs_dir", None) or CERTS_DIR
                    has_tls = getattr(self.server, "ssl_context", None) is not None
                    tls_info = inspect_tls_certificate(active_certs_dir)
                    ts_dns = _extract_tailscale_dns_san(tls_info.get("sans") or ())
                    self._send_json(200, {
                        **tls_info,
                        "https_available": has_tls,
                        "https_redirect": bool(has_tls and _parse_bool(os.environ.get("HTTPS_REDIRECT"), True)),
                        "tailscale_https_domain": ts_dns,
                        "is_tls_request": self._is_tls_request(),
                        "has_local_ca": tls_info["ca_present"],
                        "ca_crt_url": "/api/tls/ca.crt",
                        "mobileconfig_url": "/api/tls/ca.mobileconfig",
                        "setup_commands": {
                            "local_ca": "./scripts/setup-trusted-ssl.sh --trust-macos",
                            "tailscale": "./scripts/setup-trusted-ssl.sh --tailscale",
                        },
                    })
                    return

                if path in ("/api/tls/ca.crt", "/api/ssl/ca.crt"):
                    active_certs_dir = getattr(self.server, "certs_dir", None) or CERTS_DIR
                    ca_file = active_certs_dir / "ca.crt"
                    if not ca_file.is_file():
                        self._send_json(404, {"error": "Local Root CA not present (using external/Tailscale cert)"})
                        return
                    self._send(
                        200,
                        ca_file.read_bytes(),
                        "application/x-x509-ca-cert",
                        {"Content-Disposition": 'inline; filename="agent-trace-collector-ca.crt"'},
                    )
                    return

                if path == "/api/tls/ca.mobileconfig":
                    active_certs_dir = getattr(self.server, "certs_dir", None) or CERTS_DIR
                    ca_file = active_certs_dir / "ca.crt"
                    if not ca_file.is_file():
                        self._send_json(404, {"error": "Local Root CA not present (using external/Tailscale cert)"})
                        return
                    try:
                        profile_bytes = build_apple_ca_mobileconfig(ca_file.read_bytes())
                    except ValueError as exc:
                        self._send_json(500, {"error": str(exc)})
                        return
                    self._send(
                        200,
                        profile_bytes,
                        "application/x-apple-aspen-config",
                        {"Content-Disposition": 'attachment; filename="agent-trace-collector-ca.mobileconfig"'},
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

                if path == "/api/tech-tags/verify":
                    force_all = bool(body.get("force", False))
                    if force_all and hasattr(store, "reset_tech_tag_verification"):
                        store.reset_tech_tag_verification()
                    cfg_now = store.get_llm_config(mask_secret=False) if hasattr(store, "get_llm_config") else {}
                    inc_sub = bool(cfg_now.get("include_subagents", True))
                    pending_cnt = (
                        store.count_unverified_tech_tag_sessions(include_subagents=inc_sub)
                        if hasattr(store, "count_unverified_tech_tag_sessions")
                        else 0
                    )
                    store.notify_wake(reason="verify_tech_tags")
                    self._send_json(200, {
                        "ok": True,
                        "notified": "verify_tech_tags",
                        "pending_count": pending_cnt,
                        "force": force_all,
                    })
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
                            project=str(row.get("project") or ""),
                            cwd=str(row.get("cwd") or ""),
                            title=str(row.get("title") or ""),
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
                        "tech_tags": updated.get("tech_tags"),
                        "privacy_risk": updated.get("privacy_risk"),
                        "privacy_quarantine": updated.get("privacy_quarantine"),
                        "task_type": updated.get("task_type"),
                        "llm_score": updated.get("llm_score"),
                    })
                    return

                if path.startswith("/api/sessions/") and path.endswith("/verify-tech-tags"):
                    sid = unquote(path[len("/api/sessions/") : -len("/verify-tech-tags")])
                    row = store.get_session(sid)
                    if not row:
                        self._send_json(404, {"error": "session not found"})
                        return
                    cfg = store.get_llm_config(mask_secret=False)
                    client = JudgeClient.from_config(cfg)
                    judge_obj = row.get("judge") if isinstance(row.get("judge"), dict) else {}
                    res = client.verify_tech_stacks(
                        row.get("messages") or [],
                        project=str(row.get("project") or ""),
                        cwd=str(row.get("cwd") or ""),
                        title=str(row.get("title") or ""),
                        topic=str(judge_obj.get("topic") or ""),
                        judge_reason=str(judge_obj.get("reason") or ""),
                        task_type=str(row.get("task_type") or judge_obj.get("task_type") or ""),
                        current_tags=list(row.get("tech_tags") or []),
                    )
                    if res is None:
                        self._send_json(502, {"error": "LLM Tech-Stack Verifier returned invalid JSON"})
                        return
                    saved = store.save_verified_tech_tags(
                        sid,
                        res.get("tech_stacks") or [],
                        model_name=str(cfg.get("model") or "llm"),
                        reason=str(res.get("reason") or ""),
                    )
                    if saved is None:
                        self._send_json(404, {"error": "session not found"})
                        return
                    self._send_json(200, {"ok": True, **saved})
                    return

                if path.startswith("/api/sessions/") and path.endswith("/tech-tags"):
                    sid = unquote(path[len("/api/sessions/") : -len("/tech-tags")])
                    raw_add: List[Any] = []
                    raw_remove: List[Any] = []
                    if "tag" in body:
                        action = str(body.get("action") or "add").strip().lower()
                        if action not in ("add", "remove"):
                            self._send_json(400, {"error": f"invalid action: {action!r} (expected 'add' or 'remove')"})
                            return
                        if action == "add":
                            raw_add.append(body.get("tag"))
                        else:
                            raw_remove.append(body.get("tag"))
                    if "add" in body and body.get("add") is not None:
                        v_add = body.get("add")
                        if isinstance(v_add, str):
                            raw_add.append(v_add)
                        elif isinstance(v_add, list):
                            raw_add.extend(v_add)
                        else:
                            self._send_json(400, {"error": "'add' must be a list of tag strings"})
                            return
                    if "remove" in body and body.get("remove") is not None:
                        v_rem = body.get("remove")
                        if isinstance(v_rem, str):
                            raw_remove.append(v_rem)
                        elif isinstance(v_rem, list):
                            raw_remove.extend(v_rem)
                        else:
                            self._send_json(400, {"error": "'remove' must be a list of tag strings"})
                            return

                    norm_add: List[str] = []
                    for item in raw_add:
                        norm = normalize_tech_tag(item)
                        if not norm:
                            self._send_json(400, {"error": f"invalid or empty tech tag: {item!r}"})
                            return
                        norm_add.append(norm)
                    norm_remove: List[str] = []
                    for item in raw_remove:
                        norm = normalize_tech_tag(item)
                        if not norm:
                            self._send_json(400, {"error": f"invalid or empty tech tag: {item!r}"})
                            return
                        norm_remove.append(norm)

                    if not norm_add and not norm_remove:
                        self._send_json(400, {"error": "at least one valid tech tag is required"})
                        return

                    updated_tags_res = store.update_session_tech_tags(
                        sid, add_tags=norm_add, remove_tags=norm_remove
                    )
                    if updated_tags_res is None:
                        self._send_json(404, {"error": "session not found"})
                        return
                    self._send_json(200, {"ok": True, **updated_tags_res})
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
    server = DualProtocolHTTPServer(
        ("0.0.0.0", PORT),
        create_handler(store),
        ssl_context=ssl_ctx,
        certs_dir=CERTS_DIR,
    )
    proto_desc = "http+https (TLS enabled)" if ssl_ctx else "http"
    log.info("agent-trace-web listening on 0.0.0.0:%d [%s]", PORT, proto_desc)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
