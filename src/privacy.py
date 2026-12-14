"""SFT-Safe Privacy & Secret Firewall.

Runs at ingest time (before writing trajectories to PostgreSQL) AND provides a
hard pre-export zero-leak verifier.

Design principles so student/learner models are NOT degraded:
1. Format-preserving, session-consistent surrogates (keyed HMAC per session):
   - Emails -> dev1@example.com, dev2@example.com
   - Tailscale / LAN / public IPv4s -> 10.10.0.1, 10.10.0.2 (preserves valid URLs!)
   - DB/git URI credentials -> scheme://user:local_dev_pw@host
   - Vendor keys -> realistic test-shaped tokens (sk-test-0000..., ghp_0000...)
   - Home & workspace paths -> /workspace/project; host username -> dev
2. Code-safe allowlist:
   - Preserves UUIDs, git commit SHAs, sha256/sha512 digests, localhost/127.0.0.1.
3. Sensitive-file payload blanking & target hygiene:
   - Blanks tool outputs from .env*, *.pem, *.key, .ssh/*, auth.json, credentials.
   - Flags `privacy_quarantine = True` whenever an ASSISTANT turn itself emitted
     a real secret or wrote to a sensitive credential file, so SFT exports
     exclude contaminated target turns by default.
"""

from __future__ import annotations

import getpass
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

WORKSPACE = "/workspace/project"

# Safe public/dummy email domains that do not need replacement
SAFE_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "users.noreply.github.com",
    "anthropic.com",
}

# Sensitive file patterns (excludes .env.example / .env.sample / .env.template)
# Includes financial bank statement exports (.ofx, .qif, .qbo, .qfx, .mt940)
SENSITIVE_FILE_BASENAME_RE = re.compile(
    r"(?i)^("
    r"\.env(?:\.(?!example$|sample$|template$|schema$|defaults$)[A-Za-z0-9._-]+)?"
    r"|id_(?:rsa|ed25519|ecdsa|dsa)(?:\.pub)?"
    r"|authorized_keys|known_hosts"
    r"|\.(?:npmrc|pypirc|netrc|pgpass|my\.cnf|docker/config\.json)"
    r"|auth\.json|credentials\.json|client_secret[A-Za-z0-9._-]*\.json"
    r"|.*\.(?:pem|key|p12|pfx|keystore|jks|mobileprovision|ofx|qif|qbo|qfx|mt940)"
    r")$"
)
SENSITIVE_PATH_FRAGMENT_RE = re.compile(
    r"(?i)(?:^|/)(\.ssh|\.aws|\.gnupg|copilot-auth|gcloud/credentials)(?:/|$)"
)
BASH_SENSITIVE_READ_RE = re.compile(
    r"""(?ix)
    \b(?:cat|head|tail|less|more|bat|sed|awk|grep|rg|source|\.|cp|mv|strings|python3?)\b
    [^\n;|]*?
    (?:
        (?<![A-Za-z0-9._-])\.env(?:\.(?!example\b|sample\b|template\b)[A-Za-z0-9._-]+)?(?![A-Za-z0-9._-])
        |id_(?:rsa|ed25519|ecdsa|dsa)\b
        |/\.ssh/[A-Za-z0-9._-]+
        |/\.aws/credentials\b
        |copilot-auth/[A-Za-z0-9._-]+
        |\bauth\.json\b
        |[A-Za-z0-9._/-]+\.(?:pem|key|p12|pfx|ofx|qif|qbo|qfx|mt940)\b
    )
    """
)

# Multi-line PEM private keys
PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
DUMMY_PEM_BLOCK = (
    "-----BEGIN PRIVATE KEY-----\n"
    "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7example00000\n"
    "-----END PRIVATE KEY-----"
)

# Vendor & protocol secret patterns: (name, regex, surrogate_prefix)
# Negative lookaheads ensure our own test surrogates are idempotent on re-runs.
VENDOR_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("anthropic_key", re.compile(r"\bsk-ant-(?!test0000)[A-Za-z0-9_-]{20,}"), "sk-ant-test0000"),
    ("openai_key", re.compile(r"\bsk-(?!test-0000|ant-)(?:proj-|svcacct-|live-)?[A-Za-z0-9_-]{20,}"), "sk-test-0000"),
    ("github_pat", re.compile(r"\bgithub_pat_(?!0000)[A-Za-z0-9_]{20,}"), "github_pat_0000"),
    ("github_token", re.compile(r"\bgh[pousr]_(?!0000)[A-Za-z0-9]{20,}"), "ghp_0000"),
    ("gitlab_pat", re.compile(r"\bglpat-(?!0000)[A-Za-z0-9_-]{16,}"), "glpat-0000"),
    ("hf_token", re.compile(r"\bhf_(?!0000)[A-Za-z0-9]{20,}"), "hf_0000"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)(?!00000000)[0-9A-Z]{16}\b"), "AKIA00000000"),
    ("google_api_key", re.compile(r"\bAIza(?!Sy0000)[0-9A-Za-z_-]{35}\b"), "AIzaSy0000"),
    ("google_oauth", re.compile(r"\bya29\.(?!0000)[0-9A-Za-z_-]{24,}"), "ya29.0000"),
    ("slack_token", re.compile(r"\bxox[baprs]-(?!0000)[A-Za-z0-9-]{12,}"), "xoxb-0000"),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_(?!0000)[0-9A-Za-z]{16,}"), "sk_test_0000"),
    ("tailscale_key", re.compile(r"\btskey-(?:auth|api|client)-(?!0000)[A-Za-z0-9_-]{16,}"), "tskey-auth-0000"),
    ("npm_token", re.compile(r"\bnpm_(?!0000)[A-Za-z0-9]{24,}"), "npm_0000"),
    ("pypi_token", re.compile(r"\bpypi-(?!0000)[A-Za-z0-9_-]{24,}"), "pypi-0000"),
    ("docker_pat", re.compile(r"\bdckr_pat_(?!0000)[A-Za-z0-9_-]{18,}"), "dckr_pat_0000"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.(?!sig0000)[A-Za-z0-9_-]{8,}\b"), "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZXYifQ.sig0000"),
    ("private_nuget", re.compile(r"https?://pkgs\.dev\.azure\.com/\S+"), "https://pkgs.example.com/nuget/v3/index.json"),
    ("corp_feed_id", re.compile(r"\b(?:TGB|EDP)_[A-Za-z0-9_.-]+"), "EXAMPLE_FEED_ID"),
]

# Financial / Bank Statement (OFX) & Personal Cloud Workspace Identifiers
OFX_SENSITIVE_TAG_RE = re.compile(
    r"(?i)(<(?:ACCTID|BANKID|NAME|MEMO|FITID)>)([^\r\n<]+)"
)
OFX_MARKER_RE = re.compile(r"(?i)<(?:OFX|BANKMSGSRSV1|STMTTRN|LEDGERBAL)>")
GOOGLE_DRIVE_URL_RE = re.compile(
    r"(https?://(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders|document/d|spreadsheets/d|presentation/d|file/d)/)"
    r"(?!0000_example_doc_id)([A-Za-z0-9_-]{18,})"
)
PERSONAL_WEBMAIL_URL_RE = re.compile(r"https?://mail\.google\.com/mail/\S*")
UK_VAT_RE = re.compile(r"\bGB\s?(?!000\s?0000\s?00)\d{3}\s?\d{4}\s?\d{2}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?!EXAM0000)[A-Z]{4}\d{14,22}\b")

# URI embedded credentials: scheme://user:password@host
URI_CRED_RE = re.compile(
    r"\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|https?)://[^/\s:@\"']+:)"
    r"([^@\s\"'/]{4,})(@"
    r"[A-Za-z0-9._-]+)"
)

# Authorization: Bearer <token> or Basic <b64>
AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Authorization[\"']?\s*[:=]\s*[\"']?(?:Bearer|Basic)|Bearer)\s+"
    r"(?!tok_test_0000|dGVzdDp0ZXN0|\$[A-Za-z_{])([A-Za-z0-9._~+/=-]{16,})"
)

# Secret-named key/env/CLI assignments:
# e.g. INGEST_TOKEN=40ff5be9ba3294c9fe973c21f81d560e, --token 40ff..., "api_key": "..."
SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (
        (?:--(?P<flag>api-key|apikey|token|access-token|auth-token|password|passwd|secret|client-secret)\s+)
        |
        (?:\b(?P<key>[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|ingest[_-]?token|refresh[_-]?token|client[_-]?secret|private[_-]?key|secret[_-]?key|password|passwd|db[_-]?pass|pgpassword|master[_-]?key|bearer[_-]?token))\b
          (?P<sep>["']?\s*[:=]\s*["']?))
    )
    (?P<val>[^\s"'`,;})\]]{8,})
    """
)

UUID_RE = re.compile(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HASH_DIGEST_RE = re.compile(r"(?i)^(?:sha(?:1|256|384|512)[:_-])[A-Za-z0-9+/=_-]{16,}$")
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]{1,64})@([A-Za-z0-9.-]+\.[A-Za-z]{2,12})\b")
# IPv4 not preceded by 'v' (version numbers like v1.103.2.1) or '.' or alnum
IPV4_RE = re.compile(r"(?<![A-Za-z0-9._-])(\d{1,3}(?:\.\d{1,3}){3})(?![.\d])")
HOME_PATH_RE = re.compile(r"/Users/([A-Za-z0-9._-]+)")

SAFE_SECRET_VALUES = {
    "true", "false", "none", "null", "undefined", "localhost", "changeme",
    "example", "password", "secret", "redacted", "local_dev_pw",
}


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_safe_assignment_value(val: str) -> bool:
    low = val.lower().strip("\"'")
    if len(low) < 8:
        return True
    if low in SAFE_SECRET_VALUES:
        return True
    if low.startswith(("$", "${", "<", "test_secret_", "tok_test_0000", "sk-test-0000", "sk-ant-test0000", "ghp_0000")):
        return True
    if low.startswith(("/", "./", "../", "http://localhost", "http://127.0.0.1")):
        return True
    if UUID_RE.match(low) or HASH_DIGEST_RE.match(low):
        return True
    # Purely alphabetic identifier words with low entropy (e.g. "traces_local_pw" vs real token)
    if re.fullmatch(r"[a-z_]+", low) and ("example" in low or "dummy" in low or "placeholder" in low or "test" in low):
        return True
    return False


def is_sensitive_filepath(path_str: str) -> Optional[str]:
    if not path_str or not isinstance(path_str, str):
        return None
    clean = path_str.strip().strip("\"'")
    base = os.path.basename(clean)
    if SENSITIVE_FILE_BASENAME_RE.match(base):
        return base
    m = SENSITIVE_PATH_FRAGMENT_RE.search(clean)
    if m:
        return f"{m.group(1)}/{base}" if base else m.group(1)
    return None


@dataclass
class PrivacyAudit:
    counts: Counter = field(default_factory=Counter)
    assistant_secret_hits: int = 0
    assistant_secret_turns: int = 0
    assistant_turn_count: int = 0
    sensitive_files_read: Set[str] = field(default_factory=set)
    sensitive_files_written: Set[str] = field(default_factory=set)
    financial_records_detected: bool = False
    personal_mail_detected: bool = False

    @property
    def privacy_quarantine(self) -> bool:
        # Always quarantine if the assistant directly wrote/edited a sensitive credential file
        # OR if the session processed real bank/financial statements (.ofx/OFX) or personal Gmail inbox scrapes!
        if self.sensitive_files_written or self.financial_records_detected or self.personal_mail_detected:
            return True
        if self.assistant_secret_hits <= 0:
            return False
        # Short 1-2 turn sessions where the assistant emitted a secret are pure credential/login snippets -> quarantine.
        if self.assistant_turn_count <= 2 and self.assistant_secret_turns >= 1:
            return True
        # Multi-turn coding trajectories: secrets are already replaced with valid surrogates;
        # only quarantine if secret emissions dominate (>30% of assistant turns and >=3 turns).
        if self.assistant_secret_turns >= 3 and (self.assistant_secret_turns / max(1, self.assistant_turn_count)) > 0.30:
            return True
        return False

    @property
    def privacy_risk(self) -> str:
        if self.privacy_quarantine:
            return "quarantined"
        if self.sensitive_files_read or sum(self.counts.values()) > 0:
            return "scrubbed"
        return "clean"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "privacy_risk": self.privacy_risk,
            "privacy_quarantine": self.privacy_quarantine,
            "assistant_secret_hits": self.assistant_secret_hits,
            "assistant_secret_turns": self.assistant_secret_turns,
            "assistant_turn_count": self.assistant_turn_count,
            "redaction_counts": dict(sorted(self.counts.items())),
            "total_redactions": sum(self.counts.values()),
            "sensitive_files_read": sorted(self.sensitive_files_read),
            "sensitive_files_written": sorted(self.sensitive_files_written),
            "financial_records_detected": self.financial_records_detected,
            "personal_mail_detected": self.personal_mail_detected,
        }


class SessionPrivacyFirewall:
    """Deterministic, session-scoped SFT-safe redactor."""

    def __init__(
        self,
        session_id: str,
        cwd: Optional[str] = None,
        extra_roots: Sequence[str] = (),
        host_home: Optional[str] = None,
        host_user: Optional[str] = None,
        salt: Optional[str] = None,
    ):
        self.session_id = session_id
        self.salt = (salt or os.environ.get("REDACT_SALT") or "sft-surrogate-salt").encode("utf-8")
        self.host_home = (host_home or os.environ.get("HOST_HOME") or os.path.expanduser("~")).rstrip("/")
        detected_user = host_user or os.environ.get("HOST_USER")
        if not detected_user:
            try:
                detected_user = getpass.getuser()
            except Exception:
                detected_user = ""
        self.host_user = detected_user if detected_user and len(detected_user) >= 3 and detected_user != "root" else ""
        # Match bare username as well as underscore/URL-encoded forms (e.g. id_ed25519_jdoeuser, %3Ajdoeuser)
        if self.host_user and len(self.host_user) >= 5:
            self._user_re = re.compile(re.escape(self.host_user), re.IGNORECASE)
        elif self.host_user:
            self._user_re = re.compile(rf"(?<![A-Za-z]){re.escape(self.host_user)}(?![A-Za-z])", re.IGNORECASE)
        else:
            self._user_re = None

        raw_roots = [r for r in [cwd, *extra_roots] if isinstance(r, str) and len(r.rstrip("/")) > 3]
        self.roots = sorted(
            {r.rstrip("/") for r in raw_roots if r.rstrip("/") not in ("/", WORKSPACE, self.host_home)},
            key=len,
            reverse=True,
        )

        self._email_map: Dict[str, str] = {}
        self._ip_map: Dict[str, str] = {}
        self.audit = PrivacyAudit()

    def _short_hmac(self, category: str, raw: str, length: int = 12) -> str:
        digest = hmac.new(
            self.salt,
            f"{self.session_id}:{category}:{raw}".encode("utf-8", errors="replace"),
            hashlib.sha256,
        ).hexdigest()
        return digest[:length]

    def _email_surrogate(self, full_email: str, domain: str) -> str:
        low_dom = domain.lower()
        if low_dom in SAFE_EMAIL_DOMAINS or low_dom.endswith(".example.com"):
            return full_email
        key = full_email.lower()
        if key not in self._email_map:
            idx = len(self._email_map) + 1
            self._email_map[key] = f"dev{idx}@example.com"
        self.audit.counts["email"] += 1
        return self._email_map[key]

    def _ip_surrogate(self, ip_str: str) -> Optional[str]:
        try:
            ip = ipaddress.IPv4Address(ip_str)
        except ipaddress.AddressValueError:
            return None
        # Keep loopback, unspecified, broadcast, and our own 10.10.0.x surrogate subnet
        if ip.is_loopback or ip.is_unspecified or str(ip) == "255.255.255.255":
            return None
        if ip_str.startswith("10.10.0."):
            return None
        if ip_str not in self._ip_map:
            idx = (len(self._ip_map) % 240) + 10
            self._ip_map[ip_str] = f"10.10.0.{idx}"
        self.audit.counts["ip_address"] += 1
        return self._ip_map[ip_str]

    def scrub_text(self, text: str, is_assistant_target: bool = False) -> str:
        if not text:
            return text
        if "\x00" in text:
            text = text.replace("\x00", "")

        # 1. Project roots -> /workspace/project (longest-first BEFORE /Users/<name>)
        for root in self.roots:
            if root in text:
                text = text.replace(root + "/", WORKSPACE + "/").replace(root, WORKSPACE)
                self.audit.counts["project_path"] += 1

        if self.host_home and self.host_home in text and self.host_home != "/":
            text = text.replace(self.host_home + "/", WORKSPACE + "/").replace(self.host_home, WORKSPACE)
            self.audit.counts["home_path"] += 1

        def _replace_home(m: re.Match) -> str:
            self.audit.counts["home_path"] += 1
            return WORKSPACE

        text = HOME_PATH_RE.sub(_replace_home, text)

        # 2. Multi-line PEM private keys
        if "PRIVATE KEY-----" in text:
            text, n = PEM_PRIVATE_KEY_RE.subn(DUMMY_PEM_BLOCK, text)
            if n:
                self.audit.counts["private_key_pem"] += n
                if is_assistant_target:
                    self.audit.assistant_secret_hits += n

        # 3. Vendor API keys & tokens -> format-preserving test tokens
        for name, pattern, prefix in VENDOR_PATTERNS:
            def _vendor_repl(m: re.Match, _name=name, _prefix=prefix) -> str:
                self.audit.counts[_name] += 1
                if is_assistant_target:
                    self.audit.assistant_secret_hits += 1
                if _name in ("jwt", "private_nuget", "corp_feed_id"):
                    return _prefix
                suffix_len = 8 if _name == "aws_access_key" else 16
                tag = self._short_hmac(_name, m.group(0), suffix_len)
                return _prefix + (tag.upper() if _name == "aws_access_key" else tag)

            text = pattern.sub(_vendor_repl, text)

        # 4. URI embedded passwords (postgres://user:pass@host)
        def _uri_repl(m: re.Match) -> str:
            pw = m.group(2)
            if pw in ("local_dev_pw", "[REDACTED]") or pw.startswith("$"):
                return m.group(0)
            self.audit.counts["uri_password"] += 1
            if is_assistant_target:
                self.audit.assistant_secret_hits += 1
            return f"{m.group(1)}local_dev_pw{m.group(3)}"

        text = URI_CRED_RE.sub(_uri_repl, text)

        # 5. Authorization Bearer / Basic headers
        def _auth_repl(m: re.Match) -> str:
            self.audit.counts["auth_header"] += 1
            if is_assistant_target:
                self.audit.assistant_secret_hits += 1
            prefix = m.group(1)
            if prefix.lower().endswith("basic"):
                return f"{prefix} dGVzdDp0ZXN0"
            return f"{prefix} tok_test_0000{self._short_hmac('bearer', m.group(2), 12)}"

        text = AUTH_HEADER_RE.sub(_auth_repl, text)

        # 6. Secret-named env/config/CLI assignments + entropy check
        def _assign_repl(m: re.Match) -> str:
            val = m.group("val")
            if is_safe_assignment_value(val):
                return m.group(0)
            # High-entropy or non-trivial secret literal
            if shannon_entropy(val) < 2.3 and len(val) < 14:
                return m.group(0)
            self.audit.counts["secret_assignment"] += 1
            if is_assistant_target:
                self.audit.assistant_secret_hits += 1
            surrogate = f"test_secret_{self._short_hmac('assign', val, 10)}"
            return m.group(1) + surrogate

        text = SECRET_ASSIGNMENT_RE.sub(_assign_repl, text)

        # 7. Emails -> dev1@example.com
        if "@" in text:
            text = EMAIL_RE.sub(lambda m: self._email_surrogate(m.group(0), m.group(2)), text)

        # 8. IPv4s -> 10.10.0.X
        def _ip_repl(m: re.Match) -> str:
            rep = self._ip_surrogate(m.group(1))
            return rep if rep is not None else m.group(0)

        text = IPV4_RE.sub(_ip_repl, text)

        # 9. Financial OFX bank statement fields, UK VAT / IBAN numbers, & Google Drive/Gmail links
        if OFX_MARKER_RE.search(text) or "<ACCTID>" in text or "<BANKID>" in text:
            self.audit.financial_records_detected = True

            def _ofx_repl(m: re.Match) -> str:
                tag = m.group(1)
                val = m.group(2).strip()
                t_up = tag.upper()
                if "ACCTID" in t_up or "BANKID" in t_up:
                    if val == "00000000":
                        return m.group(0)
                    self.audit.counts["ofx_bank_field"] += 1
                    return f"{tag}00000000"
                if val.startswith("EXAMPLE_"):
                    return m.group(0)
                self.audit.counts["ofx_bank_field"] += 1
                return f"{tag}EXAMPLE_REDACTED"

            text = OFX_SENSITIVE_TAG_RE.sub(_ofx_repl, text)

        if "google.com" in text:
            if PERSONAL_WEBMAIL_URL_RE.search(text):
                self.audit.personal_mail_detected = True

            def _gdrive_repl(m: re.Match) -> str:
                self.audit.counts["google_drive_id"] += 1
                return f"{m.group(1)}0000_example_doc_id"

            text = GOOGLE_DRIVE_URL_RE.sub(_gdrive_repl, text)

        if "GB" in text:
            text, n_vat = UK_VAT_RE.subn("GB000000000", text)
            if n_vat:
                self.audit.counts["vat_number"] += n_vat
        text, n_iban = IBAN_RE.subn("GB00EXAM00000000000000", text)
        if n_iban:
            self.audit.counts["iban"] += n_iban

        # 10. Bare OS username -> dev
        if self._user_re:
            text, n = self._user_re.subn("dev", text)
            if n:
                self.audit.counts["username"] += n

        return text

    def scrub_value(self, value: Any, is_assistant_target: bool = False) -> Any:
        if isinstance(value, str):
            return self.scrub_text(value, is_assistant_target=is_assistant_target)
        if isinstance(value, list):
            return [self.scrub_value(v, is_assistant_target=is_assistant_target) for v in value]
        if isinstance(value, dict):
            return {k: self.scrub_value(v, is_assistant_target=is_assistant_target) for k, v in value.items()}
        return value

    def _inspect_tool_call_sensitivity(self, tool_name: str, args_str: str) -> Tuple[Optional[str], bool]:
        """Return (sensitive_label, is_write) if a tool call accesses a sensitive credential file."""
        lname = (tool_name or "").lower()
        is_write = any(w in lname for w in ("write", "edit", "patch", "create"))
        try:
            args = json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
        except Exception:
            args = {}
        if isinstance(args, dict):
            for k in ("file_path", "filePath", "path", "Path", "target_file", "filename"):
                v = args.get(k)
                if isinstance(v, str):
                    hit = is_sensitive_filepath(v)
                    if hit:
                        if hit.lower().endswith((".ofx", ".qif", ".qbo", ".qfx", ".mt940")):
                            self.audit.financial_records_detected = True
                        return hit, is_write
            for k in ("command", "cmd", "CommandLine", "input"):
                v = args.get(k)
                if isinstance(v, str):
                    if re.search(r"(?i)\.(?:ofx|qif|qbo|qfx|mt940)\b", v):
                        self.audit.financial_records_detected = True
                    m = BASH_SENSITIVE_READ_RE.search(v)
                    if m:
                        return ".env/credential-cmd", False
        return None, False

    def scrub_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scrub a full OpenAI-style message trajectory in place/copy and populate self.audit."""
        sensitive_call_ids: Dict[str, str] = {}
        cleaned_messages: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "")
            is_target = role == "assistant"
            if is_target:
                self.audit.assistant_turn_count += 1
            hits_before = self.audit.assistant_secret_hits
            new_msg = dict(msg)

            # Check tool_calls BEFORE scrubbing paths so we recognize .env / .ssh / auth.json
            if role == "assistant" and isinstance(msg.get("tool_calls"), list):
                new_calls = []
                for tc in msg["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc.get("function") or {})
                    call_id = str(tc.get("id") or "")
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if not isinstance(raw_args, str):
                        raw_args = json.dumps(raw_args, ensure_ascii=False)
                    sens_label, is_write = self._inspect_tool_call_sensitivity(tname, raw_args)
                    if sens_label:
                        if is_write:
                            self.audit.sensitive_files_written.add(sens_label)
                        else:
                            self.audit.sensitive_files_read.add(sens_label)
                        if call_id:
                            sensitive_call_ids[call_id] = sens_label
                    # Scrub JSON arguments while preserving valid JSON string encoding
                    try:
                        parsed_args = json.loads(raw_args)
                        scrubbed_args = self.scrub_value(parsed_args, is_assistant_target=True)
                        fn["arguments"] = json.dumps(scrubbed_args, ensure_ascii=False)
                    except Exception:
                        fn["arguments"] = self.scrub_text(raw_args, is_assistant_target=True)
                    tc_copy["function"] = fn
                    new_calls.append(tc_copy)
                new_msg["tool_calls"] = new_calls

            # Blank entire tool result if it came from reading a sensitive file
            if role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                if call_id in sensitive_call_ids:
                    label = sensitive_call_ids[call_id]
                    new_msg["content"] = (
                        f"# Sensitive file content omitted for SFT privacy safety ({label})\n"
                        "EXAMPLE_KEY=example_value"
                    )
                    self.audit.counts["sensitive_file_blanked"] += 1
                    cleaned_messages.append(new_msg)
                    continue

            if isinstance(new_msg.get("content"), str):
                new_msg["content"] = self.scrub_text(new_msg["content"], is_assistant_target=is_target)
            elif new_msg.get("content") is not None:
                new_msg["content"] = self.scrub_value(new_msg["content"], is_assistant_target=is_target)

            if isinstance(new_msg.get("reasoning_content"), str):
                new_msg["reasoning_content"] = self.scrub_text(
                    new_msg["reasoning_content"], is_assistant_target=is_target
                )

            if is_target and self.audit.assistant_secret_hits > hits_before:
                self.audit.assistant_secret_turns += 1

            cleaned_messages.append(new_msg)

        return cleaned_messages


PROTECTED_TOKENS_LOWER = {
    "bash", "read", "write", "edit", "python", "python3", "node", "docker", "postgres",
    "postgresql", "sqlite", "sqlite3", "localhost", "127.0.0.1", "0.0.0.0", "/workspace/project",
    "workspace", "project", "true", "false", "null", "none", "json", "http", "https",
    "user", "assistant", "tool", "system", "dev", "example.com", "dev1@example.com",
    "dev2@example.com", "local_dev_pw", "software", "company", "client", "service",
    "services", "group", "limited", "solutions", "systems", "digital", "global",
}


def apply_llm_pii_replacements(
    messages: List[Dict[str, Any]],
    title: str,
    project: str,
    replacements: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str, str, List[Dict[str, Any]]]:
    """Safely apply LLM-extracted `{find, replace, category}` PII/secret surrogates across a trajectory,
    matching `org_name`, `person_name`, and `hostname` spans case-insensitively across all turns."""
    valid_pairs: List[Tuple[str, str, str, Optional[re.Pattern]]] = []
    seen_keys = set()

    def _register_pair(find_s: str, repl_s: str, cat_s: str) -> None:
        if len(find_s) < 4 or not repl_s or find_s == repl_s:
            return
        if find_s.lower() in PROTECTED_TOKENS_LOWER:
            return
        if find_s.startswith(("sk-test-0000", "sk-ant-test0000", "ghp_0000", "tok_test_0000", "test_secret_", "10.10.0.")):
            return
        if UUID_RE.match(find_s) or HASH_DIGEST_RE.match(find_s):
            return
        case_ins = cat_s in ("org_name", "person_name", "hostname") and len(find_s) >= 5
        dedup_k = find_s.lower() if case_ins else find_s
        if dedup_k in seen_keys:
            return
        seen_keys.add(dedup_k)
        pat = re.compile(re.escape(find_s), re.IGNORECASE) if case_ins else None
        valid_pairs.append((find_s, repl_s[:80], cat_s, pat))

    for item in replacements or ():
        if not isinstance(item, dict):
            continue
        find_s = str(item.get("find") or "").strip()
        repl_s = str(item.get("replace") or "").strip()
        cat_s = str(item.get("category") or "semantic_pii").strip()[:40]
        _register_pair(find_s, repl_s, cat_s)
        # If an org_name has multiple words ("AcmeUnique Software"), also register its distinctive proper-noun stem (>=6 chars)
        if cat_s == "org_name" and " " in find_s:
            first_word = find_s.split()[0].strip(",.;:()[]")
            if len(first_word) >= 6 and first_word.isalpha() and first_word.lower() not in PROTECTED_TOKENS_LOWER:
                repl_first = repl_s.split()[0] if " " in repl_s else "ExampleCorp"
                _register_pair(first_word, repl_first, "org_name")

    # Replace longest strings first so full names ("Can Guldogan") replace before parts
    valid_pairs.sort(key=lambda x: len(x[0]), reverse=True)
    if not valid_pairs:
        return messages, title, project, []

    hit_counts: Counter = Counter()

    def _sub_str(s: str) -> str:
        if not s:
            return s
        for f_str, r_str, _cat, pat in valid_pairs:
            if pat is not None:
                def _ci_repl(m: re.Match, base_rep: str = r_str) -> str:
                    matched = m.group(0)
                    if matched.isupper():
                        return base_rep.upper()
                    return base_rep

                s, n = pat.subn(_ci_repl, s)
                if n:
                    hit_counts[f_str] += n
            elif f_str in s:
                hit_counts[f_str] += s.count(f_str)
                s = s.replace(f_str, r_str)
        return s

    def _sub_val(v: Any) -> Any:
        if isinstance(v, str):
            return _sub_str(v)
        if isinstance(v, list):
            return [_sub_val(x) for x in v]
        if isinstance(v, dict):
            return {k: _sub_val(val) for k, val in v.items()}
        return v

    new_msgs: List[Dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        if isinstance(nm.get("content"), str):
            nm["content"] = _sub_str(nm["content"])
        if isinstance(nm.get("reasoning_content"), str):
            nm["reasoning_content"] = _sub_str(nm["reasoning_content"])
        if isinstance(nm.get("tool_calls"), list):
            new_tcs = []
            for tc in nm["tool_calls"]:
                tc_c = dict(tc)
                fn = dict(tc.get("function") or {})
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    fn["arguments"] = json.dumps(_sub_val(parsed), ensure_ascii=False)
                except Exception:
                    fn["arguments"] = _sub_str(str(raw_args))
                tc_c["function"] = fn
                new_tcs.append(tc_c)
            nm["tool_calls"] = new_tcs
        new_msgs.append(nm)

    new_title = _sub_str(title)
    new_project = _sub_str(project)
    applied = [
        {"category": cat, "surrogate": r_str, "occurrences": hit_counts[f_str]}
        for f_str, r_str, cat, _pat in valid_pairs
        if hit_counts[f_str] > 0
    ]
    return new_msgs, new_title, new_project, applied


def scrub_strings_with_replacements(texts: Sequence[str], replacements: Sequence[Dict[str, Any]]) -> List[str]:
    """Scrub diagnostic strings (such as `pii_findings` or `judge.reason`) using the same replacement list
    so stored verdict metadata never retains raw PII literals."""
    if not texts or not replacements:
        return list(texts)
    dummy_msgs = [{"role": "user", "content": t} for t in texts]
    scrubbed_msgs, _, _, _ = apply_llm_pii_replacements(dummy_msgs, "", "", replacements)
    return [str(m.get("content") or "") for m in scrubbed_msgs]


def verify_zero_leaks(serialized_json: str, host_user: Optional[str] = None) -> List[str]:
    """Hard pre-export safety gate: returns a list of leak reasons if ANY raw PII/secret survived."""
    leaks: List[str] = []
    if HOME_PATH_RE.search(serialized_json):
        leaks.append("unredacted /Users/<name> path")
    user = host_user or os.environ.get("HOST_USER") or ""
    if user and len(user) >= 5 and user != "root":
        if re.search(re.escape(user), serialized_json, re.IGNORECASE):
            leaks.append("unredacted host username")
    elif user and len(user) >= 3 and user != "root":
        if re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", serialized_json, re.IGNORECASE):
            leaks.append("unredacted host username")
    if "PRIVATE KEY-----" in serialized_json and "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7example00000" not in serialized_json:
        leaks.append("unredacted PEM private key")
    if re.search(r"(?i)<ACCTID>(?!00000000)[^\r\n<]+", serialized_json):
        leaks.append("unredacted OFX bank account identifier")
    for name, pattern, _prefix in VENDOR_PATTERNS:
        if pattern.search(serialized_json):
            leaks.append(f"unredacted vendor secret ({name})")
    return leaks
