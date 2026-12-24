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

from functools import lru_cache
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
    (?:
        \b(?:cat|head|tail|less|more|bat|sed|awk|grep|rg|source|cp|mv|strings|python3?)\b
        |(?<![A-Za-z0-9._/-])\.(?=\s)
    )
    [^\n;|&]*?
    (?:
        (?<![A-Za-z0-9._-])\.env(?:\.(?!example\b|sample\b|template\b)[A-Za-z0-9._-]+)?(?![A-Za-z0-9._-])
        |\bid_(?:rsa|ed25519|ecdsa|dsa)\b
        |/\.ssh/[A-Za-z0-9._-]+
        |/\.aws/credentials\b
        |copilot-auth/[A-Za-z0-9._-]+
        |\bauth\.json\b
        |\.(?:pem|key|p12|pfx|ofx|qif|qbo|qfx|mt940)\b
    )
    """
)
_BASH_SENSITIVE_LITERALS: Tuple[str, ...] = (
    ".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
    "/.ssh/", "/.aws/", "copilot-auth/", "auth.json",
    ".pem", ".key", ".p12", ".pfx", ".ofx", ".qif", ".qbo", ".qfx", ".mt940",
)
_FIN_EXT_LITERALS: Tuple[str, ...] = (".ofx", ".qif", ".qbo", ".qfx", ".mt940")
_FIN_EXT_RE = re.compile(r"(?i)\.(?:ofx|qif|qbo|qfx|mt940)\b")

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

# Fast C-level literal pre-guards (zero false negatives; avoids scanning 18+ complex regexes on clean code)
_VENDOR_LITERALS: Tuple[str, ...] = (
    "sk-", "sk_", "rk_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_",
    "glpat-", "hf_", "AKIA", "ASIA", "AIza", "ya29.", "xox", "tskey-",
    "npm_", "pypi-", "dckr_pat_", "eyJ", "pkgs.dev.azure.com", "TGB_", "EDP_",
)
_PHONE_PREFIXES: Tuple[str, ...] = (
    "+44", "+1", "+33", "+49", "+90", "+31", "+34", "+39", "+41", "+61", "+353", "07",
)
_SECRET_ASSIGN_KW_RE = re.compile(
    r"(?i)(?:--(?:api-key|apikey|token|access-token|auth-token|password|passwd|secret|client-secret)\s"
    r"|(?:api[_-]?key|access[_-]?token|auth[_-]?token|ingest[_-]?token|refresh[_-]?token|client[_-]?secret"
    r"|private[_-]?key|secret[_-]?key|account[_-]?key|shared[_-]?access[_-]?key|jwt[_-]?secret"
    r"|signing[_-]?key|connection[_-]?secret|password|passwd|db[_-]?pass|pgpassword|master[_-]?key|bearer[_-]?token))"
)
_MAC_OR_IPV6_HINT_RE = re.compile(r"(?:^|[^A-Za-z0-9_])[0-9A-Fa-f]{1,4}:(?::|[0-9A-Fa-f]{1,4}:)")
_FOUR_DIGITS_RE = re.compile(r"\d{4}")
_IBAN_HINT_RE = re.compile(r"\b[A-Z]{2}\d{2}")
_UK_NI_HINT_RE = re.compile(r"\b[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s*\d{2}")
_WS_RE = re.compile(r"\s+")
_NON_DIGITS_RE = re.compile(r"\D+")
_IBAN_COMPACT_RE = re.compile(r"[A-Z]{2}\d{2}[A-Z]{4}\d{14,22}")
_ACCTID_LEAK_RE = re.compile(r"(?i)<ACCTID>(?!00000000)[^\r\n<]+")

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
IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?!\s*EXAM0000)(?:[A-Z]{4}\d{14,22}|(?:\s+[A-Z0-9]{4}){3,7}(?:\s+[A-Z0-9]{1,4})?)\b"
)

# Presidio-style mathematical checksum & structured PII recognizers (Credit Card Luhn, UK NI, Sort Code, SSN, E.164/UK Phone)
CREDIT_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9._/-])(?:"
    r"(?!4111[- ]1111[- ]1111[- ]1111)(?:\d{4}[- ]){3}\d{4}"
    r"|\d{4}[- ]\d{6}[- ]\d{5}"
    r"|(?!4111111111111111)(?:4\d{15}|5[1-5]\d{14}|3[47]\d{13}|6011\d{12})"
    r")(?![A-Za-z0-9._/-])"
)
UK_NI_RE = re.compile(
    r"\b(?!BG|GB|NK|KN|TN|NT|ZZ|QQ)(?:"
    r"[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s+\d{2}\s+\d{2}\s+\d{2}\s+[A-D]"
    r"|(?=[A-Z]{2}\d{6}[A-D]\b)(?![A-F]{2}\d{6}[A-D]\b)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\d{6}[A-D]"
    r")\b"
)
UK_SORT_CODE_CONTEXT_RE = re.compile(
    r"(?i)\b(sort[\s_-]*code\s*[:=#-]?\s*)(?!00-00-00)(\d{2}-\d{2}-\d{2})\b"
)
US_SSN_CONTEXT_RE = re.compile(
    r"(?i)\b((?:ssn|social\s+security(?:\s+number)?)\s*[:=#-]?\s*)(?!000-00-0000)(\d{3}-\d{2}-\d{4})\b"
)
UK_NHS_CONTEXT_RE = re.compile(
    r"(?i)\b(nhs(?:\s*(?:no|num|number|id))?\s*[:=#-]?\s*)(?!999[\s-]?999[\s-]?9999)(\d{3}[\s-]?\d{3}[\s-]?\d{4})\b"
)
PHONE_RE = re.compile(
    r"(?:(?<![A-Za-z0-9+])\+(?:44|1|33|49|90|31|34|39|41|61|353)(?!\s*1632\s*960)[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b"
    r"|\b07(?!700[\s.-]?900)\d{3}[\s.-]?\d{6}\b)"
)
MAC_ADDRESS_RE = re.compile(
    r"(?<![A-Za-z0-9:-])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![A-Za-z0-9:-])"
)
IPV6_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9:_.-])[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![A-Za-z0-9:_.-])"
)
AZURE_SAS_SIG_RE = re.compile(
    r"([?&]sig=)(?!0000_example_sas_sig)([A-Za-z0-9%+/=-]{20,})"
)
DUMMY_B64_ACCOUNT_KEY = "dGVzdF9hY2NvdW50X2tleV8wMDAwMDAwMDAwMDAwMDA="

try:
    from faker import Faker as _FakerClass
except Exception:  # pragma: no cover - pure-stdlib fallback when running outside Docker
    _FakerClass = None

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
        (?:\b(?P<key>[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|ingest[_-]?token|refresh[_-]?token|client[_-]?secret|private[_-]?key|secret[_-]?key|account[_-]?key|shared[_-]?access[_-]?key|jwt[_-]?secret|signing[_-]?key|connection[_-]?secret|password|passwd|db[_-]?pass|pgpassword|master[_-]?key|bearer[_-]?token))\b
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
    DUMMY_B64_ACCOUNT_KEY.lower(),
}


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_valid_luhn(raw: str) -> bool:
    """Presidio-style Luhn mod-10 checksum validator for payment cards."""
    digits = [int(ch) for ch in raw if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) <= 1 or "".join(str(d) for d in digits) == "4111111111111111":
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def is_valid_iban_mod97(raw: str) -> bool:
    """Presidio-style ISO-13616 mod-97 validator for compact or space-grouped IBANs."""
    compact = re.sub(r"\s+", "", raw).upper()
    if not (15 <= len(compact) <= 34) or not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    if compact.startswith("GB00EXAM"):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric_parts: List[str] = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        elif "A" <= ch <= "Z":
            numeric_parts.append(str(ord(ch) - 55))
        else:
            return False
    return int("".join(numeric_parts)) % 97 == 1


def is_valid_uk_nhs_mod11(raw: str) -> bool:
    """Presidio `UkNhsRecognizer` Modulus-11 checksum validator for 10-digit UK NHS numbers."""
    digits = [int(ch) for ch in raw if ch.isdigit()]
    if len(digits) != 10 or len(set(digits)) <= 1:
        return False
    weights = (10, 9, 8, 7, 6, 5, 4, 3, 2)
    total = sum(d * w for d, w in zip(digits[:9], weights))
    rem = total % 11
    check = 11 - rem
    if check == 11:
        check = 0
    if check == 10:
        return False
    return check == digits[9]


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
        ner_scanner: Any = None,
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
        self._ipv6_map: Dict[str, str] = {}
        self._mac_map: Dict[str, str] = {}
        self._phone_map: Dict[str, str] = {}
        self._ner_vault: Dict[str, str] = {}
        self._ner_counts: Counter = Counter()
        self._rust_fw: Any = None
        self._rust_shadow_fw: Any = None
        self._in_py_scrub_messages: bool = False
        if ner_scanner is not None:
            self._ner_scanner = ner_scanner
        else:
            try:
                from .privacy_ner import get_default_ner_scanner

                self._ner_scanner = get_default_ner_scanner()
            except Exception:
                self._ner_scanner = None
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

    def _ipv6_surrogate(self, ip_str: str) -> Optional[str]:
        try:
            ip6 = ipaddress.IPv6Address(ip_str)
        except ipaddress.AddressValueError:
            return None
        # Preserve loopback (::1), unspecified (::), link-local (fe80::), multicast, and RFC-3849 doc subnet (2001:db8::/32)
        if ip6.is_loopback or ip6.is_unspecified or ip6.is_link_local or ip6.is_multicast:
            return None
        norm = ip6.compressed.lower()
        if norm.startswith("2001:db8:"):
            return None
        if norm not in self._ipv6_map:
            idx = len(self._ipv6_map) + 10
            self._ipv6_map[norm] = f"2001:db8::{idx:x}"
        self.audit.counts["ipv6_address"] += 1
        return self._ipv6_map[norm]

    def _mac_surrogate(self, mac_str: str) -> Optional[str]:
        norm = mac_str.lower()
        if norm in ("00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff") or norm.startswith("00:53:00:"):
            return None
        if norm not in self._mac_map:
            idx = (len(self._mac_map) % 230) + 16
            # RFC-7042 documentation MAC block: 00:53:00:xx:xx:xx
            self._mac_map[norm] = f"00:53:00:00:00:{idx:02x}"
        self.audit.counts["mac_address"] += 1
        return self._mac_map[norm]

    def scrub_text(self, text: str, is_assistant_target: bool = False) -> str:
        if not text:
            return text
        orig_text = text
        rust_mode = "off"
        if not self._in_py_scrub_messages:
            from .rust_bridge import get_rust_mode

            rust_mode = get_rust_mode("ATC_RUST_PRIVACY")
            if rust_mode == "on":
                rfw = self._get_rust_fw(shadow=False)
                out = rfw.scrub_text(text, is_assistant_target=is_assistant_target)
                self._sync_rust_audit(json.loads(rfw.audit_json()))
                if self._ner_scanner is not None:
                    before_ner = Counter(self._ner_counts)
                    out = self._ner_scanner.scrub_text_with_vault(out, self._ner_vault, self._ner_counts)
                    for k, v in self._ner_counts.items():
                        diff = v - before_ner.get(k, 0)
                        if diff:
                            self.audit.counts[k] += diff
                return out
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

        # 3. Vendor API keys & tokens -> format-preserving test tokens (fast C-level literal pre-guard)
        if any(lit in text for lit in _VENDOR_LITERALS):
            for name, pattern, prefix in VENDOR_PATTERNS:
                if not pattern.search(text):
                    continue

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

        # Single lowercase copy for cheap C-level substring guards across auth/secret/context-PII regexes
        text_low = text.lower()

        # 4. URI embedded passwords (postgres://user:pass@host)
        if "://" in text and "@" in text:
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
        if "bearer" in text_low or "authorization" in text_low:
            def _auth_repl(m: re.Match) -> str:
                self.audit.counts["auth_header"] += 1
                if is_assistant_target:
                    self.audit.assistant_secret_hits += 1
                prefix = m.group(1)
                if prefix.lower().endswith("basic"):
                    return f"{prefix} dGVzdDp0ZXN0"
                return f"{prefix} tok_test_0000{self._short_hmac('bearer', m.group(2), 12)}"

            text = AUTH_HEADER_RE.sub(_auth_repl, text)

        # 6. Secret-named env/config/CLI assignments + entropy check (keyword pre-guard + line-scoped matching
        #    eliminates O(N) identifier backtracking across large multi-KB source/tool outputs)
        if ("key" in text_low or "token" in text_low or "secret" in text_low or "pass" in text_low) and _SECRET_ASSIGN_KW_RE.search(text):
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
                key_low = (m.group("key") or "").lower()
                if key_low.endswith(("accountkey", "account_key", "account-key", "sharedaccesskey", "shared_access_key", "shared-access-key")):
                    return m.group(1) + DUMMY_B64_ACCOUNT_KEY
                surrogate = f"test_secret_{self._short_hmac('assign', val, 10)}"
                return m.group(1) + surrogate

            if len(text) > 1024 and "\n" in text:
                text = "".join(
                    SECRET_ASSIGNMENT_RE.sub(_assign_repl, ln) if _SECRET_ASSIGN_KW_RE.search(ln) else ln
                    for ln in text.splitlines(keepends=True)
                )
            else:
                text = SECRET_ASSIGNMENT_RE.sub(_assign_repl, text)

        if "sig=" in text:
            def _sas_repl(m: re.Match) -> str:
                self.audit.counts["azure_sas_sig"] += 1
                if is_assistant_target:
                    self.audit.assistant_secret_hits += 1
                return f"{m.group(1)}0000_example_sas_sig"

            text = AZURE_SAS_SIG_RE.sub(_sas_repl, text)

        # 7. Emails -> dev1@example.com
        if "@" in text:
            text = EMAIL_RE.sub(lambda m: self._email_surrogate(m.group(0), m.group(2)), text)

        # 8. IPv4, IPv6, and MAC hardware addresses (Presidio IpRecognizer & MacAddressRecognizer)
        if "." in text:
            def _ip_repl(m: re.Match) -> str:
                rep = self._ip_surrogate(m.group(1))
                return rep if rep is not None else m.group(0)

            text = IPV4_RE.sub(_ip_repl, text)

        if ":" in text and ("::" in text or text.count(":") >= 5) and _MAC_OR_IPV6_HINT_RE.search(text):
            if text.count(":") >= 5:
                def _mac_repl(m: re.Match) -> str:
                    rep = self._mac_surrogate(m.group(0))
                    return rep if rep is not None else m.group(0)

                text = MAC_ADDRESS_RE.sub(_mac_repl, text)

            if "::" in text or text.count(":") >= 7:
                def _ipv6_repl(m: re.Match) -> str:
                    rep = self._ipv6_surrogate(m.group(0))
                    return rep if rep is not None else m.group(0)

                text = IPV6_CANDIDATE_RE.sub(_ipv6_repl, text)

        # 9. Financial OFX bank statement fields, UK VAT / IBAN numbers, & Google Drive/Gmail links
        if "<" in text and (OFX_MARKER_RE.search(text) or "<ACCTID>" in text or "<BANKID>" in text):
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

        if _IBAN_HINT_RE.search(text):
            def _iban_repl(m: re.Match) -> str:
                cand = m.group(0)
                compact = _WS_RE.sub("", cand)
                if not (is_valid_iban_mod97(compact) or _IBAN_COMPACT_RE.fullmatch(compact)):
                    return cand
                self.audit.counts["iban"] += 1
                self.audit.financial_records_detected = True
                return "GB00EXAM00000000000000"

            text = IBAN_RE.sub(_iban_repl, text)

        # 9b. Presidio-style checksum & context recognizers (Luhn Credit Cards, UK NI, Sort Code, SSN, Phone)
        if _FOUR_DIGITS_RE.search(text):
            def _cc_repl(m: re.Match) -> str:
                cand = m.group(0)
                if not is_valid_luhn(cand):
                    return cand
                self.audit.counts["credit_card"] += 1
                return "4111-1111-1111-1111"

            text = CREDIT_CARD_RE.sub(_cc_repl, text)

        if _UK_NI_HINT_RE.search(text):
            text, n_ni = UK_NI_RE.subn("QQ123456C", text)
            if n_ni:
                self.audit.counts["uk_ni_number"] += n_ni

        if "sort" in text_low:
            text, n_sc = UK_SORT_CODE_CONTEXT_RE.subn(r"\g<1>00-00-00", text)
            if n_sc:
                self.audit.counts["uk_sort_code"] += n_sc
                self.audit.financial_records_detected = True

        if "ssn" in text_low or "social" in text_low:
            text, n_ssn = US_SSN_CONTEXT_RE.subn(r"\g<1>000-00-0000", text)
            if n_ssn:
                self.audit.counts["us_ssn"] += n_ssn

        if "nhs" in text_low:
            def _nhs_repl(m: re.Match) -> str:
                if not is_valid_uk_nhs_mod11(m.group(2)):
                    return m.group(0)
                self.audit.counts["uk_nhs_number"] += 1
                return f"{m.group(1)}999 999 9999"

            text = UK_NHS_CONTEXT_RE.sub(_nhs_repl, text)

        if any(p in text for p in _PHONE_PREFIXES):
            def _phone_repl(m: re.Match) -> str:
                raw_p = m.group(0)
                digits_key = _NON_DIGITS_RE.sub("", raw_p)
                if len(digits_key) < 10 or len(digits_key) > 15:
                    return raw_p
                if digits_key not in self._phone_map:
                    idx = (len(self._phone_map) % 890) + 100
                    # Ofcom officially reserved non-routable drama range: +44 1632 960100..960989
                    self._phone_map[digits_key] = f"+44 1632 960{idx}"
                self.audit.counts["phone_number"] += 1
                return self._phone_map[digits_key]

            text = PHONE_RE.sub(_phone_repl, text)

        # 10. Bare OS username -> dev
        if self._user_re:
            text, n = self._user_re.subn("dev", text)
            if n:
                self.audit.counts["username"] += n

        # 11. Optional Local NER PII fallback (only active when LOCAL_NER_PII_ENABLED=true or injected)
        if self._ner_scanner is not None:
            text = self._ner_scanner.scrub_text_with_vault(text, self._ner_vault, self.audit.counts)
        elif rust_mode == "shadow" and not self._in_py_scrub_messages:
            from .rust_bridge import log as _rust_log

            try:
                rs_out = self._get_rust_fw(shadow=True).scrub_text(
                    orig_text, is_assistant_target=is_assistant_target
                )
                if rs_out != text:
                    _rust_log.warning(
                        "ATC_RUST_PRIVACY scrub_text shadow diff on session=%s",
                        self.session_id,
                    )
            except Exception as exc:
                _rust_log.warning("ATC_RUST_PRIVACY scrub_text shadow error on session=%s: %s", self.session_id, exc)

        return text

    def scrub_value(self, value: Any, is_assistant_target: bool = False) -> Any:
        if isinstance(value, str):
            return self.scrub_text(value, is_assistant_target=is_assistant_target)
        if isinstance(value, list):
            return [self.scrub_value(v, is_assistant_target=is_assistant_target) for v in value]
        if isinstance(value, dict):
            return {k: self.scrub_value(v, is_assistant_target=is_assistant_target) for k, v in value.items()}
        return value

    def _inspect_tool_call_sensitivity(self, tool_name: str, args_str: Any) -> Tuple[Optional[str], bool]:
        """Return (sensitive_label, is_write) if a tool call accesses a sensitive credential file."""
        lname = (tool_name or "").lower()
        is_write = any(w in lname for w in ("write", "edit", "patch", "create"))
        if isinstance(args_str, dict):
            args = args_str
        else:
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
                        if hit.lower().endswith(_FIN_EXT_LITERALS):
                            self.audit.financial_records_detected = True
                        return hit, is_write
            for k in ("command", "cmd", "CommandLine", "input"):
                v = args.get(k)
                if isinstance(v, str) and v:
                    v_low = v.lower()
                    if any(ext in v_low for ext in _FIN_EXT_LITERALS) and _FIN_EXT_RE.search(v):
                        self.audit.financial_records_detected = True
                    if any(lit in v_low for lit in _BASH_SENSITIVE_LITERALS) and BASH_SENSITIVE_READ_RE.search(v):
                        return ".env/credential-cmd", False
        return None, False

    def _get_rust_fw(self, *, shadow: bool = False) -> Any:
        attr = "_rust_shadow_fw" if shadow else "_rust_fw"
        rfw = getattr(self, attr, None)
        if rfw is None:
            from .rust_bridge import get_native_module

            rfw = get_native_module().RustPrivacyFirewall(
                self.session_id,
                None,
                list(self.roots),
                self.host_home or None,
                self.host_user or None,
                self.salt.decode("utf-8", errors="replace"),
            )
            setattr(self, attr, rfw)
        return rfw

    def _sync_rust_audit(self, audit_dict: Dict[str, Any]) -> None:
        self.audit.counts = Counter(audit_dict.get("redaction_counts") or {})
        if self._ner_counts:
            self.audit.counts.update(self._ner_counts)
        self.audit.assistant_secret_hits = int(audit_dict.get("assistant_secret_hits") or 0)
        self.audit.assistant_secret_turns = int(audit_dict.get("assistant_secret_turns") or 0)
        self.audit.assistant_turn_count = int(audit_dict.get("assistant_turn_count") or 0)
        self.audit.sensitive_files_read = set(audit_dict.get("sensitive_files_read") or ())
        self.audit.sensitive_files_written = set(audit_dict.get("sensitive_files_written") or ())
        self.audit.financial_records_detected = bool(audit_dict.get("financial_records_detected"))
        self.audit.personal_mail_detected = bool(audit_dict.get("personal_mail_detected"))

    def _run_rust_scrub_messages(
        self, messages: List[Dict[str, Any]], *, shadow: bool = False
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rfw = self._get_rust_fw(shadow=shadow)
        cleaned_json, audit_json = rfw.scrub_messages_json(json.dumps(messages, ensure_ascii=False))
        return json.loads(cleaned_json), json.loads(audit_json)

    def scrub_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scrub a full OpenAI-style message trajectory in place/copy and populate self.audit."""
        from .rust_bridge import get_rust_mode, log as _rust_log

        rust_mode = get_rust_mode("ATC_RUST_PRIVACY")
        if rust_mode == "on":
            cleaned_messages, audit_dict = self._run_rust_scrub_messages(messages, shadow=False)
            self._sync_rust_audit(audit_dict)
            if self._ner_scanner is not None:
                before_ner = Counter(self._ner_counts)
                for msg in cleaned_messages:
                    if isinstance(msg.get("content"), str):
                        msg["content"] = self._ner_scanner.scrub_text_with_vault(
                            msg["content"], self._ner_vault, self._ner_counts
                        )
                    if isinstance(msg.get("reasoning_content"), str):
                        msg["reasoning_content"] = self._ner_scanner.scrub_text_with_vault(
                            msg["reasoning_content"], self._ner_vault, self._ner_counts
                        )
                for k, v in self._ner_counts.items():
                    diff = v - before_ner.get(k, 0)
                    if diff:
                        self.audit.counts[k] += diff
            return cleaned_messages

        sensitive_call_ids: Dict[str, str] = {}
        cleaned_messages: List[Dict[str, Any]] = []

        self._in_py_scrub_messages = True
        try:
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
                        parsed_ok = False
                        parsed_args: Any = None
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args)
                                parsed_ok = True
                            except Exception:
                                parsed_ok = False
                        else:
                            parsed_args = raw_args
                            parsed_ok = True

                        sens_label, is_write = self._inspect_tool_call_sensitivity(
                            tname, parsed_args if parsed_ok else raw_args
                        )
                        if sens_label:
                            if is_write:
                                self.audit.sensitive_files_written.add(sens_label)
                            else:
                                self.audit.sensitive_files_read.add(sens_label)
                            if call_id:
                                sensitive_call_ids[call_id] = sens_label
                        # Scrub JSON arguments while preserving valid JSON string encoding
                        if parsed_ok:
                            scrubbed_args = self.scrub_value(parsed_args, is_assistant_target=True)
                            fn["arguments"] = json.dumps(scrubbed_args, ensure_ascii=False)
                        else:
                            fn["arguments"] = self.scrub_text(str(raw_args), is_assistant_target=True)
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
        finally:
            self._in_py_scrub_messages = False

        if rust_mode == "shadow" and self._ner_scanner is None:
            try:
                rust_msgs, rust_audit = self._run_rust_scrub_messages(messages, shadow=True)
                py_audit = self.audit.to_dict()
                if (
                    rust_msgs != cleaned_messages
                    or rust_audit.get("privacy_quarantine") != py_audit.get("privacy_quarantine")
                    or rust_audit.get("redaction_counts") != py_audit.get("redaction_counts")
                ):
                    _rust_log.warning(
                        "ATC_RUST_PRIVACY shadow diff on session=%s py_quar=%s rs_quar=%s py_counts=%s rs_counts=%s",
                        self.session_id,
                        py_audit.get("privacy_quarantine"),
                        rust_audit.get("privacy_quarantine"),
                        py_audit.get("redaction_counts"),
                        rust_audit.get("redaction_counts"),
                    )
            except Exception as exc:
                _rust_log.warning("ATC_RUST_PRIVACY shadow error on session=%s: %s", self.session_id, exc)

        return cleaned_messages


PROTECTED_TOKENS_LOWER = {
    "bash", "read", "write", "edit", "python", "python3", "node", "docker", "postgres",
    "postgresql", "sqlite", "sqlite3", "localhost", "127.0.0.1", "0.0.0.0", "/workspace/project",
    "workspace", "project", "true", "false", "null", "none", "json", "http", "https",
    "user", "assistant", "tool", "system", "dev", "example.com", "dev1@example.com",
    "dev2@example.com", "local_dev_pw", "software", "company", "client", "service",
    "services", "group", "limited", "solutions", "systems", "digital", "global",
    # Common .NET + React / JS / Python ecosystem tokens that must never be treated as person/org PII
    "dotnet", "aspnet", "csharp", "xunit", "nunit", "mstest", "mediatr", "polly", "serilog",
    "efcore", "npgsql", "dapper", "bogus", "fluentvalidation", "automapper", "scalar", "swagger",
    "openapi", "kestrel", "blazor", "signalr", "minimal", "problemdetails", "typedresults",
    "react", "vite", "vitest", "playwright", "typescript", "tailwind", "tailwindcss", "lucide",
    "axios", "zustand", "redux", "nextjs", "prisma", "pytest", "fastapi", "pydantic",
    "program.cs", "app.tsx", "main.tsx", "package.json", "appsettings.json",
    "gb000000000", "gb00exam00000000000000", "0000_example_doc_id", "qq123456c", "4111-1111-1111-1111",
    "999 999 9999", "000-00-0000", "00-00-00",
    # Common C#/TypeScript/OAuth domain & code identifiers that must never be mistaken for first names
    "grant", "grants", "grace", "token", "tokens", "claim", "claims", "scope", "scopes",
    "admin", "owner", "author", "tenant", "issuer", "subject", "policy", "ledger", "account",
    "journal", "invoice", "vendor", "customer", "route", "model", "state", "store", "query",
    "command", "handler", "entity", "domain", "console", "server", "worker", "builder", "factory",
    "options", "context", "result", "record", "status", "action", "event", "filter", "header",
    "cookie", "session", "bearer", "basic", "digest", "public", "private", "static", "async",
    "await", "string", "number", "object", "boolean", "decimal", "guid", "datetime", "task",
}

GENERIC_PLACEHOLDER_REPLACEMENTS = {
    "", "examplecorp", "sampleclient", "vendorco", "synthetic_data", "redacted",
    "[redacted]", "<redacted>", "anonymized", "[anonymized]", "company", "person",
}

_FALLBACK_FIRST_NAMES = (
    "Claire", "Oliver", "Hannah", "Arthur", "Eleanor", "charlotte".capitalize(), "Edward", " Amelia".strip(),
    "Samuel", " Evelyn".strip(), "Lucas", "Maya", "Daniel", "Sophie", "Henry", "Grace",
    "Thomas", "Chloe", " Nathan".strip(), "Alice", " Benjamin".strip(), "Clara", " Liam".strip(), "Nora",
)
_FALLBACK_LAST_NAMES = (
    "Bennett", "Fletcher", "Mercer", "Whitaker", "caldwell".capitalize(), "Langley", "Harlow", "Preston",
    "Aldridge", "Sutton", "Kensington", "pembroke".capitalize(), "Waverly", "Thornton", "Marlowe", "Ashford",
)
_FALLBACK_ORG_PREFIXES = (
    "Northbridge", "Oakridge", "Silverline", "Clearwater", "Westbrook", "Crestview", "Stonegate", "Redwood",
    "Fairview", "Highland", "Brookfield", "Ironwood", "Bluewater", "Meadowbrook", "Pinecrest", "Harborview",
)
_FALLBACK_ORG_NOUNS = (
    "Systems", "Digital", "Analytics", "Technologies", "Ventures", "Holdings", "Logistics", "Consulting",
    "Labs", "Engineering", "Cloud", "Partners",
)
_FALLBACK_STREETS = (
    "Oakwood Avenue", "Station Road", "Highfield Close", "Parkside Lane", "Millbrook Way", "Victoria Grove",
    "Meadow View", " Cedarhurst Drive".strip(),
)
_FALLBACK_TOWNS = (
    "Sampleton", "Brookhaven", "Westford", "Clearvale", "Northgate", "Fairhaven", "Millfield", "Oakham",
)


class SyntheticEntityVault:
    """SparkShield-style `Faker` synthetic surrogate generator upgraded with HMAC session-consistent
    seeding and zero-collision entity mapping across multi-turn coding trajectories."""

    def __init__(self, session_id: str, salt: Optional[str] = None) -> None:
        self.session_id = session_id or "default-session"
        self.salt = (salt or os.environ.get("REDACT_SALT") or "sft-surrogate-salt").encode("utf-8")
        self._entity_map: Dict[Tuple[str, str], str] = {}
        self._used_lower: Set[str] = set()
        self._faker = _FakerClass("en_GB") if _FakerClass is not None else None

    def _seed_int(self, category: str, norm_key: str, attempt: int = 0) -> int:
        digest = hmac.new(
            self.salt,
            f"{self.session_id}:{category}:{norm_key}:{attempt}".encode("utf-8", errors="replace"),
            hashlib.sha256,
        ).digest()
        return int.from_bytes(digest[:8], "big")

    def _draw_candidate(self, raw_text: str, category: str, seed_val: int) -> str:
        cat = category.lower()
        words = [w for w in raw_text.strip().split() if w]
        hex_tag = f"{seed_val & 0xFFFF:04x}"

        if cat in ("person_name", "person"):
            is_single_word = len(words) <= 1
            if self._faker is not None:
                self._faker.seed_instance(seed_val)
                first = self._faker.first_name()
                if is_single_word:
                    return first
                last = self._faker.last_name()
                return f"{first} {last}"
            first = _FALLBACK_FIRST_NAMES[seed_val % len(_FALLBACK_FIRST_NAMES)]
            if is_single_word:
                return first
            last = _FALLBACK_LAST_NAMES[(seed_val >> 8) % len(_FALLBACK_LAST_NAMES)]
            return f"{first} {last}"

        if cat in ("org_name", "organization", "company"):
            raw_last = words[-1].rstrip(".,;:") if words else ""
            keep_suffix = raw_last if raw_last.lower() in {"ltd", "limited", "inc", "llc", "plc", "corp", "gmbh", "software"} else "Ltd"
            if self._faker is not None:
                self._faker.seed_instance(seed_val)
                # Strip commas/hyphens from Faker companies so CSV tables stay column-safe
                comp = re.sub(r"[,&]+", " ", self._faker.company())
                comp_words = [w for w in comp.split() if w.lower() not in {"and", "ltd", "limited", "plc", "llc", "inc"}]
                stem = " ".join(comp_words[:2]) or "Northbridge Systems"
                return f"{stem} {keep_suffix}".strip()
            p1 = _FALLBACK_ORG_PREFIXES[seed_val % len(_FALLBACK_ORG_PREFIXES)]
            p2 = _FALLBACK_ORG_NOUNS[(seed_val >> 8) % len(_FALLBACK_ORG_NOUNS)]
            return f"{p1} {p2} {keep_suffix}".strip()

        if cat in ("location", "address", "street_address"):
            house_no = (seed_val % 180) + 10
            if self._faker is not None:
                self._faker.seed_instance(seed_val)
                street = re.sub(r"[,\r\n]+", " ", self._faker.street_name()).strip()
                town = re.sub(r"[,\r\n]+", " ", self._faker.city()).strip()
                return f"{house_no} {street} {town}"
            st = _FALLBACK_STREETS[seed_val % len(_FALLBACK_STREETS)]
            tw = _FALLBACK_TOWNS[(seed_val >> 8) % len(_FALLBACK_TOWNS)]
            return f"{house_no} {st} {tw}"

        if cat in ("hostname", "domain"):
            return f"svc-{hex_tag}.example.com"

        if cat in ("financial_id", "tax_id", "account_number", "invoice_id"):
            if raw_text.upper().startswith("GB"):
                return "GB000000000"
            return f"REF-0000-{hex_tag.upper()}"

        if cat in ("phone", "phone_number"):
            num = 100 + (seed_val % 880)
            return f"+44 1632 960{num}"

        if cat in ("email", "email_address"):
            num = 1 + (seed_val % 900)
            return f"user{num}@example.com"

        # Default: secret / token / unknown semantic PII
        return f"test_secret_{seed_val & 0xFFFFFFFFFF:010x}"

    def surrogate_for(self, raw_text: str, category: str = "semantic_pii") -> str:
        cat = (category or "semantic_pii").strip().lower()
        norm_key = raw_text.strip().lower() if cat in ("person_name", "person", "org_name", "organization", "company", "location", "hostname", "domain") else raw_text.strip()
        cache_key = (cat, norm_key)
        if cache_key in self._entity_map:
            return self._entity_map[cache_key]

        for attempt in range(16):
            seed_val = self._seed_int(cat, norm_key, attempt=attempt)
            cand = self._draw_candidate(raw_text, cat, seed_val)
            if cand.lower() != raw_text.strip().lower() and cand.lower() not in self._used_lower:
                self._used_lower.add(cand.lower())
                self._entity_map[cache_key] = cand
                return cand

        fallback = f"Synthetic_{cat}_{self._seed_int(cat, norm_key, 99) & 0xFFFF:04x}"
        self._entity_map[cache_key] = fallback
        return fallback


def apply_llm_pii_replacements(
    messages: List[Dict[str, Any]],
    title: str,
    project: str,
    replacements: Sequence[Dict[str, Any]],
    *,
    session_id: Optional[str] = None,
    salt: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str, str, List[Dict[str, Any]]]:
    """Safely apply LLM-extracted PII/secret replacements across a trajectory.
    When `session_id` is provided (or `replace` is omitted/generic), generates deterministic,
    collision-free `Faker` synthetic surrogates via `SyntheticEntityVault`."""
    valid_pairs: List[Tuple[str, str, str, Optional[re.Pattern]]] = []
    seen_keys: Set[str] = set()
    vault = SyntheticEntityVault(session_id or "default-session", salt=salt)
    use_vault_for_all = session_id is not None

    def _is_already_safe_surrogate(find_s: str) -> bool:
        low = find_s.lower()
        if low in PROTECTED_TOKENS_LOWER:
            return True
        if find_s.startswith((
            "sk-test-0000", "sk-ant-test0000", "ghp_0000", "tok_test_0000",
            "test_secret_", "10.10.0.", "+44 1632 960", "REF-0000-", "0000_example",
        )):
            return True
        if low.endswith(("@example.com", "@example.org", "@example.net", ".example.com")):
            return True
        return False

    def _register_pair(find_s: str, repl_s: str, cat_s: str) -> None:
        if len(find_s) < 4 or not repl_s or find_s == repl_s:
            return
        if _is_already_safe_surrogate(find_s):
            return
        if UUID_RE.match(find_s) or HASH_DIGEST_RE.match(find_s):
            return
        case_ins = cat_s in ("org_name", "person_name", "location", "hostname") and len(find_s) >= 4
        dedup_k = find_s.lower() if case_ins else find_s
        if dedup_k in seen_keys:
            return
        seen_keys.add(dedup_k)
        if case_ins:
            # Protect camelCase / PascalCase / snake_case code identifiers (e.g. "TaylorSeries", "MartinHelper", "grant_type")
            # when replacing person/org/location words!
            if cat_s in ("org_name", "person_name", "location") and find_s[0].isalnum() and find_s[-1].isalnum():
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(find_s)}(?![A-Za-z0-9_])", re.IGNORECASE)
            else:
                pat = re.compile(re.escape(find_s), re.IGNORECASE)
        else:
            pat = None
        valid_pairs.append((find_s, repl_s[:80], cat_s, pat))

    for item in replacements or ():
        if not isinstance(item, dict):
            continue
        find_s = str(item.get("find") or "").strip()
        if len(find_s) < 4 or _is_already_safe_surrogate(find_s):
            continue
        raw_repl = str(item.get("replace") or "").strip()
        cat_s = str(item.get("category") or "semantic_pii").strip().lower()[:40]
        if use_vault_for_all or raw_repl.lower() in GENERIC_PLACEHOLDER_REPLACEMENTS:
            repl_s = vault.surrogate_for(find_s, cat_s)
        else:
            repl_s = raw_repl
        _register_pair(find_s, repl_s, cat_s)
        # If an org_name has multiple words ("AcmeUnique Software"), also register its distinctive proper-noun stem (>=6 chars)
        if cat_s == "org_name" and " " in find_s:
            first_word = find_s.split()[0].strip(",.;:()[]")
            if len(first_word) >= 6 and first_word.isalpha() and first_word.lower() not in PROTECTED_TOKENS_LOWER:
                repl_first = repl_s.split()[0] if " " in repl_s else vault.surrogate_for(first_word, "org_name")
                _register_pair(first_word, repl_first, "org_name")

    # Replace longest strings first so full names replace before first-name/org-stem parts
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


def scrub_strings_with_replacements(
    texts: Sequence[str],
    replacements: Sequence[Dict[str, Any]],
    *,
    session_id: Optional[str] = None,
    salt: Optional[str] = None,
) -> List[str]:
    """Scrub diagnostic strings (such as `pii_findings` or `judge.reason`) using the same replacement list
    so stored verdict metadata never retains raw PII literals."""
    if not texts or not replacements:
        return list(texts)
    dummy_msgs = [{"role": "user", "content": t} for t in texts]
    scrubbed_msgs, _, _, _ = apply_llm_pii_replacements(
        dummy_msgs, "", "", replacements, session_id=session_id, salt=salt
    )
    return [str(m.get("content") or "") for m in scrubbed_msgs]


@lru_cache(maxsize=16)
def _compiled_user_leak_re(user: str) -> Optional[re.Pattern]:
    if not user or user == "root":
        return None
    if len(user) >= 5:
        return re.compile(re.escape(user), re.IGNORECASE)
    if len(user) >= 3:
        return re.compile(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", re.IGNORECASE)
    return None


def verify_zero_leaks(serialized_json: str, host_user: Optional[str] = None) -> List[str]:
    """Hard pre-export safety gate: returns a list of leak reasons if ANY raw PII/secret survived."""
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    user = host_user or os.environ.get("HOST_USER") or ""
    rust_mode = get_rust_mode("ATC_RUST_PRIVACY")
    if rust_mode == "on":
        return list(get_native_module().verify_zero_leaks(serialized_json, user or None))

    leaks: List[str] = []
    if "/Users/" in serialized_json and HOME_PATH_RE.search(serialized_json):
        leaks.append("unredacted /Users/<name> path")
    user_re = _compiled_user_leak_re(user)
    if user_re is not None and user_re.search(serialized_json):
        leaks.append("unredacted host username")
    if "PRIVATE KEY-----" in serialized_json and "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7example00000" not in serialized_json:
        leaks.append("unredacted PEM private key")
    if "<ACCTID>" in serialized_json or "<acctid>" in serialized_json:
        if _ACCTID_LEAK_RE.search(serialized_json):
            leaks.append("unredacted OFX bank account identifier")
    if any(lit in serialized_json for lit in _VENDOR_LITERALS):
        for name, pattern, _prefix in VENDOR_PATTERNS:
            if pattern.search(serialized_json):
                leaks.append(f"unredacted vendor secret ({name})")
    if rust_mode == "shadow":
        try:
            rs_leaks = list(get_native_module().verify_zero_leaks(serialized_json, user or None))
            if rs_leaks != leaks:
                _rust_log.warning("ATC_RUST_PRIVACY verify_zero_leaks shadow diff py=%s rs=%s", leaks, rs_leaks)
        except Exception as exc:
            _rust_log.warning("ATC_RUST_PRIVACY verify_zero_leaks shadow error: %s", exc)
    return leaks
