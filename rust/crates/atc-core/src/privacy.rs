//! SFT-Safe Privacy & Secret Firewall (`atc_core::privacy`).
//!
//! Faithful high-performance Rust port of `src/privacy.py`, using Aho-Corasick
//! literal pre-guards, linear `regex` for standard patterns, and `fancy-regex`
//! for lookaround patterns to maintain 100% parity with Python.

use aho_corasick::AhoCorasick;
use fancy_regex::Regex as FancyRegex;
use hmac::{Hmac, Mac};
use regex::{Regex, RegexSet};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Sha256;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::LazyLock;

type HmacSha256 = Hmac<Sha256>;

pub const WORKSPACE: &str = "/workspace/project";
const WORKSPACE_SLASH: &str = "/workspace/project/";
pub const DUMMY_PEM_BLOCK: &str = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7example00000\n-----END PRIVATE KEY-----";
pub const DUMMY_B64_ACCOUNT_KEY: &str = "dGVzdF9hY2NvdW50X2tleV8wMDAwMDAwMDAwMDAwMDA=";
const DUMMY_B64_ACCOUNT_KEY_LOWER: &str = "dgvzdf9hy2nvdw50x2tlev8wmdawmdawmdawmdawmda=";

const SAFE_EMAIL_DOMAINS: &[&str] = &[
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "users.noreply.github.com",
    "anthropic.com",
];

const SAFE_SECRET_VALUES: &[&str] = &[
    "true",
    "false",
    "none",
    "null",
    "undefined",
    "localhost",
    "changeme",
    "example",
    "password",
    "secret",
    "redacted",
    "local_dev_pw",
];

const BASH_SENSITIVE_LITERALS: &[&str] = &[
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "/.ssh/",
    "/.aws/",
    "copilot-auth/",
    "auth.json",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".ofx",
    ".qif",
    ".qbo",
    ".qfx",
    ".mt940",
];

const FIN_EXT_LITERALS: &[&str] = &[".ofx", ".qif", ".qbo", ".qfx", ".mt940"];

const VENDOR_LITERALS: &[&str] = &[
    "sk-",
    "sk_",
    "rk_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "hf_",
    "AKIA",
    "ASIA",
    "AIza",
    "ya29.",
    "xox",
    "tskey-",
    "npm_",
    "pypi-",
    "dckr_pat_",
    "eyJ",
    "pkgs.dev.azure.com",
    "TGB_",
    "EDP_",
];

const PHONE_PREFIXES: &[&str] = &[
    "+44", "+1", "+33", "+49", "+90", "+31", "+34", "+39", "+41", "+61", "+353", "07",
];

static VENDOR_AC: LazyLock<AhoCorasick> =
    LazyLock::new(|| AhoCorasick::new(VENDOR_LITERALS).expect("vendor ac"));
static PHONE_AC: LazyLock<AhoCorasick> =
    LazyLock::new(|| AhoCorasick::new(PHONE_PREFIXES).expect("phone ac"));
static BASH_SENSITIVE_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(BASH_SENSITIVE_LITERALS)
        .expect("bash ac")
});
static FIN_EXT_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(FIN_EXT_LITERALS)
        .expect("fin ac")
});

// Single case-insensitive Aho-Corasick guard replacing both full-buffer `to_ascii_lowercase()` copies!
const SCRUB_KW_PATTERNS: &[&str] = &[
    "bearer",        // 0
    "authorization", // 1
    "key",           // 2
    "token",         // 3
    "secret",        // 4
    "pass",          // 5
    "sort",          // 6
    "ssn",           // 7
    "social",        // 8
    "nhs",           // 9
];
static SCRUB_KW_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(SCRUB_KW_PATTERNS)
        .expect("scrub kw ac")
});

#[inline]
fn scan_text_flags(s: &str) -> (u8, u16) {
    // Byte feature flags: bit0=null, bit1=dot, bit2=colon, bit3=at, bit4=lt, bit5=digit, bit6=upper
    let mut bflags = 0u8;
    for &b in s.as_bytes() {
        match b {
            0 => bflags |= 1 << 0,
            b'.' => bflags |= 1 << 1,
            b':' => bflags |= 1 << 2,
            b'@' => bflags |= 1 << 3,
            b'<' => bflags |= 1 << 4,
            b'0'..=b'9' => bflags |= 1 << 5,
            b'A'..=b'Z' => bflags |= 1 << 6,
            _ => {}
        }
    }
    let mut kw_mask = 0u16;
    for m in SCRUB_KW_AC.find_iter(s) {
        kw_mask |= 1u16 << m.pattern().as_usize();
        if kw_mask == (1u16 << SCRUB_KW_PATTERNS.len()) - 1 {
            break;
        }
    }
    (bflags, kw_mask)
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &str, need_alpha_boundary: bool) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let nlen = nb.len();
    if nlen == 0 || nlen > hb.len() {
        return false;
    }
    let first_lo = nb[0].to_ascii_lowercase();
    let first_hi = nb[0].to_ascii_uppercase();
    let last = hb.len() - nlen;
    let mut i = 0usize;
    while i <= last {
        let b = hb[i];
        if (b == first_lo || b == first_hi) && hb[i..i + nlen].eq_ignore_ascii_case(nb) {
            if !need_alpha_boundary {
                return true;
            }
            let prev_ok = i == 0 || !hb[i - 1].is_ascii_alphabetic();
            let next_ok = i + nlen == hb.len() || !hb[i + nlen].is_ascii_alphabetic();
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

static SENSITIVE_FILE_BASENAME_RE: LazyLock<FancyRegex> = LazyLock::new(|| {
    FancyRegex::new(concat!(
        r"(?i)^(",
        r"\.env(?:\.(?!example$|sample$|template$|schema$|defaults$)[A-Za-z0-9._-]+)?",
        r"|id_(?:rsa|ed25519|ecdsa|dsa)(?:\.pub)?",
        r"|authorized_keys|known_hosts",
        r"|\.(?:npmrc|pypirc|netrc|pgpass|my\.cnf|docker/config\.json)",
        r"|auth\.json|credentials\.json|client_secret[A-Za-z0-9._-]*\.json",
        r"|.*\.(?:pem|key|p12|pfx|keystore|jks|mobileprovision|ofx|qif|qbo|qfx|mt940)",
        r")$"
    ))
    .expect("sensitive basename re")
});

static SENSITIVE_PATH_FRAGMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|/)(\.ssh|\.aws|\.gnupg|copilot-auth|gcloud/credentials)(?:/|$)")
        .expect("sensitive path fragment re")
});

static BASH_SENSITIVE_READ_RE: LazyLock<FancyRegex> = LazyLock::new(|| {
    FancyRegex::new(
        r"(?ix)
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
        )",
    )
    .expect("bash sensitive read re")
});

static FIN_EXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(?:ofx|qif|qbo|qfx|mt940)\b").expect("fin ext re"));

static PEM_PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
        .expect("pem re")
});

static PEM_BEGIN_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----").expect("pem begin header re")
});

static PEM_END_FOOTER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----END [A-Z0-9 ]*PRIVATE KEY-----").expect("pem end footer re")
});

const DUMMY_PEM_BODY_SNIPPET: &str =
    "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7example00000";

/// Checks whether `text` (plain text OR JSON-serialized string with `\n` escapes)
/// contains an unredacted PEM private key block.
///
/// Triggers ONLY when a `-----BEGIN ... PRIVATE KEY-----` header is followed by:
/// - an accompanying `-----END ... PRIVATE KEY-----` marker (not matching our dummy surrogate), OR
/// - at least 40 characters of base64/PEM body lines.
///
/// Prose/documentation mentions such as `` `-----BEGIN OPENSSH PRIVATE KEY-----` ``
/// without a key body or footer do NOT trigger a false positive.
fn has_unredacted_pem_private_key(text: &str) -> bool {
    if !text.contains("PRIVATE KEY-----") {
        return false;
    }

    for m in PEM_BEGIN_HEADER_RE.find_iter(text) {
        let after = &text[m.end()..];

        // Skip leading line breaks (raw `\r`/`\n` or JSON-escaped `\r`/`\n`) and spaces.
        fn skip_linebreaks(mut s: &str) -> (&str, bool) {
            let mut saw_sep = false;
            loop {
                if let Some(rest) = s.strip_prefix("\\r\\n") {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix("\\n") {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix("\\r") {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix('\n') {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix('\r') {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix(' ') {
                    s = rest;
                    saw_sep = true;
                } else if let Some(rest) = s.strip_prefix('\t') {
                    s = rest;
                    saw_sep = true;
                } else {
                    break;
                }
            }
            (s, saw_sep)
        }

        let (body_start, saw_sep) = skip_linebreaks(after);

        // Skip our own safe surrogate `DUMMY_PEM_BLOCK`.
        if body_start.starts_with(DUMMY_PEM_BODY_SNIPPET) {
            continue;
        }

        // Inline backtick / closing paren / quote right after the header (e.g. `` `-----BEGIN OPENSSH PRIVATE KEY-----` ``)
        // is a documentation mention unless followed by a genuine BEGIN..END key body.
        let starts_with_inline_prose_delim = matches!(
            after.as_bytes().first(),
            Some(b'`' | b'"' | b'\'' | b')' | b']' | b',' | b'.' | b';')
        );

        // Condition 1: accompanying `-----END ... PRIVATE KEY-----` marker.
        if let Some(end_m) = PEM_END_FOOTER_RE.find(after) {
            let between = &after[..end_m.start()];
            if !between.contains(DUMMY_PEM_BODY_SNIPPET) {
                // Guard against prose like: ``keys start with `-----BEGIN PRIVATE KEY-----` and end with `-----END PRIVATE KEY-----` ``
                if !starts_with_inline_prose_delim {
                    return true;
                }
            } else {
                continue;
            }
        }

        if starts_with_inline_prose_delim || !saw_sep {
            continue;
        }

        // Condition 2: at least 40 characters of base64/PEM body lines following the header.
        let mut b64_chars: usize = 0;
        let mut rest = body_start;
        while !rest.is_empty() && b64_chars < 40 {
            // Split off one logical line (terminated by `\n`, `\r`, `\\n`, `\\r`, or JSON quote `"`).
            let mut line_end = rest.len();
            let bytes = rest.as_bytes();
            let mut idx = 0usize;
            while idx < bytes.len() {
                if bytes[idx] == b'\n' || bytes[idx] == b'\r' || bytes[idx] == b'"' {
                    line_end = idx;
                    break;
                }
                if bytes[idx] == b'\\'
                    && idx + 1 < bytes.len()
                    && matches!(bytes[idx + 1], b'n' | b'r')
                {
                    line_end = idx;
                    break;
                }
                idx += 1;
            }
            let raw_line = rest[..line_end].trim();
            // Advance past line + delimiter
            rest = if line_end < rest.len() {
                if rest.as_bytes()[line_end] == b'"' {
                    ""
                } else {
                    skip_linebreaks(&rest[line_end..]).0
                }
            } else {
                ""
            };

            if raw_line.is_empty() {
                continue;
            }
            // Allow RFC 1421 PEM metadata headers (e.g. `Proc-Type: 4,ENCRYPTED`, `DEK-Info: ...`)
            if raw_line.starts_with("Proc-Type:") || raw_line.starts_with("DEK-Info:") {
                continue;
            }
            // A base64/PEM body line consists exclusively of base64 characters (no prose spaces/punctuation)
            // and is at least 16 chars long (standard PEM lines are 64-76 chars; final line may be shorter).
            let is_b64_line = raw_line.len() >= 16
                && raw_line
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='));
            if is_b64_line {
                b64_chars += raw_line.len();
            } else {
                break;
            }
        }
        if b64_chars >= 40 {
            return true;
        }
    }

    false
}

struct VendorRule {
    name: &'static str,
    pattern: Regex,
    prefix: &'static str,
}

const VENDOR_RAW_RULES: &[(&str, &str, &str)] = &[
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,}", "sk-ant-test0000"),
    ("openai_key", r"\bsk-(?:proj-|svcacct-|live-)?[A-Za-z0-9_-]{20,}", "sk-test-0000"),
    ("github_pat", r"\bgithub_pat_[A-Za-z0-9_]{20,}", "github_pat_0000"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{20,}", "ghp_0000"),
    ("gitlab_pat", r"\bglpat-[A-Za-z0-9_-]{16,}", "glpat-0000"),
    ("hf_token", r"\bhf_[A-Za-z0-9]{20,}", "hf_0000"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", "AKIA00000000"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}\b", "AIzaSy0000"),
    ("google_oauth", r"\bya29\.[0-9A-Za-z_-]{24,}", "ya29.0000"),
    ("slack_token", r"\bxox[baprs]-[A-Za-z0-9-]{12,}", "xoxb-0000"),
    ("stripe_key", r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}", "sk_test_0000"),
    ("tailscale_key", r"\btskey-(?:auth|api|client)-[A-Za-z0-9_-]{16,}", "tskey-auth-0000"),
    ("npm_token", r"\bnpm_[A-Za-z0-9]{24,}", "npm_0000"),
    ("pypi_token", r"\bpypi-[A-Za-z0-9_-]{24,}", "pypi-0000"),
    ("docker_pat", r"\bdckr_pat_[A-Za-z0-9_-]{18,}", "dckr_pat_0000"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{8,}\b", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZXYifQ.sig0000"),
    ("private_nuget", r"https?://pkgs\.dev\.azure\.com/\S+", "https://pkgs.example.com/nuget/v3/index.json"),
    ("corp_feed_id", r"\b(?:TGB|EDP)_[A-Za-z0-9_.-]+", "EXAMPLE_FEED_ID"),
];

static VENDOR_PATTERNS: LazyLock<Vec<VendorRule>> = LazyLock::new(|| {
    VENDOR_RAW_RULES
        .iter()
        .map(|&(name, pat, prefix)| VendorRule {
            name,
            pattern: Regex::new(pat).expect("vendor re"),
            prefix,
        })
        .collect()
});

static VENDOR_REGEX_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new(VENDOR_RAW_RULES.iter().map(|&(_, pat, _)| pat)).expect("vendor regex set")
});

#[inline]
fn is_vendor_surrogate(name: &str, m: &str) -> bool {
    match name {
        "anthropic_key" => m.starts_with("sk-ant-test0000"),
        "openai_key" => m.starts_with("sk-test-0000") || m.starts_with("sk-ant-"),
        "github_pat" => m.starts_with("github_pat_0000"),
        "github_token" => m.get(4..).is_some_and(|s| s.starts_with("0000")),
        "gitlab_pat" => m.starts_with("glpat-0000"),
        "hf_token" => m.starts_with("hf_0000"),
        "aws_access_key" => m.get(4..).is_some_and(|s| s.starts_with("00000000")),
        "google_api_key" => m.starts_with("AIzaSy0000"),
        "google_oauth" => m.starts_with("ya29.0000"),
        "slack_token" => m.get(5..).is_some_and(|s| s.starts_with("0000")),
        "stripe_key" => m
            .splitn(3, '_')
            .nth(2)
            .is_some_and(|s| s.starts_with("0000")),
        "tailscale_key" => m
            .splitn(3, '-')
            .nth(2)
            .is_some_and(|s| s.starts_with("0000")),
        "npm_token" => m.starts_with("npm_0000"),
        "pypi_token" => m.starts_with("pypi-0000"),
        "docker_pat" => m.starts_with("dckr_pat_0000"),
        "jwt" => m
            .rsplit_once('.')
            .is_some_and(|(_, sig)| sig.starts_with("sig0000")),
        _ => false,
    }
}

#[inline]
fn is_ascii_boundary_char(b: u8, extra: &[u8]) -> bool {
    b.is_ascii_alphanumeric() || extra.contains(&b)
}

#[inline]
fn linear_replace_checked<F>(rx: &Regex, text: &str, mut f: F) -> Option<(String, usize)>
where
    F: FnMut(&regex::Captures<'_>) -> Option<String>,
{
    let mut out: Option<String> = None;
    let mut last_end = 0usize;
    let mut changed = 0usize;
    for caps in rx.captures_iter(text) {
        let Some(m) = caps.get(0) else {
            continue;
        };
        if let Some(rep) = f(&caps) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last_end..m.start()]);
            buf.push_str(&rep);
            last_end = m.end();
            changed += 1;
        }
    }
    out.map(|mut buf| {
        buf.push_str(&text[last_end..]);
        (buf, changed)
    })
}

static SECRET_ASSIGN_KW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?:--(?:api-key|apikey|token|access-token|auth-token|password|passwd|secret|client-secret)\s",
        r"|(?:api[_-]?key|access[_-]?token|auth[_-]?token|ingest[_-]?token|refresh[_-]?token|client[_-]?secret",
        r"|private[_-]?key|secret[_-]?key|account[_-]?key|shared[_-]?access[_-]?key|jwt[_-]?secret",
        r"|signing[_-]?key|connection[_-]?secret|password|passwd|db[_-]?pass|pgpassword|master[_-]?key|bearer[_-]?token))"
    ))
    .expect("secret assign kw re")
});

static MAC_OR_IPV6_HINT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[^A-Za-z0-9_])[0-9A-Fa-f]{1,4}:(?::|[0-9A-Fa-f]{1,4}:)")
        .expect("mac/ipv6 hint re")
});
static FOUR_DIGITS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?-u)\d{4}").expect("4d re"));
static IBAN_HINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)\b[A-Z]{2}\d{2}").expect("iban hint re"));
static UK_NI_HINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)\b[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s*\d{2}").expect("uk ni hint"));
static IBAN_COMPACT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)^[A-Z]{2}\d{2}[A-Z]{4}\d{14,22}$").expect("iban compact re"));
static ACCTID_LEAK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<ACCTID>([^\r\n<]+)").expect("acctid re"));

static OFX_SENSITIVE_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(<(?:ACCTID|BANKID|NAME|MEMO|FITID)>)([^\r\n<]+)").expect("ofx tag re")
});
static OFX_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<(?:OFX|BANKMSGSRSV1|STMTTRN|LEDGERBAL)>").expect("ofx marker"));
static GOOGLE_DRIVE_URL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(https?://(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders|document/d|spreadsheets/d|presentation/d|file/d)/)",
        r"([A-Za-z0-9_-]{18,})"
    ))
    .expect("gdrive re")
});
static PERSONAL_WEBMAIL_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"https?://mail\.google\.com/mail/\S*").expect("webmail re"));
static UK_VAT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bGB\s?\d{3}\s?\d{4}\s?\d{2}\b").expect("uk vat re"));
static IBAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Z]{2}\d{2}(?:[A-Z]{4}\d{14,22}|(?:\s+[A-Z0-9]{4}){3,7}(?:\s+[A-Z0-9]{1,4})?)\b")
        .expect("iban re")
});

static CREDIT_CARD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?:(?:\d{4}[- ]){3}\d{4}",
        r"|\d{4}[- ]\d{6}[- ]\d{5}",
        r"|(?:4\d{15}|5[1-5]\d{14}|3[47]\d{13}|6011\d{12}))"
    ))
    .expect("credit card re")
});

static UK_NI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\b(?:",
        r"[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s+\d{2}\s+\d{2}\s+\d{2}\s+[A-D]",
        r"|[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\d{6}[A-D]",
        r")\b"
    ))
    .expect("uk ni re")
});

static UK_SORT_CODE_CONTEXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(sort[\s_-]*code\s*[:=#-]?\s*)(\d{2}-\d{2}-\d{2})\b").expect("sort code re")
});
static US_SSN_CONTEXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b((?:ssn|social\s+security(?:\s+number)?)\s*[:=#-]?\s*)(\d{3}-\d{2}-\d{4})\b")
        .expect("ssn re")
});
static UK_NHS_CONTEXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(nhs(?:\s*(?:no|num|number|id))?\s*[:=#-]?\s*)(\d{3}[\s-]?\d{3}[\s-]?\d{4})\b")
        .expect("nhs re")
});
static PHONE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?:\+(?:44|1|33|49|90|31|34|39|41|61|353)[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b",
        r"|\b07\d{3}[\s.-]?\d{6}\b)"
    ))
    .expect("phone re")
});
static MAC_ADDRESS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}").expect("mac re"));
static IPV6_CANDIDATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{0,4}){2,7}").expect("ipv6 re"));
static AZURE_SAS_SIG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([?&]sig=)([A-Za-z0-9%+/=-]{20,})").expect("azure sas re"));
static URI_CRED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|https?)://[^/\s:@"']+:)"#,
        r#"([^@\s"'/]{4,})(@[A-Za-z0-9._-]+)"#
    ))
    .expect("uri cred re")
});
static AUTH_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)\b(Authorization["']?\s*[:=]\s*["']?(?:Bearer|Basic)|Bearer)\s+"#,
        r"([A-Za-z0-9._~+/=-]{16,})"
    ))
    .expect("auth header re")
});
static SECRET_ASSIGNMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?ix)
        (
            (?:--(?P<flag>api-key|apikey|token|access-token|auth-token|password|passwd|secret|client-secret)\s+)
            |
            (?:\b(?P<key>[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|ingest[_-]?token|refresh[_-]?token|client[_-]?secret|private[_-]?key|secret[_-]?key|account[_-]?key|shared[_-]?access[_-]?key|jwt[_-]?secret|signing[_-]?key|connection[_-]?secret|password|passwd|db[_-]?pass|pgpassword|master[_-]?key|bearer[_-]?token))\b
              (?P<sep>["']?\s*[:=]\s*["']?))
        )
        (?P<val>[^\s"'`,;})\]]{8,})"#,
    )
    .expect("secret assignment re")
});

static UUID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        .expect("uuid re")
});
static HASH_DIGEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:sha(?:1|256|384|512)[:_-])[A-Za-z0-9+/=_-]{16,}$").expect("hash digest re")
});
static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z0-9._%+-]{1,64})@([A-Za-z0-9.-]+\.[A-Za-z]{2,12})\b").expect("email re")
});
static IPV4_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)\d{1,3}(?:\.\d{1,3}){3}").expect("ipv4 re"));
static HOME_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"/Users/([A-Za-z0-9._-]+)").expect("home path re"));

pub fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    if s.is_ascii() {
        let mut counts = [0u32; 128];
        for &b in s.as_bytes() {
            counts[b as usize] += 1;
        }
        let len_f = s.len() as f64;
        let mut ent = 0.0;
        for &c in &counts {
            if c > 0 {
                let p = c as f64 / len_f;
                ent -= p * p.log2();
            }
        }
        return ent;
    }
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut len = 0usize;
    for ch in s.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        len += 1;
    }
    let len_f = len as f64;
    let mut ent = 0.0;
    for &c in counts.values() {
        let p = c as f64 / len_f;
        ent -= p * p.log2();
    }
    ent
}

pub fn is_valid_luhn(raw: &str) -> bool {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    for b in raw.bytes() {
        if b.is_ascii_digit() {
            if len >= 19 {
                return false;
            }
            digits[len] = b - b'0';
            len += 1;
        }
    }
    if !(13..=19).contains(&len) {
        return false;
    }
    let slice = &digits[..len];
    if slice.iter().all(|&d| d == slice[0]) {
        return false;
    }
    if len == 16 && slice[0] == 4 && slice[1..].iter().all(|&d| d == 1) {
        return false;
    }
    let mut checksum = 0u32;
    let parity = len % 2;
    for (idx, &d) in slice.iter().enumerate() {
        let mut val = d as u32;
        if idx % 2 == parity {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        checksum += val;
    }
    checksum.is_multiple_of(10)
}

pub fn is_valid_iban_mod97(raw: &str) -> bool {
    let compact: String = raw
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let bytes = compact.as_bytes();
    if !(15..=34).contains(&bytes.len())
        || !bytes[0].is_ascii_alphabetic()
        || !bytes[1].is_ascii_alphabetic()
        || !bytes[2].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
    {
        return false;
    }
    if compact.starts_with("GB00EXAM") {
        return false;
    }
    let mut rem: u32 = 0;
    for &b in bytes[4..].iter().chain(bytes[..4].iter()) {
        if b.is_ascii_digit() {
            rem = (rem * 10 + (b - b'0') as u32) % 97;
        } else if b.is_ascii_uppercase() {
            let val = (b - b'A') as u32 + 10;
            rem = (rem * 100 + val) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

pub fn is_valid_uk_nhs_mod11(raw: &str) -> bool {
    let mut digits = [0u32; 11];
    let mut len = 0usize;
    for b in raw.bytes() {
        if b.is_ascii_digit() {
            if len >= 10 {
                return false;
            }
            digits[len] = (b - b'0') as u32;
            len += 1;
        }
    }
    if len != 10 || digits[..10].iter().all(|&d| d == digits[0]) {
        return false;
    }
    let weights = [10u32, 9, 8, 7, 6, 5, 4, 3, 2];
    let total: u32 = digits[..9]
        .iter()
        .zip(weights.iter())
        .map(|(&d, &w)| d * w)
        .sum();
    let mut check = 11 - (total % 11);
    if check == 11 {
        check = 0;
    }
    if check == 10 {
        return false;
    }
    check == digits[9]
}

pub(crate) struct PyJsonFormatter;

impl serde_json::ser::Formatter for PyJsonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

pub(crate) fn to_py_json_string<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyJsonFormatter);
    value.serialize(&mut ser)?;
    Ok(String::from_utf8(buf).expect("serde_json always emits valid UTF-8"))
}

pub fn is_safe_assignment_value(val: &str) -> bool {
    let low = val.to_ascii_lowercase();
    let low = low.trim_matches(|c| c == '"' || c == '\'');
    if low.chars().count() < 8 {
        return true;
    }
    if low == DUMMY_B64_ACCOUNT_KEY_LOWER || SAFE_SECRET_VALUES.contains(&low) {
        return true;
    }
    const SAFE_PREFIXES: &[&str] = &[
        "$",
        "${",
        "<",
        "test_secret_",
        "tok_test_0000",
        "sk-test-0000",
        "sk-ant-test0000",
        "ghp_0000",
        "/",
        "./",
        "../",
        "http://localhost",
        "http://127.0.0.1",
    ];
    if SAFE_PREFIXES.iter().any(|p| low.starts_with(p)) {
        return true;
    }
    if UUID_RE.is_match(low) || HASH_DIGEST_RE.is_match(low) {
        return true;
    }
    if low.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
        && (low.contains("example")
            || low.contains("dummy")
            || low.contains("placeholder")
            || low.contains("test"))
    {
        return true;
    }
    false
}

pub fn is_sensitive_filepath(path_str: &str) -> Option<String> {
    if path_str.is_empty() {
        return None;
    }
    let clean = path_str.trim().trim_matches(|c| c == '"' || c == '\'');
    let base = clean.rsplit('/').next().unwrap_or(clean);
    if SENSITIVE_FILE_BASENAME_RE.is_match(base).unwrap_or(false) {
        return Some(base.to_string());
    }
    if let Some(caps) = SENSITIVE_PATH_FRAGMENT_RE.captures(clean) {
        let frag = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if base.is_empty() {
            return Some(frag.to_string());
        }
        return Some(format!("{frag}/{base}"));
    }
    None
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrivacyAudit {
    pub counts: BTreeMap<String, usize>,
    pub assistant_secret_hits: usize,
    pub assistant_secret_turns: usize,
    pub assistant_turn_count: usize,
    pub sensitive_files_read: BTreeSet<String>,
    pub sensitive_files_written: BTreeSet<String>,
    pub financial_records_detected: bool,
    pub personal_mail_detected: bool,
}

impl PrivacyAudit {
    #[inline]
    fn inc(&mut self, key: &str, by: usize) {
        if by > 0 {
            if let Some(v) = self.counts.get_mut(key) {
                *v += by;
            } else {
                self.counts.insert(key.to_string(), by);
            }
        }
    }

    pub fn privacy_quarantine(&self) -> bool {
        if !self.sensitive_files_written.is_empty()
            || self.financial_records_detected
            || self.personal_mail_detected
        {
            return true;
        }
        if self.assistant_secret_hits == 0 {
            return false;
        }
        if self.assistant_turn_count <= 2 && self.assistant_secret_turns >= 1 {
            return true;
        }
        if self.assistant_secret_turns >= 3
            && (self.assistant_secret_turns as f64 / self.assistant_turn_count.max(1) as f64) > 0.30
        {
            return true;
        }
        false
    }

    pub fn privacy_risk(&self) -> &'static str {
        if self.privacy_quarantine() {
            "quarantined"
        } else if !self.sensitive_files_read.is_empty() || self.total_redactions() > 0 {
            "scrubbed"
        } else {
            "clean"
        }
    }

    pub fn total_redactions(&self) -> usize {
        self.counts.values().sum()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "privacy_risk": self.privacy_risk(),
            "privacy_quarantine": self.privacy_quarantine(),
            "assistant_secret_hits": self.assistant_secret_hits,
            "assistant_secret_turns": self.assistant_secret_turns,
            "assistant_turn_count": self.assistant_turn_count,
            "redaction_counts": self.counts,
            "total_redactions": self.total_redactions(),
            "sensitive_files_read": self.sensitive_files_read.iter().cloned().collect::<Vec<_>>(),
            "sensitive_files_written": self.sensitive_files_written.iter().cloned().collect::<Vec<_>>(),
            "financial_records_detected": self.financial_records_detected,
            "personal_mail_detected": self.personal_mail_detected,
        })
    }
}

pub struct SessionPrivacyFirewall {
    session_id: String,
    hmac_base: HmacSha256,
    host_home: String,
    host_home_slash: String,
    user_re: Option<(Regex, bool)>,
    roots: Vec<(String, String)>,
    email_map: HashMap<String, String>,
    ip_map: HashMap<String, String>,
    ipv6_map: HashMap<String, String>,
    mac_map: HashMap<String, String>,
    phone_map: HashMap<String, String>,
    pub audit: PrivacyAudit,
}

impl SessionPrivacyFirewall {
    pub fn new(
        session_id: &str,
        cwd: Option<&str>,
        extra_roots: &[String],
        host_home: Option<&str>,
        host_user: Option<&str>,
        salt: Option<&str>,
    ) -> Self {
        let salt_str = salt.unwrap_or("sft-surrogate-salt");
        let hmac_base =
            HmacSha256::new_from_slice(salt_str.as_bytes()).expect("hmac accepts any key len");
        let home = host_home.unwrap_or("").trim_end_matches('/').to_string();
        let home_slash = if !home.is_empty() && home != "/" {
            format!("{home}/")
        } else {
            String::new()
        };
        let user_raw = host_user.unwrap_or("");
        let user_char_len = user_raw.chars().count();
        let host_user = if user_char_len >= 3 && user_raw != "root" {
            user_raw
        } else {
            ""
        };
        let user_re = if !host_user.is_empty() {
            let need_alpha_boundary = host_user.chars().count() < 5;
            Regex::new(&format!("(?i){}", regex::escape(host_user)))
                .ok()
                .map(|rx| (rx, need_alpha_boundary))
        } else {
            None
        };

        let mut root_set: HashSet<String> = HashSet::new();
        for r in cwd
            .into_iter()
            .chain(extra_roots.iter().map(|s| s.as_str()))
        {
            let trimmed = r.trim_end_matches('/');
            if trimmed.len() > 3 && trimmed != "/" && trimmed != WORKSPACE && trimmed != home {
                root_set.insert(trimmed.to_string());
            }
        }
        let mut root_strs: Vec<String> = root_set.into_iter().collect();
        root_strs.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let roots: Vec<(String, String)> = root_strs
            .into_iter()
            .map(|r| {
                let rs = format!("{r}/");
                (r, rs)
            })
            .collect();

        Self {
            session_id: session_id.to_string(),
            hmac_base,
            host_home: home,
            host_home_slash: home_slash,
            user_re,
            roots,
            email_map: HashMap::new(),
            ip_map: HashMap::new(),
            ipv6_map: HashMap::new(),
            mac_map: HashMap::new(),
            phone_map: HashMap::new(),
            audit: PrivacyAudit::default(),
        }
    }

    fn short_hmac(&self, category: &str, raw: &str, length: usize) -> String {
        let mut mac = self.hmac_base.clone();
        mac.update(self.session_id.as_bytes());
        mac.update(b":");
        mac.update(category.as_bytes());
        mac.update(b":");
        mac.update(raw.as_bytes());
        let hex_str = hex::encode(mac.finalize().into_bytes());
        hex_str[..length.min(hex_str.len())].to_string()
    }

    fn email_surrogate(&mut self, full_email: &str, domain: &str) -> String {
        let low_dom = domain.to_ascii_lowercase();
        if SAFE_EMAIL_DOMAINS.contains(&low_dom.as_str()) || low_dom.ends_with(".example.com") {
            return full_email.to_string();
        }
        let key = full_email.to_ascii_lowercase();
        let val = if let Some(existing) = self.email_map.get(&key) {
            existing.clone()
        } else {
            let idx = self.email_map.len() + 1;
            let s = format!("dev{idx}@example.com");
            self.email_map.insert(key, s.clone());
            s
        };
        self.audit.inc("email", 1);
        val
    }

    fn ip_surrogate(&mut self, ip_str: &str) -> Option<String> {
        let ip: Ipv4Addr = ip_str.parse().ok()?;
        if ip.is_loopback() || ip.is_unspecified() || ip.is_broadcast() {
            return None;
        }
        if ip_str.starts_with("10.10.0.") {
            return None;
        }
        let val = if let Some(existing) = self.ip_map.get(ip_str) {
            existing.clone()
        } else {
            let idx = (self.ip_map.len() % 240) + 10;
            let s = format!("10.10.0.{idx}");
            self.ip_map.insert(ip_str.to_string(), s.clone());
            s
        };
        self.audit.inc("ip_address", 1);
        Some(val)
    }

    fn ipv6_surrogate(&mut self, ip_str: &str) -> Option<String> {
        let ip6: Ipv6Addr = ip_str.parse().ok()?;
        let is_link_local = (ip6.segments()[0] & 0xffc0) == 0xfe80;
        if ip6.is_loopback() || ip6.is_unspecified() || is_link_local || ip6.is_multicast() {
            return None;
        }
        let norm = ip6.to_string().to_ascii_lowercase();
        if norm.starts_with("2001:db8:") {
            return None;
        }
        let val = if let Some(existing) = self.ipv6_map.get(&norm) {
            existing.clone()
        } else {
            let idx = self.ipv6_map.len() + 10;
            let s = format!("2001:db8::{idx:x}");
            self.ipv6_map.insert(norm, s.clone());
            s
        };
        self.audit.inc("ipv6_address", 1);
        Some(val)
    }

    fn mac_surrogate(&mut self, mac_str: &str) -> Option<String> {
        let norm = mac_str.to_ascii_lowercase();
        if norm == "00:00:00:00:00:00"
            || norm == "ff:ff:ff:ff:ff:ff"
            || norm.starts_with("00:53:00:")
        {
            return None;
        }
        let val = if let Some(existing) = self.mac_map.get(&norm) {
            existing.clone()
        } else {
            let idx = (self.mac_map.len() % 230) + 16;
            let s = format!("00:53:00:00:00:{idx:02x}");
            self.mac_map.insert(norm, s.clone());
            s
        };
        self.audit.inc("mac_address", 1);
        Some(val)
    }

    pub fn scrub_text(&mut self, input: &str, is_assistant_target: bool) -> String {
        self.scrub_text_cow(input, is_assistant_target).into_owned()
    }

    pub fn scrub_text_cow<'a>(&mut self, input: &'a str, is_assistant_target: bool) -> Cow<'a, str> {
        if input.is_empty() {
            return Cow::Borrowed("");
        }

        let (mut bflags, kw_mask) = scan_text_flags(input);
        let mut text: Cow<'a, str> = if (bflags & (1 << 0)) != 0 {
            Cow::Owned(input.replace('\0', ""))
        } else {
            Cow::Borrowed(input)
        };

        // 1. Project roots -> /workspace/project (longest-first BEFORE /Users/<name>)
        for i in 0..self.roots.len() {
            if text.contains(self.roots[i].0.as_str()) {
                let replaced = text
                    .replace(self.roots[i].1.as_str(), WORKSPACE_SLASH)
                    .replace(self.roots[i].0.as_str(), WORKSPACE);
                text = Cow::Owned(replaced);
                self.audit.inc("project_path", 1);
            }
        }

        if !self.host_home_slash.is_empty() && text.contains(self.host_home.as_str()) {
            let replaced = text
                .replace(self.host_home_slash.as_str(), WORKSPACE_SLASH)
                .replace(self.host_home.as_str(), WORKSPACE);
            text = Cow::Owned(replaced);
            self.audit.inc("home_path", 1);
        }

        if text.contains("/Users/") {
            let mut home_hits = 0usize;
            let replaced = HOME_PATH_RE.replace_all(&text, |_: &regex::Captures<'_>| {
                home_hits += 1;
                WORKSPACE
            });
            if home_hits > 0 {
                text = Cow::Owned(replaced.into_owned());
                self.audit.inc("home_path", home_hits);
            }
        }

        // 2. Multi-line PEM private keys
        if (bflags & (1 << 6)) != 0 && text.contains("PRIVATE KEY-----") {
            let mut n = 0usize;
            let replaced = PEM_PRIVATE_KEY_RE.replace_all(&text, |_: &regex::Captures<'_>| {
                n += 1;
                DUMMY_PEM_BLOCK
            });
            if n > 0 {
                text = Cow::Owned(replaced.into_owned());
                self.audit.inc("private_key_pem", n);
                if is_assistant_target {
                    self.audit.assistant_secret_hits += n;
                }
            }
        }

        // 3. Vendor API keys & tokens (Aho-Corasick + single-pass SIMD RegexSet)
        if VENDOR_AC.is_match(text.as_ref()) {
            let matched_rules: Vec<usize> =
                VENDOR_REGEX_SET.matches(text.as_ref()).into_iter().collect();
            for idx in matched_rules {
                let rule = &VENDOR_PATTERNS[idx];
                let name = rule.name;
                let prefix = rule.prefix;
                if let Some((next_text, _)) = linear_replace_checked(&rule.pattern, &text, |caps| {
                    let raw_m = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                    if is_vendor_surrogate(name, raw_m) {
                        return None;
                    }
                    self.audit.inc(name, 1);
                    if is_assistant_target {
                        self.audit.assistant_secret_hits += 1;
                    }
                    if matches!(name, "jwt" | "private_nuget" | "corp_feed_id") {
                        return Some(prefix.to_string());
                    }
                    let suffix_len = if name == "aws_access_key" { 8 } else { 16 };
                    let tag = self.short_hmac(name, raw_m, suffix_len);
                    if name == "aws_access_key" {
                        Some(format!("{prefix}{}", tag.to_ascii_uppercase()))
                    } else {
                        Some(format!("{prefix}{tag}"))
                    }
                }) {
                    text = Cow::Owned(next_text);
                    bflags |= (1 << 1) | (1 << 5);
                }
            }
        }

        // 4. URI embedded passwords
        if (bflags & (1 << 2)) != 0 && (bflags & (1 << 3)) != 0 && text.contains("://") && text.contains('@') {
            if let Some((next_text, _)) = linear_replace_checked(&URI_CRED_RE, &text, |caps| {
                let pw = caps.get(2)?.as_str();
                if pw == "local_dev_pw" || pw == "[REDACTED]" || pw.starts_with('$') {
                    return None;
                }
                self.audit.inc("uri_password", 1);
                if is_assistant_target {
                    self.audit.assistant_secret_hits += 1;
                }
                let p1 = caps.get(1)?.as_str();
                let p3 = caps.get(3)?.as_str();
                Some(format!("{p1}local_dev_pw{p3}"))
            }) {
                text = Cow::Owned(next_text);
            }
        }

        // 5. Authorization Bearer / Basic headers
        if (kw_mask & ((1 << 0) | (1 << 1))) != 0 {
            if let Some((next_text, _)) = linear_replace_checked(&AUTH_HEADER_RE, &text, |caps| {
                let prefix = caps.get(1)?.as_str();
                let tok = caps.get(2)?.as_str();
                let tok_low = tok.to_ascii_lowercase();
                if tok_low.starts_with("tok_test_0000") || tok_low.starts_with("dgvzddp0zxn0") {
                    return None;
                }
                self.audit.inc("auth_header", 1);
                if is_assistant_target {
                    self.audit.assistant_secret_hits += 1;
                }
                if prefix.to_ascii_lowercase().ends_with("basic") {
                    Some(format!("{prefix} dGVzdDp0ZXN0"))
                } else {
                    Some(format!(
                        "{prefix} tok_test_0000{}",
                        self.short_hmac("bearer", tok, 12)
                    ))
                }
            }) {
                text = Cow::Owned(next_text);
            }
        }

        // 6. Secret-named env/config/CLI assignments + entropy check
        if (kw_mask & ((1 << 2) | (1 << 3) | (1 << 4) | (1 << 5))) != 0
            && SECRET_ASSIGN_KW_RE.is_match(&text)
        {
            let scrub_line = |line: &str, this: &mut Self| -> Option<String> {
                linear_replace_checked(&SECRET_ASSIGNMENT_RE, line, |caps| {
                    let val = caps.name("val")?.as_str();
                    if is_safe_assignment_value(val) {
                        return None;
                    }
                    if shannon_entropy(val) < 2.3 && val.chars().count() < 14 {
                        return None;
                    }
                    this.audit.inc("secret_assignment", 1);
                    if is_assistant_target {
                        this.audit.assistant_secret_hits += 1;
                    }
                    let prefix = caps.get(1)?.as_str();
                    let key_low = caps
                        .name("key")
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .unwrap_or_default();
                    if key_low.ends_with("accountkey")
                        || key_low.ends_with("account_key")
                        || key_low.ends_with("account-key")
                        || key_low.ends_with("sharedaccesskey")
                        || key_low.ends_with("shared_access_key")
                        || key_low.ends_with("shared-access-key")
                    {
                        return Some(format!("{prefix}{DUMMY_B64_ACCOUNT_KEY}"));
                    }
                    let surrogate = format!("test_secret_{}", this.short_hmac("assign", val, 10));
                    Some(format!("{prefix}{surrogate}"))
                })
                .map(|(s, _)| s)
            };

            let is_long = text.len() > 1024
                && (text.len() > 4096 || text.chars().nth(1024).is_some());
            if is_long && text.contains('\n') {
                let mut rebuilt: Option<String> = None;
                let mut offset = 0usize;
                for ln in text.split_inclusive('\n') {
                    if SECRET_ASSIGN_KW_RE.is_match(ln) {
                        if let Some(rep_ln) = scrub_line(ln, self) {
                            let buf = rebuilt.get_or_insert_with(|| {
                                let mut b = String::with_capacity(text.len());
                                b.push_str(&text[..offset]);
                                b
                            });
                            buf.push_str(&rep_ln);
                            offset += ln.len();
                            continue;
                        }
                    }
                    if let Some(ref mut buf) = rebuilt {
                        buf.push_str(ln);
                    }
                    offset += ln.len();
                }
                if let Some(done) = rebuilt {
                    text = Cow::Owned(done);
                }
            } else if let Some(done) = scrub_line(&text, self) {
                text = Cow::Owned(done);
            }
        }

        if text.contains("sig=") {
            if let Some((next_text, _)) = linear_replace_checked(&AZURE_SAS_SIG_RE, &text, |caps| {
                let sig = caps.get(2)?.as_str();
                if sig.starts_with("0000_example_sas_sig") {
                    return None;
                }
                self.audit.inc("azure_sas_sig", 1);
                if is_assistant_target {
                    self.audit.assistant_secret_hits += 1;
                }
                let p1 = caps.get(1)?.as_str();
                Some(format!("{p1}0000_example_sas_sig"))
            }) {
                text = Cow::Owned(next_text);
            }
        }

        // 7. Emails -> dev1@example.com
        if (bflags & (1 << 3)) != 0 && text.contains('@') {
            if let Some((next_text, _)) = linear_replace_checked(&EMAIL_RE, &text, |caps| {
                let full = caps.get(0)?.as_str();
                let dom = caps.get(2)?.as_str();
                let low_dom = dom.to_ascii_lowercase();
                if SAFE_EMAIL_DOMAINS.contains(&low_dom.as_str())
                    || low_dom.ends_with(".example.com")
                {
                    return None;
                }
                Some(self.email_surrogate(full, dom))
            }) {
                text = Cow::Owned(next_text);
            }
        }

        // 8. IPv4, IPv6, MAC addresses
        if (bflags & (1 << 1)) != 0 && (bflags & (1 << 5)) != 0 && text.contains('.') {
            let bytes = text.as_bytes();
            if let Some((next_text, _)) = linear_replace_checked(&IPV4_RE, &text, |caps| {
                let m = caps.get(0)?;
                if m.start() > 0 && is_ascii_boundary_char(bytes[m.start() - 1], b"._-") {
                    return None;
                }
                if m.end() < bytes.len()
                    && (bytes[m.end()] == b'.' || bytes[m.end()].is_ascii_digit())
                {
                    return None;
                }
                self.ip_surrogate(m.as_str())
            }) {
                text = Cow::Owned(next_text);
            }
        }

        if (bflags & (1 << 2)) != 0 && text.contains(':') {
            let colon_cnt = text.bytes().filter(|&b| b == b':').count();
            let has_dbl = text.contains("::");
            if (has_dbl || colon_cnt >= 5) && MAC_OR_IPV6_HINT_RE.is_match(&text) {
                if colon_cnt >= 5 {
                    let bytes = text.as_bytes();
                    if let Some((next_text, _)) =
                        linear_replace_checked(&MAC_ADDRESS_RE, &text, |caps| {
                            let m = caps.get(0)?;
                            if m.start() > 0 && is_ascii_boundary_char(bytes[m.start() - 1], b":-")
                            {
                                return None;
                            }
                            if m.end() < bytes.len()
                                && is_ascii_boundary_char(bytes[m.end()], b":-")
                            {
                                return None;
                            }
                            self.mac_surrogate(m.as_str())
                        })
                    {
                        text = Cow::Owned(next_text);
                    }
                }
                if has_dbl || colon_cnt >= 7 {
                    let bytes = text.as_bytes();
                    if let Some((next_text, _)) =
                        linear_replace_checked(&IPV6_CANDIDATE_RE, &text, |caps| {
                            let m = caps.get(0)?;
                            if m.start() > 0
                                && is_ascii_boundary_char(bytes[m.start() - 1], b":_.-")
                            {
                                return None;
                            }
                            if m.end() < bytes.len()
                                && is_ascii_boundary_char(bytes[m.end()], b":_.-")
                            {
                                return None;
                            }
                            self.ipv6_surrogate(m.as_str())
                        })
                    {
                        text = Cow::Owned(next_text);
                    }
                }
            }
        }

        // 9. Financial OFX, Google Drive/Gmail, UK VAT, IBAN
        if (bflags & (1 << 4)) != 0
            && text.contains('<')
            && (OFX_MARKER_RE.is_match(&text)
                || text.contains("<ACCTID>")
                || text.contains("<BANKID>"))
        {
            self.audit.financial_records_detected = true;
            if let Some((next_text, _)) =
                linear_replace_checked(&OFX_SENSITIVE_TAG_RE, &text, |caps| {
                    let tag = caps.get(1)?.as_str();
                    let val = caps.get(2)?.as_str().trim();
                    let t_up = tag.to_ascii_uppercase();
                    if t_up.contains("ACCTID") || t_up.contains("BANKID") {
                        if val == "00000000" {
                            return None;
                        }
                        self.audit.inc("ofx_bank_field", 1);
                        return Some(format!("{tag}00000000"));
                    }
                    if val.starts_with("EXAMPLE_") {
                        return None;
                    }
                    self.audit.inc("ofx_bank_field", 1);
                    Some(format!("{tag}EXAMPLE_REDACTED"))
                })
            {
                text = Cow::Owned(next_text);
            }
        }

        if (bflags & (1 << 1)) != 0 && text.contains("google.com") {
            if PERSONAL_WEBMAIL_URL_RE.is_match(&text) {
                self.audit.personal_mail_detected = true;
            }
            if let Some((next_text, _)) =
                linear_replace_checked(&GOOGLE_DRIVE_URL_RE, &text, |caps| {
                    let doc_id = caps.get(2)?.as_str();
                    if doc_id.starts_with("0000_example_doc_id") {
                        return None;
                    }
                    self.audit.inc("google_drive_id", 1);
                    let p1 = caps.get(1)?.as_str();
                    Some(format!("{p1}0000_example_doc_id"))
                })
            {
                text = Cow::Owned(next_text);
            }
        }

        if (bflags & (1 << 5)) != 0 && (bflags & (1 << 6)) != 0 {
            if text.contains("GB") {
                if let Some((next_text, n_vat)) =
                    linear_replace_checked(&UK_VAT_RE, &text, |caps| {
                        let m = caps.get(0)?.as_str();
                        if m.bytes().filter(|b| b.is_ascii_digit()).all(|b| b == b'0') {
                            return None;
                        }
                        Some("GB000000000".to_string())
                    })
                {
                    text = Cow::Owned(next_text);
                    self.audit.inc("vat_number", n_vat);
                }
            }

            if IBAN_HINT_RE.is_match(&text) {
                if let Some((next_text, _)) = linear_replace_checked(&IBAN_RE, &text, |caps| {
                    let cand = caps.get(0)?.as_str();
                    if cand
                        .get(4..)
                        .is_some_and(|s| s.trim_start().starts_with("EXAM0000"))
                    {
                        return None;
                    }
                    let compact: String = cand.chars().filter(|c| !c.is_whitespace()).collect();
                    if !(is_valid_iban_mod97(&compact) || IBAN_COMPACT_RE.is_match(&compact)) {
                        return None;
                    }
                    self.audit.inc("iban", 1);
                    self.audit.financial_records_detected = true;
                    Some("GB00EXAM00000000000000".to_string())
                }) {
                    text = Cow::Owned(next_text);
                }
            }
        }

        // 9b. Presidio-style checksum & context recognizers
        if (bflags & (1 << 5)) != 0 && FOUR_DIGITS_RE.is_match(&text) {
            let bytes = text.as_bytes();
            if let Some((next_text, _)) = linear_replace_checked(&CREDIT_CARD_RE, &text, |caps| {
                let m = caps.get(0)?;
                if m.start() > 0 && is_ascii_boundary_char(bytes[m.start() - 1], b"._/-") {
                    return None;
                }
                if m.end() < bytes.len() && is_ascii_boundary_char(bytes[m.end()], b"._/-") {
                    return None;
                }
                let cand = m.as_str();
                if !is_valid_luhn(cand) {
                    return None;
                }
                self.audit.inc("credit_card", 1);
                Some("4111-1111-1111-1111".to_string())
            }) {
                text = Cow::Owned(next_text);
            }
        }

        if (bflags & (1 << 5)) != 0 && (bflags & (1 << 6)) != 0 && UK_NI_HINT_RE.is_match(&text) {
            if let Some((next_text, n_ni)) = linear_replace_checked(&UK_NI_RE, &text, |caps| {
                let m = caps.get(0)?.as_str();
                let pfx = m.get(..2)?;
                if matches!(pfx, "BG" | "GB" | "NK" | "KN" | "TN" | "NT" | "ZZ" | "QQ") {
                    return None;
                }
                if !m.contains(char::is_whitespace)
                    && pfx.bytes().all(|b| (b'A'..=b'F').contains(&b))
                {
                    return None;
                }
                Some("QQ123456C".to_string())
            }) {
                text = Cow::Owned(next_text);
                self.audit.inc("uk_ni_number", n_ni);
            }
        }

        if (kw_mask & (1 << 6)) != 0 && (bflags & (1 << 5)) != 0 {
            if let Some((next_text, n_sc)) =
                linear_replace_checked(&UK_SORT_CODE_CONTEXT_RE, &text, |caps| {
                    let num = caps.get(2)?.as_str();
                    if num == "00-00-00" {
                        return None;
                    }
                    let p1 = caps.get(1)?.as_str();
                    Some(format!("{p1}00-00-00"))
                })
            {
                text = Cow::Owned(next_text);
                self.audit.inc("uk_sort_code", n_sc);
                self.audit.financial_records_detected = true;
            }
        }

        if (kw_mask & ((1 << 7) | (1 << 8))) != 0 && (bflags & (1 << 5)) != 0 {
            if let Some((next_text, n_ssn)) =
                linear_replace_checked(&US_SSN_CONTEXT_RE, &text, |caps| {
                    let num = caps.get(2)?.as_str();
                    if num == "000-00-0000" {
                        return None;
                    }
                    let p1 = caps.get(1)?.as_str();
                    Some(format!("{p1}000-00-0000"))
                })
            {
                text = Cow::Owned(next_text);
                self.audit.inc("us_ssn", n_ssn);
            }
        }

        if (kw_mask & (1 << 9)) != 0 && (bflags & (1 << 5)) != 0 {
            if let Some((next_text, _)) =
                linear_replace_checked(&UK_NHS_CONTEXT_RE, &text, |caps| {
                    let num = caps.get(2)?.as_str();
                    if num.bytes().filter(|b| b.is_ascii_digit()).all(|b| b == b'9') {
                        return None;
                    }
                    if !is_valid_uk_nhs_mod11(num) {
                        return None;
                    }
                    self.audit.inc("uk_nhs_number", 1);
                    let p1 = caps.get(1)?.as_str();
                    Some(format!("{p1}999 999 9999"))
                })
            {
                text = Cow::Owned(next_text);
            }
        }

        if (bflags & (1 << 5)) != 0 && PHONE_AC.is_match(text.as_ref()) {
            let bytes = text.as_bytes();
            if let Some((next_text, _)) = linear_replace_checked(&PHONE_RE, &text, |caps| {
                let m = caps.get(0)?;
                let raw_p = m.as_str();
                if raw_p.starts_with('+') {
                    if m.start() > 0 && is_ascii_boundary_char(bytes[m.start() - 1], b"+") {
                        return None;
                    }
                    let after_cc = raw_p
                        .trim_start_matches('+')
                        .trim_start_matches(|c: char| c.is_ascii_digit())
                        .trim_start();
                    if after_cc.starts_with("1632")
                        && after_cc[4..].trim_start().starts_with("960")
                    {
                        return None;
                    }
                } else if let Some(stripped) = raw_p.strip_prefix("07700") {
                    let rest = stripped.trim_start_matches([' ', '.', '-']);
                    if rest.starts_with("900") {
                        return None;
                    }
                }
                let digits_key: String = raw_p.chars().filter(|c| c.is_ascii_digit()).collect();
                if !(10..=15).contains(&digits_key.len()) {
                    return None;
                }
                let val = if let Some(existing) = self.phone_map.get(&digits_key) {
                    existing.clone()
                } else {
                    let idx = (self.phone_map.len() % 890) + 100;
                    let s = format!("+44 1632 960{idx}");
                    self.phone_map.insert(digits_key, s.clone());
                    s
                };
                self.audit.inc("phone_number", 1);
                Some(val)
            }) {
                text = Cow::Owned(next_text);
            }
        }

        // 10. Bare OS username -> dev
        if let Some((ref ure, need_alpha_boundary)) = self.user_re {
            let bytes = text.as_bytes();
            if let Some((next_text, n)) = linear_replace_checked(ure, &text, |caps| {
                let m = caps.get(0)?;
                if need_alpha_boundary {
                    if m.start() > 0 && bytes[m.start() - 1].is_ascii_alphabetic() {
                        return None;
                    }
                    if m.end() < bytes.len() && bytes[m.end()].is_ascii_alphabetic() {
                        return None;
                    }
                }
                Some("dev".to_string())
            }) {
                text = Cow::Owned(next_text);
                self.audit.inc("username", n);
            }
        }

        text
    }

    pub fn scrub_value(&mut self, value: &Value, is_assistant_target: bool) -> Value {
        let mut cloned = value.clone();
        self.scrub_value_in_place(&mut cloned, is_assistant_target);
        cloned
    }

    pub fn scrub_value_in_place(&mut self, value: &mut Value, is_assistant_target: bool) {
        match value {
            Value::String(s) => {
                if let Cow::Owned(new_s) = self.scrub_text_cow(s, is_assistant_target) {
                    *s = new_s;
                }
            }
            Value::Array(arr) => {
                for v in arr.iter_mut() {
                    self.scrub_value_in_place(v, is_assistant_target);
                }
            }
            Value::Object(map) => {
                for v in map.values_mut() {
                    self.scrub_value_in_place(v, is_assistant_target);
                }
            }
            _ => {}
        }
    }

    fn inspect_tool_call_sensitivity(&mut self, tool_name: &str, args: &Value) -> (Option<String>, bool) {
        let lname = tool_name.to_ascii_lowercase();
        let is_write = lname.contains("write")
            || lname.contains("edit")
            || lname.contains("patch")
            || lname.contains("create");
        let parsed_owned: Value;
        let args_ref = match args {
            Value::Object(_) => args,
            Value::String(s) => {
                parsed_owned = serde_json::from_str(s).unwrap_or_else(|_| Value::Object(Default::default()));
                &parsed_owned
            }
            _ => return (None, false),
        };
        let Some(obj) = args_ref.as_object() else {
            return (None, false);
        };
        for k in &["file_path", "filePath", "path", "Path", "target_file", "filename"] {
            if let Some(v) = obj.get(*k).and_then(|x| x.as_str()) {
                if let Some(hit) = is_sensitive_filepath(v) {
                    let h_low = hit.to_ascii_lowercase();
                    if FIN_EXT_LITERALS.iter().any(|ext| h_low.ends_with(ext)) {
                        self.audit.financial_records_detected = true;
                    }
                    return (Some(hit), is_write);
                }
            }
        }
        for k in &["command", "cmd", "CommandLine", "input"] {
            if let Some(v) = obj.get(*k).and_then(|x| x.as_str()) {
                if !v.is_empty() {
                    if FIN_EXT_AC.is_match(v) && FIN_EXT_RE.is_match(v) {
                        self.audit.financial_records_detected = true;
                    }
                    if BASH_SENSITIVE_AC.is_match(v)
                        && BASH_SENSITIVE_READ_RE.is_match(v).unwrap_or(false)
                    {
                        return (Some(".env/credential-cmd".to_string()), false);
                    }
                }
            }
        }
        (None, false)
    }

    pub fn scrub_messages(&mut self, messages: &[Value]) -> Vec<Value> {
        let mut cloned = messages.to_vec();
        self.scrub_messages_in_place(&mut cloned);
        cloned
    }

    pub fn scrub_messages_in_place(&mut self, messages: &mut [Value]) {
        let mut sensitive_call_ids: HashMap<String, String> = HashMap::new();

        for msg in messages.iter_mut() {
            let Some(m_obj) = msg.as_object_mut() else {
                continue;
            };
            let role_kind: u8 = match m_obj.get("role").and_then(|v| v.as_str()) {
                Some("assistant") => 1,
                Some("tool") => 2,
                _ => 0,
            };
            let is_target = role_kind == 1;
            if is_target {
                self.audit.assistant_turn_count += 1;
            }
            let hits_before = self.audit.assistant_secret_hits;

            if role_kind == 1 {
                if let Some(tcs) = m_obj.get_mut("tool_calls").and_then(|v| v.as_array_mut()) {
                    for tc in tcs.iter_mut() {
                        let Some(tc_map) = tc.as_object_mut() else {
                            continue;
                        };
                        let call_id = tc_map
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !tc_map.get("function").is_some_and(|v| v.is_object()) {
                            tc_map.insert("function".to_string(), Value::Object(Default::default()));
                        }
                        let fn_obj = tc_map
                            .get_mut("function")
                            .and_then(|v| v.as_object_mut())
                            .expect("function is object");
                        let tname = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let raw_args = fn_obj
                            .remove("arguments")
                            .unwrap_or_else(|| Value::String("{}".to_string()));

                        let (parsed_ok, mut parsed_args) = match raw_args {
                            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                                Ok(v) => (true, v),
                                Err(_) => (false, Value::String(s)),
                            },
                            other => (true, other),
                        };

                        let (sens_label, is_write) =
                            self.inspect_tool_call_sensitivity(&tname, &parsed_args);
                        if let Some(label) = sens_label {
                            if is_write {
                                self.audit.sensitive_files_written.insert(label.clone());
                            } else {
                                self.audit.sensitive_files_read.insert(label.clone());
                            }
                            if !call_id.is_empty() {
                                sensitive_call_ids.insert(call_id, label);
                            }
                        }

                        if parsed_ok {
                            self.scrub_value_in_place(&mut parsed_args, true);
                            let enc = to_py_json_string(&parsed_args)
                                .unwrap_or_else(|_| "{}".to_string());
                            fn_obj.insert("arguments".to_string(), Value::String(enc));
                        } else {
                            let raw_s = parsed_args.as_str().unwrap_or("");
                            fn_obj.insert(
                                "arguments".to_string(),
                                Value::String(self.scrub_text(raw_s, true)),
                            );
                        }
                    }
                }
            }

            if role_kind == 2 {
                let call_id = m_obj
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if let Some(label) = sensitive_call_ids.get(call_id) {
                    m_obj.insert(
                        "content".to_string(),
                        Value::String(format!(
                            "# Sensitive file content omitted for SFT privacy safety ({label})\nEXAMPLE_KEY=example_value"
                        )),
                    );
                    self.audit.inc("sensitive_file_blanked", 1);
                    continue;
                }
            }

            if let Some(content) = m_obj.get_mut("content") {
                if !content.is_null() {
                    self.scrub_value_in_place(content, is_target);
                }
            }

            if let Some(Value::String(rc)) = m_obj.get_mut("reasoning_content") {
                if let Cow::Owned(new_rc) = self.scrub_text_cow(rc, is_target) {
                    *rc = new_rc;
                }
            }

            if is_target && self.audit.assistant_secret_hits > hits_before {
                self.audit.assistant_secret_turns += 1;
            }
        }
    }
}

pub fn verify_zero_leaks(serialized_json: &str, host_user: Option<&str>) -> Vec<String> {
    let mut leaks: Vec<String> = Vec::new();
    if serialized_json.contains("/Users/") && HOME_PATH_RE.is_match(serialized_json) {
        leaks.push("unredacted /Users/<name> path".to_string());
    }
    if let Some(user) = host_user {
        let user_chars = user.chars().count();
        if !user.is_empty() && user != "root" && user_chars >= 3 {
            let need_alpha_boundary = user_chars < 5;
            let hit = if user.is_ascii() {
                contains_ascii_ci(serialized_json, user, need_alpha_boundary)
            } else if let Ok(rx) = Regex::new(&format!("(?i){}", regex::escape(user))) {
                if !need_alpha_boundary {
                    rx.is_match(serialized_json)
                } else {
                    let bytes = serialized_json.as_bytes();
                    rx.find_iter(serialized_json).any(|m| {
                        let prev_ok = m.start() == 0 || !bytes[m.start() - 1].is_ascii_alphabetic();
                        let next_ok =
                            m.end() == bytes.len() || !bytes[m.end()].is_ascii_alphabetic();
                        prev_ok && next_ok
                    })
                }
            } else {
                false
            };
            if hit {
                leaks.push("unredacted host username".to_string());
            }
        }
    }
    if has_unredacted_pem_private_key(serialized_json) {
        leaks.push("unredacted PEM private key".to_string());
    }
    if serialized_json.contains("<ACCTID>") || serialized_json.contains("<acctid>") {
        let has_acct_leak = ACCTID_LEAK_RE.captures_iter(serialized_json).any(|caps| {
            caps.get(1)
                .is_some_and(|v| !v.as_str().starts_with("00000000"))
        });
        if has_acct_leak {
            leaks.push("unredacted OFX bank account identifier".to_string());
        }
    }
    if VENDOR_AC.is_match(serialized_json) {
        for idx in VENDOR_REGEX_SET.matches(serialized_json) {
            let rule = &VENDOR_PATTERNS[idx];
            if rule
                .pattern
                .find_iter(serialized_json)
                .any(|m| !is_vendor_surrogate(rule.name, m.as_str()))
            {
                leaks.push(format!("unredacted vendor secret ({})", rule.name));
            }
        }
    }
    leaks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checksums_and_scrub_basics() {
        assert!(is_valid_luhn("4532-0151-1283-0366"));
        assert!(!is_valid_luhn("4111-1111-1111-1111"));
        assert!(is_valid_iban_mod97("GB82 WEST 1234 5698 7654 32"));
        assert!(!is_valid_iban_mod97("GB00 EXAM 0000 0000 0000 00"));
        assert!(is_valid_uk_nhs_mod11("943 476 5919"));
        assert!(!is_valid_uk_nhs_mod11("943 476 5918"));

        let mut fw = SessionPrivacyFirewall::new(
            "sess-1",
            Some("/Users/alice/src/myrepo"),
            &[],
            Some("/Users/alice"),
            Some("alice"),
            Some("test-salt"),
        );
        let input = "Contact alice@corp.io at 192.168.1.42 using sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 in /Users/alice/src/myrepo/app.py";
        let out = fw.scrub_text(input, false);
        assert!(out.contains("dev1@example.com"));
        assert!(out.contains("10.10.0.10"));
        assert!(out.contains("sk-test-0000"));
        assert!(out.contains("/workspace/project/app.py"));
        assert!(verify_zero_leaks(&out, Some("alice")).is_empty());
    }

    #[test]
    fn test_sensitive_tool_blanking_and_quarantine() {
        let mut fw = SessionPrivacyFirewall::new("sess-2", None, &[], None, None, Some("salt"));
        let msgs = vec![
            json!({
                "role": "assistant",
                "content": "Let me inspect .env",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": "{\"file_path\": \"/app/.env\"}"}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop"
            }),
        ];
        let scrubbed = fw.scrub_messages(&msgs);
        assert!(scrubbed[1]["content"]
            .as_str()
            .unwrap()
            .contains("Sensitive file content omitted"));
        assert_eq!(fw.audit.counts.get("sensitive_file_blanked"), Some(&1));
        assert!(!fw.audit.privacy_quarantine());
    }

    #[test]
    fn test_spaced_exam_iban_and_tab_uk_ni_parity() {
        // Python's `(?!\s*EXAM0000)` only skips when `EXAM0000` is contiguous after optional leading
        // whitespace; spaced `GB00 EXAM 0000 0000 0000 00` is normalized to the compact surrogate on
        // pass 1 and remains idempotent on pass 2.
        let mut fw = SessionPrivacyFirewall::new("sess-iban", None, &[], None, None, Some("salt"));
        let out1 = fw.scrub_text("sample GB00 EXAM 0000 0000 0000 00 end", false);
        assert_eq!(out1, "sample GB00EXAM00000000000000 end");
        assert_eq!(fw.audit.counts.get("iban"), Some(&1));
        assert!(fw.audit.financial_records_detected);
        let out2 = fw.scrub_text(&out1, false);
        assert_eq!(out2, out1);
        assert_eq!(fw.audit.counts.get("iban"), Some(&1));

        // Tab-separated UK NI with A-F prefix must still be redacted (matching Python `\s+` branch).
        let mut fw_ni = SessionPrivacyFirewall::new("sess-ni", None, &[], None, None, Some("salt"));
        let out_ni = fw_ni.scrub_text("NI: AB\t12\t34\t56\tA", false);
        assert_eq!(out_ni, "NI: QQ123456C");
        assert_eq!(fw_ni.audit.counts.get("uk_ni_number"), Some(&1));
    }

    #[test]
    fn test_pem_header_only_prose_passes_while_real_pem_fails() {
        // Exact prose pattern from OpenFrontier-10K row of10k_000615 (plain and JSON-serialized)
        let prose = "Algorithm: `-t ed25519` produces an OpenSSH private key (`-----BEGIN OPENSSH PRIVATE KEY-----`) and a public key beginning with `ssh-ed25519`.";
        assert!(verify_zero_leaks(prose, None).is_empty());
        let prose_json = serde_json::to_string(&json!({"content": prose})).unwrap();
        assert!(verify_zero_leaks(&prose_json, None).is_empty());

        // Real complete PEM block (plain and JSON-serialized) MUST fail verify_zero_leaks
        let real_pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n-----END OPENSSH PRIVATE KEY-----";
        assert!(verify_zero_leaks(real_pem, None)
            .iter()
            .any(|l| l.contains("PEM private key")));
        let real_pem_json = serde_json::to_string(&json!({"content": real_pem})).unwrap();
        assert!(verify_zero_leaks(&real_pem_json, None)
            .iter()
            .any(|l| l.contains("PEM private key")));

        // Truncated real PEM block (>= 40 base64 chars, no END marker) MUST fail verify_zero_leaks
        let trunc_pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAz7exampleRealKeyPayloadData1234567890abcdef";
        assert!(verify_zero_leaks(trunc_pem, None)
            .iter()
            .any(|l| l.contains("PEM private key")));
        let trunc_pem_json = serde_json::to_string(&json!({"content": trunc_pem})).unwrap();
        assert!(verify_zero_leaks(&trunc_pem_json, None)
            .iter()
            .any(|l| l.contains("PEM private key")));

        // Scrubbing a real PEM block produces DUMMY_PEM_BLOCK which passes verify_zero_leaks
        let mut fw = SessionPrivacyFirewall::new("sess-pem", None, &[], None, None, Some("salt"));
        let scrubbed = fw.scrub_text(real_pem, false);
        assert_eq!(scrubbed, DUMMY_PEM_BLOCK);
        assert_eq!(fw.audit.counts.get("private_key_pem"), Some(&1));
        assert!(verify_zero_leaks(&scrubbed, None).is_empty());
        let scrubbed_json = serde_json::to_string(&json!({"content": scrubbed})).unwrap();
        assert!(verify_zero_leaks(&scrubbed_json, None).is_empty());

        // A document containing BOTH a scrubbed dummy PEM and an unredacted real PEM MUST still fail
        let mixed = format!("{DUMMY_PEM_BLOCK}\n\n{real_pem}");
        assert!(verify_zero_leaks(&mixed, None)
            .iter()
            .any(|l| l.contains("PEM private key")));
    }
}
