//! Deterministic HMAC-SHA256 synthetic entity vault & LLM semantic PII replacement scrubber.
//!
//! 100% parity with `apply_llm_pii_replacements` and `scrub_strings_with_replacements` in `src/privacy.py`.

use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::env;
use std::sync::LazyLock;

const FALLBACK_FIRST_NAMES: &[&str] = &[
    "Alex", "Jordan", "Morgan", "Taylor", "Casey", "Riley", "Avery", "Quinn", "Jamie", "Parker",
    "Skyler", "Drew", "Cameron", "Reese", "Rowan", "Sage", "Hayden", "Robin", "Ellis", "Sam",
];

const FALLBACK_LAST_NAMES: &[&str] = &[
    "Carter", "Bennett", "Parker", "Morgan", "Hayes", "Brooks", "Reed", "Foster", "Bailey",
    "Cooper", "Turner", "Ward", "Collins", "Stewart", "Morris", "Rogers", "Cook", "Bell", "Murphy",
    "Bailey",
];

const FALLBACK_ORG_PREFIXES: &[&str] = &[
    "Northbridge",
    "Oakridge",
    "Silverline",
    "Clearwater",
    "Westbrook",
    "Crestview",
    "Stonegate",
    "Redwood",
    "Fairview",
    "Highland",
    "Brookfield",
    "Ironwood",
    "Bluewater",
    "Meadowbrook",
    "Pinecrest",
    "Harborview",
];

const FALLBACK_ORG_NOUNS: &[&str] = &[
    "Systems",
    "Digital",
    "Analytics",
    "Technologies",
    "Ventures",
    "Holdings",
    "Logistics",
    "Consulting",
    "Labs",
    "Engineering",
    "Cloud",
    "Partners",
];

const FALLBACK_STREETS: &[&str] = &[
    "Oakwood Avenue",
    "Station Road",
    "Highfield Close",
    "Parkside Lane",
    "Millbrook Way",
    "Victoria Grove",
    "Meadow View",
    "Cedarhurst Drive",
];

const FALLBACK_TOWNS: &[&str] = &[
    "Sampleton",
    "Brookhaven",
    "Westford",
    "Clearvale",
    "Northgate",
    "Fairhaven",
    "Millfield",
    "Oakham",
];

const GENERIC_PLACEHOLDER_REPLACEMENTS: &[&str] = &[
    "",
    "redacted",
    "[redacted]",
    "<redacted>",
    "xxx",
    "xxxx",
    "person",
    "user",
    "company",
    "example",
    "examplecorp",
    "example corp",
    "alex dev",
    "john doe",
    "jane doe",
];

const PROTECTED_TOKENS_LOWER: &[&str] = &[
    "dev",
    "localhost",
    "127.0.0.1",
    "example",
    "example.com",
    "example.org",
    "example.net",
    "/workspace/project",
    "local_dev_pw",
    "gb000000000",
    "gb00exam00000000000000",
    "qq123456c",
    "4111-1111-1111-1111",
    "example_redacted",
    "00000000",
    "0000_example_doc_id",
    "claude",
    "openai",
    "anthropic",
    "google",
    "microsoft",
    "github",
    "docker",
    "postgres",
    "postgresql",
    "python",
    "react",
    "typescript",
    "javascript",
    "dotnet",
    "xunit",
    "mediatr",
    "polly",
    "fluentvalidation",
    "scalar",
    "tailwind",
];

static UUID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        .expect("uuid re")
});

static HASH_DIGEST_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[0-9a-f]{32,64}$").expect("hash digest re"));

/// Minimal FIPS 180-4 SHA-256 implementation (zero extra crate dependency).
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha256(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut inner = Vec::with_capacity(64 + msg.len());
    for b in k_block {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(msg);
    let inner_hash = sha256(&inner);

    let mut outer = [0u8; 96];
    for (i, b) in k_block.iter().enumerate() {
        outer[i] = b ^ 0x5c;
    }
    outer[64..96].copy_from_slice(&inner_hash);
    sha256(&outer)
}

/// Session-consistent, collision-free deterministic synthetic surrogate vault.
pub struct SyntheticEntityVault {
    session_id: String,
    salt: Vec<u8>,
    entity_map: HashMap<(String, String), String>,
    used_lower: HashSet<String>,
}

impl SyntheticEntityVault {
    pub fn new(session_id: &str, salt: Option<&str>) -> Self {
        let eff_salt = salt
            .map(str::to_string)
            .or_else(|| env::var("REDACT_SALT").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "sft-surrogate-salt".to_string());
        Self {
            session_id: if session_id.is_empty() {
                "default-session".to_string()
            } else {
                session_id.to_string()
            },
            salt: eff_salt.into_bytes(),
            entity_map: HashMap::new(),
            used_lower: HashSet::new(),
        }
    }

    fn seed_u64(&self, category: &str, norm_key: &str, attempt: usize) -> u64 {
        let input = format!("{}:{}:{}:{}", self.session_id, category, norm_key, attempt);
        let digest = hmac_sha256(&self.salt, input.as_bytes());
        u64::from_be_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ])
    }

    fn draw_candidate(&self, raw_text: &str, category: &str, seed_val: u64) -> String {
        let cat = category.to_ascii_lowercase();
        let words: Vec<&str> = raw_text.split_whitespace().collect();
        let hex_tag = format!("{:04x}", seed_val & 0xFFFF);

        match cat.as_str() {
            "person_name" | "person" => {
                let first = FALLBACK_FIRST_NAMES[(seed_val as usize) % FALLBACK_FIRST_NAMES.len()];
                if words.len() <= 1 {
                    first.to_string()
                } else {
                    let last = FALLBACK_LAST_NAMES
                        [((seed_val >> 8) as usize) % FALLBACK_LAST_NAMES.len()];
                    format!("{first} {last}")
                }
            }
            "org_name" | "organization" | "company" => {
                let raw_last = words
                    .last()
                    .copied()
                    .unwrap_or("")
                    .trim_end_matches(['.', ',', ';', ':']);
                let keep_suffix = match raw_last.to_ascii_lowercase().as_str() {
                    "ltd" | "limited" | "inc" | "llc" | "plc" | "corp" | "gmbh" | "software" => {
                        raw_last
                    }
                    _ => "Ltd",
                };
                let p1 = FALLBACK_ORG_PREFIXES[(seed_val as usize) % FALLBACK_ORG_PREFIXES.len()];
                let p2 = FALLBACK_ORG_NOUNS[((seed_val >> 8) as usize) % FALLBACK_ORG_NOUNS.len()];
                format!("{p1} {p2} {keep_suffix}").trim().to_string()
            }
            "location" | "address" | "street_address" => {
                let house_no = (seed_val % 180) + 10;
                let st = FALLBACK_STREETS[(seed_val as usize) % FALLBACK_STREETS.len()];
                let tw = FALLBACK_TOWNS[((seed_val >> 8) as usize) % FALLBACK_TOWNS.len()];
                format!("{house_no} {st} {tw}")
            }
            "hostname" | "domain" => format!("svc-{hex_tag}.example.com"),
            "financial_id" | "tax_id" | "account_number" | "invoice_id" => {
                if raw_text.to_ascii_uppercase().starts_with("GB") {
                    "GB000000000".to_string()
                } else {
                    format!("REF-0000-{}", hex_tag.to_ascii_uppercase())
                }
            }
            "phone" | "phone_number" => {
                let num = 100 + (seed_val % 880);
                format!("+44 1632 960{num}")
            }
            "email" | "email_address" => {
                let num = 1 + (seed_val % 900);
                format!("user{num}@example.com")
            }
            _ => format!("test_secret_{:010x}", seed_val & 0xFF_FFFF_FFFF),
        }
    }

    pub fn surrogate_for(&mut self, raw_text: &str, category: &str) -> String {
        let cat = if category.trim().is_empty() {
            "semantic_pii".to_string()
        } else {
            category.trim().to_ascii_lowercase()
        };
        let norm_key = if matches!(
            cat.as_str(),
            "person_name"
                | "person"
                | "org_name"
                | "organization"
                | "company"
                | "location"
                | "hostname"
                | "domain"
        ) {
            raw_text.trim().to_ascii_lowercase()
        } else {
            raw_text.trim().to_string()
        };
        let cache_key = (cat.clone(), norm_key.clone());
        if let Some(existing) = self.entity_map.get(&cache_key) {
            return existing.clone();
        }

        let raw_low = raw_text.trim().to_ascii_lowercase();
        for attempt in 0..16 {
            let seed_val = self.seed_u64(&cat, &norm_key, attempt);
            let cand = self.draw_candidate(raw_text, &cat, seed_val);
            let cand_low = cand.to_ascii_lowercase();
            if cand_low != raw_low && !self.used_lower.contains(&cand_low) {
                self.used_lower.insert(cand_low);
                self.entity_map.insert(cache_key, cand.clone());
                return cand;
            }
        }

        let fallback = format!(
            "Synthetic_{}_{:04x}",
            cat,
            self.seed_u64(&cat, &norm_key, 99) & 0xFFFF
        );
        self.entity_map.insert(cache_key, fallback.clone());
        fallback
    }
}

fn is_already_safe_surrogate(find_s: &str) -> bool {
    let low = find_s.to_ascii_lowercase();
    if PROTECTED_TOKENS_LOWER.contains(&low.as_str()) {
        return true;
    }
    const SAFE_PREFIXES: &[&str] = &[
        "sk-test-0000",
        "sk-ant-test0000",
        "ghp_0000",
        "tok_test_0000",
        "test_secret_",
        "10.10.0.",
        "+44 1632 960",
        "REF-0000-",
        "0000_example",
    ];
    if SAFE_PREFIXES.iter().any(|p| find_s.starts_with(p)) {
        return true;
    }
    low.ends_with("@example.com")
        || low.ends_with("@example.org")
        || low.ends_with("@example.net")
        || low.ends_with(".example.com")
}

struct ReplacementPair {
    find: String,
    replace: String,
    category: String,
    ci_regex: Option<(Regex, bool)>, // (regex, require_ident_boundaries)
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn replace_with_ci(
    input: &str,
    rx: &Regex,
    require_ident_boundaries: bool,
    base_rep: &str,
) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut last = 0usize;
    let mut count = 0usize;
    for m in rx.find_iter(input) {
        if require_ident_boundaries {
            let prev_ok = input[..m.start()]
                .chars()
                .next_back()
                .map(|c| !is_ident_char(c))
                .unwrap_or(true);
            let next_ok = input[m.end()..]
                .chars()
                .next()
                .map(|c| !is_ident_char(c))
                .unwrap_or(true);
            if !prev_ok || !next_ok {
                continue;
            }
        }
        out.push_str(&input[last..m.start()]);
        let matched = m.as_str();
        if matched.chars().any(|c| c.is_alphabetic())
            && matched
                .chars()
                .all(|c| !c.is_alphabetic() || c.is_uppercase())
        {
            out.push_str(&base_rep.to_uppercase());
        } else {
            out.push_str(base_rep);
        }
        last = m.end();
        count += 1;
    }
    if count == 0 {
        return (input.to_string(), 0);
    }
    out.push_str(&input[last..]);
    (out, count)
}

fn build_valid_pairs(
    replacements: &[Value],
    session_id: Option<&str>,
    salt: Option<&str>,
) -> Vec<ReplacementPair> {
    let mut valid_pairs = Vec::new();
    let mut seen_keys = HashSet::new();
    let mut vault = SyntheticEntityVault::new(session_id.unwrap_or("default-session"), salt);
    let use_vault_for_all = session_id.is_some();

    let mut register = |find_s: &str, repl_s: &str, cat_s: &str| {
        if find_s.chars().count() < 4 || repl_s.is_empty() || find_s == repl_s {
            return;
        }
        if is_already_safe_surrogate(find_s) {
            return;
        }
        if UUID_RE.is_match(find_s) || HASH_DIGEST_RE.is_match(find_s) {
            return;
        }
        let case_ins = matches!(cat_s, "org_name" | "person_name" | "location" | "hostname")
            && find_s.chars().count() >= 4;
        let dedup_k = if case_ins {
            find_s.to_ascii_lowercase()
        } else {
            find_s.to_string()
        };
        if !seen_keys.insert(dedup_k) {
            return;
        }
        let ci_regex = if case_ins {
            let need_bounds = matches!(cat_s, "org_name" | "person_name" | "location")
                && find_s
                    .chars()
                    .next()
                    .map(|c| c.is_alphanumeric())
                    .unwrap_or(false)
                && find_s
                    .chars()
                    .next_back()
                    .map(|c| c.is_alphanumeric())
                    .unwrap_or(false);
            Regex::new(&format!("(?i){}", regex::escape(find_s)))
                .ok()
                .map(|r| (r, need_bounds))
        } else {
            None
        };
        let truncated_repl: String = repl_s.chars().take(80).collect();
        valid_pairs.push(ReplacementPair {
            find: find_s.to_string(),
            replace: truncated_repl,
            category: cat_s.to_string(),
            ci_regex,
        });
    };

    for item in replacements {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let find_s = obj
            .get("find")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if find_s.chars().count() < 4 || is_already_safe_surrogate(&find_s) {
            continue;
        }
        let raw_repl = obj
            .get("replace")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let raw_cat = obj
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("semantic_pii")
            .trim()
            .to_ascii_lowercase();
        let cat_s: String = if raw_cat.is_empty() {
            "semantic_pii".to_string()
        } else {
            raw_cat.chars().take(40).collect()
        };

        let repl_s = if use_vault_for_all
            || GENERIC_PLACEHOLDER_REPLACEMENTS.contains(&raw_repl.to_ascii_lowercase().as_str())
        {
            vault.surrogate_for(&find_s, &cat_s)
        } else {
            raw_repl
        };
        register(&find_s, &repl_s, &cat_s);

        if cat_s == "org_name" && find_s.contains(' ') {
            if let Some(first_raw) = find_s.split_whitespace().next() {
                let first_word = first_raw.trim_matches(|c| matches!(c, ',' | '.' | ';' | ':' | '(' | ')' | '[' | ']'));
                if first_word.chars().count() >= 6
                    && first_word.chars().all(|c| c.is_alphabetic())
                    && !PROTECTED_TOKENS_LOWER.contains(&first_word.to_ascii_lowercase().as_str())
                {
                    let repl_first = if repl_s.contains(' ') {
                        repl_s.split_whitespace().next().unwrap_or(&repl_s).to_string()
                    } else {
                        vault.surrogate_for(first_word, "org_name")
                    };
                    register(first_word, &repl_first, "org_name");
                }
            }
        }
    }

    valid_pairs.sort_by_key(|a| std::cmp::Reverse(a.find.len()));
    valid_pairs
}

fn sub_str(s: &str, pairs: &[ReplacementPair], hits: &mut HashMap<String, usize>) -> String {
    if s.is_empty() {
        return String::new();
    }
    let mut cur = s.to_string();
    for pair in pairs {
        if let Some((rx, need_bounds)) = &pair.ci_regex {
            let (next, n) = replace_with_ci(&cur, rx, *need_bounds, &pair.replace);
            if n > 0 {
                *hits.entry(pair.find.clone()).or_insert(0) += n;
                cur = next;
            }
        } else if cur.contains(&pair.find) {
            let n = cur.matches(&pair.find).count();
            if n > 0 {
                *hits.entry(pair.find.clone()).or_insert(0) += n;
                cur = cur.replace(&pair.find, &pair.replace);
            }
        }
    }
    cur
}

fn sub_val(val: &Value, pairs: &[ReplacementPair], hits: &mut HashMap<String, usize>) -> Value {
    match val {
        Value::String(s) => Value::String(sub_str(s, pairs, hits)),
        Value::Array(arr) => Value::Array(arr.iter().map(|x| sub_val(x, pairs, hits)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), sub_val(v, pairs, hits)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Apply LLM-extracted PII replacements across messages, title, and project.
/// Returns `(scrubbed_messages, scrubbed_title, scrubbed_project, applied_spans)`.
pub fn apply_llm_pii_replacements(
    messages: &[Value],
    title: &str,
    project: &str,
    replacements: &[Value],
    session_id: Option<&str>,
    salt: Option<&str>,
) -> (Vec<Value>, String, String, Vec<Value>) {
    let pairs = build_valid_pairs(replacements, session_id, salt);
    if pairs.is_empty() {
        return (
            messages.to_vec(),
            title.to_string(),
            project.to_string(),
            Vec::new(),
        );
    }

    let mut hits: HashMap<String, usize> = HashMap::new();
    let mut new_msgs = Vec::with_capacity(messages.len());

    for m in messages {
        let mut nm = m.clone();
        if let Some(obj) = nm.as_object_mut() {
            if let Some(Value::String(c)) = obj.get("content") {
                let replaced = sub_str(c, &pairs, &mut hits);
                obj.insert("content".to_string(), Value::String(replaced));
            }
            if let Some(Value::String(rc)) = obj.get("reasoning_content") {
                let replaced = sub_str(rc, &pairs, &mut hits);
                obj.insert("reasoning_content".to_string(), Value::String(replaced));
            }
            if let Some(Value::Array(tcs)) = obj.get_mut("tool_calls") {
                for tc in tcs.iter_mut() {
                    if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
                        let raw_args = fn_obj
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| Value::String("{}".to_string()));
                        let replaced_args = match raw_args {
                            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                                Ok(parsed) => {
                                    let scrubbed = sub_val(&parsed, &pairs, &mut hits);
                                    serde_json::to_string(&scrubbed)
                                        .unwrap_or_else(|_| sub_str(&s, &pairs, &mut hits))
                                }
                                Err(_) => sub_str(&s, &pairs, &mut hits),
                            },
                            other => {
                                let scrubbed = sub_val(&other, &pairs, &mut hits);
                                serde_json::to_string(&scrubbed).unwrap_or_default()
                            }
                        };
                        fn_obj.insert("arguments".to_string(), Value::String(replaced_args));
                    }
                }
            }
        }
        new_msgs.push(nm);
    }

    let new_title = sub_str(title, &pairs, &mut hits);
    let new_project = sub_str(project, &pairs, &mut hits);
    let applied: Vec<Value> = pairs
        .iter()
        .filter_map(|p| {
            let occ = *hits.get(&p.find).unwrap_or(&0);
            if occ > 0 {
                Some(json!({
                    "category": p.category,
                    "surrogate": p.replace,
                    "occurrences": occ,
                }))
            } else {
                None
            }
        })
        .collect();

    (new_msgs, new_title, new_project, applied)
}

/// Scrub diagnostic strings (`pii_findings`, `reason`, `topic`) using the same replacement list
/// so stored verdict metadata never retains raw PII literals.
pub fn scrub_strings_with_replacements(
    texts: &[String],
    replacements: &[Value],
    session_id: Option<&str>,
    salt: Option<&str>,
) -> Vec<String> {
    if texts.is_empty() || replacements.is_empty() {
        return texts.to_vec();
    }
    let dummy_msgs: Vec<Value> = texts
        .iter()
        .map(|t| json!({ "role": "user", "content": t }))
        .collect();
    let (scrubbed, _, _, _) =
        apply_llm_pii_replacements(&dummy_msgs, "", "", replacements, session_id, salt);
    scrubbed
        .into_iter()
        .map(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        })
        .collect()
}
