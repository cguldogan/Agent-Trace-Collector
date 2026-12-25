//! Streaming 13-gram benchmark decontamination gate (`atc_core::exporters::decontam`).
//!
//! Indexes normalized `n`-word shingles (default `n = 13`) from benchmark lockbox files
//! (`.jsonl` or `.txt`) into a compact `HashSet<u64>` using deterministic 64-bit FNV-1a
//! hashing with zero external dependencies, then checks candidate training texts/records
//! in linear time.

use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const DEFAULT_DECONTAM_NGRAM: usize = 13;

/// Deterministic 64-bit FNV-1a hash over a contiguous slice of normalized word tokens.
#[inline]
fn fnv1a_ngram(words: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in words {
        for &b in w.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Unambiguous token boundary separator so ("ab", "c") != ("a", "bc").
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Normalizes text into lowercase alphanumeric word tokens (stripping punctuation and
/// collapsing whitespace) for robust benchmark overlap detection.
fn normalize_words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

/// Compact 64-bit `n`-gram word-shingle index for benchmark decontamination.
#[derive(Debug, Clone)]
pub struct NgramDecontaminator {
    n: usize,
    shingles: HashSet<u64>,
}

impl Default for NgramDecontaminator {
    fn default() -> Self {
        Self::new(DEFAULT_DECONTAM_NGRAM)
    }
}

impl NgramDecontaminator {
    /// Creates a new decontaminator using `n`-word shingles (clamped to `>= 1`).
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(1),
            shingles: HashSet::new(),
        }
    }

    /// Returns the configured shingle size `n`.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Returns the number of unique hashed shingles currently indexed.
    pub fn len(&self) -> usize {
        self.shingles.len()
    }

    /// Returns `true` if no shingles have been indexed yet.
    pub fn is_empty(&self) -> bool {
        self.shingles.is_empty()
    }

    /// Indexes all normalized `n`-word shingles present in `text`.
    pub fn add_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let words = normalize_words(text);
        if words.len() < self.n {
            return;
        }
        for win in words.windows(self.n) {
            self.shingles.insert(fnv1a_ngram(win));
        }
    }

    fn add_json_value(&mut self, val: &Value) {
        match val {
            Value::String(s) => {
                if s.len() >= self.n * 2 {
                    self.add_text(s);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    self.add_json_value(item);
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    if matches!(
                        k.as_str(),
                        "id" | "external_id"
                            | "conversation_id"
                            | "group_id"
                            | "domain"
                            | "source"
                            | "subset"
                            | "split"
                            | "model"
                            | "agent"
                            | "schema_version"
                    ) {
                        continue;
                    }
                    self.add_json_value(v);
                }
            }
            _ => {}
        }
    }

    /// Loads benchmark texts from a `.jsonl` or `.txt` lockbox file and indexes their
    /// `n`-word shingles. Returns the number of entries/paragraphs loaded.
    pub fn load_jsonl_or_txt_file(&mut self, path: &Path) -> Result<usize, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open lockbox file {}: {e}", path.display()))?;
        let reader = BufReader::new(file);
        let is_json_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("json"));

        let mut loaded = 0usize;
        let mut txt_para = String::new();

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| {
                format!(
                    "failed to read line {} of {}: {e}",
                    line_no + 1,
                    path.display()
                )
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if !txt_para.is_empty() {
                    self.add_text(&txt_para);
                    txt_para.clear();
                    loaded += 1;
                }
                continue;
            }

            if (is_json_ext || trimmed.starts_with('{')) && trimmed.starts_with('{') {
                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    self.add_json_value(&val);
                    loaded += 1;
                    continue;
                }
            }

            // Plain text line: index line directly AND accumulate paragraph so wrapped prompts match.
            self.add_text(trimmed);
            if !txt_para.is_empty() {
                txt_para.push(' ');
            }
            txt_para.push_str(trimmed);
        }

        if !txt_para.is_empty() {
            self.add_text(&txt_para);
            loaded += 1;
        }

        Ok(loaded)
    }

    /// Returns `true` if `text` contains any indexed `n`-word shingle.
    pub fn is_contaminated(&self, text: &str) -> bool {
        if self.shingles.is_empty() || text.is_empty() {
            return false;
        }
        let words = normalize_words(text);
        if words.len() < self.n {
            return false;
        }
        words
            .windows(self.n)
            .any(|win| self.shingles.contains(&fnv1a_ngram(win)))
    }

    /// Recursively checks all substantive text fields of an exported JSON record
    /// (`messages`, `prompt`, `chosen`, `rejected`, `answer`, `completion`, etc.)
    /// without concatenating unrelated metadata fields.
    pub fn is_record_contaminated(&self, record: &Value) -> bool {
        if self.shingles.is_empty() {
            return false;
        }
        match record {
            Value::String(s) => self.is_contaminated(s),
            Value::Array(arr) => arr.iter().any(|item| self.is_record_contaminated(item)),
            Value::Object(map) => map.iter().any(|(k, v)| {
                if matches!(
                    k.as_str(),
                    "metadata"
                        | "tools"
                        | "schema_version"
                        | "id"
                        | "group_id"
                        | "datasource"
                        | "type"
                        | "task_name"
                ) {
                    return false;
                }
                self.is_record_contaminated(v)
            }),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CNT: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn test_13gram_decontaminator_exact_and_punctuation_normalized() {
        let mut dec = NgramDecontaminator::new(13);
        let benchmark_prompt = "Given a binary tree of integers, find the maximum path sum between any two nodes in the tree.";
        dec.add_text(benchmark_prompt);
        assert!(!dec.is_empty());

        // Punctuation/casing changes should still be caught
        let contaminated = "Please solve: given a binary tree of integers find the maximum path sum between any two nodes in the tree and explain complexity.";
        assert!(dec.is_contaminated(contaminated));

        // Short overlap (< 13 words) should NOT trigger false positive
        let clean = "Given a binary tree of integers, return its height using an iterative BFS queue.";
        assert!(!dec.is_contaminated(clean));
    }

    #[test]
    fn test_load_jsonl_and_txt_lockboxes() {
        let id = CNT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("atc_decontam_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let jsonl_path = dir.join("bench.jsonl");
        fs::write(
            &jsonl_path,
            format!(
                "{}\n",
                json!({"id": "b1", "prompt": "Implement a lock free ring buffer in Rust supporting single producer and single consumer semantics cleanly."})
            ),
        )
        .unwrap();

        let txt_path = dir.join("bench.txt");
        fs::write(
            &txt_path,
            "Compute the exact eigenvalue decomposition of a symmetric tridiagonal matrix\nusing the implicit QR algorithm with Wilkinson shifts.\n",
        )
        .unwrap();

        let mut dec = NgramDecontaminator::new(13);
        assert_eq!(dec.load_jsonl_or_txt_file(&jsonl_path).unwrap(), 1);
        assert_eq!(dec.load_jsonl_or_txt_file(&txt_path).unwrap(), 1);

        let hit_rec = json!({
            "messages": [
                {"role": "user", "content": "Can you implement a lock-free ring buffer in Rust supporting single producer and single consumer semantics cleanly?"},
                {"role": "assistant", "content": "Sure!"}
            ]
        });
        assert!(dec.is_record_contaminated(&hit_rec));

        let hit_txt = "We compute the exact eigenvalue decomposition of a symmetric tridiagonal matrix using the implicit QR algorithm with Wilkinson shifts.";
        assert!(dec.is_contaminated(hit_txt));

        let clean_rec = json!({
            "messages": [
                {"role": "user", "content": "Write a tiny HTTP health endpoint in Axum."},
                {"role": "assistant", "content": "Here is an Axum handler returning 200 OK."}
            ]
        });
        assert!(!dec.is_record_contaminated(&clean_rec));

        let _ = fs::remove_dir_all(&dir);
    }
}
