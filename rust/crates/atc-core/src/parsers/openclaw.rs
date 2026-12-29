//! OpenClaw (`~/.openclaw/agents/<agent>/sessions/*.jsonl`) session parser.
//!
//! OpenClaw uses the Pi-derived DAG JSONL session format (`session`, `model_change`,
//! `thinking_level_change`, `custom`, `compaction`, and `message` nodes with
//! `user`/`assistant`/`toolResult` roles).

use crate::parsers::omp::parse_pi_tree_file;
use crate::parsers::{NormalizedSession, ParseConfig};

pub const AGENT: &str = "openclaw";

pub fn parse_openclaw_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    parse_pi_tree_file(path, AGENT, config)
}
