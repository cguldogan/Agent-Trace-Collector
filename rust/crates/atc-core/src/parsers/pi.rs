//! Pi (`~/.pi/agent/sessions/**/*.jsonl`) session parser.
//!
//! Shares the Pi/OMP DAG-structured JSONL tree schema via `omp::parse_pi_tree_file`.

use crate::parsers::omp::parse_pi_tree_file;
use crate::parsers::{NormalizedSession, ParseConfig};

pub const AGENT: &str = "pi";

pub fn parse_pi_file(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    parse_pi_tree_file(path, AGENT, config)
}
