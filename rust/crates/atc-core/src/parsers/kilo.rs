//! Kilo Code (`~/.local/share/kilo/kilo.db`) SQLite parser.
//!
//! Faithful Rust port of `src/parsers/kilo.py`, reusing `opencode::parse_opencode_db`.

use crate::parsers::opencode::{parse_opencode_db, SqliteIncrementalFilter};
use crate::parsers::{NormalizedSession, ParseConfig};

pub const KILO_DB: &str = "kilo.db";
pub const AGENT: &str = "kilo";

pub fn parse_kilo_db(
    root_or_db_path: &str,
    filter: &SqliteIncrementalFilter,
    config: &ParseConfig,
) -> Vec<NormalizedSession> {
    parse_opencode_db(root_or_db_path, KILO_DB, AGENT, filter, config)
}
