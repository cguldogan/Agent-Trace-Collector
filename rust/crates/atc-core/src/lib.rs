//! High-performance Rust core for Agent Trace Collector.
//!
//! Phase 1 modules:
//! - `privacy`: SFT-safe deterministic privacy firewall & zero-leak verifier
//! - `tech_tags`: Evidence-weighted, outcome-correlated tech stack detector (v3)
//! - `pricing`: Model pricing & prompt-cache savings estimator
//! - `media`: Pure-Rust PNG/JPEG EXIF stripper & content-addressed media sidecar
//!
//! Phase 2 modules:
//! - `curation`: Deterministic trajectory anti-pattern signals & heuristic 1-5★ verdict scoring
//! - `parsers`: All 7 coding-agent trajectory parsers + canonical tool catalogs & normalization
//!
//! Phase 3 modules:
//! - `exporters`: All 17 dataset formats + pure-Rust Apache Parquet v1 writer + NVIDIA-NeMo YAML sidecars

pub mod curation;
pub mod exporters;
pub mod media;
pub mod parsers;
pub mod pricing;
pub mod privacy;
pub mod tech_tags;
