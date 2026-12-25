//! Zero-bloat pure-Rust Apache Parquet v1 writer (`atc_core::exporters::parquet`).
//!
//! Faithful port of `src/parquet_export.py`. Writes 100% spec-compliant Apache Parquet v1
//! files (`.parquet`) using Thrift Compact Protocol + `flate2` GZIP compression, producing
//! native Parquet files readable by PyArrow, DuckDB, Polars, Spark, Hugging Face `datasets`,
//! TRL, and veRL.
//!
//! Supports:
//! - Nullable primitive types: `STRING` (`BYTE_ARRAY` + `UTF8`), `INT64`, `DOUBLE`, `BOOLEAN`
//! - Native nested `STRUCT` groups
//! - Standard 3-level `LIST<T>` (`LIST` -> `list` -> `element`) with arbitrary nesting
//! - Safe JSON-encoded `STRING` fallback for empty/dynamic schema-less objects (`tools`,
//!   `tool_definitions`, `parameters`, wide objects > 40 keys, or mixed types)
//! - Streaming row-group flushing to keep peak RAM bounded

use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Default Parquet row group size (`250` rows) optimized for fast Hugging Face
/// Dataset Viewer streaming previews while maintaining strong GZIP compression.
pub const DEFAULT_PARQUET_ROW_GROUP_SIZE: usize = 250;

// ---------------------------------------------------------------------------
// Parquet Thrift Enums (official apache/parquet-format parquet.thrift)
// ---------------------------------------------------------------------------
const PT_BOOLEAN: i32 = 0;
const PT_INT64: i32 = 2;
const PT_DOUBLE: i32 = 5;
const PT_BYTE_ARRAY: i32 = 6;

const CT_UTF8: i32 = 0;
const CT_LIST: i32 = 3;

const REP_OPTIONAL: i32 = 1;
const REP_REPEATED: i32 = 2;

const ENC_PLAIN: i32 = 0;
const ENC_RLE: i32 = 3;

const CODEC_UNCOMPRESSED: i32 = 0;
const CODEC_GZIP: i32 = 2;

const PAGE_DATA_PAGE: i32 = 0;

// Thrift Compact Protocol type IDs
const T_I32: u8 = 5;
const T_I64: u8 = 6;
const T_BINARY: u8 = 8;
const T_LIST: u8 = 9;
const T_STRUCT: u8 = 12;

fn is_json_string_key(name: &str) -> bool {
    matches!(name, "tools" | "tool_definitions" | "parameters")
}

// ---------------------------------------------------------------------------
// Thrift Compact Protocol Encoder
// ---------------------------------------------------------------------------
struct CompactWriter {
    buf: Vec<u8>,
    last_fid_stack: Vec<i32>,
}

impl CompactWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
            last_fid_stack: vec![0],
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    fn write_varint(&mut self, mut n: u64) {
        while n >= 0x80 {
            self.buf.push(((n as u8) & 0x7F) | 0x80);
            n >>= 7;
        }
        self.buf.push((n as u8) & 0x7F);
    }

    fn write_zigzag_i32(&mut self, n: i32) {
        let u = ((n << 1) ^ (n >> 31)) as u32 as u64;
        self.write_varint(u);
    }

    fn write_zigzag_i64(&mut self, n: i64) {
        let u = ((n << 1) ^ (n >> 63)) as u64;
        self.write_varint(u);
    }

    fn write_field_header(&mut self, field_id: i32, ttype: u8) {
        let last = *self.last_fid_stack.last().expect("fid stack non-empty");
        let delta = field_id - last;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | ttype);
        } else {
            self.buf.push(ttype);
            self.write_zigzag_i32(field_id);
        }
        *self.last_fid_stack.last_mut().expect("fid stack non-empty") = field_id;
    }

    fn begin_struct(&mut self) {
        self.last_fid_stack.push(0);
    }

    fn end_struct(&mut self) {
        self.buf.push(0);
        self.last_fid_stack.pop();
    }

    fn write_i32_field(&mut self, field_id: i32, val: i32) {
        self.write_field_header(field_id, T_I32);
        self.write_zigzag_i32(val);
    }

    fn write_i64_field(&mut self, field_id: i32, val: i64) {
        self.write_field_header(field_id, T_I64);
        self.write_zigzag_i64(val);
    }

    fn write_binary_field(&mut self, field_id: i32, data: &[u8]) {
        self.write_field_header(field_id, T_BINARY);
        self.write_varint(data.len() as u64);
        self.buf.extend_from_slice(data);
    }

    fn write_struct_field_begin(&mut self, field_id: i32) {
        self.write_field_header(field_id, T_STRUCT);
        self.last_fid_stack.push(0);
    }

    fn write_list_header(&mut self, field_id: i32, elem_ttype: u8, size: usize) {
        self.write_field_header(field_id, T_LIST);
        if size < 15 {
            self.buf.push(((size as u8) << 4) | elem_ttype);
        } else {
            self.buf.push(0xF0 | elem_ttype);
            self.write_varint(size as u64);
        }
    }

    fn write_raw_i32(&mut self, val: i32) {
        self.write_zigzag_i32(val);
    }

    fn write_raw_binary(&mut self, data: &[u8]) {
        self.write_varint(data.len() as u64);
        self.buf.extend_from_slice(data);
    }
}

// ---------------------------------------------------------------------------
// RLE / Bit-Packed Hybrid Level Encoder (Parquet v1)
// ---------------------------------------------------------------------------
fn encode_rle_levels(levels: &[u32], max_level: u32) -> Vec<u8> {
    if levels.is_empty() || max_level == 0 {
        return Vec::new();
    }
    let bit_width = 32 - max_level.leading_zeros();
    let byte_width = (bit_width as usize).div_ceil(8);
    let mut payload: Vec<u8> = Vec::with_capacity(levels.len() / 2 + 8);
    let n = levels.len();
    let mut i = 0;
    while i < n {
        let val = levels[i];
        let mut j = i + 1;
        while j < n && levels[j] == val {
            j += 1;
        }
        let run_len = (j - i) as u64;
        // Header = (run_len << 1) | 0 (RLE mode), unsigned LEB128 varint
        let mut hdr = run_len << 1;
        while hdr >= 0x80 {
            payload.push(((hdr as u8) & 0x7F) | 0x80);
            hdr >>= 7;
        }
        payload.push((hdr as u8) & 0x7F);
        let le = val.to_le_bytes();
        payload.extend_from_slice(&le[..byte_width]);
        i = j;
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

// ---------------------------------------------------------------------------
// Recursive Parquet Schema Tree & Dremel Column Shredding
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafKind {
    String,
    Int64,
    Double,
    Bool,
    Json,
}

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf(LeafKind),
    Struct(Vec<Node>),
    List(Box<Node>),
}

#[derive(Debug, Clone)]
struct Node {
    name: String,
    kind: NodeKind,
}

impl Node {
    fn leaf(name: impl Into<String>, kind: LeafKind) -> Self {
        Self {
            name: name.into(),
            kind: NodeKind::Leaf(kind),
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledNode {
    name: String,
    start_leaf: usize,
    end_leaf: usize,
    kind: CompiledKind,
}

#[derive(Debug, Clone)]
enum CompiledKind {
    Leaf,
    Struct(Vec<CompiledNode>),
    List(Box<CompiledNode>),
}

#[derive(Debug, Clone)]
enum LeafValue {
    String(String),
    Int64(i64),
    Double(f64),
    Bool(bool),
}

struct LeafCol {
    path: Vec<String>,
    kind: LeafKind,
    parquet_type: i32,
    max_def: u32,
    max_rep: u32,
    values: Vec<LeafValue>,
    def_levels: Vec<u32>,
    rep_levels: Vec<u32>,
}

struct SchemaElementMeta {
    name: String,
    parquet_type: Option<i32>,
    repetition_type: Option<i32>,
    num_children: Option<i32>,
    converted_type: Option<i32>,
}

struct ColChunkMeta {
    parquet_type: i32,
    path_in_schema: Vec<String>,
    codec: i32,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
}

struct RowGroupMeta {
    columns: Vec<ColChunkMeta>,
    total_byte_size: i64,
    total_compressed_size: i64,
    num_rows: i64,
    file_offset: i64,
}

fn merge_leaf_kinds(a: LeafKind, b: LeafKind) -> LeafKind {
    if a == b {
        return a;
    }
    if matches!(
        (a, b),
        (LeafKind::Int64, LeafKind::Double) | (LeafKind::Double, LeafKind::Int64)
    ) {
        return LeafKind::Double;
    }
    LeafKind::Json
}

fn infer_value_node(name: &str, val: &Value, depth: usize) -> Option<Node> {
    if val.is_null() {
        return None;
    }
    if is_json_string_key(name) || depth >= 6 {
        return Some(Node::leaf(name, LeafKind::Json));
    }
    match val {
        Value::Null => None,
        Value::Bool(_) => Some(Node::leaf(name, LeafKind::Bool)),
        Value::Number(num) => {
            if num.is_i64() {
                Some(Node::leaf(name, LeafKind::Int64))
            } else {
                Some(Node::leaf(name, LeafKind::Double))
            }
        }
        Value::String(_) => Some(Node::leaf(name, LeafKind::String)),
        Value::Object(map) => {
            if map.is_empty() || map.len() > 40 {
                return Some(Node::leaf(name, LeafKind::Json));
            }
            let mut kids: Vec<Node> = Vec::new();
            for (k, v) in map {
                if let Some(sub) = infer_value_node(k, v, depth + 1) {
                    kids.push(sub);
                }
            }
            if kids.is_empty() {
                return Some(Node::leaf(name, LeafKind::Json));
            }
            Some(Node {
                name: name.to_string(),
                kind: NodeKind::Struct(kids),
            })
        }
        Value::Array(arr) => {
            let mut merged_el: Option<Node> = None;
            for item in arr {
                if item.is_null() {
                    continue;
                }
                if let Some(cand) = infer_value_node("element", item, depth + 1) {
                    merged_el = merge_nodes(merged_el, Some(cand));
                }
            }
            merged_el.map(|el| Node {
                name: name.to_string(),
                kind: NodeKind::List(Box::new(el)),
            })
        }
    }
}

fn merge_nodes(a: Option<Node>, b: Option<Node>) -> Option<Node> {
    match (a, b) {
        (None, b) => b,
        (a, None) => a,
        (Some(na), Some(nb)) => {
            let name = na.name;
            match (na.kind, nb.kind) {
                (NodeKind::Leaf(la), NodeKind::Leaf(lb)) => {
                    Some(Node::leaf(name, merge_leaf_kinds(la, lb)))
                }
                (NodeKind::Struct(ca), NodeKind::Struct(cb)) => {
                    let mut by_name: HashMap<String, Node> = HashMap::new();
                    let mut order: Vec<String> = Vec::new();
                    for c in ca {
                        order.push(c.name.clone());
                        by_name.insert(c.name.clone(), c);
                    }
                    for c in cb {
                        if let Some(existing) = by_name.remove(&c.name) {
                            if let Some(merged_c) = merge_nodes(Some(existing), Some(c)) {
                                by_name.insert(merged_c.name.clone(), merged_c);
                            }
                        } else {
                            order.push(c.name.clone());
                            by_name.insert(c.name.clone(), c);
                        }
                    }
                    if order.len() > 48 {
                        return Some(Node::leaf(name, LeafKind::Json));
                    }
                    let children = order
                        .into_iter()
                        .filter_map(|k| by_name.remove(&k))
                        .collect();
                    Some(Node {
                        name,
                        kind: NodeKind::Struct(children),
                    })
                }
                (NodeKind::List(ea), NodeKind::List(eb)) => {
                    match merge_nodes(Some(*ea), Some(*eb)) {
                        Some(merged_el) => Some(Node {
                            name,
                            kind: NodeKind::List(Box::new(merged_el)),
                        }),
                        None => Some(Node::leaf(name, LeafKind::Json)),
                    }
                }
                _ => Some(Node::leaf(name, LeafKind::Json)),
            }
        }
    }
}

fn infer_schema(records: &[Value]) -> Vec<Node> {
    let mut col_order: Vec<String> = Vec::new();
    let mut col_nodes: HashMap<String, Option<Node>> = HashMap::new();
    for rec in records {
        let Some(map) = rec.as_object() else {
            continue;
        };
        for (k, v) in map {
            if !col_nodes.contains_key(k) {
                col_order.push(k.clone());
                col_nodes.insert(k.clone(), None);
            }
            if let Some(inferred) = infer_value_node(k, v, 0) {
                let prev = col_nodes.remove(k).flatten();
                let merged = merge_nodes(prev, Some(inferred));
                col_nodes.insert(k.clone(), merged);
            }
        }
    }

    col_order
        .into_iter()
        .map(|k| {
            col_nodes
                .remove(&k)
                .flatten()
                .unwrap_or_else(|| Node::leaf(k, LeafKind::String))
        })
        .collect()
}

fn leaf_parquet_type(kind: LeafKind) -> (i32, Option<i32>) {
    match kind {
        LeafKind::Bool => (PT_BOOLEAN, None),
        LeafKind::Int64 => (PT_INT64, None),
        LeafKind::Double => (PT_DOUBLE, None),
        LeafKind::String | LeafKind::Json => (PT_BYTE_ARRAY, Some(CT_UTF8)),
    }
}

fn build_schema_and_leaves(
    top_nodes: &[Node],
) -> (Vec<SchemaElementMeta>, Vec<LeafCol>, Vec<CompiledNode>) {
    let mut elements: Vec<SchemaElementMeta> = vec![SchemaElementMeta {
        name: "schema".to_string(),
        parquet_type: None,
        repetition_type: None,
        num_children: Some(top_nodes.len() as i32),
        converted_type: None,
    }];
    let mut leaves: Vec<LeafCol> = Vec::new();

    fn visit(
        node: &Node,
        path: &[String],
        cur_def: u32,
        cur_rep: u32,
        elements: &mut Vec<SchemaElementMeta>,
        leaves: &mut Vec<LeafCol>,
    ) -> CompiledNode {
        let start_leaf = leaves.len();
        let kind = match &node.kind {
            NodeKind::Struct(children) => {
                elements.push(SchemaElementMeta {
                    name: node.name.clone(),
                    parquet_type: None,
                    repetition_type: Some(REP_OPTIONAL),
                    num_children: Some(children.len() as i32),
                    converted_type: None,
                });
                let mut next_path = path.to_vec();
                next_path.push(node.name.clone());
                let compiled_kids = children
                    .iter()
                    .map(|c| visit(c, &next_path, cur_def + 1, cur_rep, elements, leaves))
                    .collect();
                CompiledKind::Struct(compiled_kids)
            }
            NodeKind::List(elem) => {
                // Standard 3-level Parquet LIST representation:
                // OPTIONAL group <name> (LIST) { REPEATED group list { OPTIONAL <element> } }
                elements.push(SchemaElementMeta {
                    name: node.name.clone(),
                    parquet_type: None,
                    repetition_type: Some(REP_OPTIONAL),
                    num_children: Some(1),
                    converted_type: Some(CT_LIST),
                });
                elements.push(SchemaElementMeta {
                    name: "list".to_string(),
                    parquet_type: None,
                    repetition_type: Some(REP_REPEATED),
                    num_children: Some(1),
                    converted_type: None,
                });
                let mut next_path = path.to_vec();
                next_path.push(node.name.clone());
                next_path.push("list".to_string());
                let compiled_el =
                    visit(elem, &next_path, cur_def + 2, cur_rep + 1, elements, leaves);
                CompiledKind::List(Box::new(compiled_el))
            }
            NodeKind::Leaf(lkind) => {
                let (ptype, ctype) = leaf_parquet_type(*lkind);
                elements.push(SchemaElementMeta {
                    name: node.name.clone(),
                    parquet_type: Some(ptype),
                    repetition_type: Some(REP_OPTIONAL),
                    num_children: None,
                    converted_type: ctype,
                });
                let mut leaf_path = path.to_vec();
                leaf_path.push(node.name.clone());
                leaves.push(LeafCol {
                    path: leaf_path,
                    kind: *lkind,
                    parquet_type: ptype,
                    max_def: cur_def + 1,
                    max_rep: cur_rep,
                    values: Vec::new(),
                    def_levels: Vec::new(),
                    rep_levels: Vec::new(),
                });
                CompiledKind::Leaf
            }
        };
        CompiledNode {
            name: node.name.clone(),
            start_leaf,
            end_leaf: leaves.len(),
            kind,
        }
    }

    let compiled_top = top_nodes
        .iter()
        .map(|n| visit(n, &[], 0, 0, &mut elements, &mut leaves))
        .collect();

    (elements, leaves, compiled_top)
}

fn coerce_leaf_value(kind: LeafKind, val: &Value) -> LeafValue {
    match kind {
        LeafKind::Json => match val {
            Value::String(s) => LeafValue::String(s.clone()),
            other => LeafValue::String(serde_json::to_string(other).unwrap_or_default()),
        },
        LeafKind::String => match val {
            Value::String(s) => LeafValue::String(s.clone()),
            Value::Object(_) | Value::Array(_) => {
                LeafValue::String(serde_json::to_string(val).unwrap_or_default())
            }
            Value::Bool(b) => LeafValue::String(if *b { "True" } else { "False" }.to_string()),
            Value::Number(n) => LeafValue::String(n.to_string()),
            Value::Null => LeafValue::String(String::new()),
        },
        LeafKind::Bool => {
            let b = match val {
                Value::Bool(b) => *b,
                Value::Number(n) => n.as_i64().map(|v| v != 0).unwrap_or(false),
                Value::String(s) => !s.is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Object(m) => !m.is_empty(),
                Value::Null => false,
            };
            LeafValue::Bool(b)
        }
        LeafKind::Int64 => {
            let i = match val {
                Value::Number(n) => n
                    .as_i64()
                    .or_else(|| n.as_f64().map(|f| f as i64))
                    .unwrap_or(0),
                Value::Bool(b) => i64::from(*b),
                Value::String(s) => s.parse::<i64>().unwrap_or(0),
                _ => 0,
            };
            LeafValue::Int64(i)
        }
        LeafKind::Double => {
            let f = match val {
                Value::Number(n) => n.as_f64().unwrap_or(0.0),
                Value::Bool(b) => {
                    if *b {
                        1.0
                    } else {
                        0.0
                    }
                }
                Value::String(s) => s.parse::<f64>().unwrap_or(0.0),
                _ => 0.0,
            };
            LeafValue::Double(f)
        }
    }
}

fn emit_null_span(node: &CompiledNode, leaves: &mut [LeafCol], def_lvl: u32, rep_lvl: u32) {
    for lf in &mut leaves[node.start_leaf..node.end_leaf] {
        lf.def_levels.push(def_lvl);
        if lf.max_rep > 0 {
            lf.rep_levels.push(rep_lvl);
        }
    }
}

fn shred_node(
    node: &CompiledNode,
    val: Option<&Value>,
    leaves: &mut [LeafCol],
    parent_def: u32,
    cur_rep: u32,
    list_rep: u32,
) {
    let Some(v) = val.filter(|v| !v.is_null()) else {
        emit_null_span(node, leaves, parent_def, cur_rep);
        return;
    };

    match &node.kind {
        CompiledKind::Struct(children) => {
            let Some(map) = v.as_object() else {
                emit_null_span(node, leaves, parent_def, cur_rep);
                return;
            };
            for child in children {
                shred_node(
                    child,
                    map.get(&child.name),
                    leaves,
                    parent_def + 1,
                    cur_rep,
                    list_rep,
                );
            }
        }
        CompiledKind::List(elem) => {
            let Some(arr) = v.as_array() else {
                emit_null_span(node, leaves, parent_def, cur_rep);
                return;
            };
            if arr.is_empty() {
                // Non-null empty list: outer LIST group is defined (+1), repeated `list` is absent
                emit_null_span(node, leaves, parent_def + 1, cur_rep);
                return;
            }
            let next_list_rep = list_rep + 1;
            for (idx, item) in arr.iter().enumerate() {
                let item_rep = if idx == 0 { cur_rep } else { next_list_rep };
                shred_node(
                    elem,
                    Some(item),
                    leaves,
                    parent_def + 2,
                    item_rep,
                    next_list_rep,
                );
            }
        }
        CompiledKind::Leaf => {
            let lf = &mut leaves[node.start_leaf];
            lf.def_levels.push(parent_def + 1);
            if lf.max_rep > 0 {
                lf.rep_levels.push(cur_rep);
            }
            lf.values.push(coerce_leaf_value(lf.kind, v));
        }
    }
}

fn shred_records_into_leaves(
    records: &[Value],
    compiled_top: &[CompiledNode],
    leaves: &mut [LeafCol],
) {
    for rec in records {
        let map_opt = rec.as_object();
        for top in compiled_top {
            let val = map_opt.and_then(|m| m.get(&top.name));
            shred_node(top, val, leaves, 0, 0, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// PLAIN Value Encoding & Parquet Thrift Struct Serialization
// ---------------------------------------------------------------------------
fn encode_plain_values(lf: &LeafCol) -> Vec<u8> {
    if lf.values.is_empty() {
        return Vec::new();
    }
    match lf.parquet_type {
        PT_BYTE_ARRAY => {
            let mut out = Vec::with_capacity(lf.values.len() * 16);
            for v in &lf.values {
                let s = match v {
                    LeafValue::String(s) => s.as_bytes(),
                    _ => b"",
                };
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s);
            }
            out
        }
        PT_INT64 => {
            let mut out = Vec::with_capacity(lf.values.len() * 8);
            for v in &lf.values {
                let i = match v {
                    LeafValue::Int64(i) => *i,
                    _ => 0,
                };
                out.extend_from_slice(&i.to_le_bytes());
            }
            out
        }
        PT_DOUBLE => {
            let mut out = Vec::with_capacity(lf.values.len() * 8);
            for v in &lf.values {
                let f = match v {
                    LeafValue::Double(f) => *f,
                    _ => 0.0,
                };
                out.extend_from_slice(&f.to_le_bytes());
            }
            out
        }
        PT_BOOLEAN => {
            let n_bytes = lf.values.len().div_ceil(8);
            let mut out = vec![0u8; n_bytes];
            for (idx, v) in lf.values.iter().enumerate() {
                if matches!(v, LeafValue::Bool(true)) {
                    out[idx >> 3] |= 1 << (idx & 7);
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn encode_page_header(num_values: i32, uncomp_sz: i32, comp_sz: i32) -> Vec<u8> {
    let mut w = CompactWriter::new();
    w.write_i32_field(1, PAGE_DATA_PAGE);
    w.write_i32_field(2, uncomp_sz);
    w.write_i32_field(3, comp_sz);
    w.write_struct_field_begin(5); // data_page_header
    w.write_i32_field(1, num_values);
    w.write_i32_field(2, ENC_PLAIN);
    w.write_i32_field(3, ENC_RLE);
    w.write_i32_field(4, ENC_RLE);
    w.end_struct();
    w.end_struct();
    w.into_bytes()
}

fn encode_file_metadata(
    schema_elems: &[SchemaElementMeta],
    total_rows: i64,
    row_groups: &[RowGroupMeta],
    kv_metadata: Option<&[(String, String)]>,
) -> Vec<u8> {
    let mut w = CompactWriter::new();
    w.write_i32_field(1, 1); // Parquet format version 1

    // 2: list<SchemaElement> schema
    w.write_list_header(2, T_STRUCT, schema_elems.len());
    for se in schema_elems {
        w.begin_struct();
        if let Some(pt) = se.parquet_type {
            w.write_i32_field(1, pt);
        }
        if let Some(rt) = se.repetition_type {
            w.write_i32_field(3, rt);
        }
        w.write_binary_field(4, se.name.as_bytes());
        if let Some(nc) = se.num_children {
            w.write_i32_field(5, nc);
        }
        if let Some(ct) = se.converted_type {
            w.write_i32_field(6, ct);
        }
        w.end_struct();
    }

    // 3: i64 num_rows
    w.write_i64_field(3, total_rows);

    // 4: list<RowGroup> row_groups
    w.write_list_header(4, T_STRUCT, row_groups.len());
    for rg in row_groups {
        w.begin_struct();
        w.write_list_header(1, T_STRUCT, rg.columns.len());
        for col in &rg.columns {
            w.begin_struct();
            w.write_i64_field(2, col.data_page_offset);
            w.write_struct_field_begin(3); // ColumnMetaData
            w.write_i32_field(1, col.parquet_type);
            w.write_list_header(2, T_I32, 2);
            w.write_raw_i32(ENC_RLE);
            w.write_raw_i32(ENC_PLAIN);
            w.write_list_header(3, T_BINARY, col.path_in_schema.len());
            for seg in &col.path_in_schema {
                w.write_raw_binary(seg.as_bytes());
            }
            w.write_i32_field(4, col.codec);
            w.write_i64_field(5, col.num_values);
            w.write_i64_field(6, col.total_uncompressed_size);
            w.write_i64_field(7, col.total_compressed_size);
            w.write_i64_field(9, col.data_page_offset);
            w.end_struct();
            w.end_struct();
        }
        w.write_i64_field(2, rg.total_byte_size);
        w.write_i64_field(3, rg.num_rows);
        w.write_i64_field(5, rg.file_offset);
        w.write_i64_field(6, rg.total_compressed_size);
        w.end_struct();
    }

    // 5: optional list<KeyValue> key_value_metadata
    if let Some(kvs) = kv_metadata {
        if !kvs.is_empty() {
            w.write_list_header(5, T_STRUCT, kvs.len());
            for (k, v) in kvs {
                w.begin_struct();
                w.write_binary_field(1, k.as_bytes());
                w.write_binary_field(2, v.as_bytes());
                w.end_struct();
            }
        }
    }

    // 6: optional string created_by
    w.write_binary_field(6, b"agent-trace-collector pure-rust parquet writer");
    w.end_struct();
    w.into_bytes()
}

fn gzip_compress(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::new(4));
    enc.write_all(data)?;
    enc.finish()
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Write a slice of JSON object records to an Apache Parquet v1 file.
/// Returns the number of rows written.
pub fn write_records_to_parquet(
    records: &[Value],
    out_path: &Path,
    row_group_size: usize,
    compression: &str,
    kv_metadata: Option<&[(String, String)]>,
) -> io::Result<usize> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if records.is_empty() {
        return Ok(0);
    }

    let top_nodes = infer_schema(records);
    let (schema_elems, mut leaves, compiled_top) = build_schema_and_leaves(&top_nodes);
    let use_gzip = compression.trim().eq_ignore_ascii_case("gzip");
    let codec = if use_gzip {
        CODEC_GZIP
    } else {
        CODEC_UNCOMPRESSED
    };
    let rg_size = row_group_size.max(1);

    let file = File::create(out_path)?;
    let mut fh = BufWriter::new(file);
    let mut offset: i64 = 0;

    fh.write_all(b"PAR1")?;
    offset += 4;

    let mut row_groups_meta: Vec<RowGroupMeta> = Vec::new();

    for batch in records.chunks(rg_size) {
        for lf in &mut leaves {
            lf.values.clear();
            lf.def_levels.clear();
            lf.rep_levels.clear();
        }
        shred_records_into_leaves(batch, &compiled_top, &mut leaves);

        let rg_start_offset = offset;
        let mut rg_cols_meta: Vec<ColChunkMeta> = Vec::with_capacity(leaves.len());
        let mut rg_uncomp_total: i64 = 0;
        let mut rg_comp_total: i64 = 0;

        for lf in &leaves {
            let col_offset = offset;
            let rep_bytes = if lf.max_rep > 0 {
                encode_rle_levels(&lf.rep_levels, lf.max_rep)
            } else {
                Vec::new()
            };
            let def_bytes = if lf.max_def > 0 {
                encode_rle_levels(&lf.def_levels, lf.max_def)
            } else {
                Vec::new()
            };
            let val_bytes = encode_plain_values(lf);

            let mut raw_page = Vec::with_capacity(rep_bytes.len() + def_bytes.len() + val_bytes.len());
            raw_page.extend_from_slice(&rep_bytes);
            raw_page.extend_from_slice(&def_bytes);
            raw_page.extend_from_slice(&val_bytes);

            let comp_page = if use_gzip {
                gzip_compress(&raw_page)?
            } else {
                raw_page.clone()
            };

            let num_values = if lf.max_def > 0 {
                lf.def_levels.len()
            } else {
                lf.values.len()
            };
            let page_hdr = encode_page_header(
                num_values as i32,
                raw_page.len() as i32,
                comp_page.len() as i32,
            );

            fh.write_all(&page_hdr)?;
            fh.write_all(&comp_page)?;
            let tot_uncomp = (page_hdr.len() + raw_page.len()) as i64;
            let tot_comp = (page_hdr.len() + comp_page.len()) as i64;
            offset += tot_comp;
            rg_uncomp_total += tot_uncomp;
            rg_comp_total += tot_comp;

            rg_cols_meta.push(ColChunkMeta {
                parquet_type: lf.parquet_type,
                path_in_schema: lf.path.clone(),
                codec,
                num_values: num_values as i64,
                total_uncompressed_size: tot_uncomp,
                total_compressed_size: tot_comp,
                data_page_offset: col_offset,
            });
        }

        row_groups_meta.push(RowGroupMeta {
            columns: rg_cols_meta,
            total_byte_size: rg_uncomp_total,
            total_compressed_size: rg_comp_total,
            num_rows: batch.len() as i64,
            file_offset: rg_start_offset,
        });
    }

    let footer = encode_file_metadata(
        &schema_elems,
        records.len() as i64,
        &row_groups_meta,
        kv_metadata,
    );
    fh.write_all(&footer)?;
    fh.write_all(&(footer.len() as u32).to_le_bytes())?;
    fh.write_all(b"PAR1")?;
    fh.flush()?;

    Ok(records.len())
}

/// Convert an existing `.jsonl` split file to `.parquet` using the pure-Rust writer.
pub fn convert_jsonl_to_parquet(
    jsonl_path: &Path,
    parquet_path: &Path,
    row_group_size: usize,
    compression: &str,
    kv_metadata: Option<&[(String, String)]>,
) -> io::Result<usize> {
    if !jsonl_path.is_file() {
        return Ok(0);
    }
    let file = File::open(jsonl_path)?;
    let reader = BufReader::new(file);
    let mut records: Vec<Value> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(obj @ Value::Object(_)) = serde_json::from_str::<Value>(s) {
            records.push(obj);
        }
    }
    if records.is_empty() {
        return Ok(0);
    }
    write_records_to_parquet(&records, parquet_path, row_group_size, compression, kv_metadata)
}
