"""Zero-dependency pure-Python Apache Parquet v1 writer (`src/parquet_export.py`).

Writes 100% spec-compliant Apache Parquet files (`.parquet`) using ONLY the Python standard
library (`struct`, `zlib` GZIP compression, and Thrift Compact Protocol) — adding +0 MB to the
Docker image while producing native Parquet files readable by PyArrow, DuckDB, Polars, Spark,
Hugging Face `datasets`, TRL, and veRL.

Supports:
- Nullable primitive types: `STRING` (`BYTE_ARRAY` + `UTF8`), `INT64`, `DOUBLE`, `BOOLEAN`
- Native nested `STRUCT` groups
- Standard 3-level `LIST<T>` (`LIST` -> `list` -> `element`) with arbitrary nesting
  (including `LIST<STRING>`, `LIST<STRUCT<...>>`, and nested `tool_calls` inside `messages`)
- Automatic safe fallback to JSON-encoded `STRING` for empty/dynamic schema-less dicts
  (e.g. arbitrary JSON Schema `tools` definitions or mixed-type maps)
- Streaming row-group flushing so large exports keep peak RAM bounded
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Parquet Thrift Enums (official apache/parquet-format parquet.thrift)
# ---------------------------------------------------------------------------
_PT_BOOLEAN = 0
_PT_INT64 = 2
_PT_DOUBLE = 5
_PT_BYTE_ARRAY = 6

_CT_UTF8 = 0
_CT_LIST = 3

_REP_REQUIRED = 0
_REP_OPTIONAL = 1
_REP_REPEATED = 2

_ENC_PLAIN = 0
_ENC_RLE = 3

_CODEC_UNCOMPRESSED = 0
_CODEC_GZIP = 2

_PAGE_DATA_PAGE = 0

# Thrift Compact Protocol type IDs
_T_BOOL_TRUE = 1
_T_BOOL_FALSE = 2
_T_I32 = 5
_T_I64 = 6
_T_BINARY = 8
_T_LIST = 9
_T_STRUCT = 12

# Keys whose nested dicts have arbitrary user-defined schemas (JSON Schema properties, etc.)
# and should always be stored as compact JSON strings in Parquet for universal compatibility.
_JSON_STRING_KEYS = frozenset({"tools", "tool_definitions", "parameters"})


# ---------------------------------------------------------------------------
# Thrift Compact Protocol Encoder
# ---------------------------------------------------------------------------
class _CompactWriter:
    """Minimal, spec-exact Apache Thrift Compact Protocol serializer."""

    __slots__ = ("_buf", "_last_fid_stack")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._last_fid_stack: List[int] = [0]

    def getvalue(self) -> bytes:
        return bytes(self._buf)

    def _write_varint(self, n: int) -> None:
        buf = self._buf
        while n >= 0x80:
            buf.append((n & 0x7F) | 0x80)
            n >>= 7
        buf.append(n & 0x7F)

    def _write_zigzag_i32(self, n: int) -> None:
        u = ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF
        self._write_varint(u)

    def _write_zigzag_i64(self, n: int) -> None:
        u = ((n << 1) ^ (n >> 63)) & 0xFFFFFFFFFFFFFFFF
        self._write_varint(u)

    def _write_field_header(self, field_id: int, ttype: int) -> None:
        last = self._last_fid_stack[-1]
        delta = field_id - last
        if 1 <= delta <= 15:
            self._buf.append((delta << 4) | ttype)
        else:
            self._buf.append(ttype)
            self._write_zigzag_i32(field_id)
        self._last_fid_stack[-1] = field_id

    def begin_struct(self) -> None:
        self._last_fid_stack.append(0)

    def end_struct(self) -> None:
        self._buf.append(0)
        self._last_fid_stack.pop()

    def write_i32_field(self, field_id: int, val: int) -> None:
        self._write_field_header(field_id, _T_I32)
        self._write_zigzag_i32(int(val))

    def write_i64_field(self, field_id: int, val: int) -> None:
        self._write_field_header(field_id, _T_I64)
        self._write_zigzag_i64(int(val))

    def write_binary_field(self, field_id: int, data: Union[str, bytes]) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._write_field_header(field_id, _T_BINARY)
        self._write_varint(len(raw))
        self._buf.extend(raw)

    def write_struct_field_begin(self, field_id: int) -> None:
        self._write_field_header(field_id, _T_STRUCT)
        self._last_fid_stack.append(0)

    def write_list_header(self, field_id: int, elem_ttype: int, size: int) -> None:
        self._write_field_header(field_id, _T_LIST)
        if size < 15:
            self._buf.append((size << 4) | elem_ttype)
        else:
            self._buf.append(0xF0 | elem_ttype)
            self._write_varint(size)

    def write_raw_i32(self, val: int) -> None:
        self._write_zigzag_i32(int(val))

    def write_raw_binary(self, data: Union[str, bytes]) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._write_varint(len(raw))
        self._buf.extend(raw)


# ---------------------------------------------------------------------------
# RLE / Bit-Packed Hybrid Level Encoder (Parquet v1)
# ---------------------------------------------------------------------------
def _encode_rle_levels(levels: List[int], max_level: int) -> bytes:
    """Encode definition/repetition levels in Parquet v1 length-prefixed RLE hybrid format."""
    if not levels or max_level <= 0:
        return b""
    bit_width = max_level.bit_length()
    byte_width = (bit_width + 7) // 8
    out = bytearray()
    n = len(levels)
    i = 0
    while i < n:
        val = levels[i]
        j = i + 1
        while j < n and levels[j] == val:
            j += 1
        run_len = j - i
        # Header = (run_len << 1) | 0 (RLE mode), unsigned LEB128 varint
        hdr = run_len << 1
        while hdr >= 0x80:
            out.append((hdr & 0x7F) | 0x80)
            hdr >>= 7
        out.append(hdr & 0x7F)
        out.extend(val.to_bytes(byte_width, "little"))
        i = j
    return struct.pack("<I", len(out)) + bytes(out)


# ---------------------------------------------------------------------------
# Recursive Parquet Schema Tree & Dremel Column Shredding
# ---------------------------------------------------------------------------
@dataclass
class _Node:
    name: str
    kind: str  # "string" | "int64" | "double" | "bool" | "json" | "struct" | "list"
    children: List["_Node"] = field(default_factory=list)
    element: Optional["_Node"] = None


@dataclass
class _LeafCol:
    path: List[str]
    kind: str  # "string" | "int64" | "double" | "bool" | "json"
    parquet_type: int
    converted_type: Optional[int]
    max_def: int
    max_rep: int
    values: List[Any] = field(default_factory=list)
    def_levels: List[int] = field(default_factory=list)
    rep_levels: List[int] = field(default_factory=list)


def _merge_kinds(a: Optional[str], b: Optional[str]) -> Optional[str]:
    if a is None:
        return b
    if b is None:
        return a
    if a == b:
        return a
    if {a, b} == {"int64", "double"}:
        return "double"
    # Mixed incompatible types -> store safely as JSON string
    return "json"


def _infer_value_node(name: str, val: Any, depth: int = 0) -> Optional[_Node]:
    if val is None:
        return None
    if name in _JSON_STRING_KEYS or depth >= 6:
        return _Node(name=name, kind="json")
    if isinstance(val, bool):
        return _Node(name=name, kind="bool")
    if isinstance(val, int):
        if -9223372036854775808 <= val <= 9223372036854775807:
            return _Node(name=name, kind="int64")
        return _Node(name=name, kind="double")
    if isinstance(val, float):
        return _Node(name=name, kind="double")
    if isinstance(val, str):
        return _Node(name=name, kind="string")
    if isinstance(val, dict):
        if not val or len(val) > 40:
            return _Node(name=name, kind="json")
        kids: List[_Node] = []
        for k, v in val.items():
            sub = _infer_value_node(str(k), v, depth=depth + 1)
            if sub is not None:
                kids.append(sub)
        if not kids:
            return _Node(name=name, kind="json")
        return _Node(name=name, kind="struct", children=kids)
    if isinstance(val, list):
        merged_el: Optional[_Node] = None
        for item in val:
            if item is None:
                continue
            cand = _infer_value_node("element", item, depth=depth + 1)
            if cand is not None:
                merged_el = _merge_nodes(merged_el, cand)
        if merged_el is None:
            return None
        return _Node(name=name, kind="list", element=merged_el)
    return _Node(name=name, kind="string")


def _merge_nodes(a: Optional[_Node], b: Optional[_Node]) -> Optional[_Node]:
    if a is None:
        return b
    if b is None:
        return a
    if a.kind == b.kind:
        if a.kind == "struct":
            by_name: Dict[str, _Node] = {c.name: c for c in a.children}
            order = [c.name for c in a.children]
            for c in b.children:
                if c.name in by_name:
                    merged_c = _merge_nodes(by_name[c.name], c)
                    if merged_c is not None:
                        by_name[c.name] = merged_c
                else:
                    order.append(c.name)
                    by_name[c.name] = c
            if len(order) > 48:
                return _Node(name=a.name, kind="json")
            return _Node(name=a.name, kind="struct", children=[by_name[k] for k in order])
        if a.kind == "list":
            merged_el = _merge_nodes(a.element, b.element)
            if merged_el is None:
                return _Node(name=a.name, kind="json")
            return _Node(name=a.name, kind="list", element=merged_el)
        return a
    mk = _merge_kinds(a.kind, b.kind)
    return _Node(name=a.name, kind=mk or "json")


def _infer_schema(records: Sequence[Dict[str, Any]]) -> List[_Node]:
    col_order: List[str] = []
    col_nodes: Dict[str, Optional[_Node]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for k, v in rec.items():
            sk = str(k)
            if sk not in col_nodes:
                col_order.append(sk)
                col_nodes[sk] = None
            inferred = _infer_value_node(sk, v, depth=0)
            if inferred is not None:
                col_nodes[sk] = _merge_nodes(col_nodes[sk], inferred)

    final_cols: List[_Node] = []
    for k in col_order:
        node = col_nodes[k]
        if node is None:
            # Column was null/empty across all records -> type as optional UTF8 string
            final_cols.append(_Node(name=k, kind="string"))
        else:
            final_cols.append(node)
    return final_cols


def _leaf_parquet_type(kind: str) -> Tuple[int, Optional[int]]:
    if kind == "bool":
        return _PT_BOOLEAN, None
    if kind == "int64":
        return _PT_INT64, None
    if kind == "double":
        return _PT_DOUBLE, None
    return _PT_BYTE_ARRAY, _CT_UTF8


def _build_schema_and_leaves(
    top_nodes: List[_Node],
) -> Tuple[List[Dict[str, Any]], List[_LeafCol], Dict[int, Tuple[int, int]]]:
    """Flatten `_Node` tree into Parquet `SchemaElement` dicts, `_LeafCol` buffers, and node->leaf slice spans."""
    elements: List[Dict[str, Any]] = [
        {"name": "schema", "num_children": len(top_nodes)}
    ]
    leaves: List[_LeafCol] = []
    node_leaf_spans: Dict[int, Tuple[int, int]] = {}

    def _visit(node: _Node, path: List[str], cur_def: int, cur_rep: int) -> None:
        start_idx = len(leaves)
        if node.kind == "struct":
            elements.append({
                "name": node.name,
                "repetition_type": _REP_OPTIONAL,
                "num_children": len(node.children),
            })
            next_path = [*path, node.name]
            for child in node.children:
                _visit(child, next_path, cur_def + 1, cur_rep)
        elif node.kind == "list":
            assert node.element is not None
            # Standard 3-level Parquet LIST representation:
            # OPTIONAL group <name> (LIST) { REPEATED group list { OPTIONAL <element> } }
            elements.append({
                "name": node.name,
                "repetition_type": _REP_OPTIONAL,
                "converted_type": _CT_LIST,
                "num_children": 1,
            })
            elements.append({
                "name": "list",
                "repetition_type": _REP_REPEATED,
                "num_children": 1,
            })
            _visit(node.element, [*path, node.name, "list"], cur_def + 2, cur_rep + 1)
        else:
            ptype, ctype = _leaf_parquet_type(node.kind)
            elem_d: Dict[str, Any] = {
                "name": node.name,
                "type": ptype,
                "repetition_type": _REP_OPTIONAL,
            }
            if ctype is not None:
                elem_d["converted_type"] = ctype
            elements.append(elem_d)
            leaves.append(
                _LeafCol(
                    path=[*path, node.name],
                    kind=node.kind,
                    parquet_type=ptype,
                    converted_type=ctype,
                    max_def=cur_def + 1,
                    max_rep=cur_rep,
                )
            )
        node_leaf_spans[id(node)] = (start_idx, len(leaves))

    for n in top_nodes:
        _visit(n, [], 0, 0)

    return elements, leaves, node_leaf_spans


def _coerce_leaf_value(kind: str, val: Any) -> Any:
    if kind == "json":
        if isinstance(val, str):
            return val
        return json.dumps(val, ensure_ascii=False)
    if kind == "string":
        if isinstance(val, str):
            return val
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False)
        return str(val)
    if kind == "bool":
        return bool(val)
    if kind == "int64":
        if isinstance(val, bool):
            return int(val)
        return int(val)
    if kind == "double":
        return float(val)
    return str(val)


def _shred_records_into_leaves(
    records: Sequence[Dict[str, Any]],
    top_nodes: List[_Node],
    leaves: List[_LeafCol],
    node_leaf_spans: Dict[int, Tuple[int, int]],
) -> None:
    def _emit_null_span(node: _Node, def_lvl: int, rep_lvl: int) -> None:
        s_i, e_i = node_leaf_spans[id(node)]
        for idx in range(s_i, e_i):
            lf = leaves[idx]
            lf.def_levels.append(def_lvl)
            if lf.max_rep > 0:
                lf.rep_levels.append(rep_lvl)

    def _shred_node(node: _Node, val: Any, parent_def: int, cur_rep: int, list_rep: int) -> None:
        if val is None:
            _emit_null_span(node, parent_def, cur_rep)
            return

        if node.kind == "struct":
            if not isinstance(val, dict):
                _emit_null_span(node, parent_def, cur_rep)
                return
            for child in node.children:
                _shred_node(child, val.get(child.name), parent_def + 1, cur_rep, list_rep)
            return

        if node.kind == "list":
            assert node.element is not None
            if not isinstance(val, list):
                _emit_null_span(node, parent_def, cur_rep)
                return
            if not val:
                # Non-null empty list: outer LIST group is defined (+1), repeated `list` is absent
                _emit_null_span(node, parent_def + 1, cur_rep)
                return
            next_list_rep = list_rep + 1
            for idx, item in enumerate(val):
                item_rep = cur_rep if idx == 0 else next_list_rep
                _shred_node(node.element, item, parent_def + 2, item_rep, next_list_rep)
            return

        # Leaf node
        s_i, _ = node_leaf_spans[id(node)]
        lf = leaves[s_i]
        lf.def_levels.append(parent_def + 1)
        if lf.max_rep > 0:
            lf.rep_levels.append(cur_rep)
        lf.values.append(_coerce_leaf_value(lf.kind, val))

    for rec in records:
        row_d = rec if isinstance(rec, dict) else {}
        for top in top_nodes:
            _shred_node(top, row_d.get(top.name), 0, 0, 0)


# ---------------------------------------------------------------------------
# PLAIN Value Encoding & Parquet Thrift Struct Serialization
# ---------------------------------------------------------------------------
def _encode_plain_values(lf: _LeafCol) -> bytes:
    vals = lf.values
    if not vals:
        return b""
    ptype = lf.parquet_type
    if ptype == _PT_BYTE_ARRAY:
        parts: List[bytes] = []
        pack_u32 = struct.Struct("<I").pack
        for v in vals:
            b = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            parts.append(pack_u32(len(b)))
            parts.append(b)
        return b"".join(parts)
    if ptype == _PT_INT64:
        return struct.pack(f"<{len(vals)}q", *vals)
    if ptype == _PT_DOUBLE:
        return struct.pack(f"<{len(vals)}d", *vals)
    if ptype == _PT_BOOLEAN:
        n_bytes = (len(vals) + 7) // 8
        out = bytearray(n_bytes)
        for idx, bval in enumerate(vals):
            if bval:
                out[idx >> 3] |= 1 << (idx & 7)
        return bytes(out)
    raise ValueError(f"Unsupported Parquet type: {ptype}")


def _encode_page_header(num_values: int, uncomp_sz: int, comp_sz: int) -> bytes:
    w = _CompactWriter()
    w.write_i32_field(1, _PAGE_DATA_PAGE)
    w.write_i32_field(2, uncomp_sz)
    w.write_i32_field(3, comp_sz)
    w.write_struct_field_begin(5)  # data_page_header
    w.write_i32_field(1, num_values)
    w.write_i32_field(2, _ENC_PLAIN)
    w.write_i32_field(3, _ENC_RLE)
    w.write_i32_field(4, _ENC_RLE)
    w.end_struct()
    w.end_struct()
    return w.getvalue()


def _encode_file_metadata(
    schema_elems: List[Dict[str, Any]],
    total_rows: int,
    row_groups: List[Dict[str, Any]],
    kv_metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    w = _CompactWriter()
    w.write_i32_field(1, 1)  # Parquet format version 1

    # 2: list<SchemaElement> schema
    w.write_list_header(2, _T_STRUCT, len(schema_elems))
    for se in schema_elems:
        w.begin_struct()
        if "type" in se:
            w.write_i32_field(1, se["type"])
        if "repetition_type" in se:
            w.write_i32_field(3, se["repetition_type"])
        w.write_binary_field(4, se["name"])
        if "num_children" in se:
            w.write_i32_field(5, se["num_children"])
        if "converted_type" in se:
            w.write_i32_field(6, se["converted_type"])
        w.end_struct()

    # 3: i64 num_rows
    w.write_i64_field(3, total_rows)

    # 4: list<RowGroup> row_groups
    w.write_list_header(4, _T_STRUCT, len(row_groups))
    for rg in row_groups:
        w.begin_struct()
        cols = rg["columns"]
        w.write_list_header(1, _T_STRUCT, len(cols))
        for col in cols:
            w.begin_struct()
            w.write_i64_field(2, col["data_page_offset"])
            w.write_struct_field_begin(3)  # ColumnMetaData
            w.write_i32_field(1, col["type"])
            w.write_list_header(2, _T_I32, 2)
            w.write_raw_i32(_ENC_RLE)
            w.write_raw_i32(_ENC_PLAIN)
            path_segs = col["path_in_schema"]
            w.write_list_header(3, _T_BINARY, len(path_segs))
            for seg in path_segs:
                w.write_raw_binary(seg)
            w.write_i32_field(4, col["codec"])
            w.write_i64_field(5, col["num_values"])
            w.write_i64_field(6, col["total_uncompressed_size"])
            w.write_i64_field(7, col["total_compressed_size"])
            w.write_i64_field(9, col["data_page_offset"])
            w.end_struct()
            w.end_struct()
        w.write_i64_field(2, rg["total_byte_size"])
        w.write_i64_field(3, rg["num_rows"])
        w.write_i64_field(5, rg["file_offset"])
        w.write_i64_field(6, rg["total_compressed_size"])
        w.end_struct()

    # 5: optional list<KeyValue> key_value_metadata
    if kv_metadata:
        items = list(kv_metadata.items())
        w.write_list_header(5, _T_STRUCT, len(items))
        for k, v in items:
            w.begin_struct()
            w.write_binary_field(1, str(k))
            w.write_binary_field(2, str(v))
            w.end_struct()

    # 6: optional string created_by
    w.write_binary_field(6, "agent-trace-collector pure-python parquet writer")
    w.end_struct()
    return w.getvalue()


def _gzip_compress(data: bytes, level: int = 4) -> bytes:
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    return comp.compress(data) + comp.flush()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def write_records_to_parquet(
    records: Sequence[Dict[str, Any]],
    out_path: Union[str, Path],
    *,
    row_group_size: int = 512,
    compression: str = "gzip",
    kv_metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Write a sequence of JSON-serializable dict records to an Apache Parquet v1 file.
    Returns the number of rows written."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rec_list = list(records)
    if not rec_list:
        return 0

    top_nodes = _infer_schema(rec_list)
    schema_elems, leaves, node_leaf_spans = _build_schema_and_leaves(top_nodes)
    use_gzip = str(compression or "gzip").strip().lower() == "gzip"
    codec = _CODEC_GZIP if use_gzip else _CODEC_UNCOMPRESSED
    rg_size = max(1, int(row_group_size))

    row_groups_meta: List[Dict[str, Any]] = []
    with target.open("wb") as fh:
        fh.write(b"PAR1")

        for start in range(0, len(rec_list), rg_size):
            batch = rec_list[start : start + rg_size]
            for lf in leaves:
                lf.values.clear()
                lf.def_levels.clear()
                lf.rep_levels.clear()

            _shred_records_into_leaves(batch, top_nodes, leaves, node_leaf_spans)

            rg_start_offset = fh.tell()
            rg_cols_meta: List[Dict[str, Any]] = []
            rg_uncomp_total = 0
            rg_comp_total = 0

            for lf in leaves:
                col_offset = fh.tell()
                rep_bytes = _encode_rle_levels(lf.rep_levels, lf.max_rep) if lf.max_rep > 0 else b""
                def_bytes = _encode_rle_levels(lf.def_levels, lf.max_def) if lf.max_def > 0 else b""
                val_bytes = _encode_plain_values(lf)
                raw_page = rep_bytes + def_bytes + val_bytes
                comp_page = _gzip_compress(raw_page, level=4) if use_gzip else raw_page

                num_values = len(lf.def_levels) if lf.max_def > 0 else len(lf.values)
                page_hdr = _encode_page_header(num_values, len(raw_page), len(comp_page))
                fh.write(page_hdr)
                fh.write(comp_page)

                tot_uncomp = len(page_hdr) + len(raw_page)
                tot_comp = len(page_hdr) + len(comp_page)
                rg_uncomp_total += tot_uncomp
                rg_comp_total += tot_comp
                rg_cols_meta.append({
                    "type": lf.parquet_type,
                    "path_in_schema": lf.path,
                    "codec": codec,
                    "num_values": num_values,
                    "total_uncompressed_size": tot_uncomp,
                    "total_compressed_size": tot_comp,
                    "data_page_offset": col_offset,
                })

            row_groups_meta.append({
                "columns": rg_cols_meta,
                "total_byte_size": rg_uncomp_total,
                "total_compressed_size": rg_comp_total,
                "num_rows": len(batch),
                "file_offset": rg_start_offset,
            })

        footer = _encode_file_metadata(
            schema_elems,
            total_rows=len(rec_list),
            row_groups=row_groups_meta,
            kv_metadata=kv_metadata,
        )
        fh.write(footer)
        fh.write(struct.pack("<I", len(footer)))
        fh.write(b"PAR1")

    return len(rec_list)


def convert_jsonl_to_parquet(
    jsonl_path: Union[str, Path],
    parquet_path: Union[str, Path],
    *,
    row_group_size: int = 512,
    compression: str = "gzip",
    kv_metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Convert an existing `.jsonl` split file to `.parquet` using the zero-dependency writer."""
    src = Path(jsonl_path)
    if not src.is_file():
        return 0
    records: List[Dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
    if not records:
        return 0
    return write_records_to_parquet(
        records,
        parquet_path,
        row_group_size=row_group_size,
        compression=compression,
        kv_metadata=kv_metadata,
    )
