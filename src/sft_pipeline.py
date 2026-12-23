"""SFT Dataset Preparation, Smart Output Budgeting, Tool-Schema Synthesis, and Validation.

Adapted from opencode-export/scripts/trace_to_sft.py (`opencode-sft/v2` portable format)
so exported `train.jsonl` and `valid.jsonl` work out of the box with `mlx_lm.lora --data`
and standard OpenAI tool-calling trainers.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .media import build_nemo_energon_record
from .nemo_exporters import (
    NEMO_DATASET_FORMATS,
    build_atif_v1_7_record,
    build_polar_trace_records,
    extract_nemo_gym_pivot_records,
    extract_nemo_gym_turn_sim_records,
    extract_nemo_rl_preference_records,
    extract_tool_eval_samples,
    pack_records_for_megatron_sft,
    write_nemo_config_sidecars,
)
from .parquet_export import write_records_to_parquet
from .privacy import SessionPrivacyFirewall, verify_zero_leaks

PORTABLE_SCHEMA_VERSION = "opencode-sft/v2"
PORTABLE_SYSTEM_MESSAGE = (
    "You are an expert software engineering agent. Explore the repository, use tools carefully, "
    "verify your changes with tests or builds when possible, and respond concisely."
)

HTML_TAG_RE = re.compile(r"<(?:!DOCTYPE|html|head|body|script|style|svg)\b[\s\S]*?>", re.IGNORECASE)
_WS_COLLAPSE_RE = re.compile(r"\s+")
DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]{120,}")
ORPHAN_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{320,}={0,2}(?![A-Za-z0-9+/=])")
SVG_BLOCK_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
BINARY_NOISE_RE = re.compile(r"[\x00-\x08\x0e-\x1f]{8,}")
IMPORTANT_LINE_RE = re.compile(
    r"(?i)(?:\berror\b|\bfail(?:ed|ure)?\b|\bexception\b|\btraceback\b|\bwarning\b|\bFile \"|exit code)"
)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")
THINK_CONTENT_RE = re.compile(r"<think>([\s\S]*?)</think>")
SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>\s*", re.IGNORECASE)
TOOLS_USED_SUMMARY_RE = re.compile(r"<tools-used-before-summary>[\s\S]*?</tools-used-before-summary>\s*", re.IGNORECASE)
PERSISTED_OUTPUT_RE = re.compile(
    r"<persisted-output>\s*Output too large \([^)]+\)\.\s*Full output saved to:[^\n]+\s*(?:Preview \([^)]+\):\r?\n)?([\s\S]*?)</persisted-output>",
    re.IGNORECASE,
)
CODEX_TOOLS_CALL_RE = re.compile(r"\btools\.([A-Za-z0-9_]+)\s*\(")
CODEX_SCRIPT_HEADER_RE = re.compile(
    r"^Script completed\r?\nWall time\s+[^\r\n]+\r?\nOutput:\r?\n?",
    re.IGNORECASE,
)
HARNESS_META_TOOLS = frozenset({"toolsearch", "exitplanmode", "enterplanmode"})

_BPE_PUNCT_CHARS = "{}[]()\"':;,./\\=-+<>|\n\t_*#@$"
_BPE_DIGIT_CHARS = "0123456789"
_BPE_PUNCT_BYTES = _BPE_PUNCT_CHARS.encode("ascii")
_BPE_DIGIT_BYTES = _BPE_DIGIT_CHARS.encode("ascii")

_READ_SEARCH_TOOLS = frozenset({
    "read", "read_file", "view", "view_file", "cat",
    "grep", "rg", "grep_search", "ripgrep", "search_files",
    "glob", "find_by_name", "list_files", "ls",
    "websearch", "web_search", "search_web",
    "webfetch", "web_fetch", "fetch_url", "read_url_content",
})
_READ_TOOL_FAILURE_RE = re.compile(
    r"(?i)^\s*(?:error\b|enoent\b|eacces\b|file does not exist|path does not exist|"
    r"no such file or directory|permission denied|failed to (?:read|open|fetch)|"
    r"invalid regular expression)"
)
_EXIT_CODE_ZERO_RE = re.compile(
    r'(?i)(?:\bexit[_\s-]*code["\s:=]+0\b|\bexited\s+with\s+code\s+0\b)'
)
_EXIT_ZERO_TEST_FAILURE_RE = re.compile(
    r"(?i)(?:Traceback \(most recent call last\):|\b[1-9]\d*\s+failed\b|^FAIL\b|\bAssertionError:|\bBuild FAILED\b)",
    re.MULTILINE,
)
_NONZERO_EXIT_CODE_RE = re.compile(
    r'(?i)(?:\bexit[_\s-]*code["\s:=]+[1-9]\d*\b|\bexit\s+status\s+[1-9]\d*\b|\bexited\s+with\s+code\s+[1-9]\d*\b)'
)
_TOOL_EXEC_FAILURE_RE = re.compile(
    r"(?i)(?:Traceback \(most recent call last\):|^\s*(?:ERROR:|FAIL:|FAILED\b|error\[E\d+\])|"
    r"\b[1-9]\d*\s+failed\b|"
    r"\b(?:SyntaxError|TypeError|ValueError|AttributeError|ImportError|ModuleNotFoundError|"
    r"NameError|KeyError|IndexError|RuntimeError|AssertionError|CompilationError):|"
    r"\bCompilation failed\b|\bBuild FAILED\b|\bcommand not found\b|"
    r"\bNo such file or directory\b|\bPermission denied\b|\bold_string not found\b|\bTarget not found\b)",
    re.MULTILINE,
)


def estimate_text_bpe_tokens(text: str) -> int:
    """Fast, zero-regex O(N) Qwen3/BPE-calibrated token estimator for code, JSON, diffs, digits, and prose."""
    if not text:
        return 0
    n = len(text)
    raw = text.encode("utf-8", errors="ignore")
    raw_len = len(raw)
    punct = raw_len - len(raw.translate(None, _BPE_PUNCT_BYTES))
    digits = raw_len - len(raw.translate(None, _BPE_DIGIT_BYTES))
    utf8_extra = raw_len - n
    return int(n / 4.0 + punct * 0.44 + digits * 0.78 + utf8_extra * 0.55) + 1


def _estimate_msg_bpe_tokens(m: Dict[str, Any]) -> int:
    """Additive BPE token estimate for a single OpenAI chat message including template framing."""
    total = 14  # <|im_start|>role\n...<|im_end|>\n
    content = m.get("content")
    if isinstance(content, str) and content:
        total += estimate_text_bpe_tokens(content)
    rc = m.get("reasoning_content")
    if isinstance(rc, str) and rc:
        total += 8 + estimate_text_bpe_tokens(rc)
    if m.get("role") == "tool":
        total += 10  # <tool_response>...</tool_response>
    tcs = m.get("tool_calls")
    if tcs:
        for tc in tcs:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            fn_args = fn.get("arguments")
            if not isinstance(fn_args, str):
                fn_args = json.dumps(fn_args, ensure_ascii=False) if fn_args is not None else ""
            total += 18 + estimate_text_bpe_tokens(fn_name) + estimate_text_bpe_tokens(fn_args)
    return total


def estimate_messages_bpe_tokens(
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]] = (),
) -> int:
    """Calibrated BPE token estimate for a full OpenAI messages + tools payload including chat-template framing."""
    total = (220 + estimate_text_bpe_tokens(json.dumps(tools, ensure_ascii=False))) if tools else 16
    for m in messages:
        total += _estimate_msg_bpe_tokens(m)
    return total


def _is_tool_call_failed(
    tool_name: str,
    call_id: str,
    outcomes: Dict[str, str],
    tool_output: str,
) -> bool:
    """Strictly determine whether a tool call failed without false-positiving on source code,
    grep matches, or Codex's `Exit code: 0` headers."""
    if outcomes.get(call_id) == "error":
        return True
    head = (tool_output or "")[:1600]
    if not head.strip():
        return False
    tname = (tool_name or "").strip().lower()
    if tname in _READ_SEARCH_TOOLS:
        return bool(_READ_TOOL_FAILURE_RE.search(head))
    if _EXIT_CODE_ZERO_RE.search(head):
        return bool(_EXIT_ZERO_TEST_FAILURE_RE.search(head))
    return bool(_NONZERO_EXIT_CODE_RE.search(head) or _TOOL_EXEC_FAILURE_RE.search(head))


def _fast_msg_chars(m: Dict[str, Any]) -> int:
    """Fast O(1)-per-message character estimator (avoids repeated `json.dumps` in inner loops)."""
    total = 36 + len(str(m.get("role") or ""))
    c = m.get("content")
    if isinstance(c, str):
        total += len(c)
    rc = m.get("reasoning_content")
    if isinstance(rc, str):
        total += len(rc)
    tcid = m.get("tool_call_id")
    if isinstance(tcid, str):
        total += len(tcid) + 18
    tcs = m.get("tool_calls")
    if tcs:
        total += 20
        for tc in tcs:
            fn = tc.get("function") or {}
            total += 48 + len(str(tc.get("id") or "")) + len(str(fn.get("name") or ""))
            args = fn.get("arguments")
            if isinstance(args, str):
                total += len(args)
    return total


def _fast_msgs_chars(ms: Sequence[Dict[str, Any]]) -> int:
    return sum(_fast_msg_chars(m) for m in ms)


def _clone_messages_shallow(raw_messages: Any) -> List[Dict[str, Any]]:
    """Copy message dicts and nested tool_calls/function dicts without mutating source rows or JSON round-trips."""
    out: List[Dict[str, Any]] = []
    for m in (raw_messages or ()):
        if not isinstance(m, dict):
            continue
        mc = dict(m)
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            mc["tool_calls"] = [
                {**tc, "function": dict(tc["function"])}
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
                else (dict(tc) if isinstance(tc, dict) else tc)
                for tc in tcs
            ]
        out.append(mc)
    return out


def _strict_smart_truncate(text: str, budget: int, stats: Optional[Counter] = None) -> str:
    """Smart-truncate `text` guaranteeing `len(result) <= budget`."""
    if len(text) <= budget:
        return text
    res = smart_truncate(text, max(120, budget - 80), stats)
    if len(res) > budget:
        res = res[:budget]
    return res


@lru_cache(maxsize=64)
def _compiled_js_prop_re(key_names: Tuple[str, ...]) -> re.Pattern:
    key_alt = "|".join(re.escape(k) for k in key_names)
    return re.compile(rf"(?:^|[\{{\s,])(?:\"|')?(?:{key_alt})(?:\"|')?\s*:\s*")


def _extract_js_string_prop(text: str, key_names: Sequence[str]) -> Optional[str]:
    """Extract a string (or string-array) property value from a JS object literal like `{cmd:\"ls\", workdir:\"/w\"}`."""
    pat = _compiled_js_prop_re(tuple(key_names))
    m = pat.search(text)
    if not m:
        return None
    pos = m.end()
    n = len(text)
    if pos >= n:
        return None
    ch = text[pos]
    if ch in ('"', "'", "`"):
        quote = ch
        i = pos + 1
        while i < n:
            c = text[i]
            if c == "\\":
                i += 2
                continue
            if c == quote:
                raw_inner = text[pos + 1 : i]
                if quote == '"':
                    try:
                        val = json.loads(text[pos : i + 1])
                        return str(val) if isinstance(val, str) else None
                    except Exception:
                        pass
                elif quote == "`":
                    if "${" in raw_inner:
                        return None
                    return raw_inner.replace("\\`", "`").replace("\\\\", "\\")
                # Single-quoted JS string (or double-quote fallback)
                out_chars: List[str] = []
                j = 0
                rlen = len(raw_inner)
                esc_map = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"', "/": "/"}
                while j < rlen:
                    if raw_inner[j] == "\\" and j + 1 < rlen:
                        nxt = raw_inner[j + 1]
                        if nxt == "u" and j + 5 < rlen:
                            try:
                                out_chars.append(chr(int(raw_inner[j + 2 : j + 6], 16)))
                                j += 6
                                continue
                            except ValueError:
                                pass
                        out_chars.append(esc_map.get(nxt, nxt))
                        j += 2
                    else:
                        out_chars.append(raw_inner[j])
                        j += 1
                return "".join(out_chars)
            i += 1
        return None
    if ch == "[":
        depth = 0
        in_q: Optional[str] = None
        i = pos
        while i < n:
            c = text[i]
            if in_q:
                if c == "\\":
                    i += 2
                    continue
                if c == in_q:
                    in_q = None
            else:
                if c in ('"', "'"):
                    in_q = c
                elif c == "[":
                    depth += 1
                elif c == "]":
                    depth -= 1
                    if depth == 0:
                        try:
                            arr = json.loads(text[pos : i + 1])
                            if isinstance(arr, list) and all(isinstance(x, str) for x in arr):
                                return " ".join(arr)
                        except Exception:
                            return None
                        return None
            i += 1
    return None


def _unwrap_codex_exec_input(raw_input: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Unwrap Codex JS-REPL `exec` inputs.
    Returns:
      - `("bash", cmd_str, workdir_str)` for `tools.exec_command(...)` / `tools.shell(...)` or plain shell commands.
      - `("keep_exec", None, None)` for non-shell `tools.<other>(...)` calls or unparseable multi-call JS scripts."""
    if not isinstance(raw_input, str):
        return (None, None, None)
    tool_matches = CODEX_TOOLS_CALL_RE.findall(raw_input)
    if not tool_matches:
        return ("bash", raw_input, None)
    shell_tools = {"exec_command", "shell", "shell_command"}
    if any(t.lower() not in shell_tools for t in tool_matches):
        return ("keep_exec", None, None)
    if len(tool_matches) > 1:
        return ("keep_exec", None, None)
    m = CODEX_TOOLS_CALL_RE.search(raw_input)
    call_body = raw_input[m.end() :] if m else raw_input
    cmd_str = _extract_js_string_prop(call_body, ("cmd", "command"))
    if cmd_str is None:
        return ("keep_exec", None, None)
    workdir_str = _extract_js_string_prop(call_body, ("workdir", "cwd"))
    return ("bash", cmd_str, workdir_str)


def strip_harness_scaffolding_from_messages(
    messages: List[Dict[str, Any]],
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Strip internal harness reminders, dead persisted-output wrappers, and meta-tool calls before pairing."""
    dropped_call_ids: set = set()
    out: List[Dict[str, Any]] = []
    for raw in messages:
        if not isinstance(raw, dict):
            continue
        m = dict(raw)
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            kept_tcs = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "").strip().lower()
                if tname in HARNESS_META_TOOLS:
                    cid = str(tc.get("id") or "")
                    if cid:
                        dropped_call_ids.add(cid)
                    if stats is not None:
                        stats["harness_meta_tools_dropped"] += 1
                    continue
                kept_tcs.append(tc)
            if kept_tcs:
                m["tool_calls"] = kept_tcs
            else:
                m.pop("tool_calls", None)
                if not str(m.get("content") or "").strip() and not str(m.get("reasoning_content") or "").strip():
                    continue
            out.append(m)
        elif role in ("user", "tool"):
            content = m.get("content")
            if isinstance(content, str):
                changed = False
                low = content.lower()
                if "<system-reminder" in low:
                    content, n1 = SYSTEM_REMINDER_RE.subn("", content)
                    if n1:
                        changed = True
                        if stats is not None:
                            stats["harness_reminders_stripped"] += n1
                if "<tools-used-before-summary" in low:
                    content, n2 = TOOLS_USED_SUMMARY_RE.subn("", content)
                    if n2:
                        changed = True
                        if stats is not None:
                            stats["harness_reminders_stripped"] += n2
                if "<persisted-output" in low:
                    content, n3 = PERSISTED_OUTPUT_RE.subn(r"[Large output preview]\n\1", content)
                    if n3:
                        changed = True
                        if stats is not None:
                            stats["persisted_outputs_cleaned"] += n3
                if changed:
                    m["content"] = content.strip()
            out.append(m)
        else:
            out.append(m)
    if dropped_call_ids:
        out = [
            m
            for m in out
            if not (m.get("role") == "tool" and str(m.get("tool_call_id") or "") in dropped_call_ids)
        ]
    return out


@dataclass
class ExportLimits:
    student_context: int = 32768

    @property
    def scale(self) -> float:
        return max(0.5, self.student_context / 32768.0)

    @property
    def standard_output_chars(self) -> int:
        return int(8000 * self.scale)

    @property
    def error_output_chars(self) -> int:
        return int(16000 * self.scale)

    @property
    def html_output_chars(self) -> int:
        return int(2000 * self.scale)


def smart_truncate(text: str, budget: int, stats: Optional[Counter] = None) -> str:
    """Budgeted 30% head + important middle lines + 20% tail truncation with explicit marker."""
    if len(text) <= budget:
        return text
    if stats is not None:
        stats["outputs_truncated"] += 1
    orig_len = len(text)
    head_len = int(budget * 0.35)
    tail_len = int(budget * 0.25)
    mid_budget = max(0, budget - head_len - tail_len - 120)

    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    middle = text[head_len : len(text) - tail_len]

    picked: List[str] = []
    used = 0
    if mid_budget > 0 and middle:
        seen_line_starts: set = set()
        for m in IMPORTANT_LINE_RE.finditer(middle):
            ls = middle.rfind("\n", 0, m.start()) + 1
            if ls in seen_line_starts:
                continue
            seen_line_starts.add(ls)
            le = middle.find("\n", m.end())
            if le == -1:
                le = len(middle)
            line = middle[ls:le]
            if line.endswith("\r"):
                line = line[:-1]
            s = line[:240]
            if used + len(s) + 1 > mid_budget:
                break
            picked.append(s)
            used += len(s) + 1

    mid_section = ("\n" + "\n".join(picked) + "\n") if picked else "\n"
    marker = f"\n[Truncated from {orig_len} to ~{budget} chars]\n"
    result = head + marker + mid_section + tail
    return result[: budget + 80]


def sanitize_and_cap_messages(
    messages: List[Dict[str, Any]],
    limits: ExportLimits,
    stats: Counter,
) -> int:
    """Strip data URIs / SVGs / binary noise and apply category-aware output caps.
    Returns BPE-calibrated estimated tool output tokens."""
    total_tool_tokens = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        if "data:" in content:
            content, n = DATA_URI_RE.subn("[DATA_URI_OMITTED]", content)
            stats["data_uris_suppressed"] += n
        if len(content) >= 320:
            def _scrub_orphan_b64(match: re.Match[str]) -> str:
                blob = match.group(0)
                head = blob[:160]
                if (
                    blob.count("/") <= len(blob) // 8
                    and any(c.isupper() for c in head)
                    and any(c.islower() for c in head)
                    and any(c.isdigit() for c in head)
                ):
                    stats["data_uris_suppressed"] += 1
                    return "[BASE64_BLOB_OMITTED]"
                return blob

            content = ORPHAN_BASE64_RE.sub(_scrub_orphan_b64, content)
        if "<svg" in content.lower():
            content, n = SVG_BLOCK_RE.subn("[SVG_OMITTED]", content)
            stats["svg_blocks_removed"] += n
        if BINARY_NOISE_RE.search(content):
            content = BINARY_NOISE_RE.sub("[BINARY_BYTES_OMITTED]", content)
            stats["binary_outputs_suppressed"] += 1

        if msg.get("role") == "tool":
            head4k = content[:4000]
            if "<" in head4k and HTML_TAG_RE.search(head4k):
                cap = limits.html_output_chars
            elif IMPORTANT_LINE_RE.search(head4k):
                cap = limits.error_output_chars
            else:
                cap = limits.standard_output_chars
            content = smart_truncate(content, cap, stats)
            total_tool_tokens += estimate_text_bpe_tokens(content)

        msg["content"] = content
    return total_tool_tokens


def infer_json_type(val: Any) -> Dict[str, Any]:
    if isinstance(val, bool):
        return {"type": "boolean"}
    if isinstance(val, int):
        return {"type": "integer"}
    if isinstance(val, float):
        return {"type": "number"}
    if isinstance(val, list):
        return {"type": "array"}
    if isinstance(val, dict):
        return {"type": "object"}
    return {"type": "string"}


CANONICAL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "bash": {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command line to execute."},
                    "workdir": {"type": "string", "description": "Optional working directory."},
                },
                "required": ["command"],
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "offset": {"type": "integer", "description": "Optional 1-based start line."},
                    "limit": {"type": "integer", "description": "Optional maximum lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the given contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "Full text contents to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    "edit_file": {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit an existing file by replacing an exact target block or applying a patch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to modify."},
                    "old_string": {"type": "string", "description": "Exact existing text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                    "edits": {
                        "type": "array",
                        "description": "List of exact search/replace edits to apply.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                            },
                        },
                    },
                    "patch": {"type": "string", "description": "Unified diff / patch string when patching directly."},
                },
            },
        },
    },
    "grep": {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents using a regular expression or literal pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                    "path": {"type": "string", "description": "Optional directory or file path to search."},
                    "include": {"type": "string", "description": "Optional file glob filter."},
                },
                "required": ["pattern"],
            },
        },
    },
    "glob": {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files by glob pattern in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "File glob or name pattern."},
                    "path": {"type": "string", "description": "Optional base directory."},
                },
                "required": ["pattern"],
            },
        },
    },
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for documentation or references.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                },
                "required": ["query"],
            },
        },
    },
    "web_fetch": {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch content from an HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target URL."},
                },
                "required": ["url"],
            },
        },
    },
}

_UNIFIED_NAME_MAP: Dict[str, str] = {
    "bash": "bash",
    "exec": "bash",
    "exec_command": "bash",
    "shell": "bash",
    "shell_command": "bash",
    "local_shell": "bash",
    "run_command": "bash",
    "execute_command": "bash",
    "terminal": "bash",
    "read": "read_file",
    "read_file": "read_file",
    "view": "read_file",
    "view_file": "read_file",
    "cat": "read_file",
    "write": "write_file",
    "write_file": "write_file",
    "create": "write_file",
    "create_file": "write_file",
    "edit": "edit_file",
    "edit_file": "edit_file",
    "multiedit": "edit_file",
    "str_replace": "edit_file",
    "str_replace_editor": "edit_file",
    "replace_string": "edit_file",
    "apply_patch": "edit_file",
    "patch": "edit_file",
    "grep": "grep",
    "rg": "grep",
    "grep_search": "grep",
    "ripgrep": "grep",
    "search_files": "grep",
    "glob": "glob",
    "find_by_name": "glob",
    "list_files": "glob",
    "websearch": "web_search",
    "web_search": "web_search",
    "search_web": "web_search",
    "webfetch": "web_fetch",
    "web_fetch": "web_fetch",
    "fetch_url": "web_fetch",
    "read_url_content": "web_fetch",
}


def _remap_unified_args(canonical_name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize divergent per-agent tool argument keys onto the canonical tool schema."""
    args = dict(raw_args)
    if canonical_name == "bash":
        out: Dict[str, Any] = {}
        for k in ("command", "cmd", "CommandLine", "script", "input"):
            if k in args and args[k] is not None:
                val = args.pop(k)
                if k == "input" and isinstance(val, str):
                    kind, unwrapped_cmd, unwrapped_wd = _unwrap_codex_exec_input(val)
                    if kind == "bash" and unwrapped_cmd is not None:
                        out["command"] = unwrapped_cmd
                        if unwrapped_wd and "workdir" not in out:
                            out["workdir"] = unwrapped_wd
                        break
                out["command"] = " ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                break
        for k in ("workdir", "cwd", "Cwd", "directory", "working_directory"):
            if k in args and args[k]:
                out["workdir"] = str(args.pop(k))
                break
        # Drop harness-internal sandbox/UI flags that add noise across agents
        for drop_k in ("BypassSandbox", "WaitMsBeforeAsync", "NotificationTimeoutSeconds", "toolSummary", "IsDaemon", "description"):
            args.pop(drop_k, None)
        out.update(args)
        return out

    if canonical_name == "read_file":
        out = {}
        for k in ("path", "file_path", "filePath", "Path", "file", "AbsolutePath"):
            if k in args and args[k] is not None:
                out["path"] = str(args.pop(k))
                break
        start_line = args.pop("StartLine", args.pop("start_line", args.pop("offset", None)))
        end_line = args.pop("EndLine", args.pop("end_line", None))
        limit = args.pop("limit", None)
        if isinstance(start_line, int):
            out["offset"] = start_line
        if isinstance(limit, int):
            out["limit"] = limit
        elif isinstance(start_line, int) and isinstance(end_line, int) and end_line >= start_line:
            out["limit"] = end_line - start_line + 1
        args.pop("ByteOffset", None)
        out.update(args)
        return out

    if canonical_name == "write_file":
        out = {}
        for k in ("path", "file_path", "filePath", "Path", "file"):
            if k in args and args[k] is not None:
                out["path"] = str(args.pop(k))
                break
        for k in ("content", "Content", "text", "file_text"):
            if k in args and args[k] is not None:
                out["content"] = str(args.pop(k))
                break
        for drop_k in ("Overwrite", "Append", "ArtifactMetadata"):
            args.pop(drop_k, None)
        out.update(args)
        return out

    if canonical_name == "edit_file":
        out = {}
        for k in ("path", "file_path", "filePath", "Path", "file", "TargetFile"):
            if k in args and args[k] is not None:
                out["path"] = str(args.pop(k))
                break
        for k in ("old_string", "old_str", "oldString", "Target"):
            if k in args and args[k] is not None:
                out["old_string"] = str(args.pop(k))
                break
        for k in ("new_string", "new_str", "newString", "Replacement"):
            if k in args and args[k] is not None:
                out["new_string"] = str(args.pop(k))
                break
        raw_edits = None
        for k in ("edits", "Edits"):
            if k in args and isinstance(args[k], list):
                raw_edits = args.pop(k)
                break
        if raw_edits is not None:
            norm_edits: List[Dict[str, str]] = []
            for item in raw_edits:
                if not isinstance(item, dict):
                    continue
                e_old: Optional[str] = None
                for ok in ("old_string", "old_str", "oldString", "Target"):
                    if ok in item and item[ok] is not None:
                        e_old = str(item[ok])
                        break
                e_new: Optional[str] = None
                for nk in ("new_string", "new_str", "newString", "Replacement"):
                    if nk in item and item[nk] is not None:
                        e_new = str(item[nk])
                        break
                if e_old is not None or e_new is not None:
                    norm_item: Dict[str, str] = {}
                    if e_old is not None:
                        norm_item["old_string"] = e_old
                    if e_new is not None:
                        norm_item["new_string"] = e_new
                    norm_edits.append(norm_item)
            if len(norm_edits) == 1 and "old_string" not in out:
                if "old_string" in norm_edits[0]:
                    out["old_string"] = norm_edits[0]["old_string"]
                if "new_string" in norm_edits[0]:
                    out["new_string"] = norm_edits[0]["new_string"]
            elif norm_edits:
                out["edits"] = norm_edits
        patch_from_input = False
        for k in ("patch", "patchText", "diff", "input", "raw"):
            if k in args and args[k] is not None and "old_string" not in out and "edits" not in out:
                out["patch"] = str(args.pop(k))
                if k == "input":
                    patch_from_input = True
                break
        if patch_from_input and "i" in args:
            i_val = args.get("i")
            if isinstance(i_val, (int, bool)) or not i_val or i_val == out.get("patch"):
                args.pop("i", None)
        for drop_k in ("ArtifactMetadata", "replace_all", "replace_full"):
            args.pop(drop_k, None)
        out.update(args)
        return out

    if canonical_name == "grep":
        out = {}
        for k in ("pattern", "query", "Query", "regex"):
            if k in args and args[k] is not None:
                out["pattern"] = str(args.pop(k))
                break
        for k in ("path", "SearchPath", "directory", "dir"):
            if k in args and args[k]:
                out["path"] = str(args.pop(k))
                break
        for k in ("include", "glob"):
            if k in args and args[k]:
                out["include"] = str(args.pop(k))
                break
        out.update(args)
        return out

    if canonical_name == "glob":
        out = {}
        for k in ("pattern", "Pattern", "query"):
            if k in args and args[k] is not None:
                out["pattern"] = str(args.pop(k))
                break
        for k in ("path", "SearchDirectory", "directory", "dir"):
            if k in args and args[k]:
                out["path"] = str(args.pop(k))
                break
        out.update(args)
        return out

    if canonical_name == "web_search":
        out = {}
        for k in ("query", "q", "pattern"):
            if k in args and args[k] is not None:
                out["query"] = str(args.pop(k))
                break
        out.update(args)
        return out

    if canonical_name == "web_fetch":
        out = {}
        for k in ("url", "Url", "uri"):
            if k in args and args[k] is not None:
                out["url"] = str(args.pop(k))
                break
        out.update(args)
        return out

    return args


def unify_tool_vocabulary(messages: List[Dict[str, Any]], stats: Optional[Counter] = None) -> List[Dict[str, Any]]:
    """Map divergent per-agent tool names and argument keys onto a single canonical toolset."""
    unwrap_output_ids: set = set()
    codex_exec_ids: set = set()
    for msg in messages:
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            orig_name = str(fn.get("name") or "").strip()
            cid = str(tc.get("id") or "")
            orig_low = orig_name.lower()
            canonical = _UNIFIED_NAME_MAP.get(orig_low)
            if not canonical:
                continue
            try:
                parsed_args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except Exception:
                parsed_args = {}
            if orig_low == "exec" and isinstance(parsed_args.get("input"), str):
                if cid:
                    codex_exec_ids.add(cid)
                    unwrap_output_ids.add(cid)
                kind, unwrapped_cmd, _ = _unwrap_codex_exec_input(parsed_args["input"])
                if kind == "keep_exec":
                    continue
                if unwrapped_cmd is not None and unwrapped_cmd != parsed_args["input"] and stats is not None:
                    stats["codex_exec_unwrapped"] += 1
            elif orig_low == "exec" and cid:
                codex_exec_ids.add(cid)
                unwrap_output_ids.add(cid)
            remapped_args = _remap_unified_args(canonical, parsed_args)
            if orig_name != canonical and stats is not None:
                stats["tool_calls_unified"] += 1
            fn["name"] = canonical
            fn["arguments"] = json.dumps(remapped_args, ensure_ascii=False)
            if cid:
                unwrap_output_ids.add(cid)

    if unwrap_output_ids:
        for msg in messages:
            if msg.get("role") != "tool":
                continue
            cid = str(msg.get("tool_call_id") or "")
            if cid not in unwrap_output_ids:
                continue
            content = msg.get("content")
            if not isinstance(content, str) or not content:
                continue
            stripped = content.strip()
            unwrapped: Optional[str] = None
            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    arr = json.loads(stripped)
                except Exception:
                    arr = None
                if (
                    isinstance(arr, list)
                    and arr
                    and all(
                        isinstance(it, dict)
                        and it.get("type") in ("input_text", "output_text", "text")
                        and isinstance(it.get("text"), str)
                        for it in arr
                    )
                ):
                    joined = "\n".join(it["text"] for it in arr)
                    unwrapped = CODEX_SCRIPT_HEADER_RE.sub("", joined, count=1)
            elif cid in codex_exec_ids and CODEX_SCRIPT_HEADER_RE.match(content):
                unwrapped = CODEX_SCRIPT_HEADER_RE.sub("", content, count=1)
            if unwrapped is not None:
                msg["content"] = unwrapped
                if stats is not None:
                    stats["codex_outputs_unwrapped"] += 1
    return messages


def synthesize_tool_schemas(
    messages: List[Dict[str, Any]],
    existing_definitions: Sequence[Dict[str, Any]] = (),
    tool_mode: str = "native",
) -> List[Dict[str, Any]]:
    """Return one valid OpenAI function-tool definition per used tool in messages."""
    catalog: Dict[str, Dict[str, Any]] = {}
    if tool_mode == "unified":
        for cname, cschema in CANONICAL_TOOL_SCHEMAS.items():
            catalog[cname] = json.loads(json.dumps(cschema))
    for item in existing_definitions or ():
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name and name not in catalog:
            if not isinstance(params, dict) or params.get("type") != "object":
                params = {"type": "object", "properties": {}}
            catalog[name] = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or f"Execute {name} tool."),
                    "parameters": params,
                },
            }

    used_order: List[str] = []
    observed_props: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            if name not in used_order:
                used_order.append(name)
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if isinstance(args, dict):
                props = observed_props.setdefault(name, {})
                for k, v in args.items():
                    if k not in props:
                        props[k] = infer_json_type(v)

    emitted: List[Dict[str, Any]] = []
    for name in used_order:
        if name in catalog:
            emitted.append(catalog[name])
        else:
            emitted.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Invoke {name}.",
                    "parameters": {
                        "type": "object",
                        "properties": observed_props.get(name, {}),
                    },
                },
            })
    return emitted


def apply_reasoning_mode(
    messages: List[Dict[str, Any]],
    reasoning_mode: str,
    reasoning_history_mode: str = "all",
) -> List[Dict[str, Any]]:
    """Resolve `reasoning_content` and inline `<think>` blocks into `drop` | `inline` (<think>) | `field`.

    When `reasoning_history_mode == "last_turn_only"`, reasoning is dropped from all assistant turns
    except the final assistant turn (matching NeMo Automodel `drop_history_reasoning_content=True`
    for non-interleaved models)."""
    last_asst_idx = max(
        (idx for idx, msg in enumerate(messages) if msg.get("role") == "assistant"),
        default=-1,
    )
    resolved: List[Dict[str, Any]] = []
    for idx, raw in enumerate(messages):
        m = dict(raw)
        m.pop("is_error", None)  # strip internal helper flag before OpenAI SFT serialization
        if m.get("role") != "assistant":
            resolved.append(m)
            continue

        rc_parts: List[str] = []
        rc_field = str(m.pop("reasoning_content", "") or "").strip()
        if rc_field:
            rc_parts.append(rc_field)

        raw_content = str(m.get("content") or "")
        if "<think>" in raw_content:
            for match in THINK_CONTENT_RE.finditer(raw_content):
                extracted = match.group(1).strip()
                if extracted and extracted not in rc_parts:
                    rc_parts.append(extracted)
            clean_content = THINK_BLOCK_RE.sub("", raw_content).strip()
        else:
            clean_content = raw_content

        rc = "\n\n".join(rc_parts).strip()
        if reasoning_history_mode == "last_turn_only" and idx != last_asst_idx:
            rc = ""

        if reasoning_mode == "drop":
            content = clean_content
        elif reasoning_mode == "inline":
            if rc:
                content = f"<think>\n{rc}\n</think>\n{clean_content}" if clean_content else f"<think>\n{rc}\n</think>"
            else:
                content = clean_content
        elif reasoning_mode == "field":
            content = clean_content
            if rc:
                m["reasoning_content"] = rc
        else:
            content = clean_content

        m["content"] = content
        # Keep assistant message only if it has content, reasoning_content, or tool_calls
        if content.strip() or m.get("tool_calls") or m.get("reasoning_content"):
            resolved.append(m)
    return resolved


ABSENT_INPUT_RE = re.compile(
    r"(?:\[DATA_URI_OMITTED\]|\[SVG_OMITTED\]|\[BASE64_BLOB_OMITTED\]|\[Screenshot omitted\]"
    r"|\[Image\s*#\d+\]|\[Pasted text\s*#\d+[^\]]*\])",
    re.IGNORECASE,
)
LAST_USER_PLACEHOLDER_RE = re.compile(
    r"(?:\[REDACTED\]|\[SENSITIVE_FILE_CONTENT_REDACTED[^\]]*\]|EXAMPLE_REDACTED|0000_example_doc_id)"
)
FLATTENED_TOOL_HISTORY_RE = re.compile(
    r"(?:^|\n)\s*(?:\[Tool result:|\[Called tools:)",
    re.IGNORECASE,
)


def detect_hygiene_issues(
    messages: Sequence[Dict[str, Any]],
    *,
    check_absent_inputs: bool = True,
    check_last_user_placeholder: bool = True,
    check_flattened_tool_history: bool = True,
) -> List[str]:
    """Detect NeMo Gym `clean_rows`-inspired data-hygiene problems in a normalized message list."""
    issues: List[str] = []
    last_user_content = ""
    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "user":
            if content.strip():
                last_user_content = content
            if check_absent_inputs and "absent_input" not in issues and ABSENT_INPUT_RE.search(content):
                issues.append("absent_input")
        elif role == "assistant":
            if (
                check_flattened_tool_history
                and "flattened_tool_history" not in issues
                and FLATTENED_TOOL_HISTORY_RE.search(content)
            ):
                issues.append("flattened_tool_history")
    if check_last_user_placeholder and last_user_content and LAST_USER_PLACEHOLDER_RE.search(last_user_content):
        issues.append("last_user_placeholder")
    return issues


def build_message_loss_mask(
    messages: Sequence[Dict[str, Any]],
    outcomes: Dict[str, str],
    *,
    mask_errored_turns: bool = True,
    masked_turn_indices: Optional[Sequence[int]] = None,
) -> Optional[List[int]]:
    """Build a NeMo RL `message_loss_mask` (binary 0/1 aligned with `messages`).

    - Non-assistant turns (`system`, `user`, `tool`) are always `0`.
    - Assistant turns with failed tool calls or flagged in `masked_turn_indices` (doom-loop / thrash)
      receive `0` when `mask_errored_turns=True` so the learner conditions on them without taking
      cross-entropy loss on bad actions.
    - Returns `None` only if zero assistant turns are eligible for supervision.
    """
    tool_content_by_id = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    bad_idx_set = set(int(i) for i in (masked_turn_indices or ()))
    mask: List[int] = []
    last_asst_idx = -1
    last_asst_errored = False

    for idx, m in enumerate(messages):
        if m.get("role") != "assistant":
            mask.append(0)
            continue
        last_asst_idx = idx
        tcs = m.get("tool_calls") or []
        errored = False
        if mask_errored_turns:
            if idx in bad_idx_set:
                errored = True
            elif tcs:
                errored = any(
                    _is_tool_call_failed(
                        str(((tc.get("function") or {}).get("name")) or ""),
                        str(tc.get("id") or ""),
                        outcomes,
                        tool_content_by_id.get(str(tc.get("id") or ""), ""),
                    )
                    for tc in tcs
                )
        last_asst_errored = errored
        mask.append(0 if errored else 1)

    if sum(mask) == 0:
        if last_asst_idx >= 0 and not last_asst_errored:
            mask[last_asst_idx] = 1
        else:
            return None
    return mask


def convert_tool_args_format(messages: List[Dict[str, Any]], tool_args_format: str = "json_string") -> List[Dict[str, Any]]:
    """Convert `tool_calls[].function.arguments` between OpenAI wire JSON strings (`json_string`)
    and parsed JSON dicts (`object`, for direct HuggingFace / NeMo RL `apply_chat_template`)."""
    if tool_args_format not in ("json_string", "object"):
        return messages
    for m in messages:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function")
            if not isinstance(fn, dict) or "arguments" not in fn:
                continue
            raw_args = fn.get("arguments")
            if tool_args_format == "object":
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        fn["arguments"] = {"__unparseable_arguments__": raw_args}
                elif not isinstance(raw_args, dict):
                    fn["arguments"] = {}
            else:
                if isinstance(raw_args, dict):
                    fn["arguments"] = json.dumps(raw_args, ensure_ascii=False)
                elif not isinstance(raw_args, str):
                    fn["arguments"] = "{}"
    return messages


def normalize_call_result_pairing(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Ensure every assistant tool_call has a matching in-order tool result (and no orphaned tool results).
    Required by strict trainers (mlx_lm / HuggingFace chat templates) and opencode-sft/v2 validation."""
    cleaned: List[Dict[str, Any]] = []
    outcomes: Dict[str, str] = {}

    # Index all tool messages by tool_call_id first
    tool_by_id: Dict[str, Dict[str, Any]] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            cid = str(m["tool_call_id"])
            if cid not in tool_by_id:
                tool_by_id[cid] = m

    emitted_results = set()
    for m in messages:
        role = m.get("role")
        if role == "tool":
            continue  # emitted right after its assistant tool_calls in exact call order
        if role == "assistant" and m.get("tool_calls"):
            valid_calls = []
            paired_tools = []
            for idx, tc in enumerate(m.get("tool_calls") or []):
                fn = dict((tc.get("function") or {}))
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                cid = str(tc.get("id") or f"call_{len(outcomes)}_{idx}")
                if cid in emitted_results:
                    cid = f"{cid}_{idx}"
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        args_str = json.dumps(parsed if isinstance(parsed, dict) else {"value": parsed}, ensure_ascii=False)
                    except Exception:
                        args_str = json.dumps({"__unparseable_arguments__": raw_args}, ensure_ascii=False)
                else:
                    args_str = "{}"

                tmsg = tool_by_id.get(str(tc.get("id") or ""))
                if tmsg is None:
                    # Unanswered trailing/aborted tool call — skip dangling call so conversation stays valid
                    continue

                valid_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
                is_err = bool(tmsg.get("is_error"))
                outcomes[cid] = "error" if is_err else "completed"
                paired_tools.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": str(tmsg.get("content") if tmsg.get("content") is not None else ""),
                })
                emitted_results.add(cid)

            am = dict(m)
            if valid_calls:
                am["tool_calls"] = valid_calls
                cleaned.append(am)
                cleaned.extend(paired_tools)
            else:
                am.pop("tool_calls", None)
                if str(am.get("content") or "").strip() or str(am.get("reasoning_content") or "").strip():
                    cleaned.append(am)
        elif role in ("system", "user", "assistant"):
            content = str(m.get("content") or "")
            if content.strip() or (role == "assistant" and str(m.get("reasoning_content") or "").strip()):
                mc = dict(m)
                mc["content"] = content
                cleaned.append(mc)

    return cleaned, outcomes


def prepare_portable_record(
    session_row: Dict[str, Any],
    reasoning_mode: str = "drop",
    student_context: int = 32768,
    system_prompt: Optional[str] = None,
    tool_mode: str = "native",
    stats: Optional[Counter] = None,
    fast_preview: bool = False,
    trust_pre_scrubbed: bool = False,
    strip_harness_scaffolding: bool = False,
    reasoning_history_mode: str = "all",
    tool_args_format: str = "json_string",
    system_prompt_mode: str = "portable",
    emit_loss_mask: bool = False,
    mask_errored_turns: bool = True,
    drop_absent_inputs: bool = False,
    drop_last_user_placeholders: bool = False,
    drop_flattened_tool_history: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Convert one stored PostgreSQL session row into a validated `opencode-sft/v2` record.
    Returns (record_or_None, error_reasons)."""
    stats = stats if stats is not None else Counter()
    limits = ExportLimits(student_context=student_context)

    skip_scrub = bool(fast_preview or trust_pre_scrubbed)
    if skip_scrub:
        # `session_row` loaded from PostgreSQL was already scrubbed by `SessionPrivacyFirewall`
        # prior to storage; avoid redundant deep JSON round-trips and regex/Faker passes.
        fw = None
        raw_messages = _clone_messages_shallow(session_row.get("messages"))
    else:
        # Extra defense-in-depth scrub pass during export
        fw = SessionPrivacyFirewall(
            session_id=str(session_row.get("id") or ""),
            cwd=session_row.get("cwd"),
        )
        raw_messages = _clone_messages_shallow(session_row.get("messages"))

    if strip_harness_scaffolding:
        raw_messages = strip_harness_scaffolding_from_messages(raw_messages, stats=stats)

    messages, outcomes = normalize_call_result_pairing(raw_messages)
    if tool_mode == "unified":
        messages = unify_tool_vocabulary(messages, stats=stats)
    if fw is not None:
        messages = fw.scrub_messages(messages)
    messages = apply_reasoning_mode(messages, reasoning_mode, reasoning_history_mode=reasoning_history_mode)

    # Preserve native harness system prompt when requested, else inject concise portable system prompt
    native_sys_parts = [
        str(m.get("content") or "").strip()
        for m in messages
        if m.get("role") == "system" and str(m.get("content") or "").strip()
    ]
    if not native_sys_parts:
        row_meta = session_row.get("metadata") if isinstance(session_row.get("metadata"), dict) else {}
        stored_sys = str(row_meta.get("native_system_prompt") or "").strip()
        if stored_sys:
            native_sys_parts.append(stored_sys)

    if system_prompt_mode == "preserve" and native_sys_parts:
        sys_text = "\n\n".join(native_sys_parts)
    else:
        sys_text = (system_prompt or PORTABLE_SYSTEM_MESSAGE).strip()

    messages = [m for m in messages if m.get("role") != "system"]
    # Trim trailing unanswered user turns AND trailing unfollowed tool outputs so every record ends on assistant
    while len(messages) > 1 and messages[-1].get("role") in ("user", "tool"):
        messages.pop()
    if not any(m.get("role") == "user" for m in messages) or not any(m.get("role") == "assistant" for m in messages):
        return None, ["missing_user_or_assistant_turns"]
    # Keep outcomes strictly consistent with tool_calls still present in messages
    remaining_call_ids = {
        str(tc.get("id") or "")
        for m in messages
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
        if tc.get("id")
    }
    outcomes = {cid: v for cid, v in outcomes.items() if cid in remaining_call_ids}
    messages.insert(0, {"role": "system", "content": sys_text})

    total_tool_tokens = sanitize_and_cap_messages(messages, limits, stats)

    # NeMo Gym-inspired hygiene checks (runs after sanitize_and_cap_messages so [DATA_URI_OMITTED] is visible)
    hygiene_issues = detect_hygiene_issues(
        messages,
        check_absent_inputs=True,
        check_last_user_placeholder=True,
        check_flattened_tool_history=True,
    )
    blocking_hygiene: List[str] = []
    if drop_absent_inputs and "absent_input" in hygiene_issues:
        blocking_hygiene.append("hygiene:absent_input")
        stats["hygiene_absent_input_dropped"] += 1
    if drop_last_user_placeholders and "last_user_placeholder" in hygiene_issues:
        blocking_hygiene.append("hygiene:last_user_placeholder")
        stats["hygiene_last_user_placeholder_dropped"] += 1
    if drop_flattened_tool_history and "flattened_tool_history" in hygiene_issues:
        blocking_hygiene.append("hygiene:flattened_tool_history")
        stats["hygiene_flattened_tool_history_dropped"] += 1
    if blocking_hygiene:
        return None, blocking_hygiene

    tools = synthesize_tool_schemas(
        messages,
        session_row.get("tool_definitions") or [],
        tool_mode=tool_mode,
    )

    conv_hash = hashlib.sha256(
        f"{session_row.get('agent')}:{session_row.get('raw_session_id')}".encode("utf-8")
    ).hexdigest()

    if fast_preview or trust_pre_scrubbed:
        safe_project = str(session_row.get("project") or "")[:80]
    else:
        safe_project = fw.scrub_text(str(session_row.get("project") or ""))[:80]
    payload_tokens = estimate_messages_bpe_tokens(messages, tools)

    loss_mask: Optional[List[int]] = None
    if emit_loss_mask:
        loss_mask = build_message_loss_mask(messages, outcomes, mask_errored_turns=mask_errored_turns)
        if loss_mask is None:
            stats["all_turns_masked_dropped"] += 1
            return None, ["all_assistant_turns_masked"]
        masked_asst = sum(
            1 for m, mv in zip(messages, loss_mask) if m.get("role") == "assistant" and mv == 0
        )
        if masked_asst:
            stats["errored_assistant_turns_masked"] += masked_asst

    if tool_args_format == "object":
        messages = convert_tool_args_format(messages, "object")

    record: Dict[str, Any] = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "messages": messages,
        "tools": tools,
        "metadata": {
            "conversation_id": conv_hash,
            "source_kind": f"{session_row.get('agent', 'agent')}-sft",
            "agent": session_row.get("agent") or "unknown",
            "project": safe_project,
            "model": session_row.get("primary_model") or "unknown",
            "tool_mode": tool_mode,
            "tool_args_format": tool_args_format,
            "reasoning_history_mode": reasoning_history_mode,
            "system_prompt_mode": system_prompt_mode,
            "is_subagent": bool(session_row.get("is_subagent")),
            "message_count": len(messages),
            "tool_call_count": len(outcomes),
            "tool_success_count": sum(1 for v in outcomes.values() if v == "completed"),
            "tool_error_count": sum(1 for v in outcomes.values() if v == "error"),
            "tool_outcomes": outcomes,
            "has_verification": bool(session_row.get("has_verification")),
            "hygiene_flags": hygiene_issues,
            "total_tool_tokens": total_tool_tokens,
            "token_estimate": {
                "method": "bpe_calibrated_v2",
                "payload_tokens": payload_tokens,
                "tool_tokens": total_tool_tokens,
            },
            "labels": {
                "outcome": session_row.get("outcome") or "unknown",
                "quality_score": int(session_row.get("effective_score") or session_row.get("heuristic_score") or 3),
            },
        },
    }
    if loss_mask is not None:
        record["message_loss_mask"] = loss_mask

    errors = validate_record(record)
    if not skip_scrub:
        serialized = json.dumps(record, ensure_ascii=False)
        leaks = verify_zero_leaks(serialized)
        if leaks:
            errors.extend(f"privacy_leak:{lk}" for lk in leaks)

    if errors:
        return None, errors
    return record, []


def _extract_touched_files_from_step(step_msgs: Sequence[Dict[str, Any]]) -> List[str]:
    found: List[str] = []
    write_like = {
        "write", "edit", "multiedit", "write_file", "edit_file",
        "create", "create_file", "str_replace", "str_replace_editor",
        "replace_string", "apply_patch", "patch",
    }
    for m in step_msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "").lower()
            if tname not in write_like:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if isinstance(args, dict):
                for k in ("path", "file_path", "filePath", "Path", "file", "TargetFile"):
                    val = args.get(k)
                    if isinstance(val, str) and val.strip():
                        clean_p = val.strip().removeprefix("/workspace/project/").removeprefix("./")
                        if clean_p and clean_p not in found:
                            found.append(clean_p)
                        break
    return found


def _strip_think_for_summary(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text or "").strip()
    cleaned = _WS_COLLAPSE_RE.sub(" ", cleaned)
    return cleaned[:340]


def _truncate_assistant_text(text: str, budget: int, stats: Optional[Counter] = None) -> str:
    """Truncate assistant text/reasoning while keeping any `<think>` block properly closed."""
    if len(text) <= budget:
        return text
    res = _strict_smart_truncate(text, budget, stats)
    if "<think>" in res and "</think>" not in res:
        res = res[: max(0, budget - 9)] + "\n</think>"
    return res


def _summarize_tool_observations(tool_msgs: Sequence[Dict[str, Any]], max_chars: int = 600) -> str:
    """Build a compact whitespace-normalized summary of popped trailing tool observations."""
    parts: List[str] = []
    for tm in tool_msgs:
        txt = _WS_COLLAPSE_RE.sub(" ", str(tm.get("content") or "")).strip()
        if txt:
            parts.append(txt)
    if not parts:
        return ""
    joined = " | ".join(parts)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def _tighten_window_messages_to_budget(
    full_msgs: List[Dict[str, Any]],
    w_tools: Sequence[Dict[str, Any]],
    student_context: int,
    stats: Optional[Counter] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Proportionally tighten `tool`, then `user`, then non-final `assistant` text/reasoning
    so `estimate_messages_bpe_tokens(msgs, w_tools) <= student_context`."""
    msgs = list(full_msgs)
    cur_tokens = estimate_messages_bpe_tokens(msgs, w_tools)
    if cur_tokens <= student_context:
        return msgs, cur_tokens

    def _tighten_field(target_role: str, field: str, floor_chars: int, skip_final: bool = False) -> None:
        nonlocal msgs, cur_tokens
        if cur_tokens <= student_context:
            return
        last_idx = len(msgs) - 1
        for _pass in range(2):
            if cur_tokens <= student_context:
                return
            idxs = [
                i for i, m in enumerate(msgs)
                if m.get("role") == target_role
                and (not skip_final or i < last_idx)
                and len(str(m.get(field) or "")) > floor_chars
            ]
            if not idxs:
                return
            reducible = sum(len(str(msgs[i].get(field) or "")) - floor_chars for i in idxs)
            if reducible <= 0:
                return
            excess_tokens = cur_tokens - student_context
            # Convert BPE token excess to character reduction (~3.2 chars/token + buffer)
            excess_chars = int((excess_tokens + 64) * 3.3)
            trunc_fn = _truncate_assistant_text if target_role == "assistant" and field == "content" else _strict_smart_truncate
            if excess_chars >= reducible or _pass == 1:
                for i in idxs:
                    c = str(msgs[i].get(field) or "")
                    if len(c) > floor_chars:
                        msgs[i] = {**msgs[i], field: trunc_fn(c, floor_chars, stats)}
            else:
                cut_ratio = excess_chars / reducible
                for i in idxs:
                    c = str(msgs[i].get(field) or "")
                    extra = len(c) - floor_chars
                    new_budget = max(floor_chars, len(c) - max(1, int(extra * cut_ratio)))
                    if new_budget < len(c):
                        msgs[i] = {**msgs[i], field: trunc_fn(c, new_budget, stats)}
            cur_tokens = estimate_messages_bpe_tokens(msgs, w_tools)

    _tighten_field("tool", "content", 240)
    if cur_tokens > student_context:
        _tighten_field("user", "content", 240)
    if cur_tokens > student_context:
        _tighten_field("assistant", "reasoning_content", 240, skip_final=True)
    if cur_tokens > student_context:
        _tighten_field("assistant", "content", 240, skip_final=True)
    return msgs, cur_tokens


def _enforce_unsplit_context_budget(
    record: Dict[str, Any],
    session_row: Dict[str, Any],
    student_context: int,
    tool_mode: str = "native",
    stats: Optional[Counter] = None,
) -> Optional[Dict[str, Any]]:
    """Ensure a single unsplit record fits `<= student_context` (BPE-calibrated) by tightening contents
    and, if still oversized, dropping earliest non-initial `[assistant + tools]` steps after the first user turn."""
    msgs = list(record.get("messages") or [])
    tools = list(record.get("tools") or [])
    meta = record.get("metadata") or {}
    cur_tokens = estimate_messages_bpe_tokens(msgs, tools)
    if cur_tokens <= student_context:
        if isinstance(meta.get("token_estimate"), dict):
            meta["token_estimate"]["method"] = "bpe_calibrated_v2"
            meta["token_estimate"]["payload_tokens"] = cur_tokens
        return record

    if len(msgs) < 3 or msgs[0].get("role") != "system":
        return None

    msgs, cur_tokens = _tighten_window_messages_to_budget(msgs, tools, student_context, stats=stats)
    w_tools = tools

    if cur_tokens > student_context and len(msgs) > 3:
        # Preserve system prompt + opening user turn; partition remainder into atomic [user] / [assistant+tools] units
        first_user_idx = next((i for i in range(1, len(msgs)) if msgs[i].get("role") == "user"), None)
        if first_user_idx is not None:
            head_msgs = msgs[: first_user_idx + 1]
            tail_units: List[List[Dict[str, Any]]] = []
            i = first_user_idx + 1
            n = len(msgs)
            while i < n:
                r = msgs[i].get("role")
                if r == "assistant":
                    st = [msgs[i]]
                    i += 1
                    while i < n and msgs[i].get("role") == "tool":
                        st.append(msgs[i])
                        i += 1
                    tail_units.append(st)
                else:
                    tail_units.append([msgs[i]])
                    i += 1

            while len(tail_units) > 1 and cur_tokens > student_context:
                tail_units.pop(0)
                cand_msgs = head_msgs + [m for u in tail_units for m in u]
                w_tools = synthesize_tool_schemas(
                    cand_msgs,
                    session_row.get("tool_definitions") or [],
                    tool_mode=tool_mode,
                )
                cur_tokens = estimate_messages_bpe_tokens(cand_msgs, w_tools)
                if cur_tokens > student_context and cur_tokens <= int(student_context * 1.35):
                    cand_msgs, cur_tokens = _tighten_window_messages_to_budget(
                        cand_msgs, w_tools, student_context, stats=stats
                    )
                msgs = cand_msgs

            if cur_tokens > student_context:
                msgs, cur_tokens = _tighten_window_messages_to_budget(msgs, w_tools, student_context, stats=stats)

    while len(msgs) > 2 and msgs[-1].get("role") in ("user", "tool"):
        msgs.pop()
    if len(msgs) < 3 or msgs[-1].get("role") != "assistant":
        return None

    w_tools = synthesize_tool_schemas(
        msgs,
        session_row.get("tool_definitions") or [],
        tool_mode=tool_mode,
    )
    cur_tokens = estimate_messages_bpe_tokens(msgs, w_tools)
    if cur_tokens > student_context:
        msgs, cur_tokens = _tighten_window_messages_to_budget(msgs, w_tools, student_context, stats=stats)
    if cur_tokens > student_context:
        return None

    all_outcomes = dict(meta.get("tool_outcomes") or {})
    w_outcomes: Dict[str, str] = {}
    w_tool_tokens = 0
    for m in msgs[1:]:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                cid = str(tc.get("id") or "")
                if cid:
                    w_outcomes[cid] = all_outcomes.get(cid, "completed")
        elif m.get("role") == "tool":
            w_tool_tokens += estimate_text_bpe_tokens(str(m.get("content") or ""))

    new_meta = json.loads(json.dumps(meta))
    new_meta["message_count"] = len(msgs)
    new_meta["tool_call_count"] = len(w_outcomes)
    new_meta["tool_success_count"] = sum(1 for v in w_outcomes.values() if v == "completed")
    new_meta["tool_error_count"] = sum(1 for v in w_outcomes.values() if v == "error")
    new_meta["tool_outcomes"] = w_outcomes
    new_meta["total_tool_tokens"] = w_tool_tokens
    new_meta["token_estimate"] = {
        "method": "bpe_calibrated_v2",
        "payload_tokens": cur_tokens,
        "tool_tokens": w_tool_tokens,
    }
    new_rec: Dict[str, Any] = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "messages": msgs,
        "tools": w_tools,
        "metadata": new_meta,
    }
    if "message_loss_mask" in record:
        recomputed_mask = build_message_loss_mask(msgs, w_outcomes, mask_errored_turns=True)
        if recomputed_mask is None:
            return None
        new_rec["message_loss_mask"] = recomputed_mask
    if validate_record(new_rec):
        return None
    return new_rec


def split_record_into_context_windows(
    record: Dict[str, Any],
    session_row: Dict[str, Any],
    student_context: int = 32768,
    tool_mode: str = "native",
    stats: Optional[Counter] = None,
    skip_leak_check: bool = False,
) -> List[Dict[str, Any]]:
    """Split an oversized `opencode-sft/v2` record (`payload_tokens > student_context`) into
    self-contained `<= student_context` sub-trajectories aligned on user-turn boundaries
    (and safe assistant+tool step boundaries when a single turn exceeds `student_context`).
    Every emitted window ends on `role == "assistant"` and satisfies `estimate_messages_bpe_tokens <= student_context`.
    Drops truly indivisible windows that still exceed `student_context` after proportional tightening."""
    meta = record.get("metadata") or {}
    tok_meta = meta.get("token_estimate") or {}
    payload_tokens = int(tok_meta.get("payload_tokens") or 0)
    messages = record.get("messages") or []
    base_tools = record.get("tools") or []

    if tok_meta.get("method") == "bpe_calibrated_v2" and 0 < payload_tokens <= int(student_context * 0.85):
        return [record]

    exact_payload_tokens = estimate_messages_bpe_tokens(messages, base_tools)
    if exact_payload_tokens <= student_context:
        if isinstance(meta.get("token_estimate"), dict):
            meta["token_estimate"]["method"] = "bpe_calibrated_v2"
            meta["token_estimate"]["payload_tokens"] = exact_payload_tokens
        return [record]

    if len(messages) < 3 or messages[0].get("role") != "system":
        if stats is not None:
            stats["oversized_indivisible_windows_dropped"] += 1
        return []

    sys_msg = messages[0]
    sys_and_tools_tokens = estimate_messages_bpe_tokens([sys_msg], base_tools)
    avail_tokens = max(512, student_context - sys_and_tools_tokens)
    # Code/JSON averages ~2.85–3.1 chars per Qwen3 BPE token; budget conservatively in both chars and BPE tokens
    min_floor_budget = min(8000, max(1200, int(avail_tokens * 2.2)))
    window_char_budget = max(min_floor_budget, int(avail_tokens * 2.80))
    win_tok_budget = max(512, int(avail_tokens * 0.90))
    user_char_cap = max(800, int(window_char_budget * 0.50))
    step_char_budget = max(1200, int(window_char_budget * 0.84))
    step_tok_budget = max(512, int(avail_tokens * 0.84))
    max_turn_body_chars = max(1200, int(avail_tokens * 2.95))

    # 1. Group messages[1:] into atomic units: either a [user] unit or an [assistant + paired tools] step
    units: List[Tuple[str, List[Dict[str, Any]]]] = []
    idx = 1
    n = len(messages)
    while idx < n:
        m = messages[idx]
        role = m.get("role")
        if role == "user":
            units.append(("user", [m]))
            idx += 1
        elif role == "assistant":
            step = [m]
            idx += 1
            while idx < n and messages[idx].get("role") == "tool":
                step.append(messages[idx])
                idx += 1
            units.append(("step", step))
        else:
            idx += 1

    # 2. Group atomic units into user-turn episodes: (user_msg_dict, [step_1, step_2, ...])
    raw_episodes: List[Tuple[Dict[str, Any], List[List[Dict[str, Any]]]]] = []
    cur_user: Optional[Dict[str, Any]] = None
    cur_steps: List[List[Dict[str, Any]]] = []
    for kind, u_msgs in units:
        if kind == "user":
            if cur_user is not None and cur_steps:
                raw_episodes.append((cur_user, cur_steps))
                cur_steps = []
            if cur_user is not None and not cur_steps:
                # Merge consecutive user prompts before any assistant step
                merged_txt = f"{cur_user.get('content', '').strip()}\n\n{u_msgs[0].get('content', '').strip()}".strip()
                cur_user = {"role": "user", "content": merged_txt}
            else:
                cur_user = u_msgs[0]
        elif kind == "step":
            if cur_user is None:
                cur_user = {"role": "user", "content": "Continue the task."}
            cur_steps.append(u_msgs)
    if cur_user is not None and cur_steps:
        raw_episodes.append((cur_user, cur_steps))

    if not raw_episodes:
        if stats is not None:
            stats["oversized_indivisible_windows_dropped"] += 1
        return []

    # 2b. Pre-normalize oversized user prompts and parallel/single tool steps before window packing
    episodes: List[Tuple[Dict[str, Any], List[List[Dict[str, Any]]]]] = []
    for u_msg, ep_steps in raw_episodes:
        u_content = str(u_msg.get("content") or "")
        if len(u_content) > user_char_cap:
            u_msg = {**u_msg, "content": _strict_smart_truncate(u_content, user_char_cap, stats)}
        u_chars_est = _fast_msg_chars(u_msg)

        norm_steps: List[List[Dict[str, Any]]] = []
        for st in ep_steps:
            asst_msg = st[0]
            tool_msgs = list(st[1:])
            tcs = list(asst_msg.get("tool_calls") or [])
            st_cur = [asst_msg] + tool_msgs
            st_chars = _fast_msgs_chars(st_cur)
            st_toks = sum(_estimate_msg_bpe_tokens(x) for x in st_cur)

            # (a) Parallel tool calls exceeding step budget: proportionally tighten tool outputs first (floor 600)
            if (st_chars > step_char_budget or st_toks > step_tok_budget) and len(tool_msgs) >= 2 and len(tcs) >= 2:
                asst_c = _fast_msg_chars(asst_msg)
                t_overhead = sum(_fast_msg_chars({**tm, "content": ""}) for tm in tool_msgs)
                avail_t = max(0, step_char_budget - asst_c - t_overhead)
                cur_t = sum(len(str(tm.get("content") or "")) for tm in tool_msgs)
                if cur_t > 0 and avail_t < cur_t:
                    ratio = avail_t / cur_t
                    tightened_tools: List[Dict[str, Any]] = []
                    for tm in tool_msgs:
                        tc_txt = str(tm.get("content") or "")
                        tgt = max(600, int(len(tc_txt) * ratio))
                        if len(tc_txt) > tgt:
                            tightened_tools.append({**tm, "content": _strict_smart_truncate(tc_txt, tgt, stats)})
                        else:
                            tightened_tools.append(tm)
                    tool_msgs = tightened_tools
                    st_cur = [asst_msg] + tool_msgs
                    st_chars = _fast_msgs_chars(st_cur)
                    st_toks = sum(_estimate_msg_bpe_tokens(x) for x in st_cur)

            # (b) Still exceeds step budget with >=2 parallel tool calls -> split into sequential paired sub-steps
            sub_steps: List[List[Dict[str, Any]]]
            if (st_chars > step_char_budget or st_toks > step_tok_budget) and len(tcs) >= 2:
                tool_by_id = {str(tm.get("tool_call_id") or ""): tm for tm in tool_msgs}
                paired_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                for tc in tcs:
                    cid = str(tc.get("id") or "")
                    tm = tool_by_id.get(cid)
                    if tm is not None:
                        paired_items.append((tc, tm))

                if len(paired_items) >= 2:
                    asst_head_only = {k: v for k, v in asst_msg.items() if k != "tool_calls"}
                    first_base_c = _fast_msg_chars(asst_head_only) + 20
                    cont_base_c = _fast_msg_chars({"role": "assistant", "content": ""}) + 20
                    first_base_t = _estimate_msg_bpe_tokens(asst_head_only)
                    cont_base_t = 14

                    batches: List[List[Tuple[Dict[str, Any], Dict[str, Any]]]] = []
                    cur_batch: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                    cur_b_chars = first_base_c
                    cur_b_toks = first_base_t
                    for tc, tm in paired_items:
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name") or "")
                        fn_args = str(fn.get("arguments") or "")
                        pair_c = (
                            48
                            + len(str(tc.get("id") or ""))
                            + len(fn_name)
                            + len(fn_args)
                            + _fast_msg_chars(tm)
                        )
                        pair_t = (
                            18
                            + estimate_text_bpe_tokens(fn_name)
                            + estimate_text_bpe_tokens(fn_args)
                            + _estimate_msg_bpe_tokens(tm)
                        )
                        if cur_batch and (cur_b_chars + pair_c > step_char_budget or cur_b_toks + pair_t > step_tok_budget):
                            batches.append(cur_batch)
                            cur_batch = [(tc, tm)]
                            cur_b_chars = cont_base_c + pair_c
                            cur_b_toks = cont_base_t + pair_t
                        else:
                            cur_batch.append((tc, tm))
                            cur_b_chars += pair_c
                            cur_b_toks += pair_t
                    if cur_batch:
                        batches.append(cur_batch)

                    sub_steps = []
                    for b_idx, batch in enumerate(batches):
                        b_tcs = [tc for tc, _ in batch]
                        b_tools = [tm for _, tm in batch]
                        if b_idx == 0:
                            sub_asst = {**asst_msg, "tool_calls": b_tcs}
                        else:
                            sub_asst = {"role": "assistant", "content": "", "tool_calls": b_tcs}
                        sub_steps.append([sub_asst] + b_tools)
                    if len(sub_steps) > 1 and stats is not None:
                        stats["parallel_steps_split"] += 1
                else:
                    sub_steps = [st_cur]
            else:
                sub_steps = [st_cur]

            # (c) Single-call step tightening (k == 1) so sys + tools + u + step fits budget
            for sub_st in sub_steps:
                if len(sub_st) == 2 and sub_st[1].get("role") == "tool":
                    sub_c = _fast_msgs_chars(sub_st)
                    sub_t = sum(_estimate_msg_bpe_tokens(x) for x in sub_st)
                    if u_chars_est + sub_c > max_turn_body_chars or sub_c > step_char_budget or sub_t > step_tok_budget:
                        allowed_step = min(step_char_budget, max(1200, max_turn_body_chars - u_chars_est))
                        asst_c = _fast_msg_chars(sub_st[0])
                        tm_over = _fast_msg_chars({**sub_st[1], "content": ""})
                        avail_c = max(400, allowed_step - asst_c - tm_over)
                        tc_txt = str(sub_st[1].get("content") or "")
                        if len(tc_txt) > avail_c:
                            sub_st = [sub_st[0], {**sub_st[1], "content": _strict_smart_truncate(tc_txt, avail_c, stats)}]
                norm_steps.append(sub_st)

        episodes.append((u_msg, norm_steps))

    def _build_handoff_prefix(
        prior_goals: Sequence[str],
        touched_files: Sequence[str],
        last_summary: str,
        is_intra_turn: bool,
        last_tool_result: str = "",
    ) -> str:
        header = "[Continuation Context]" if is_intra_turn else "[Prior Session Context]"
        lines = [header]
        if prior_goals and not is_intra_turn:
            goals_preview = " -> ".join(prior_goals[-3:])
            lines.append(f"- Completed earlier turn(s): {goals_preview}")
        if touched_files:
            files_preview = ", ".join(touched_files[-24:])
            lines.append(f"- Workspace files created/updated so far: {files_preview}")
        if last_summary:
            lines.append(f"- Latest status: {last_summary}")
        if last_tool_result:
            lines.append(f"- Latest tool result: {last_tool_result}")
        return "\n".join(lines)

    def _trim_window_tail(win_msgs: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
        """Pop trailing `tool` (or `user`) messages so every window ends on `role == 'assistant'`,
        returning `(trimmed_messages, compact_summary_of_popped_tool_results)`."""
        trimmed = list(win_msgs)
        popped_tools: List[Dict[str, Any]] = []
        while len(trimmed) > 1 and trimmed[-1].get("role") in ("user", "tool"):
            m_pop = trimmed.pop()
            if m_pop.get("role") == "tool":
                popped_tools.append(m_pop)
        popped_tools.reverse()
        return trimmed, _summarize_tool_observations(popped_tools, max_chars=600)

    raw_windows: List[List[Dict[str, Any]]] = []
    cur_win: List[Dict[str, Any]] = []
    cur_chars = 0
    cur_toks = 0

    prior_goals: List[str] = []
    touched_files: List[str] = []
    last_summary = ""
    last_popped_tool_result = ""

    def _record_step_history(step_msgs: Sequence[Dict[str, Any]]) -> None:
        nonlocal last_summary
        for fp in _extract_touched_files_from_step(step_msgs):
            if fp not in touched_files:
                touched_files.append(fp)
        asst_txt = _strip_think_for_summary(str(step_msgs[0].get("content") or ""))
        if asst_txt:
            last_summary = asst_txt

    for ep_idx, (u_msg, ep_steps) in enumerate(episodes):
        orig_u_text = str(u_msg.get("content") or "").strip()
        goal_one_line = _WS_COLLAPSE_RE.sub(" ", orig_u_text)[:130]
        ep_flat = [u_msg] + [m for st in ep_steps for m in st]
        ep_chars = _fast_msgs_chars(ep_flat)
        ep_toks = sum(_estimate_msg_bpe_tokens(m) for m in ep_flat)

        # Does the whole episode fit into the active window?
        if cur_win and (cur_chars + ep_chars <= window_char_budget and cur_toks + ep_toks <= win_tok_budget):
            cur_win.extend(ep_flat)
            cur_chars += ep_chars
            cur_toks += ep_toks
            for st in ep_steps:
                _record_step_history(st)
            prior_goals.append(goal_one_line)
            continue

        # Flush active window before starting a new one
        if cur_win:
            trimmed_win, popped_summary = _trim_window_tail(cur_win)
            raw_windows.append(trimmed_win)
            last_popped_tool_result = popped_summary
            cur_win = []
            cur_chars = 0
            cur_toks = 0

        # Prepend prior-turn context handoff if this is episode >= 1
        if ep_idx > 0 and (prior_goals or touched_files or last_summary or last_popped_tool_result):
            handoff = _build_handoff_prefix(
                prior_goals,
                touched_files,
                last_summary,
                is_intra_turn=False,
                last_tool_result=last_popped_tool_result,
            )
            ep_user_for_win = {"role": "user", "content": f"{handoff}\n\n{orig_u_text}"}
            last_popped_tool_result = ""
        else:
            ep_user_for_win = u_msg

        u_chars = _fast_msg_chars(ep_user_for_win)
        u_toks = _estimate_msg_bpe_tokens(ep_user_for_win)
        steps_chars = sum(_fast_msgs_chars(st) for st in ep_steps)
        steps_toks = sum(_estimate_msg_bpe_tokens(m) for st in ep_steps for m in st)

        # Whole episode fits in its own fresh window!
        if u_chars + steps_chars <= window_char_budget and u_toks + steps_toks <= win_tok_budget:
            cur_win = [ep_user_for_win] + [m for st in ep_steps for m in st]
            cur_chars = u_chars + steps_chars
            cur_toks = u_toks + steps_toks
            for st in ep_steps:
                _record_step_history(st)
            prior_goals.append(goal_one_line)
            continue

        # Oversized single-step episode cannot be split further at step boundary; emit as its own window
        # so Step 3 applies exact proportional tightening or drops it if truly indivisible.
        if len(ep_steps) <= 1:
            trimmed_win, popped_summary = _trim_window_tail([ep_user_for_win] + [m for st in ep_steps for m in st])
            raw_windows.append(trimmed_win)
            last_popped_tool_result = popped_summary
            for st in ep_steps:
                _record_step_history(st)
            prior_goals.append(goal_one_line)
            continue

        # Single mammoth episode exceeds window budget -> split cleanly across step checkpoints!
        step_chunks: List[List[List[Dict[str, Any]]]] = []
        active_chunk: List[List[Dict[str, Any]]] = []
        active_c_chars = u_chars
        active_c_toks = u_toks
        cont_overhead = 1800
        cont_tok_overhead = 650
        for st in ep_steps:
            st_c = _fast_msgs_chars(st)
            st_t = sum(_estimate_msg_bpe_tokens(m) for m in st)
            if active_chunk and (active_c_chars + st_c > window_char_budget or active_c_toks + st_t > win_tok_budget):
                step_chunks.append(active_chunk)
                active_chunk = [st]
                active_c_chars = cont_overhead + st_c
                active_c_toks = cont_tok_overhead + st_t
            else:
                active_chunk.append(st)
                active_c_chars += st_c
                active_c_toks += st_t
        if active_chunk:
            step_chunks.append(active_chunk)

        # Rebalance a tiny 1-step tail chunk if previous chunk has >= 4 steps and tail still fits budget
        if len(step_chunks) >= 2 and len(step_chunks[-1]) == 1 and len(step_chunks[-2]) >= 4:
            cand_moved = step_chunks[-2][-1]
            cand_chars = cont_overhead + _fast_msgs_chars(cand_moved) + _fast_msgs_chars(step_chunks[-1][0])
            cand_toks = (
                cont_tok_overhead
                + sum(_estimate_msg_bpe_tokens(m) for m in cand_moved)
                + sum(_estimate_msg_bpe_tokens(m) for m in step_chunks[-1][0])
            )
            if cand_chars <= window_char_budget and cand_toks <= win_tok_budget:
                step_chunks[-1].insert(0, step_chunks[-2].pop())

        capped_goal = orig_u_text if len(orig_u_text) <= 1800 else (orig_u_text[:1800] + "\n...[truncated]...")
        for c_idx, chunk in enumerate(step_chunks):
            if c_idx == 0:
                c_user = ep_user_for_win
            else:
                handoff = _build_handoff_prefix(
                    prior_goals,
                    touched_files,
                    last_summary,
                    is_intra_turn=True,
                    last_tool_result=last_popped_tool_result,
                )
                c_user = {
                    "role": "user",
                    "content": (
                        f"{handoff}\n\n"
                        f"Continue completing the active task from the current workspace state:\n{capped_goal}"
                    ),
                }
                last_popped_tool_result = ""
            win_msgs = [c_user] + [m for st in chunk for m in st]
            trimmed_win, popped_summary = _trim_window_tail(win_msgs)
            raw_windows.append(trimmed_win)
            last_popped_tool_result = popped_summary
            for st in chunk:
                _record_step_history(st)
        prior_goals.append(goal_one_line)

    if cur_win:
        trimmed_win, _ = _trim_window_tail(cur_win)
        raw_windows.append(trimmed_win)

    if not raw_windows:
        if stats is not None:
            stats["oversized_indivisible_windows_dropped"] += 1
        return []

    # 3. Materialize, strictly budget-enforce, & validate each sub-trajectory window
    base_conv_id = str(meta.get("conversation_id") or "")
    all_outcomes = dict(meta.get("tool_outcomes") or {})
    built_windows: List[Dict[str, Any]] = []
    was_multi_window = len(raw_windows) > 1

    for w_idx, body_msgs in enumerate(raw_windows):
        full_msgs = [dict(sys_msg)] + list(body_msgs)
        while len(full_msgs) > 2 and full_msgs[-1].get("role") in ("user", "tool"):
            full_msgs.pop()
        if len(full_msgs) < 3 or full_msgs[-1].get("role") != "assistant":
            continue
        w_tools = synthesize_tool_schemas(
            full_msgs,
            session_row.get("tool_definitions") or [],
            tool_mode=tool_mode,
        )
        full_msgs, w_payload_tokens = _tighten_window_messages_to_budget(
            full_msgs,
            w_tools,
            student_context,
            stats=stats,
        )
        if w_payload_tokens > student_context:
            if stats is not None:
                stats["oversized_indivisible_windows_dropped"] += 1
            continue

        w_outcomes: Dict[str, str] = {}
        w_tool_tokens = 0
        for m in full_msgs[1:]:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    cid = str(tc.get("id") or "")
                    if cid:
                        w_outcomes[cid] = all_outcomes.get(cid, "completed")
            elif m.get("role") == "tool":
                w_tool_tokens += estimate_text_bpe_tokens(str(m.get("content") or ""))

        w_meta = json.loads(json.dumps(meta))
        if was_multi_window:
            w_meta["parent_conversation_id"] = base_conv_id
            w_meta["conversation_id"] = f"{base_conv_id}:w{w_idx + 1}"
            w_meta["window_index"] = w_idx + 1
            w_meta["window_count"] = len(raw_windows)
        w_meta["message_count"] = len(full_msgs)
        w_meta["tool_call_count"] = len(w_outcomes)
        w_meta["tool_success_count"] = sum(1 for v in w_outcomes.values() if v == "completed")
        w_meta["tool_error_count"] = sum(1 for v in w_outcomes.values() if v == "error")
        w_meta["tool_outcomes"] = w_outcomes
        w_meta["total_tool_tokens"] = w_tool_tokens
        w_meta["token_estimate"] = {
            "method": "bpe_calibrated_v2",
            "payload_tokens": w_payload_tokens,
            "tool_tokens": w_tool_tokens,
        }
        w_rec: Dict[str, Any] = {
            "schema_version": PORTABLE_SCHEMA_VERSION,
            "messages": full_msgs,
            "tools": w_tools,
            "metadata": w_meta,
        }
        if "message_loss_mask" in record:
            w_mask = build_message_loss_mask(full_msgs, w_outcomes, mask_errored_turns=True)
            if w_mask is None:
                continue
            w_rec["message_loss_mask"] = w_mask
        if not validate_record(w_rec):
            if skip_leak_check or not verify_zero_leaks(json.dumps(w_rec, ensure_ascii=False)):
                built_windows.append(w_rec)

    if not built_windows:
        return []

    if was_multi_window:
        total_w = len(built_windows)
        for idx_w, wr in enumerate(built_windows):
            wm = wr["metadata"]
            wm["parent_conversation_id"] = base_conv_id
            wm["conversation_id"] = f"{base_conv_id}:w{idx_w + 1}"
            wm["window_index"] = idx_w + 1
            wm["window_count"] = total_w
        if total_w > 1 and stats is not None:
            stats["oversized_sessions_split"] += 1
            stats["context_windows_emitted"] += total_w

    return built_windows


def validate_record(record: Dict[str, Any]) -> List[str]:
    """Validate OpenAI tool-call pairing, JSON arguments, assistant-ending contract, and 100% tool-schema coverage."""
    errors: List[str] = []
    if record.get("schema_version") != PORTABLE_SCHEMA_VERSION:
        errors.append("bad_schema_version")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return ["too_few_messages"]
    if messages[-1].get("role") != "assistant":
        errors.append("must_end_on_assistant")

    defined_tools = {
        ((t.get("function") or {}).get("name"))
        for t in (record.get("tools") or [])
        if isinstance(t, dict) and t.get("type") == "function"
    }

    last_idx = len(messages) - 1
    pending: List[str] = []
    final_call_ids: set = set()
    seen_calls = set()
    for idx, m in enumerate(messages):
        role = m.get("role")
        if role != "tool" and pending:
            errors.append(f"unclosed_tool_calls_before_msg_{idx}")
            pending.clear()
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                cid = tc.get("id")
                fn = tc.get("function") or {}
                name = fn.get("name")
                args = fn.get("arguments")
                if not cid or cid in seen_calls:
                    errors.append(f"bad_or_dup_call_id:{cid}")
                seen_calls.add(cid)
                pending.append(cid)
                if idx == last_idx:
                    final_call_ids.add(cid)
                if name not in defined_tools:
                    errors.append(f"missing_tool_schema:{name}")
                if isinstance(args, dict):
                    pass
                else:
                    try:
                        parsed = json.loads(args)
                        if not isinstance(parsed, dict):
                            errors.append(f"non_object_tool_args:{cid}")
                    except Exception:
                        errors.append(f"invalid_json_tool_args:{cid}")
        elif role == "tool":
            cid = m.get("tool_call_id")
            if not pending or pending[0] != cid:
                errors.append(f"out_of_order_or_orphan_tool_result:{cid}")
            else:
                pending.pop(0)

    if pending:
        if not (messages[-1].get("role") == "assistant" and all(cid in final_call_ids for cid in pending)):
            errors.append("dangling_tool_calls_at_end")

    if "message_loss_mask" in record:
        mlm = record.get("message_loss_mask")
        if not isinstance(mlm, list) or len(mlm) != len(messages):
            errors.append("message_loss_mask_length_mismatch")
        else:
            for m_idx, (msg, mv) in enumerate(zip(messages, mlm)):
                if mv not in (0, 1) or isinstance(mv, bool):
                    errors.append(f"bad_loss_mask_value:{m_idx}")
                    break
                if mv == 1 and msg.get("role") != "assistant":
                    errors.append(f"loss_mask_non_assistant:{m_idx}")
                    break
            if sum(1 for mv in mlm if mv == 1) == 0:
                errors.append("loss_mask_all_zeros")
    return errors


SUPPORTED_DATASET_FORMATS = (
    "sft",
    "preference",
    "grpo",
    "online_rl",
    "kto",
    "verl",
    "llama_factory",
    "prm",
    "nemo_steerlm",
    *NEMO_DATASET_FORMATS,
)

VERIFICATION_CMD_RE = re.compile(
    r"(?i)\b(?:pytest|python3?\s+-m\s+unittest|playwright\s+test|dotnet\s+(?:test|build)|"
    r"cargo\s+(?:test|check|clippy)|"
    r"(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|check|typecheck|lint)|"
    r"vitest|jest|go\s+test|ruff\s+check|mypy|tsc\b|swift\s+test|xcodebuild\b.*\btest|"
    r"make\s+test|\./gradlew\s+test|mvn\s+test)\b"
)


def _extract_verification_commands(
    messages: Sequence[Dict[str, Any]],
    outcomes: Dict[str, str],
) -> List[str]:
    """Extract real test/build/lint commands that executed cleanly during the trajectory."""
    shell_names = {"bash", "exec_command", "exec", "shell", "shell_command", "run_command", "execute_command", "terminal"}
    cmds: List[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            cid = str(tc.get("id") or "")
            if outcomes.get(cid) == "error":
                continue
            fn = tc.get("function") or {}
            if str(fn.get("name") or "").lower() not in shell_names:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if not isinstance(args, dict):
                continue
            raw_cmd = args.get("command") or args.get("cmd") or args.get("CommandLine") or args.get("input") or ""
            if isinstance(raw_cmd, list):
                raw_cmd = " ".join(str(x) for x in raw_cmd)
            cmd_str = str(raw_cmd).strip()
            if cmd_str and VERIFICATION_CMD_RE.search(cmd_str) and cmd_str not in cmds:
                cmds.append(cmd_str[:240])
            if len(cmds) >= 8:
                return cmds
    return cmds


def _render_assistant_step(msg: Dict[str, Any]) -> str:
    """Serialize an assistant turn (content + any tool_calls) into a deterministic completion string
    for string-based preference trainers (`DPODataset`, `ORPODataset`, `JudgeDataset`, TRL `DPOTrainer`)."""
    parts: List[str] = []
    rc = str(msg.get("reasoning_content") or "").strip()
    if rc:
        parts.append(f"<think>\n{rc}\n</think>")
    content = str(msg.get("content") or "").strip()
    if content:
        parts.append(content)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        try:
            args_obj = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args_obj = fn.get("arguments") or {}
        call_json = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{call_json}\n</tool_call>")
    return "\n".join(parts).strip()


def _extract_primary_user_prompt(messages: Sequence[Dict[str, Any]], max_chars: int = 12000) -> str:
    """Extract the initial substantive user request from a normalized message list."""
    for m in messages:
        if m.get("role") == "user":
            txt = str(m.get("content") or "").strip()
            if len(txt) >= 8:
                return txt[:max_chars]
    return ""


def _extract_final_reference_answer(messages: Sequence[Dict[str, Any]], max_chars: int = 12000) -> str:
    """Extract the final clean assistant resolution (stripping <think> blocks for verifiable GRPO answer matching)."""
    for m in reversed(messages):
        if m.get("role") != "assistant":
            continue
        raw = str(m.get("content") or "").strip()
        cleaned = THINK_BLOCK_RE.sub("", raw).strip()
        if cleaned:
            return cleaned[:max_chars]
        rendered = THINK_BLOCK_RE.sub("", _render_assistant_step(m)).strip()
        if rendered:
            return rendered[:max_chars]
    return ""


def build_grpo_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build a verifiable RL prompt+answer record compatible with `mlx-lm-lora` (`grpo`, `gspo`, `dr_grpo`, `dapo`, `klpo`)
    and NVIDIA TRL `GRPOTrainer`."""
    msgs = sft_rec.get("messages") or []
    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    prompt_str = _extract_primary_user_prompt(msgs)
    answer_str = _extract_final_reference_answer(msgs)
    if len(prompt_str) < 10 or len(answer_str) < 4:
        return None, ["missing_prompt_or_reference_answer"]

    task_type = str(session_row.get("task_type") or (session_row.get("judge") or {}).get("task_type") or "coding")
    meta = dict(sft_rec.get("metadata") or {})
    payload_tokens = 16 + 42 + estimate_text_bpe_tokens(sys_str) + estimate_text_bpe_tokens(prompt_str) + estimate_text_bpe_tokens(answer_str)
    meta["dataset_format"] = "grpo"
    meta["token_estimate"] = {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}

    agent = str(meta.get("agent") or "agent")
    out = {
        "system": sys_str,
        "prompt": prompt_str,
        "answer": answer_str,
        "type": task_type,
        "datasource": f"agent_trace_collector/{agent}",
        "tools": sft_rec.get("tools") or [],
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def build_online_rl_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build an online rollout prompt record compatible with `mlx-lm-lora` (`online_dpo`, `xpo`, `rlhf_reinforce`, `ppo`)
    and NVIDIA TRL (`OnlineDPOTrainer`, `XPOTrainer`, `PPOTrainer`)."""
    msgs = sft_rec.get("messages") or []
    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    prompt_str = _extract_primary_user_prompt(msgs)
    if len(prompt_str) < 10:
        return None, ["missing_online_rl_prompt"]

    meta = dict(sft_rec.get("metadata") or {})
    payload_tokens = 16 + 28 + estimate_text_bpe_tokens(sys_str) + estimate_text_bpe_tokens(prompt_str)
    meta["dataset_format"] = "online_rl"
    meta["task_type"] = str(session_row.get("task_type") or "coding")
    meta["token_estimate"] = {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}

    agent = str(meta.get("agent") or "agent")
    out = {
        "prompt": [
            {"role": "system", "content": sys_str},
            {"role": "user", "content": prompt_str},
        ],
        "datasource": f"agent_trace_collector/{agent}",
        "tools": sft_rec.get("tools") or [],
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def extract_preference_pairs(
    sft_records_with_rows: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    negative_rows: Sequence[Dict[str, Any]] = (),
    reasoning_mode: str = "inline",
    student_context: int = 32768,
    system_prompt: Optional[str] = None,
    tool_mode: str = "native",
    stats: Optional[Counter] = None,
    trust_pre_scrubbed: bool = False,
    strip_harness_scaffolding: bool = False,
    skip_leak_check: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mine authentic `(system, prompt, chosen, rejected, preference_score)` pairs from archived traces without
    fabricating synthetic text. Compatible with `mlx-lm-lora` (`dpo`, `cpo`, `orpo`, `dsla`, `train_judge`) and TRL (`DPOTrainer`, `ORPOTrainer`, `CPOTrainer`).

    Sources:
    1. In-trajectory self-correction (`error_recovery`): an assistant step whose tool call failed (`error` outcome or
       explicit failure output) paired against the subsequent successful recovery step on the same user task.
    2. Retried prompt contrast (`retried_prompt_contrast`): a high-score (>=4★) session paired against a low-score (<=2★)
       failed attempt on the same normalized initial user prompt."""
    stats = stats if stats is not None else Counter()
    pairs: List[Dict[str, Any]] = []
    rejected_log: List[Dict[str, Any]] = []
    seen_pair_hashes: set = set()
    context_char_cap = max(4000, min(24000, int(student_context * 0.5)))

    # 1. Mine in-trajectory error -> recovery self-correction pairs
    for sft_rec, row in sft_records_with_rows:
        msgs = sft_rec.get("messages") or []
        meta_base = sft_rec.get("metadata") or {}
        outcomes = meta_base.get("tool_outcomes") or {}
        sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE

        # Map tool_call_id -> tool content for error inspection
        tool_content_by_id = {
            str(m.get("tool_call_id")): str(m.get("content") or "")
            for m in msgs
            if m.get("role") == "tool" and m.get("tool_call_id")
        }

        assistant_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        for pos, a_idx in enumerate(assistant_indices):
            bad_msg = msgs[a_idx]
            tcs = bad_msg.get("tool_calls") or []
            if not tcs:
                continue

            # Did any tool call in this assistant step fail?
            step_failed = any(
                _is_tool_call_failed(
                    str(((tc.get("function") or {}).get("name")) or ""),
                    str(tc.get("id") or ""),
                    outcomes,
                    tool_content_by_id.get(str(tc.get("id") or ""), ""),
                )
                for tc in tcs
            )
            if not step_failed:
                continue

            # Find the next assistant step in the SAME user turn segment (before any new user turn) that succeeded
            good_msg: Optional[Dict[str, Any]] = None
            for next_a_idx in assistant_indices[pos + 1 : pos + 5]:
                # Stop if the user intervened with a brand-new unrelated request
                intervening_users = [
                    m for m in msgs[a_idx + 1 : next_a_idx] if m.get("role") == "user"
                ]
                if intervening_users:
                    break
                cand = msgs[next_a_idx]
                cand_tcs = cand.get("tool_calls") or []
                if cand_tcs:
                    cand_failed = any(
                        _is_tool_call_failed(
                            str(((tc.get("function") or {}).get("name")) or ""),
                            str(tc.get("id") or ""),
                            outcomes,
                            tool_content_by_id.get(str(tc.get("id") or ""), ""),
                        )
                        for tc in cand_tcs
                    )
                    if not cand_failed:
                        good_msg = cand
                        break
                elif len(str(cand.get("content") or "").strip()) >= 40:
                    good_msg = cand
                    break

            if good_msg is None:
                continue

            rejected_str = _render_assistant_step(bad_msg)
            chosen_str = _render_assistant_step(good_msg)
            if not rejected_str or not chosen_str or rejected_str == chosen_str:
                continue

            # Build conditioning prompt up to `a_idx` (user request + brief recent observations)
            ctx_chunks: List[str] = []
            first_user = _extract_primary_user_prompt(msgs[:a_idx], max_chars=context_char_cap // 2)
            if not first_user:
                continue
            ctx_chunks.append(first_user)
            recent_obs: List[str] = []
            for prev_m in msgs[max(1, a_idx - 4) : a_idx]:
                r_role = prev_m.get("role")
                if r_role == "tool":
                    obs = str(prev_m.get("content") or "").strip()[:1200]
                    if obs:
                        recent_obs.append(f"[Observation]\n{obs}")
                elif r_role == "user" and str(prev_m.get("content") or "").strip() != first_user:
                    recent_obs.append(str(prev_m.get("content") or "").strip()[:1200])
            if recent_obs:
                ctx_chunks.append("\n\n".join(recent_obs))
            prompt_str = "\n\n".join(ctx_chunks)[:context_char_cap]

            sig = hashlib.sha1(f"{prompt_str[:400]}|{chosen_str[:300]}|{rejected_str[:300]}".encode("utf-8")).hexdigest()
            if sig in seen_pair_hashes:
                continue
            seen_pair_hashes.add(sig)

            q_score = int(((meta_base.get("labels") or {}).get("quality_score")) or 4)
            pref_score = round(0.95 if meta_base.get("has_verification") else min(0.9, 0.55 + 0.08 * q_score), 2)
            payload_tokens = (
                16 + 56
                + estimate_text_bpe_tokens(sys_str)
                + estimate_text_bpe_tokens(prompt_str)
                + estimate_text_bpe_tokens(chosen_str)
                + estimate_text_bpe_tokens(rejected_str)
            )
            pair_rec = {
                "system": sys_str,
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "preference_score": pref_score,
                "metadata": {
                    "conversation_id": meta_base.get("conversation_id"),
                    "dataset_format": "preference",
                    "pair_source": "error_recovery",
                    "agent": meta_base.get("agent"),
                    "project": meta_base.get("project"),
                    "model": meta_base.get("model"),
                    "has_verification": meta_base.get("has_verification"),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": meta_base.get("labels") or {},
                },
            }
            if not skip_leak_check:
                leaks = verify_zero_leaks(json.dumps(pair_rec, ensure_ascii=False))
                if leaks:
                    rejected_log.append({"id": row.get("id"), "errors": [f"privacy_leak:{lk}" for lk in leaks]})
                    continue
            stats["preference_error_recovery_pairs"] += 1
            pairs.append(pair_rec)

        # 1b. Mine explicit user-correction preference pairs (`user_correction`):
        #     pair the rejected assistant turn right before a user correction against the subsequent recovery turn.
        row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        judge_obj = row.get("judge") if isinstance(row.get("judge"), dict) else {}
        corr_turns = (
            ((judge_obj.get("_signals_detail") or {}).get("corrected_turns") if isinstance(judge_obj.get("_signals_detail"), dict) else None)
            or row_meta.get("corrected_turns")
            or ()
        )
        # Fallback: compute directly on `msgs` when stored row predates Phase 3 signal extraction
        if not corr_turns:
            try:
                from .curation import detect_user_corrections as _detect_uc

                corr_turns = _detect_uc(msgs)
            except Exception:
                corr_turns = ()
        for ct in corr_turns or ():
            if not isinstance(ct, dict):
                continue
            rej_i = ct.get("rejected_assistant_idx")
            rec_i = ct.get("recovery_assistant_idx")
            if not (
                isinstance(rej_i, int)
                and isinstance(rec_i, int)
                and 0 < rej_i < len(msgs)
                and 0 < rec_i < len(msgs)
                and msgs[rej_i].get("role") == "assistant"
                and msgs[rec_i].get("role") == "assistant"
            ):
                continue
            rejected_str = _render_assistant_step(msgs[rej_i])
            chosen_str = _render_assistant_step(msgs[rec_i])
            if not rejected_str or not chosen_str or rejected_str == chosen_str:
                continue
            first_user = _extract_primary_user_prompt(msgs[:rej_i], max_chars=context_char_cap // 2)
            if not first_user:
                continue
            prompt_str = first_user[:context_char_cap]
            sig = hashlib.sha1(f"uc|{prompt_str[:400]}|{chosen_str[:300]}|{rejected_str[:300]}".encode("utf-8")).hexdigest()
            if sig in seen_pair_hashes:
                continue
            seen_pair_hashes.add(sig)
            payload_tokens = (
                16 + 56
                + estimate_text_bpe_tokens(sys_str)
                + estimate_text_bpe_tokens(prompt_str)
                + estimate_text_bpe_tokens(chosen_str)
                + estimate_text_bpe_tokens(rejected_str)
            )
            uc_pair = {
                "system": sys_str,
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "preference_score": 0.92,
                "metadata": {
                    "conversation_id": meta_base.get("conversation_id"),
                    "dataset_format": "preference",
                    "pair_source": "user_correction",
                    "agent": meta_base.get("agent"),
                    "project": meta_base.get("project"),
                    "model": meta_base.get("model"),
                    "has_verification": meta_base.get("has_verification"),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": meta_base.get("labels") or {},
                },
            }
            if not skip_leak_check:
                leaks = verify_zero_leaks(json.dumps(uc_pair, ensure_ascii=False))
                if leaks:
                    rejected_log.append({"id": row.get("id"), "errors": [f"privacy_leak:{lk}" for lk in leaks]})
                    continue
            stats["preference_user_correction_pairs"] += 1
            pairs.append(uc_pair)

    # 2. Mine cross-session retried-prompt contrast pairs (high-score >=4★ vs low-score <=2★ on same user prompt)
    if negative_rows:
        high_by_prompt: Dict[str, Tuple[Dict[str, Any], str, str, int]] = {}
        for sft_rec, _row in sft_records_with_rows:
            msgs = sft_rec.get("messages") or []
            q_score = int((((sft_rec.get("metadata") or {}).get("labels") or {}).get("quality_score")) or 0)
            if q_score < 4:
                continue
            uprompt = _extract_primary_user_prompt(msgs)
            norm_key = _WS_COLLAPSE_RE.sub(" ", uprompt.lower()).strip()[:240]
            if len(norm_key) < 20:
                continue
            # Render the first assistant response (or final answer if single-turn)
            first_asst = next((m for m in msgs if m.get("role") == "assistant"), None)
            if not first_asst:
                continue
            c_str = _render_assistant_step(first_asst)
            sys_s = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
            if c_str and (norm_key not in high_by_prompt or q_score > high_by_prompt[norm_key][3]):
                high_by_prompt[norm_key] = (sft_rec, sys_s, c_str, q_score)

        for neg_row in negative_rows:
            neg_score = int(neg_row.get("effective_score") or neg_row.get("heuristic_score") or 3)
            if neg_score > 2:
                continue
            neg_sft, _errs = prepare_portable_record(
                neg_row,
                reasoning_mode=reasoning_mode,
                student_context=student_context,
                system_prompt=system_prompt,
                tool_mode=tool_mode,
                trust_pre_scrubbed=trust_pre_scrubbed,
                strip_harness_scaffolding=strip_harness_scaffolding,
            )
            if not neg_sft:
                continue
            n_msgs = neg_sft.get("messages") or []
            n_prompt = _extract_primary_user_prompt(n_msgs)
            norm_key = _WS_COLLAPSE_RE.sub(" ", n_prompt.lower()).strip()[:240]
            if norm_key not in high_by_prompt:
                continue
            pos_rec, sys_s, chosen_s, pos_score = high_by_prompt[norm_key]
            neg_asst = next((m for m in n_msgs if m.get("role") == "assistant"), None)
            if not neg_asst:
                continue
            rej_s = _render_assistant_step(neg_asst)
            if not rej_s or rej_s == chosen_s:
                continue
            sig = hashlib.sha1(f"{norm_key}|{chosen_s[:300]}|{rej_s[:300]}".encode("utf-8")).hexdigest()
            if sig in seen_pair_hashes:
                continue
            seen_pair_hashes.add(sig)
            p_meta = pos_rec.get("metadata") or {}
            pref_score = round(min(1.0, max(0.5, (pos_score - neg_score) / 4.0)), 2)
            payload_tokens = (
                16 + 56
                + estimate_text_bpe_tokens(sys_s)
                + estimate_text_bpe_tokens(n_prompt)
                + estimate_text_bpe_tokens(chosen_s)
                + estimate_text_bpe_tokens(rej_s)
            )
            pair_rec = {
                "system": sys_s,
                "prompt": n_prompt,
                "chosen": chosen_s,
                "rejected": rej_s,
                "preference_score": pref_score,
                "metadata": {
                    "conversation_id": p_meta.get("conversation_id"),
                    "dataset_format": "preference",
                    "pair_source": "retried_prompt_contrast",
                    "agent": p_meta.get("agent"),
                    "project": p_meta.get("project"),
                    "model": p_meta.get("model"),
                    "has_verification": p_meta.get("has_verification"),
                    "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0},
                    "labels": p_meta.get("labels") or {},
                },
            }
            if skip_leak_check or not verify_zero_leaks(json.dumps(pair_rec, ensure_ascii=False)):
                stats["preference_retried_prompt_pairs"] += 1
                pairs.append(pair_rec)

    return pairs, rejected_log


def extract_kto_records(
    sft_records_with_rows: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    negative_rows: Sequence[Dict[str, Any]] = (),
    reasoning_mode: str = "inline",
    student_context: int = 32768,
    system_prompt: Optional[str] = None,
    tool_mode: str = "native",
    stats: Optional[Counter] = None,
    trust_pre_scrubbed: bool = False,
    strip_harness_scaffolding: bool = False,
    skip_leak_check: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build unpaired binary-feedback records (`{prompt, completion, label}`) for NVIDIA TRL `KTOTrainer`,
    Unsloth KTO, and LLaMA-Factory KTO — allowing 100% of high-score (`label: true`) AND low-score/errored
    (`label: false`) trajectories to be leveraged without requiring paired prompts."""
    stats = stats if stats is not None else Counter()
    out: List[Dict[str, Any]] = []
    rejected_log: List[Dict[str, Any]] = []
    seen_sigs: set = set()
    context_char_cap = max(4000, min(24000, int(student_context * 0.5)))

    def _emit(sys_s: str, user_s: str, comp_s: str, label: bool, meta_base: Dict[str, Any], source_tag: str, row_id: Any) -> None:
        if len(user_s) < 8 or len(comp_s) < 4:
            return
        sig = hashlib.sha1(f"{label}|{user_s[:300]}|{comp_s[:300]}".encode("utf-8")).hexdigest()
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        ptoks = (
            16 + 42
            + estimate_text_bpe_tokens(sys_s)
            + estimate_text_bpe_tokens(user_s[:context_char_cap])
            + estimate_text_bpe_tokens(comp_s[:context_char_cap])
        )
        rec = {
            "prompt": [
                {"role": "system", "content": sys_s},
                {"role": "user", "content": user_s[:context_char_cap]},
            ],
            "completion": [
                {"role": "assistant", "content": comp_s[:context_char_cap]},
            ],
            "label": bool(label),
            "metadata": {
                "conversation_id": meta_base.get("conversation_id"),
                "dataset_format": "kto",
                "kto_source": source_tag,
                "agent": meta_base.get("agent") or "unknown",
                "project": meta_base.get("project") or "",
                "model": meta_base.get("model") or "unknown",
                "has_verification": bool(meta_base.get("has_verification")),
                "token_estimate": {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0},
                "labels": meta_base.get("labels") or {},
            },
        }
        if not skip_leak_check:
            leaks = verify_zero_leaks(json.dumps(rec, ensure_ascii=False))
            if leaks:
                rejected_log.append({"id": row_id, "errors": [f"privacy_leak:{lk}" for lk in leaks]})
                return
        stats["kto_positive" if label else "kto_negative"] += 1
        out.append(rec)

    # 1. Positive sessions (and any in-trajectory failed steps as bonus hard negatives!)
    for sft_rec, row in sft_records_with_rows:
        msgs = sft_rec.get("messages") or []
        meta_base = sft_rec.get("metadata") or {}
        outcomes = meta_base.get("tool_outcomes") or {}
        q_score = int(((meta_base.get("labels") or {}).get("quality_score")) or 4)
        sys_s = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
        user_s = _extract_primary_user_prompt(msgs, max_chars=context_char_cap)

        # Final clean resolution or primary assistant action
        final_asst = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
        if final_asst and q_score >= 3:
            _emit(sys_s, user_s, _render_assistant_step(final_asst), True, meta_base, "positive_session", row.get("id"))

        # Harvest errored tool steps as hard negatives (`label: False`)
        tool_content_by_id = {
            str(m.get("tool_call_id")): str(m.get("content") or "")
            for m in msgs
            if m.get("role") == "tool" and m.get("tool_call_id")
        }
        for idx, m in enumerate(msgs):
            if m.get("role") != "assistant" or not m.get("tool_calls"):
                continue
            failed = any(
                _is_tool_call_failed(
                    str(((tc.get("function") or {}).get("name")) or ""),
                    str(tc.get("id") or ""),
                    outcomes,
                    tool_content_by_id.get(str(tc.get("id") or ""), ""),
                )
                for tc in (m.get("tool_calls") or [])
            )
            if failed:
                obs_ctx = [user_s]
                for pm in msgs[max(1, idx - 3) : idx]:
                    if pm.get("role") == "tool":
                        obs_ctx.append(f"[Observation]\n{str(pm.get('content') or '')[:1000]}")
                _emit(sys_s, "\n\n".join(x for x in obs_ctx if x), _render_assistant_step(m), False, meta_base, "failed_step", row.get("id"))

    # 2. Unpaired low-score sessions (<= 2★) from negative_rows -> `label: False`
    for neg_row in negative_rows or ():
        neg_score = int(neg_row.get("effective_score") or neg_row.get("heuristic_score") or 3)
        if neg_score > 2:
            continue
        neg_sft, _errs = prepare_portable_record(
            neg_row,
            reasoning_mode=reasoning_mode,
            student_context=student_context,
            system_prompt=system_prompt,
            tool_mode=tool_mode,
            trust_pre_scrubbed=trust_pre_scrubbed,
            strip_harness_scaffolding=strip_harness_scaffolding,
        )
        if not neg_sft:
            continue
        n_msgs = neg_sft.get("messages") or []
        n_meta = neg_sft.get("metadata") or {}
        sys_s = str(n_msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if n_msgs and n_msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
        user_s = _extract_primary_user_prompt(n_msgs, max_chars=context_char_cap)
        neg_asst = next((m for m in reversed(n_msgs) if m.get("role") == "assistant"), None)
        if neg_asst:
            _emit(sys_s, user_s, _render_assistant_step(neg_asst), False, n_meta, "negative_session", neg_row.get("id"))

    return out, rejected_log


def build_verl_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build an NVIDIA `veRL` (`volcengine/verl`) / `OpenRLHF` / `SkyRL` RLVR record with extracted
    executable verification commands (`pytest`, `cargo test`, `go test`, etc.) in `extra_info`."""
    msgs = sft_rec.get("messages") or []
    meta = dict(sft_rec.get("metadata") or {})
    outcomes = meta.get("tool_outcomes") or {}
    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    prompt_str = _extract_primary_user_prompt(msgs)
    answer_str = _extract_final_reference_answer(msgs)
    if len(prompt_str) < 10 or len(answer_str) < 4:
        return None, ["missing_verl_prompt_or_ground_truth"]

    verif_cmds = _extract_verification_commands(msgs, outcomes)
    task_type = str(session_row.get("task_type") or (session_row.get("judge") or {}).get("task_type") or "coding")
    agent = str(meta.get("agent") or "agent")
    payload_tokens = 16 + 42 + estimate_text_bpe_tokens(sys_str) + estimate_text_bpe_tokens(prompt_str) + estimate_text_bpe_tokens(answer_str)
    meta["dataset_format"] = "verl"
    meta["token_estimate"] = {"method": "bpe_calibrated_v2", "payload_tokens": payload_tokens, "tool_tokens": 0}

    out = {
        "data_source": f"agent_trace_collector/{agent}",
        "prompt": [
            {"role": "system", "content": sys_str},
            {"role": "user", "content": prompt_str},
        ],
        "tools": sft_rec.get("tools") or [],
        "ability": "code",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer_str,
        },
        "extra_info": {
            "split": "train",
            "index": 0,
            "project": str(meta.get("project") or ""),
            "task_type": task_type,
            "has_verification": bool(meta.get("has_verification")),
            "verification_commands": verif_cmds,
        },
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def build_llama_factory_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Convert an `opencode-sft/v2` trajectory into LLaMA-Factory's native ShareGPT multi-turn agent schema
    (`human` / `gpt` / `function_call` / `observation` with strict even/odd turn alternation and stringified `tools`)."""
    msgs = sft_rec.get("messages") or []
    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    tool_Map: Dict[str, str] = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in msgs
        if m.get("role") == "tool" and m.get("tool_call_id")
    }

    conversations: List[Dict[str, str]] = []
    even_roles = {"human", "observation"}
    odd_roles = {"gpt", "function_call"}

    last_msg_idx = len(msgs) - 1
    for msg_idx, m in enumerate(msgs):
        role = m.get("role")
        if role in ("system", "tool"):
            continue
        if role == "user":
            txt = str(m.get("content") or "").strip()
            if not txt:
                continue
            if not conversations:
                conversations.append({"from": "human", "value": txt})
            elif conversations[-1]["from"] in odd_roles:
                conversations.append({"from": "human", "value": txt})
            else:
                # Merge consecutive even-parity user input cleanly
                conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{txt}"
        elif role == "assistant":
            txt = str(m.get("content") or "").strip()
            rc = str(m.get("reasoning_content") or "").strip()
            if rc and not txt.startswith("<think>"):
                txt = f"<think>\n{rc}\n</think>\n{txt}".strip()
            tcs = m.get("tool_calls") or []
            if not conversations:
                continue  # wait for initial human prompt

            if tcs:
                # Emit pre-call reasoning/commentary BEFORE tool invocation to preserve causal order
                if txt:
                    if conversations[-1]["from"] in even_roles:
                        conversations.append({"from": "gpt", "value": txt})
                    elif conversations[-1]["from"] == "gpt":
                        conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{txt}"
                    else:
                        conversations.append({"from": "observation", "value": "[Proceeding to response]"})
                        conversations.append({"from": "gpt", "value": txt})
                is_last_msg = (msg_idx == last_msg_idx)
                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    cid = str(tc.get("id") or "")
                    if not name or (cid not in tool_Map and not is_last_msg):
                        continue
                    try:
                        args_obj = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        args_obj = {}
                    # `function_call` value MUST be pure JSON (`{"name": ..., "arguments": {...}}`) for LLaMA-Factory `FunctionFormatter`
                    fc_json = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
                    if conversations[-1]["from"] in odd_roles:
                        conversations.append({"from": "observation", "value": "[Proceeding to tool execution]"})
                    conversations.append({"from": "function_call", "value": fc_json})
                    if cid in tool_Map:
                        conversations.append({"from": "observation", "value": tool_Map[cid]})
            elif txt:
                if conversations[-1]["from"] in even_roles:
                    conversations.append({"from": "gpt", "value": txt})
                elif conversations[-1]["from"] == "gpt":
                    conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{txt}"

    # LLaMA-Factory ShareGPT converter requires ending on an odd turn (`gpt` or `function_call`)
    while conversations and conversations[-1]["from"] in even_roles:
        conversations.pop()
    if len(conversations) < 2 or conversations[0]["from"] != "human":
        return None, ["insufficient_llama_factory_turns"]

    # LLaMA-Factory expects `"tools"` to be a JSON-encoded list of inner function specs
    lf_tools = [t["function"] for t in (sft_rec.get("tools") or []) if isinstance(t, dict) and isinstance(t.get("function"), dict)]
    tools_str = json.dumps(lf_tools, ensure_ascii=False)

    lf_payload_tokens = (220 + estimate_text_bpe_tokens(tools_str)) if lf_tools else 16
    lf_payload_tokens += 14 + estimate_text_bpe_tokens(sys_str)
    for turn in conversations:
        lf_payload_tokens += 14 + estimate_text_bpe_tokens(turn.get("value") or "")

    meta = dict(sft_rec.get("metadata") or {})
    meta["dataset_format"] = "llama_factory"
    meta["token_estimate"] = {
        "method": "bpe_calibrated_v2",
        "payload_tokens": lf_payload_tokens,
        "tool_tokens": 0,
    }
    out = {
        "system": sys_str,
        "tools": tools_str,
        "conversations": conversations,
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def build_prm_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build a step-level Process Reward Model record (`{prompt, completions, labels}`) for NVIDIA TRL `PRMTrainer`."""
    msgs = sft_rec.get("messages") or []
    meta = dict(sft_rec.get("metadata") or {})
    outcomes = meta.get("tool_outcomes") or {}
    q_score = int(((meta.get("labels") or {}).get("quality_score")) or 3)
    has_verif = bool(meta.get("has_verification"))

    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    user_str = _extract_primary_user_prompt(msgs)
    if len(user_str) < 10:
        return None, ["missing_prm_prompt"]

    tool_content_by_id = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in msgs
        if m.get("role") == "tool" and m.get("tool_call_id")
    }

    completions: List[str] = []
    labels: List[bool] = []
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        step_txt = _render_assistant_step(m)[:4000]
        if not step_txt:
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            step_errored = any(
                _is_tool_call_failed(
                    str(((tc.get("function") or {}).get("name")) or ""),
                    str(tc.get("id") or ""),
                    outcomes,
                    tool_content_by_id.get(str(tc.get("id") or ""), ""),
                )
                for tc in tcs
            )
            step_ok = (not step_errored) and (q_score >= 3 or has_verif)
        else:
            step_ok = bool(q_score >= 4 or (q_score == 3 and has_verif))
        completions.append(step_txt)
        labels.append(step_ok)

    if not completions:
        return None, ["no_assistant_steps_for_prm"]

    prompt_full = f"{sys_str}\n\n{user_str}"
    ptoks = 16 + 14 * (1 + len(completions)) + estimate_text_bpe_tokens(prompt_full) + sum(
        estimate_text_bpe_tokens(c) for c in completions
    )
    meta["dataset_format"] = "prm"
    meta["step_count"] = len(completions)
    meta["positive_steps"] = sum(1 for x in labels if x)
    meta["negative_steps"] = sum(1 for x in labels if not x)
    meta["token_estimate"] = {"method": "bpe_calibrated_v2", "payload_tokens": ptoks, "tool_tokens": 0}

    out = {
        "prompt": prompt_full,
        "completions": completions,
        "labels": labels,
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def build_nemo_steerlm_record(
    sft_rec: Dict[str, Any],
    session_row: Dict[str, Any],
    skip_leak_check: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build an NVIDIA NeMo-Aligner / SteerLM attribute-conditioned multi-turn JSONL record."""
    msgs = sft_rec.get("messages") or []
    meta = dict(sft_rec.get("metadata") or {})
    q_score = max(1, min(5, int(((meta.get("labels") or {}).get("quality_score")) or 3)))
    has_verif = bool(meta.get("has_verification"))
    err_cnt = int(meta.get("tool_error_count") or 0)
    judge_obj = session_row.get("judge") if isinstance(session_row.get("judge"), dict) else {}
    diff_raw = str(session_row.get("difficulty") or judge_obj.get("difficulty") or "medium").lower()
    complexity = {"easy": 2, "medium": 3, "hard": 4}.get(diff_raw, 3)
    correctness = 5 if has_verif else (4 if q_score >= 4 else max(1, q_score - 1))
    cleanliness = max(0, 5 - min(5, err_cnt))
    helpfulness = q_score

    tool_eff = str(judge_obj.get("tool_efficiency") or "").lower().strip()
    if tool_eff == "low":
        cleanliness = min(cleanliness, 2)
    elif tool_eff == "medium":
        cleanliness = min(cleanliness, 4)

    user_frust = str(judge_obj.get("user_frustration") or "").lower().strip()
    if user_frust == "unresolved":
        helpfulness = max(1, min(helpfulness - 2, 2))
    elif user_frust == "resolved":
        helpfulness = max(1, helpfulness - 1)

    attr_label = f"quality:{q_score},helpfulness:{helpfulness},correctness:{correctness},complexity:{complexity},tool_cleanliness:{cleanliness}"

    sys_str = str(msgs[0].get("content") or PORTABLE_SYSTEM_MESSAGE) if msgs and msgs[0].get("role") == "system" else PORTABLE_SYSTEM_MESSAGE
    conversations: List[Dict[str, str]] = []
    for m in msgs:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            txt = str(m.get("content") or "").strip()
            if not txt:
                continue
            if conversations and conversations[-1]["from"] == "User":
                conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{txt}"
            else:
                conversations.append({"from": "User", "value": txt})
        elif role == "tool":
            obs = f"[Tool Result]\n{str(m.get('content') or '').strip()}"
            if conversations and conversations[-1]["from"] == "User":
                conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{obs}"
            else:
                conversations.append({"from": "User", "value": obs})
        elif role == "assistant":
            step_txt = _render_assistant_step(m)
            if not step_txt or not conversations:
                continue
            if conversations[-1]["from"] == "Assistant":
                conversations[-1]["value"] = f"{conversations[-1]['value']}\n\n{step_txt}"
            else:
                conversations.append({"from": "Assistant", "value": step_txt, "label": attr_label})

    while conversations and conversations[-1]["from"] != "Assistant":
        conversations.pop()
    if len(conversations) < 2:
        return None, ["insufficient_nemo_turns"]

    nm_tokens = 16 + 14 + estimate_text_bpe_tokens(sys_str) + sum(
        14 + estimate_text_bpe_tokens(t.get("value") or "") for t in conversations
    )
    meta["dataset_format"] = "nemo_steerlm"
    meta["steerlm_attributes"] = attr_label
    meta["token_estimate"] = {
        "method": "bpe_calibrated_v2",
        "payload_tokens": nm_tokens,
        "tool_tokens": 0,
    }
    out = {
        "system": sys_str,
        "mask": "User",
        "type": "VALUE_TO_TEXT",
        "conversations": conversations,
        "metadata": meta,
    }
    if not skip_leak_check:
        leaks = verify_zero_leaks(json.dumps(out, ensure_ascii=False))
        if leaks:
            return None, [f"privacy_leak:{lk}" for lk in leaks]
    return out, []


def _turn_fingerprint_seq(record: Dict[str, Any]) -> Tuple[str, ...]:
    """Build a per-turn digest sequence (excluding system message) to detect forked/resumed prefix duplicates."""
    digests: List[str] = []
    for m in record.get("messages") or []:
        role = m.get("role")
        if role == "system":
            continue
        tcs = tuple(
            f"{((tc.get('function') or {}).get('name') or '')}:{((tc.get('function') or {}).get('arguments') or '')[:160]}"
            for tc in (m.get("tool_calls") or [])
        )
        raw_sig = f"{role}|{(m.get('content') or '').strip()[:300]}|{tcs}"
        digests.append(hashlib.sha1(raw_sig.encode("utf-8")).hexdigest()[:16])
    return tuple(digests)


def deduplicate_prefix_records(
    records: Sequence[Dict[str, Any]],
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Drop forked/resumed sessions whose entire turn history is an exact prefix of a longer kept session."""
    if len(records) <= 1:
        return list(records)

    indexed = [(idx, rec, _turn_fingerprint_seq(rec)) for idx, rec in enumerate(records)]
    # Process longest trajectories (and highest quality score on ties) first
    indexed.sort(
        key=lambda item: (
            len(item[2]),
            int(((item[1].get("metadata") or {}).get("labels") or {}).get("quality_score") or 0),
            -item[0],
        ),
        reverse=True,
    )

    seen_prefixes: set = set()
    kept_with_order: List[Tuple[int, Dict[str, Any]]] = []
    dropped = 0
    for orig_idx, rec, seq in indexed:
        if len(seq) >= 2 and seq in seen_prefixes:
            dropped += 1
            if stats is not None:
                stats["prefix_duplicates_dropped"] += 1
            continue
        kept_with_order.append((orig_idx, rec))
        # Register every prefix length >= 2 of this fuller trajectory
        for k in range(2, len(seq) + 1):
            seen_prefixes.add(seq[:k])

    kept_with_order.sort(key=lambda item: item[0])
    return [rec for _, rec in kept_with_order]


def _rec_meta(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Return record metadata dict, supporting strict ATIF-v1.7 records that store collector metadata under `extra`."""
    m = rec.get("metadata")
    if isinstance(m, dict):
        return m
    ex = rec.get("extra")
    if isinstance(ex, dict):
        return ex
    return {}


def split_train_valid(
    records: Sequence[Dict[str, Any]],
    valid_ratio: float = 0.05,
    seed: int = 42,
    split_strategy: str = "repo_grouped",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Split prepared records into (train_records, valid_records, effective_strategy).
    `repo_grouped` holds out whole project buckets for valid.jsonl so validation loss measures
    unseen-repo generalization; falls back to `random` when fewer than 2 distinct project buckets exist."""
    total = len(records)
    if total <= 1 or valid_ratio <= 0:
        return list(records), [], "none"

    rng = random.Random(seed)
    target_valid = max(1, min(total - 1, round(total * valid_ratio)))

    if split_strategy == "repo_grouped":
        generic_labels = {"", "unknown", "workspace", "home", "src"}
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for idx, rec in enumerate(records):
            meta = _rec_meta(rec)
            proj = str(meta.get("project") or "").strip().lower()
            parent_cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or f"idx_{idx}")
            key = f"__conv_{parent_cid}" if proj in generic_labels else f"proj:{proj}"
            buckets.setdefault(key, []).append(rec)

        named_project_count = sum(1 for k in buckets if k.startswith("proj:"))
        if len(buckets) >= 2 and named_project_count >= 2:
            keys = list(buckets.keys())
            rng.shuffle(keys)
            max_valid = max(1, min(total - 1, max(target_valid + 1, round(total * max(valid_ratio * 2.2, 0.25)))))
            valid_keys = set()
            valid_count = 0
            # Prefer named project buckets for validation holdout so unseen-repo eval is meaningful
            ordered_keys = [k for k in keys if k.startswith("proj:")] + [k for k in keys if not k.startswith("proj:")]
            for k in ordered_keys:
                b_len = len(buckets[k])
                if valid_count + b_len <= max_valid and (valid_count < target_valid):
                    valid_keys.add(k)
                    valid_count += b_len
                if valid_count >= target_valid:
                    break

            if 0 < valid_count < total:
                valid_records: List[Dict[str, Any]] = []
                train_records: List[Dict[str, Any]] = []
                for k in keys:
                    if k in valid_keys:
                        valid_records.extend(buckets[k])
                    else:
                        train_records.extend(buckets[k])
                return train_records, valid_records, "repo_grouped"

    # Group sibling context windows by parent_conversation_id even in `random` mode so windows never leak across splits
    conv_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        meta = _rec_meta(rec)
        cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or f"idx_{idx}")
        conv_buckets.setdefault(cid, []).append(rec)
    if len(conv_buckets) >= 2:
        c_keys = list(conv_buckets.keys())
        rng.shuffle(c_keys)
        valid_out: List[Dict[str, Any]] = []
        train_out: List[Dict[str, Any]] = []
        for ck in c_keys:
            if len(valid_out) < target_valid and (len(valid_out) + len(conv_buckets[ck]) < total):
                valid_out.extend(conv_buckets[ck])
            else:
                train_out.extend(conv_buckets[ck])
        if valid_out and train_out:
            return train_out, valid_out, "random"

    shuffled = list(records)
    rng.shuffle(shuffled)
    return shuffled[target_valid:], shuffled[:target_valid], "random"


def _assign_three_way_buckets(
    buckets: Dict[str, List[Dict[str, Any]]],
    valid_ratio: float,
    test_ratio: float,
    rng: random.Random,
    prefer_named_projects: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assign disjoint whole buckets into (train, valid, test), guaranteeing non-empty train and
    at least 1 bucket each for valid & test whenever `len(buckets) >= 3`."""
    keys = list(buckets.keys())
    rng.shuffle(keys)
    total = sum(len(v) for v in buckets.values())
    if len(keys) <= 1 or total <= 1:
        return [r for k in keys for r in buckets[k]], [], []
    if len(keys) == 2:
        # Never split a conversation/project bucket: keep larger in train, smaller in the higher-ratio holdout
        k_big, k_small = sorted(keys, key=lambda k: len(buckets[k]), reverse=True)
        if test_ratio > valid_ratio:
            return list(buckets[k_big]), [], list(buckets[k_small])
        return list(buckets[k_big]), list(buckets[k_small]), []

    target_valid = max(1, round(total * valid_ratio))
    target_test = max(1, round(total * test_ratio))
    if target_valid + target_test >= total:
        target_valid = max(1, min(target_valid, max(1, (total - 1) // 2)))
        target_test = max(1, min(target_test, total - 1 - target_valid))

    max_valid = max(1, min(total - 2, max(target_valid + 1, round(total * max(valid_ratio * 2.2, 0.25)))))
    max_test = max(1, min(total - 2, max(target_test + 1, round(total * max(test_ratio * 2.2, 0.25)))))
    ordered_keys = (
        [k for k in keys if k.startswith("proj:")] + [k for k in keys if not k.startswith("proj:")]
        if prefer_named_projects
        else list(keys)
    )

    valid_keys: set = set()
    valid_count = 0
    for k in ordered_keys:
        if len(ordered_keys) - len(valid_keys) <= 2:
            break
        b_len = len(buckets[k])
        if valid_count < target_valid and (valid_count + b_len <= max_valid):
            valid_keys.add(k)
            valid_count += b_len
        if valid_count >= target_valid:
            break

    test_keys: set = set()
    test_count = 0
    for k in ordered_keys:
        if k in valid_keys:
            continue
        if len(ordered_keys) - len(valid_keys) - len(test_keys) <= 1:
            break
        b_len = len(buckets[k])
        if test_count < target_test and (test_count + b_len <= max_test):
            test_keys.add(k)
            test_count += b_len
        if test_count >= target_test:
            break

    if not valid_keys:
        unused = [k for k in ordered_keys if k not in test_keys]
        min_keep = 2 if not test_keys else 1
        if len(unused) > min_keep:
            pick = min(
                unused,
                key=lambda k: (0 if (prefer_named_projects and k.startswith("proj:")) else 1, len(buckets[k])),
            )
            valid_keys.add(pick)

    if not test_keys:
        unused = [k for k in ordered_keys if k not in valid_keys]
        if len(unused) > 1:
            pick = min(
                unused,
                key=lambda k: (0 if (prefer_named_projects and k.startswith("proj:")) else 1, len(buckets[k])),
            )
            test_keys.add(pick)

    train_out: List[Dict[str, Any]] = []
    valid_out: List[Dict[str, Any]] = []
    test_out: List[Dict[str, Any]] = []
    for k in keys:
        if k in valid_keys:
            valid_out.extend(buckets[k])
        elif k in test_keys:
            test_out.extend(buckets[k])
        else:
            train_out.extend(buckets[k])
    return train_out, valid_out, test_out


def _record_prompt_text_for_dedup(rec: Dict[str, Any]) -> str:
    """Extract normalized primary/target user prompt string for near-duplicate Jaccard comparison."""
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        return _extract_primary_user_prompt(msgs, max_chars=500)
    prompt_val = rec.get("prompt")
    if isinstance(prompt_val, str):
        return prompt_val[:500]
    if isinstance(prompt_val, list):
        for m in reversed(prompt_val):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")[:500]
    rcp = rec.get("responses_create_params")
    if isinstance(rcp, dict) and isinstance(rcp.get("input"), list):
        for item in reversed(rcp["input"]):
            if isinstance(item, dict) and item.get("role") == "user":
                return str(item.get("content") or "")[:500]
    return ""


def _char_5grams(text: str) -> set:
    norm = _WS_COLLAPSE_RE.sub(" ", text.lower()).strip()[:400]
    if len(norm) < 5:
        return {norm} if norm else set()
    return {norm[i : i + 5] for i in range(len(norm) - 4)}


def deduplicate_near_duplicate_records(
    records: Sequence[Dict[str, Any]],
    threshold: float = 0.90,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Drop near-duplicate trajectories across sessions whose normalized primary user prompt has
    5-gram Jaccard similarity >= `threshold` (NeMo Gym `duplicate_same_state` / `duplicate_repeat`).
    Keeps the higher-quality / longer trajectory when two records collide."""
    if len(records) <= 1:
        return list(records)
    # Sort best-first (quality_score desc, message_count desc, original order asc)
    ranked = sorted(
        enumerate(records),
        key=lambda item: (
            int(((item[1].get("metadata") or {}).get("labels") or {}).get("quality_score") or 0),
            int((item[1].get("metadata") or {}).get("message_count") or 0),
            -item[0],
        ),
        reverse=True,
    )
    kept_indices: List[int] = []
    # Bucket kept shingle sets by length band so we avoid O(N^2) comparisons across dissimilar lengths
    buckets: Dict[int, List[Tuple[str, set]]] = {}
    for orig_idx, rec in ranked:
        txt = _record_prompt_text_for_dedup(rec)
        norm = _WS_COLLAPSE_RE.sub(" ", txt.lower()).strip()[:400]
        if len(norm) < 30:
            kept_indices.append(orig_idx)
            continue
        grams = _char_5grams(norm)
        g_len = len(grams)
        if g_len == 0:
            kept_indices.append(orig_idx)
            continue
        band = g_len // 16
        is_dup = False
        for b in (band - 1, band, band + 1):
            for prev_norm, prev_grams in buckets.get(b, ()):
                if norm == prev_norm:
                    is_dup = True
                    break
                p_len = len(prev_grams)
                # Fast upper-bound filter: min(a,b)/max(a,b) < threshold cannot satisfy Jaccard >= threshold
                if min(g_len, p_len) / max(g_len, p_len) < threshold:
                    continue
                inter = len(grams & prev_grams)
                union = g_len + p_len - inter
                if union > 0 and (inter / union) >= threshold:
                    is_dup = True
                    break
            if is_dup:
                break
        if is_dup:
            if stats is not None:
                stats["near_duplicates_dropped"] += 1
            continue
        kept_indices.append(orig_idx)
        buckets.setdefault(band, []).append((norm, grams))

    kept_indices.sort()
    return [records[i] for i in kept_indices]


def cap_rows_per_session(
    records: Sequence[Dict[str, Any]],
    max_rows_per_session: int,
    stats: Optional[Counter] = None,
) -> List[Dict[str, Any]]:
    """Keep at most `max_rows_per_session` rows per effective session, evenly spread across turns
    (NeMo Gym `session_cap` rule so one long session never dominates training batches)."""
    cap = int(max_rows_per_session or 0)
    if cap <= 0 or len(records) <= cap:
        return list(records)
    by_session: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        meta = _rec_meta(rec)
        vm = rec.get("verifier_metadata") if isinstance(rec.get("verifier_metadata"), dict) else {}
        sid = str(
            meta.get("parent_conversation_id")
            or meta.get("conversation_id")
            or vm.get("session_id")
            or rec.get("session_id")
            or f"idx_{idx}"
        )
        by_session.setdefault(sid, []).append(idx)

    keep_indices: set = set()
    for _sid, idxs in by_session.items():
        if len(idxs) <= cap:
            keep_indices.update(idxs)
        elif cap == 1:
            keep_indices.add(idxs[len(idxs) // 2])
            if stats is not None:
                stats["session_cap_rows_dropped"] += len(idxs) - 1
        else:
            step = (len(idxs) - 1) / (cap - 1)
            picked = sorted({idxs[round(i * step)] for i in range(cap)})
            keep_indices.update(picked)
            if stats is not None:
                stats["session_cap_rows_dropped"] += len(idxs) - len(picked)

    return [rec for idx, rec in enumerate(records) if idx in keep_indices]


def _deterministic_hash_split(
    records: Sequence[Dict[str, Any]],
    valid_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Cross-format deterministic hash split: maps each repo/session bucket via SHA-256(seed:bucket_key)
    into [0, 1) so SFT, Preference, GRPO, PivotRL, and TurnSim exports hold out the EXACT same repos/sessions."""
    generic_labels = {"", "unknown", "workspace", "home", "src"}
    train_out: List[Dict[str, Any]] = []
    valid_out: List[Dict[str, Any]] = []
    test_out: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        meta = _rec_meta(rec)
        proj = str(meta.get("project") or "").strip().lower()
        cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or f"idx_{idx}")
        bucket_key = f"conv:{cid}" if proj in generic_labels else f"proj:{proj}"
        h_int = int(hashlib.sha256(f"{seed}:{bucket_key}".encode("utf-8")).hexdigest()[:12], 16)
        u = h_int / float(16**12)
        if valid_ratio > 0 and u < valid_ratio:
            valid_out.append(rec)
        elif test_ratio > 0 and u < (valid_ratio + test_ratio):
            test_out.append(rec)
        else:
            train_out.append(rec)

    if not train_out and (valid_out or test_out):
        # Guarantee non-empty training split on tiny datasets
        return list(records), [], [], "none"
    return train_out, valid_out, test_out, "deterministic_hash"


def split_train_valid_test(
    records: Sequence[Dict[str, Any]],
    valid_ratio: float = 0.05,
    test_ratio: float = 0.0,
    seed: int = 42,
    split_strategy: str = "repo_grouped",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Leak-free 2-way or 3-way split into `(train_records, valid_records, test_records, effective_strategy)`.
    Whole project buckets (or whole conversation buckets) are assigned disjointly across all splits so
    sibling context windows `:w1..:wN` and same-repo trajectories never leak between train, valid, and test."""
    v_ratio = max(0.0, min(0.5, float(valid_ratio or 0.0)))
    t_ratio = max(0.0, min(0.5, float(test_ratio or 0.0)))
    if split_strategy == "deterministic_hash" and (v_ratio > 0.0 or t_ratio > 0.0):
        return _deterministic_hash_split(records, valid_ratio=v_ratio, test_ratio=t_ratio, seed=seed)
    if t_ratio <= 0.0:
        tr, va, eff = split_train_valid(records, valid_ratio=v_ratio, seed=seed, split_strategy=split_strategy)
        return tr, va, [], eff

    total = len(records)
    if total <= 1:
        return list(records), [], [], "none"

    if v_ratio <= 0.0:
        tr, te, eff = split_train_valid(records, valid_ratio=t_ratio, seed=seed, split_strategy=split_strategy)
        return tr, [], te, eff

    rng = random.Random(seed)
    if split_strategy == "repo_grouped":
        generic_labels = {"", "unknown", "workspace", "home", "src"}
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for idx, rec in enumerate(records):
            meta = _rec_meta(rec)
            proj = str(meta.get("project") or "").strip().lower()
            parent_cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or f"idx_{idx}")
            key = f"__conv_{parent_cid}" if proj in generic_labels else f"proj:{proj}"
            buckets.setdefault(key, []).append(rec)

        named_project_count = sum(1 for k in buckets if k.startswith("proj:"))
        if len(buckets) >= 3 and named_project_count >= 3:
            tr, va, te = _assign_three_way_buckets(
                buckets,
                valid_ratio=v_ratio,
                test_ratio=t_ratio,
                rng=rng,
                prefer_named_projects=True,
            )
            if tr and va and te:
                return tr, va, te, "repo_grouped"

    conv_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        meta = _rec_meta(rec)
        cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or f"idx_{idx}")
        conv_buckets.setdefault(cid, []).append(rec)

    if len(conv_buckets) >= 2:
        tr, va, te = _assign_three_way_buckets(
            conv_buckets,
            valid_ratio=v_ratio,
            test_ratio=t_ratio,
            rng=rng,
            prefer_named_projects=False,
        )
        return tr, va, te, "random"

    return list(records), [], [], "none"


def _compute_holdout_leak_check(
    train_records: Sequence[Dict[str, Any]],
    valid_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    effective_split: str,
) -> Dict[str, bool]:
    """Verify zero parent_conversation_id overlap (and zero named project overlap for `repo_grouped`) across splits."""
    generic_labels = {"", "unknown", "workspace", "home", "src"}
    splits = [s for s in (train_records, valid_records, test_records) if s]
    conv_sets: List[set] = []
    repo_sets: List[set] = []
    for sp in splits:
        c_set: set = set()
        r_set: set = set()
        for rec in sp:
            meta = _rec_meta(rec)
            cid = str(meta.get("parent_conversation_id") or meta.get("conversation_id") or rec.get("session_id") or "").strip()
            if cid:
                c_set.add(cid)
            proj = str(meta.get("project") or "").strip().lower()
            if proj and proj not in generic_labels:
                r_set.add(proj)
        conv_sets.append(c_set)
        repo_sets.append(r_set)

    zero_conv = True
    zero_repo = True
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            if conv_sets[i] & conv_sets[j]:
                zero_conv = False
            if repo_sets[i] & repo_sets[j]:
                zero_repo = False
    return {
        "zero_conversation_overlap": zero_conv,
        "zero_repo_overlap": zero_repo if effective_split == "repo_grouped" else zero_repo,
    }


def _deep_scrub_record(rec: Dict[str, Any], fw: SessionPrivacyFirewall) -> Dict[str, Any]:
    """Fallback defense-in-depth scrub of a finalized export record if `verify_zero_leaks` flags a leak."""
    def _walk(obj: Any, parent_key: str = "") -> Any:
        if isinstance(obj, str):
            return fw.scrub_text(obj)
        if isinstance(obj, list):
            return [_walk(item, parent_key) for item in obj]
        if isinstance(obj, dict):
            out_d: Dict[str, Any] = {}
            for k, v in obj.items():
                if k == "messages" and isinstance(v, list):
                    out_d[k] = fw.scrub_messages(_clone_messages_shallow(v))
                elif k == "metadata" and isinstance(v, dict):
                    meta_copy = dict(v)
                    if isinstance(meta_copy.get("project"), str):
                        meta_copy["project"] = fw.scrub_text(meta_copy["project"])[:80]
                    out_d[k] = meta_copy
                elif k in ("schema_version", "dataset_format", "conversation_id", "parent_conversation_id", "type", "ability", "mask", "style", "role", "from", "tool_call_id", "id"):
                    out_d[k] = v
                else:
                    out_d[k] = _walk(v, k)
            return out_d
        return obj

    return _walk(rec)


def export_sft_dataset(
    session_rows: Any,
    output_dir: Path,
    reasoning_mode: str = "drop",
    student_context: int = 32768,
    valid_ratio: float = 0.05,
    seed: int = 42,
    system_prompt: Optional[str] = None,
    tool_mode: str = "native",
    split_strategy: str = "repo_grouped",
    deduplicate_prefixes: bool = True,
    dataset_format: str = "sft",
    negative_rows: Any = (),
    test_ratio: float = 0.0,
    split_long_sessions: bool = True,
    trust_pre_scrubbed: bool = False,
    strip_harness_scaffolding: bool = False,
    write_parquet: Optional[bool] = None,
    reasoning_history_mode: str = "all",
    tool_args_format: str = "json_string",
    system_prompt_mode: str = "portable",
    emit_loss_mask: bool = False,
    mask_errored_turns: bool = True,
    drop_absent_inputs: bool = False,
    drop_last_user_placeholders: bool = False,
    drop_flattened_tool_history: bool = False,
    deduplicate_near_duplicates: bool = False,
    max_rows_per_session: int = 0,
    include_media: bool = False,
    media_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Prepare, validate, deduplicate, split into train.jsonl + valid.jsonl (+ optional test.jsonl & .parquet), and write report.json.
    Never modifies the stored PostgreSQL archive; derives trainer-ready views non-destructively with low peak RSS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    sft_with_rows: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    rejected: List[Dict[str, Any]] = []
    if dataset_format not in SUPPORTED_DATASET_FORMATS:
        dataset_format = "sft"
    if tool_mode not in ("native", "unified"):
        tool_mode = "native"
    if split_strategy not in ("repo_grouped", "random", "deterministic_hash"):
        split_strategy = "repo_grouped"
    if reasoning_history_mode not in ("all", "last_turn_only"):
        reasoning_history_mode = "all"
    if tool_args_format not in ("json_string", "object"):
        tool_args_format = "json_string"
    if system_prompt_mode not in ("portable", "preserve"):
        system_prompt_mode = "portable"
    effective_write_parquet = (dataset_format == "verl") if write_parquet is None else bool(write_parquet)

    input_sessions_count = 0
    for row in session_rows:
        input_sessions_count += 1
        rec, errs = prepare_portable_record(
            row,
            reasoning_mode=reasoning_mode,
            student_context=student_context,
            system_prompt=system_prompt,
            tool_mode=tool_mode,
            stats=stats,
            trust_pre_scrubbed=trust_pre_scrubbed,
            strip_harness_scaffolding=strip_harness_scaffolding,
            reasoning_history_mode=reasoning_history_mode,
            tool_args_format=tool_args_format if dataset_format == "sft" else "json_string",
            system_prompt_mode=system_prompt_mode,
            emit_loss_mask=emit_loss_mask if dataset_format == "sft" else False,
            mask_errored_turns=mask_errored_turns,
            drop_absent_inputs=drop_absent_inputs,
            drop_last_user_placeholders=drop_last_user_placeholders,
            drop_flattened_tool_history=drop_flattened_tool_history,
        )
        if rec is not None:
            # Release heavy raw `messages` & `tool_definitions` immediately so we never duplicate corpus RAM
            row_lite = {k: v for k, v in row.items() if k not in ("messages", "tool_definitions")}
            sft_with_rows.append((rec, row_lite))
        else:
            rejected.append({"id": row.get("id"), "errors": errs})

    pre_dedup_count = len(sft_with_rows)
    if deduplicate_prefixes and sft_with_rows:
        deduped_sft = deduplicate_prefix_records([r for r, _ in sft_with_rows], stats=stats)
        kept_ids = {id(r) for r in deduped_sft}
        sft_with_rows = [(r, row) for r, row in sft_with_rows if id(r) in kept_ids]
    dedup_dropped = pre_dedup_count - len(sft_with_rows)

    if deduplicate_near_duplicates and sft_with_rows:
        nd_sft = deduplicate_near_duplicate_records([r for r, _ in sft_with_rows], stats=stats)
        nd_kept = {id(r) for r in nd_sft}
        sft_with_rows = [(r, row) for r, row in sft_with_rows if id(r) in nd_kept]

    # Only retain pre-windowed trajectories for step-level preference/KTO/Gym/ATIF/Eval/Polar mining
    needs_unsplit = dataset_format in (
        "preference",
        "kto",
        "nemo_rl_preference",
        "nemo_gym_pivot",
        "nemo_gym_turn_sim",
        "atif",
        "tool_eval",
        "polar_trace",
    )
    unsplit_sft_with_rows = list(sft_with_rows) if needs_unsplit else []

    # Apply `<= student_context` turn-checkpoint window splitting (or unsplit tightening) for multi-turn formats
    # (Skip for single-prompt RL formats `grpo`, `online_rl`, `verl` and step-mining formats)
    if dataset_format in ("sft", "llama_factory", "prm", "nemo_steerlm", "megatron_packed"):
        if split_long_sessions:
            windowed_sft: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for rec, row in sft_with_rows:
                wins = split_record_into_context_windows(
                    rec,
                    row,
                    student_context=student_context,
                    tool_mode=tool_mode,
                    stats=stats,
                    skip_leak_check=True,
                )
                if not wins:
                    rejected.append({"id": row.get("id"), "errors": ["exceeds_student_context_indivisible"]})
                    continue
                for w_rec in wins:
                    windowed_sft.append((w_rec, row))
            sft_with_rows = windowed_sft
        else:
            budgeted_sft: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for rec, row in sft_with_rows:
                fitted = _enforce_unsplit_context_budget(
                    rec,
                    row,
                    student_context=student_context,
                    tool_mode=tool_mode,
                    stats=stats,
                )
                if fitted is None:
                    rejected.append({"id": row.get("id"), "errors": ["exceeds_student_context_unsplit"]})
                    continue
                budgeted_sft.append((fitted, row))
            sft_with_rows = budgeted_sft

    row_by_conv: Dict[str, Dict[str, Any]] = {}
    for rec, row in (*unsplit_sft_with_rows, *sft_with_rows):
        rm = rec.get("metadata") or {}
        slim_meta = {"id": row.get("id"), "cwd": row.get("cwd")}
        for ck in (rm.get("conversation_id"), rm.get("parent_conversation_id")):
            if ck:
                row_by_conv[str(ck)] = slim_meta

    prepared: List[Dict[str, Any]] = []
    if dataset_format == "sft":
        prepared = [r for r, _ in sft_with_rows]
    elif dataset_format == "preference":
        pref_pairs, pref_rej = extract_preference_pairs(
            unsplit_sft_with_rows,
            negative_rows=negative_rows,
            reasoning_mode=reasoning_mode,
            student_context=student_context,
            system_prompt=system_prompt,
            tool_mode=tool_mode,
            stats=stats,
            trust_pre_scrubbed=trust_pre_scrubbed,
            strip_harness_scaffolding=strip_harness_scaffolding,
            skip_leak_check=True,
        )
        prepared = pref_pairs
        rejected.extend(pref_rej)
    elif dataset_format == "grpo":
        seen_prompts: set = set()
        for rec, row in sft_with_rows:
            g_rec, g_errs = build_grpo_record(rec, row, skip_leak_check=True)
            if g_rec is None:
                rejected.append({"id": row.get("id"), "errors": g_errs})
                continue
            pkey = _WS_COLLAPSE_RE.sub(" ", g_rec["prompt"].lower()).strip()[:260]
            if pkey in seen_prompts:
                stats["duplicate_prompts_dropped"] += 1
                continue
            seen_prompts.add(pkey)
            prepared.append(g_rec)
    elif dataset_format == "online_rl":
        seen_prompts = set()
        for rec, row in sft_with_rows:
            o_rec, o_errs = build_online_rl_record(rec, row, skip_leak_check=True)
            if o_rec is None:
                rejected.append({"id": row.get("id"), "errors": o_errs})
                continue
            user_txt = str((o_rec["prompt"][-1] or {}).get("content") or "")
            pkey = _WS_COLLAPSE_RE.sub(" ", user_txt.lower()).strip()[:260]
            if pkey in seen_prompts:
                stats["duplicate_prompts_dropped"] += 1
                continue
            seen_prompts.add(pkey)
            prepared.append(o_rec)
    elif dataset_format == "kto":
        kto_rows, kto_rej = extract_kto_records(
            unsplit_sft_with_rows,
            negative_rows=negative_rows,
            reasoning_mode=reasoning_mode,
            student_context=student_context,
            system_prompt=system_prompt,
            tool_mode=tool_mode,
            stats=stats,
            trust_pre_scrubbed=trust_pre_scrubbed,
            strip_harness_scaffolding=strip_harness_scaffolding,
            skip_leak_check=True,
        )
        prepared = kto_rows
        rejected.extend(kto_rej)
    elif dataset_format == "verl":
        seen_prompts = set()
        for rec, row in sft_with_rows:
            v_rec, v_errs = build_verl_record(rec, row, skip_leak_check=True)
            if v_rec is None:
                rejected.append({"id": row.get("id"), "errors": v_errs})
                continue
            user_txt = str((v_rec["prompt"][-1] or {}).get("content") or "")
            pkey = _WS_COLLAPSE_RE.sub(" ", user_txt.lower()).strip()[:260]
            if pkey in seen_prompts:
                stats["duplicate_prompts_dropped"] += 1
                continue
            seen_prompts.add(pkey)
            prepared.append(v_rec)
    elif dataset_format == "llama_factory":
        for rec, row in sft_with_rows:
            lf_rec, lf_errs = build_llama_factory_record(rec, row, skip_leak_check=True)
            if lf_rec is None:
                rejected.append({"id": row.get("id"), "errors": lf_errs})
                continue
            prepared.append(lf_rec)
    elif dataset_format == "prm":
        for rec, row in sft_with_rows:
            prm_rec, prm_errs = build_prm_record(rec, row, skip_leak_check=True)
            if prm_rec is None:
                rejected.append({"id": row.get("id"), "errors": prm_errs})
                continue
            prepared.append(prm_rec)
    elif dataset_format == "nemo_steerlm":
        for rec, row in sft_with_rows:
            nm_rec, nm_errs = build_nemo_steerlm_record(rec, row, skip_leak_check=True)
            if nm_rec is None:
                rejected.append({"id": row.get("id"), "errors": nm_errs})
                continue
            prepared.append(nm_rec)
    elif dataset_format == "nemo_rl_preference":
        nrp_rows, nrp_rej = extract_nemo_rl_preference_records(
            unsplit_sft_with_rows,
            negative_rows=negative_rows,
            is_tool_call_failed_fn=_is_tool_call_failed,
            estimate_messages_tokens_fn=estimate_messages_bpe_tokens,
            prepare_record_fn=prepare_portable_record,
            prepare_kwargs={
                "reasoning_mode": reasoning_mode,
                "student_context": student_context,
                "system_prompt": system_prompt,
                "tool_mode": tool_mode,
                "trust_pre_scrubbed": trust_pre_scrubbed,
                "strip_harness_scaffolding": strip_harness_scaffolding,
                "reasoning_history_mode": reasoning_history_mode,
                "system_prompt_mode": system_prompt_mode,
            },
            stats=stats,
            skip_leak_check=True,
        )
        prepared = nrp_rows
        rejected.extend(nrp_rej)
    elif dataset_format == "nemo_gym_pivot":
        for rec, row in unsplit_sft_with_rows:
            piv_rows = extract_nemo_gym_pivot_records(
                rec,
                row,
                is_tool_call_failed_fn=_is_tool_call_failed,
                estimate_text_tokens_fn=estimate_text_bpe_tokens,
                stats=stats,
            )
            prepared.extend(piv_rows)
    elif dataset_format == "nemo_gym_turn_sim":
        for rec, row in unsplit_sft_with_rows:
            ts_rows = extract_nemo_gym_turn_sim_records(
                rec,
                row,
                estimate_text_tokens_fn=estimate_text_bpe_tokens,
                stats=stats,
            )
            prepared.extend(ts_rows)
    elif dataset_format == "atif":
        for rec, row in unsplit_sft_with_rows:
            a_rec, a_errs = build_atif_v1_7_record(
                rec,
                row,
                estimate_text_tokens_fn=estimate_text_bpe_tokens,
            )
            if a_rec is None:
                rejected.append({"id": row.get("id"), "errors": a_errs})
                continue
            prepared.append(a_rec)
    elif dataset_format == "megatron_packed":
        prepared = pack_records_for_megatron_sft(
            [r for r, _ in sft_with_rows],
            max_seq_length=student_context,
            estimate_messages_tokens_fn=estimate_messages_bpe_tokens,
            stats=stats,
        )
    elif dataset_format == "tool_eval":
        for rec, _row in unsplit_sft_with_rows:
            te_rows = extract_tool_eval_samples(
                rec,
                is_tool_call_failed_fn=_is_tool_call_failed,
                estimate_messages_tokens_fn=estimate_messages_bpe_tokens,
                stats=stats,
            )
            prepared.extend(te_rows)
    elif dataset_format == "polar_trace":
        for rec, row in unsplit_sft_with_rows:
            prepared.extend(build_polar_trace_records(rec, row))
    elif dataset_format == "nemo_energon":
        for rec, row in sft_with_rows:
            em = build_nemo_energon_record(
                rec,
                row,
                output_dir=output_dir if include_media else None,
                media_root=media_root,
                include_media=include_media,
            )
            prepared.append(em)

    # Release pre-format containers before zero-leak check to keep peak RSS bounded
    sft_with_rows.clear()
    unsplit_sft_with_rows.clear()

    # Single authoritative JSON zero-leak verification pass (without pinning serialized JSON strings in RAM)
    verified_prepared: List[Dict[str, Any]] = []
    for rec in prepared:
        line = json.dumps(rec, ensure_ascii=False)
        leaks = verify_zero_leaks(line)
        if not leaks:
            verified_prepared.append(rec)
            continue

        rec_meta = _rec_meta(rec)
        cid = str(rec_meta.get("parent_conversation_id") or rec_meta.get("conversation_id") or rec.get("session_id") or "")
        src_row = row_by_conv.get(cid)
        if trust_pre_scrubbed:
            fw = SessionPrivacyFirewall(
                session_id=str((src_row or {}).get("id") or cid),
                cwd=(src_row or {}).get("cwd") if src_row else None,
            )
            scrubbed_rec = _deep_scrub_record(rec, fw)
            scrubbed_line = json.dumps(scrubbed_rec, ensure_ascii=False)
            if not verify_zero_leaks(scrubbed_line) and (dataset_format != "sft" or not validate_record(scrubbed_rec)):
                stats["fallback_rescrubbed_records"] += 1
                verified_prepared.append(scrubbed_rec)
                continue

        rejected.append({
            "id": (src_row or {}).get("id") or cid,
            "errors": [f"privacy_leak:{lk}" for lk in leaks],
        })
    prepared = verified_prepared
    row_by_conv.clear()

    if max_rows_per_session and int(max_rows_per_session) > 0 and prepared:
        prepared = cap_rows_per_session(prepared, int(max_rows_per_session), stats=stats)

    train_records, valid_records, test_records, effective_split = split_train_valid_test(
        prepared,
        valid_ratio=float(valid_ratio or 0.0),
        test_ratio=float(test_ratio or 0.0),
        seed=seed,
        split_strategy=split_strategy,
    )
    holdout_leak_check = _compute_holdout_leak_check(
        train_records,
        valid_records,
        test_records,
        effective_split,
    )
    validation_hygiene_flags: Counter = Counter()
    for vr in valid_records:
        for hf in (_rec_meta(vr).get("hygiene_flags") or ()):
            validation_hygiene_flags[str(hf)] += 1

    if dataset_format == "verl":
        for split_label, split_list in (("train", train_records), ("valid", valid_records), ("test", test_records)):
            for idx, r in enumerate(split_list):
                if isinstance(r.get("extra_info"), dict):
                    r["extra_info"]["split"] = split_label
                    r["extra_info"]["index"] = idx

    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"
    test_path = output_dir / "test.jsonl"
    train_parquet_path = output_dir / "train.parquet"
    valid_parquet_path = output_dir / "valid.parquet"
    test_parquet_path = output_dir / "test.parquet"
    dataset_info_path = output_dir / "dataset_info.json"
    report_path = output_dir / "report.json"

    for stale_path in (
        train_path,
        valid_path,
        test_path,
        train_parquet_path,
        valid_parquet_path,
        test_parquet_path,
        dataset_info_path,
        report_path,
    ):
        try:
            stale_path.unlink(missing_ok=True)
        except OSError:
            pass

    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if valid_records:
        with valid_path.open("w", encoding="utf-8") as fh:
            for r in valid_records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if test_records:
        with test_path.open("w", encoding="utf-8") as fh:
            for r in test_records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_packed_path = output_dir / "train.jsonl.packed"
    valid_packed_path = output_dir / "valid.jsonl.packed"
    if dataset_format == "megatron_packed":
        with train_packed_path.open("w", encoding="utf-8") as fh:
            for r in train_records:
                fh.write(json.dumps({"messages": r.get("messages") or []}, ensure_ascii=False) + "\n")
        if valid_records:
            with valid_packed_path.open("w", encoding="utf-8") as fh:
                for r in valid_records:
                    fh.write(json.dumps({"messages": r.get("messages") or []}, ensure_ascii=False) + "\n")

    parquet_written = False
    if effective_write_parquet:
        base_kv = {
            "dataset_format": dataset_format,
            "schema_version": PORTABLE_SCHEMA_VERSION,
        }
        if train_records:
            write_records_to_parquet(
                train_records,
                train_parquet_path,
                kv_metadata={**base_kv, "split": "train"},
            )
            parquet_written = True
        if valid_records:
            write_records_to_parquet(
                valid_records,
                valid_parquet_path,
                kv_metadata={**base_kv, "split": "valid"},
            )
            parquet_written = True
        if test_records:
            write_records_to_parquet(
                test_records,
                test_parquet_path,
                kv_metadata={**base_kv, "split": "test"},
            )
            parquet_written = True

    if dataset_format == "llama_factory":
        ds_base = output_dir.name
        lf_entry_template = {
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "system": "system",
                "tools": "tools",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "observation_tag": "observation",
                "function_tag": "function_call",
            },
        }
        lf_manifest: Dict[str, Any] = {
            f"{ds_base}_train": {"file_name": "train.jsonl", **lf_entry_template},
        }
        if valid_records:
            lf_manifest[f"{ds_base}_valid"] = {"file_name": "valid.jsonl", **lf_entry_template}
        if test_records:
            lf_manifest[f"{ds_base}_test"] = {"file_name": "test.jsonl", **lf_entry_template}
        dataset_info_path.write_text(json.dumps(lf_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    token_estimates = [((_rec_meta(r).get("token_estimate") or {}).get("payload_tokens", 0)) for r in prepared]
    token_estimates_sorted = sorted(token_estimates)
    by_agent = Counter(_rec_meta(r).get("agent", "unknown") for r in prepared)
    by_model = Counter(_rec_meta(r).get("model", "unknown") for r in prepared)
    by_outcome = Counter(((_rec_meta(r).get("labels") or {}).get("outcome", "unknown")) for r in prepared)

    files_manifest = {
        "train": str(train_path),
        "report": str(report_path),
    }
    if valid_records:
        files_manifest["valid"] = str(valid_path)
    if test_records:
        files_manifest["test"] = str(test_path)
    if dataset_format == "megatron_packed":
        if train_packed_path.is_file():
            files_manifest["train_packed"] = str(train_packed_path)
        if valid_records and valid_packed_path.is_file():
            files_manifest["valid_packed"] = str(valid_packed_path)
    if parquet_written:
        if train_records and train_parquet_path.is_file():
            files_manifest["train_parquet"] = str(train_parquet_path)
        if valid_records and valid_parquet_path.is_file():
            files_manifest["valid_parquet"] = str(valid_parquet_path)
        if test_records and test_parquet_path.is_file():
            files_manifest["test_parquet"] = str(test_parquet_path)
    if dataset_format == "llama_factory":
        files_manifest["dataset_info"] = str(dataset_info_path)

    nemo_sidecars = write_nemo_config_sidecars(
        dataset_format,
        output_dir,
        student_context=student_context,
        has_valid=bool(valid_records),
        reasoning_mode=reasoning_mode,
    )
    files_manifest.update(nemo_sidecars)

    report = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "dataset_format": dataset_format,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reasoning_mode": reasoning_mode,
        "reasoning_history_mode": reasoning_history_mode,
        "tool_mode": tool_mode,
        "tool_args_format": tool_args_format,
        "system_prompt_mode": system_prompt_mode,
        "emit_loss_mask": bool(emit_loss_mask),
        "mask_errored_turns": bool(mask_errored_turns),
        "drop_absent_inputs": bool(drop_absent_inputs),
        "drop_last_user_placeholders": bool(drop_last_user_placeholders),
        "drop_flattened_tool_history": bool(drop_flattened_tool_history),
        "deduplicate_near_duplicates": bool(deduplicate_near_duplicates),
        "max_rows_per_session": int(max_rows_per_session or 0),
        "validation_hygiene_flags": dict(validation_hygiene_flags),
        "split_strategy": split_strategy,
        "effective_split_strategy": effective_split,
        "holdout_leak_check": holdout_leak_check,
        "deduplicate_prefixes": deduplicate_prefixes,
        "prefix_duplicates_dropped": dedup_dropped,
        "split_long_sessions": split_long_sessions,
        "strip_harness_scaffolding": strip_harness_scaffolding,
        "parquet_exported": parquet_written,
        "oversized_sessions_split": int(stats.get("oversized_sessions_split", 0)),
        "student_context": student_context,
        "split_seed": seed,
        "input_sessions": input_sessions_count,
        "emitted_total": len(prepared),
        "train_records": len(train_records),
        "valid_records": len(valid_records),
        "test_records": len(test_records),
        "rejected_records": len(rejected),
        "rejected_details": rejected[:50],
        "by_agent": dict(by_agent.most_common()),
        "by_model": dict(by_model.most_common()),
        "by_outcome": dict(by_outcome.most_common()),
        "estimated_tokens": {
            "total": sum(token_estimates),
            "median": token_estimates_sorted[len(token_estimates_sorted) // 2] if token_estimates_sorted else 0,
            "p95": token_estimates_sorted[min(len(token_estimates_sorted) - 1, int(len(token_estimates_sorted) * 0.95))] if token_estimates_sorted else 0,
            "max": token_estimates_sorted[-1] if token_estimates_sorted else 0,
        },
        "transform_counts": dict(stats),
        "validation": {"errors": 0, "zero_leak_verified": True},
        "files": files_manifest,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
