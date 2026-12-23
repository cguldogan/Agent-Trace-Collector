"""Built-in OpenAI function-tool JSON Schema catalogs for supported coding-agent harnesses.

Used as a deterministic, high-precision fallback behind live `captured_tools` so
`tool_definitions` carries accurate descriptions and `required` parameter lists for
`NeMo Gym` (`agentic_turn_simulation` argument code-gates), `NeMo Compass` (`Tool Issues`),
and `NeMo Automodel` / `NeMo RL` chat-template tool rendering.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List


def _fn(name: str, description: str, properties: Dict[str, Any], required: List[str] | None = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params["required"] = list(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


CLAUDE_CODE_TOOLS: List[Dict[str, Any]] = [
    _fn("Bash", "Execute a bash shell command.", {
        "command": {"type": "string", "description": "Shell command to run."},
        "description": {"type": "string", "description": "Short summary of command."},
        "timeout": {"type": "integer", "description": "Timeout in milliseconds."},
    }, required=["command"]),
    _fn("Read", "Read a file from the local filesystem.", {
        "file_path": {"type": "string", "description": "Absolute path to file."},
        "offset": {"type": "integer", "description": "1-based starting line number."},
        "limit": {"type": "integer", "description": "Maximum number of lines to read."},
    }, required=["file_path"]),
    _fn("Write", "Write full contents to a file, creating or overwriting it.", {
        "file_path": {"type": "string", "description": "Absolute path to file."},
        "content": {"type": "string", "description": "File content to write."},
    }, required=["file_path", "content"]),
    _fn("Edit", "Perform exact string replacement inside an existing file.", {
        "file_path": {"type": "string", "description": "Absolute path to file."},
        "old_string": {"type": "string", "description": "Exact existing text to replace."},
        "new_string": {"type": "string", "description": "Replacement text."},
        "replace_all": {"type": "boolean", "description": "Replace all occurrences."},
    }, required=["file_path", "old_string", "new_string"]),
    _fn("Grep", "Search file contents using ripgrep regex.", {
        "pattern": {"type": "string", "description": "Regex pattern to search for."},
        "path": {"type": "string", "description": "File or directory to search."},
        "glob": {"type": "string", "description": "File glob filter."},
    }, required=["pattern"]),
    _fn("Glob", "Find files matching a glob pattern.", {
        "pattern": {"type": "string", "description": "Glob pattern."},
        "path": {"type": "string", "description": "Directory to search in."},
    }, required=["pattern"]),
    _fn("WebSearch", "Search the web for current information.", {
        "query": {"type": "string", "description": "Search query."},
    }, required=["query"]),
    _fn("WebFetch", "Fetch and analyze content from a URL.", {
        "url": {"type": "string", "description": "Target URL."},
        "prompt": {"type": "string", "description": "Extraction prompt."},
    }, required=["url"]),
]

CODEX_TOOLS: List[Dict[str, Any]] = [
    _fn("exec_command", "Run a shell command in a workspace directory.", {
        "cmd": {"type": "string", "description": "Shell command line."},
        "workdir": {"type": "string", "description": "Working directory."},
        "yield_time_ms": {"type": "integer", "description": "Initial wait time in ms."},
    }, required=["cmd"]),
    _fn("shell_command", "Execute a shell command.", {
        "command": {"type": "string", "description": "Shell command."},
        "workdir": {"type": "string", "description": "Working directory."},
    }, required=["command"]),
    _fn("apply_patch", "Apply a structured patch to create, update, or delete files.", {
        "input": {"type": "string", "description": "Patch text in apply_patch format."},
    }, required=["input"]),
    _fn("read_file", "Read a file from disk.", {
        "path": {"type": "string", "description": "File path."},
        "offset": {"type": "integer"},
        "limit": {"type": "integer"},
    }, required=["path"]),
]

OPENCODE_KILO_TOOLS: List[Dict[str, Any]] = [
    _fn("bash", "Execute a shell command.", {
        "command": {"type": "string", "description": "Shell command."},
        "workdir": {"type": "string", "description": "Optional working directory."},
        "description": {"type": "string"},
    }, required=["command"]),
    _fn("read", "Read a file from disk.", {
        "filePath": {"type": "string", "description": "Path to file."},
        "offset": {"type": "integer"},
        "limit": {"type": "integer"},
    }, required=["filePath"]),
    _fn("write", "Create or overwrite a file.", {
        "filePath": {"type": "string"},
        "content": {"type": "string"},
    }, required=["filePath", "content"]),
    _fn("edit", "Edit a file by exact string replacement.", {
        "filePath": {"type": "string"},
        "oldString": {"type": "string"},
        "newString": {"type": "string"},
    }, required=["filePath", "oldString", "newString"]),
    _fn("grep", "Search file contents by regex.", {
        "pattern": {"type": "string"},
        "path": {"type": "string"},
        "include": {"type": "string"},
    }, required=["pattern"]),
    _fn("glob", "Find files matching a glob pattern.", {
        "pattern": {"type": "string"},
        "path": {"type": "string"},
    }, required=["pattern"]),
]

ANTIGRAVITY_TOOLS: List[Dict[str, Any]] = [
    _fn("run_command", "Execute a shell command in the workspace.", {
        "CommandLine": {"type": "string"},
        "WaitMsBeforeAsync": {"type": "integer"},
        "toolSummary": {"type": "string"},
    }, required=["CommandLine"]),
    _fn("read_file", "Read file contents.", {
        "Path": {"type": "string"},
        "StartLine": {"type": "integer"},
        "EndLine": {"type": "integer"},
    }, required=["Path"]),
    _fn("write_file", "Write or overwrite a file.", {
        "Path": {"type": "string"},
        "Content": {"type": "string"},
        "Overwrite": {"type": "boolean"},
    }, required=["Path", "Content"]),
    _fn("edit_file", "Edit an existing file using Target/Replacement or Edits.", {
        "Path": {"type": "string"},
        "Target": {"type": "string"},
        "Replacement": {"type": "string"},
        "Edits": {"type": "array"},
    }, required=["Path"]),
]

HARNESS_TOOL_CATALOGS: Dict[str, List[Dict[str, Any]]] = {
    "claude-code": CLAUDE_CODE_TOOLS,
    "codex": CODEX_TOOLS,
    "opencode": OPENCODE_KILO_TOOLS,
    "kilo": OPENCODE_KILO_TOOLS,
    "omp": OPENCODE_KILO_TOOLS,
    "copilot-cli": OPENCODE_KILO_TOOLS,
    "antigravity": ANTIGRAVITY_TOOLS,
}


def get_known_harness_tools(agent: str) -> List[Dict[str, Any]]:
    """Return a deep-copied list of known OpenAI function schemas for the given agent harness."""
    key = (agent or "").strip().lower()
    return copy.deepcopy(HARNESS_TOOL_CATALOGS.get(key, []))
