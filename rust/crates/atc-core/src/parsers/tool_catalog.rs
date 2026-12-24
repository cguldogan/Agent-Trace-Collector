//! Built-in OpenAI function-tool JSON Schema catalogs for supported coding-agent harnesses.
//!
//! Faithful Rust port of `src/parsers/tool_catalog.py`.

use serde_json::{json, Value};

fn fn_schema(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    let mut params = json!({
        "type": "object",
        "properties": properties,
    });
    if !required.is_empty() {
        if let Some(m) = params.as_object_mut() {
            m.insert("required".to_string(), json!(required));
        }
    }
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        }
    })
}

fn claude_code_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "Bash",
            "Execute a bash shell command.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
                "description": {"type": "string", "description": "Short summary of command."},
                "timeout": {"type": "integer", "description": "Timeout in milliseconds."},
            }),
            &["command"],
        ),
        fn_schema(
            "Read",
            "Read a file from the local filesystem.",
            json!({
                "file_path": {"type": "string", "description": "Absolute path to file."},
                "offset": {"type": "integer", "description": "1-based starting line number."},
                "limit": {"type": "integer", "description": "Maximum number of lines to read."},
            }),
            &["file_path"],
        ),
        fn_schema(
            "Write",
            "Write full contents to a file, creating or overwriting it.",
            json!({
                "file_path": {"type": "string", "description": "Absolute path to file."},
                "content": {"type": "string", "description": "File content to write."},
            }),
            &["file_path", "content"],
        ),
        fn_schema(
            "Edit",
            "Perform exact string replacement inside an existing file.",
            json!({
                "file_path": {"type": "string", "description": "Absolute path to file."},
                "old_string": {"type": "string", "description": "Exact existing text to replace."},
                "new_string": {"type": "string", "description": "Replacement text."},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences."},
            }),
            &["file_path", "old_string", "new_string"],
        ),
        fn_schema(
            "Grep",
            "Search file contents using ripgrep regex.",
            json!({
                "pattern": {"type": "string", "description": "Regex pattern to search for."},
                "path": {"type": "string", "description": "File or directory to search."},
                "glob": {"type": "string", "description": "File glob filter."},
            }),
            &["pattern"],
        ),
        fn_schema(
            "Glob",
            "Find files matching a glob pattern.",
            json!({
                "pattern": {"type": "string", "description": "Glob pattern."},
                "path": {"type": "string", "description": "Directory to search in."},
            }),
            &["pattern"],
        ),
        fn_schema(
            "WebSearch",
            "Search the web for current information.",
            json!({
                "query": {"type": "string", "description": "Search query."},
            }),
            &["query"],
        ),
        fn_schema(
            "WebFetch",
            "Fetch and analyze content from a URL.",
            json!({
                "url": {"type": "string", "description": "Target URL."},
                "prompt": {"type": "string", "description": "Extraction prompt."},
            }),
            &["url"],
        ),
    ]
}

fn codex_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "exec_command",
            "Run a shell command in a workspace directory.",
            json!({
                "cmd": {"type": "string", "description": "Shell command line."},
                "workdir": {"type": "string", "description": "Working directory."},
                "yield_time_ms": {"type": "integer", "description": "Initial wait time in ms."},
            }),
            &["cmd"],
        ),
        fn_schema(
            "shell_command",
            "Execute a shell command.",
            json!({
                "command": {"type": "string", "description": "Shell command."},
                "workdir": {"type": "string", "description": "Working directory."},
            }),
            &["command"],
        ),
        fn_schema(
            "apply_patch",
            "Apply a structured patch to create, update, or delete files.",
            json!({
                "input": {"type": "string", "description": "Patch text in apply_patch format."},
            }),
            &["input"],
        ),
        fn_schema(
            "read_file",
            "Read a file from disk.",
            json!({
                "path": {"type": "string", "description": "File path."},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &["path"],
        ),
    ]
}

fn opencode_kilo_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "bash",
            "Execute a shell command.",
            json!({
                "command": {"type": "string", "description": "Shell command."},
                "workdir": {"type": "string", "description": "Optional working directory."},
                "description": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "read",
            "Read a file from disk.",
            json!({
                "filePath": {"type": "string", "description": "Path to file."},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &["filePath"],
        ),
        fn_schema(
            "write",
            "Create or overwrite a file.",
            json!({
                "filePath": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["filePath", "content"],
        ),
        fn_schema(
            "edit",
            "Edit a file by exact string replacement.",
            json!({
                "filePath": {"type": "string"},
                "oldString": {"type": "string"},
                "newString": {"type": "string"},
            }),
            &["filePath", "oldString", "newString"],
        ),
        fn_schema(
            "grep",
            "Search file contents by regex.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "include": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "glob",
            "Find files matching a glob pattern.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            }),
            &["pattern"],
        ),
    ]
}

fn antigravity_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "run_command",
            "Execute a shell command in the workspace.",
            json!({
                "CommandLine": {"type": "string"},
                "WaitMsBeforeAsync": {"type": "integer"},
                "toolSummary": {"type": "string"},
            }),
            &["CommandLine"],
        ),
        fn_schema(
            "read_file",
            "Read file contents.",
            json!({
                "Path": {"type": "string"},
                "StartLine": {"type": "integer"},
                "EndLine": {"type": "integer"},
            }),
            &["Path"],
        ),
        fn_schema(
            "write_file",
            "Write or overwrite a file.",
            json!({
                "Path": {"type": "string"},
                "Content": {"type": "string"},
                "Overwrite": {"type": "boolean"},
            }),
            &["Path", "Content"],
        ),
        fn_schema(
            "edit_file",
            "Edit an existing file using Target/Replacement or Edits.",
            json!({
                "Path": {"type": "string"},
                "Target": {"type": "string"},
                "Replacement": {"type": "string"},
                "Edits": {"type": "array"},
            }),
            &["Path"],
        ),
    ]
}

/// Return known OpenAI function schemas for the given agent harness.
pub fn get_known_harness_tools(agent: &str) -> Vec<Value> {
    match agent.trim().to_ascii_lowercase().as_str() {
        "claude-code" => claude_code_tools(),
        "codex" => codex_tools(),
        "opencode" | "kilo" | "omp" | "copilot-cli" => opencode_kilo_tools(),
        "antigravity" => antigravity_tools(),
        _ => Vec::new(),
    }
}
