//! Built-in OpenAI function-tool JSON Schema catalogs for all 19 supported coding-agent harnesses.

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

fn zcode_tools() -> Vec<Value> {
    let mut tools = claude_code_tools();
    tools.extend([
        fn_schema(
            "Agent",
            "Launch a specialized subagent for complex multi-step tasks.",
            json!({
                "description": {"type": "string", "description": "Short task summary."},
                "prompt": {"type": "string", "description": "Detailed task instructions."},
                "subagent_type": {"type": "string", "description": "Subagent role type."},
            }),
            &["description", "prompt"],
        ),
        fn_schema(
            "TodoWrite",
            "Update the structured task checklist for the session.",
            json!({
                "todos": {"type": "array", "description": "Task items with status and content."},
            }),
            &["todos"],
        ),
        fn_schema(
            "AskUserQuestion",
            "Ask the user clarifying questions before proceeding.",
            json!({
                "questions": {"type": "array", "description": "List of questions to present."},
            }),
            &["questions"],
        ),
    ]);
    tools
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

fn pi_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "bash",
            "Execute a bash command in the current working directory.",
            json!({
                "command": {"type": "string", "description": "Bash command to execute."},
                "timeout": {"type": "integer", "description": "Optional timeout in seconds."},
            }),
            &["command"],
        ),
        fn_schema(
            "read",
            "Read the contents of a file.",
            json!({
                "path": {"type": "string", "description": "Path to the file to read."},
                "offset": {"type": "integer", "description": "1-based line offset."},
                "limit": {"type": "integer", "description": "Maximum number of lines to read."},
            }),
            &["path"],
        ),
        fn_schema(
            "write",
            "Write content to a file, creating parent directories if needed.",
            json!({
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Content to write to the file."},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "edit",
            "Edit a file by replacing exact text.",
            json!({
                "path": {"type": "string", "description": "Path to the file to edit."},
                "oldText": {"type": "string", "description": "Exact text to find and replace."},
                "newText": {"type": "string", "description": "New text to replace the old text with."},
            }),
            &["path", "oldText", "newText"],
        ),
        fn_schema(
            "grep",
            "Search file contents for a pattern.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "find",
            "Search for files by glob pattern.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "ls",
            "List directory contents.",
            json!({
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            }),
            &[],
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

fn hermes_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "terminal",
            "Execute a shell command in the workspace terminal.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
                "workdir": {"type": "string", "description": "Working directory."},
                "timeout": {"type": "integer", "description": "Timeout in seconds."},
            }),
            &["command"],
        ),
        fn_schema(
            "read_file",
            "Read a file from the local filesystem.",
            json!({
                "path": {"type": "string", "description": "Path to file."},
                "offset": {"type": "integer", "description": "1-based starting line."},
                "limit": {"type": "integer", "description": "Maximum lines to read."},
            }),
            &["path"],
        ),
        fn_schema(
            "write_file",
            "Create or overwrite a file with the given content.",
            json!({
                "path": {"type": "string", "description": "Path to file."},
                "content": {"type": "string", "description": "File contents."},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "patch",
            "Apply targeted edits or a unified diff patch to a file.",
            json!({
                "path": {"type": "string", "description": "Target file path."},
                "old_string": {"type": "string", "description": "Existing text to replace."},
                "new_string": {"type": "string", "description": "Replacement text."},
                "patch": {"type": "string", "description": "Unified diff patch content."},
            }),
            &[],
        ),
        fn_schema(
            "search_files",
            "Search file names or file contents across the workspace.",
            json!({
                "pattern": {"type": "string", "description": "Regex or glob pattern."},
                "path": {"type": "string", "description": "Directory to search."},
                "target": {"type": "string", "description": "Search target ('content' or 'files')."},
            }),
            &["pattern"],
        ),
        fn_schema(
            "web_search",
            "Search the web for up-to-date information.",
            json!({
                "query": {"type": "string", "description": "Search query."},
            }),
            &["query"],
        ),
        fn_schema(
            "web_extract",
            "Fetch and extract readable content from one or more URLs.",
            json!({
                "urls": {"type": "array", "description": "List of URLs to extract."},
            }),
            &["urls"],
        ),
        fn_schema(
            "clarify",
            "Ask the user a clarifying question with optional choices.",
            json!({
                "question": {"type": "string", "description": "Clarification question."},
                "choices": {"type": "array", "description": "Optional multiple-choice answers."},
            }),
            &["question"],
        ),
        fn_schema(
            "delegate_task",
            "Delegate a focused subtask to a subagent.",
            json!({
                "goal": {"type": "string", "description": "Goal for the delegated subagent."},
                "context": {"type": "string", "description": "Relevant context."},
            }),
            &["goal"],
        ),
        fn_schema(
            "execute_code",
            "Run a script in a sandboxed code execution environment.",
            json!({
                "code": {"type": "string", "description": "Code to execute."},
            }),
            &["code"],
        ),
        fn_schema(
            "memory",
            "Read, add, replace, or remove persistent agent memory entries.",
            json!({
                "action": {"type": "string", "description": "Memory operation."},
                "target": {"type": "string", "description": "Memory store target."},
                "content": {"type": "string", "description": "Memory entry content."},
            }),
            &["action"],
        ),
        fn_schema(
            "browser_navigate",
            "Navigate the headless browser to a URL.",
            json!({
                "url": {"type": "string", "description": "Destination URL."},
            }),
            &["url"],
        ),
        fn_schema(
            "browser_snapshot",
            "Capture an accessibility snapshot of the current browser page.",
            json!({
                "full": {"type": "boolean", "description": "Whether to return full snapshot."},
            }),
            &[],
        ),
    ]
}

fn cline_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "execute_command",
            "Execute a CLI command on the system.",
            json!({
                "command": {"type": "string", "description": "Shell command to execute."},
                "requires_approval": {"type": "boolean", "description": "Whether user approval is required."},
            }),
            &["command"],
        ),
        fn_schema(
            "read_file",
            "Read the contents of a file at the specified path.",
            json!({
                "path": {"type": "string", "description": "Path to file relative to workspace."},
            }),
            &["path"],
        ),
        fn_schema(
            "write_to_file",
            "Write full content to a file, creating it if it does not exist.",
            json!({
                "path": {"type": "string", "description": "Path to file."},
                "content": {"type": "string", "description": "Complete file contents."},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "replace_in_file",
            "Replace sections of content in an existing file using SEARCH/REPLACE blocks.",
            json!({
                "path": {"type": "string", "description": "Path to file."},
                "diff": {"type": "string", "description": "One or more SEARCH/REPLACE blocks."},
            }),
            &["path", "diff"],
        ),
        fn_schema(
            "search_files",
            "Perform a regex search across files in a directory.",
            json!({
                "path": {"type": "string", "description": "Directory to search."},
                "regex": {"type": "string", "description": "Rust regex pattern."},
                "file_pattern": {"type": "string", "description": "Optional glob filter."},
            }),
            &["path", "regex"],
        ),
        fn_schema(
            "list_files",
            "List files and directories within the specified directory.",
            json!({
                "path": {"type": "string", "description": "Directory path."},
                "recursive": {"type": "boolean", "description": "Whether to list recursively."},
            }),
            &["path"],
        ),
        fn_schema(
            "list_code_definition_names",
            "List top-level source code definitions in a directory.",
            json!({
                "path": {"type": "string", "description": "Directory path."},
            }),
            &["path"],
        ),
        fn_schema(
            "browser_action",
            "Interact with a Puppeteer-controlled browser.",
            json!({
                "action": {"type": "string", "description": "Action to perform (launch, click, type, close)."},
                "url": {"type": "string"},
                "coordinate": {"type": "string"},
                "text": {"type": "string"},
            }),
            &["action"],
        ),
        fn_schema(
            "use_mcp_tool",
            "Invoke a tool provided by a connected MCP server.",
            json!({
                "server_name": {"type": "string"},
                "tool_name": {"type": "string"},
                "arguments": {"type": "object"},
            }),
            &["server_name", "tool_name"],
        ),
        fn_schema(
            "access_mcp_resource",
            "Read a resource exposed by a connected MCP server.",
            json!({
                "server_name": {"type": "string"},
                "uri": {"type": "string"},
            }),
            &["server_name", "uri"],
        ),
        fn_schema(
            "ask_followup_question",
            "Ask the user a follow-up question to gather additional information.",
            json!({
                "question": {"type": "string"},
                "options": {"type": "array"},
            }),
            &["question"],
        ),
        fn_schema(
            "attempt_completion",
            "Present the final result of the task to the user.",
            json!({
                "result": {"type": "string", "description": "Summary of completed work."},
                "command": {"type": "string", "description": "Optional demo command."},
            }),
            &["result"],
        ),
    ]
}

fn gemini_cli_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "run_shell_command",
            "Execute a shell command in the workspace.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
                "description": {"type": "string"},
                "directory": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "read_file",
            "Read the content of a file from disk.",
            json!({
                "absolute_path": {"type": "string"},
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &[],
        ),
        fn_schema(
            "write_file",
            "Write content to a specified file.",
            json!({
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["file_path", "content"],
        ),
        fn_schema(
            "replace",
            "Replace text within an existing file.",
            json!({
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "expected_replacements": {"type": "integer"},
            }),
            &["file_path", "old_string", "new_string"],
        ),
        fn_schema(
            "grep_search",
            "Search for a regular expression pattern within file contents.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "include": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "glob",
            "Find files matching specific glob patterns.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "list_directory",
            "List files and subdirectories inside a directory.",
            json!({
                "path": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "google_web_search",
            "Search the web using Google Search.",
            json!({
                "query": {"type": "string"},
            }),
            &["query"],
        ),
        fn_schema(
            "web_fetch",
            "Fetch and process content from URLs.",
            json!({
                "prompt": {"type": "string"},
                "url": {"type": "string"},
            }),
            &[],
        ),
    ]
}

fn goose_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "developer__shell",
            "Execute a shell command using the Goose developer extension.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
            }),
            &["command"],
        ),
        fn_schema(
            "developer__text_editor",
            "View, write, or edit files via the Goose developer text editor.",
            json!({
                "command": {"type": "string", "description": "Editor command (view, write, str_replace, undo_edit)."},
                "path": {"type": "string", "description": "Target file path."},
                "file_text": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
            }),
            &["command", "path"],
        ),
        fn_schema(
            "developer__image_processor",
            "Inspect or process an image file.",
            json!({
                "path": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "shell",
            "Execute a shell command.",
            json!({
                "command": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "text_editor",
            "View, create, or edit a text file.",
            json!({
                "command": {"type": "string"},
                "path": {"type": "string"},
                "file_text": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
            }),
            &["command", "path"],
        ),
        fn_schema(
            "read_file",
            "Read a file from disk.",
            json!({
                "path": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "write_file",
            "Write contents to a file.",
            json!({
                "path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "search",
            "Search files or symbols in the workspace.",
            json!({
                "query": {"type": "string"},
                "path": {"type": "string"},
            }),
            &["query"],
        ),
    ]
}

fn crush_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "bash",
            "Execute a bash command.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
                "description": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "view",
            "View the contents of a file.",
            json!({
                "file_path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &["file_path"],
        ),
        fn_schema(
            "write",
            "Write content to a file.",
            json!({
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["file_path", "content"],
        ),
        fn_schema(
            "edit",
            "Edit a file by replacing an exact string.",
            json!({
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            }),
            &["file_path", "old_string", "new_string"],
        ),
        fn_schema(
            "multiedit",
            "Apply multiple sequential edits to a single file.",
            json!({
                "file_path": {"type": "string"},
                "edits": {"type": "array"},
            }),
            &["file_path", "edits"],
        ),
        fn_schema(
            "grep",
            "Search file contents using regex.",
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
        fn_schema(
            "ls",
            "List files in a directory.",
            json!({
                "path": {"type": "string"},
            }),
            &[],
        ),
        fn_schema(
            "fetch",
            "Fetch content from a URL.",
            json!({
                "url": {"type": "string"},
                "format": {"type": "string"},
            }),
            &["url"],
        ),
        fn_schema(
            "agent",
            "Delegate a task to a subagent.",
            json!({
                "prompt": {"type": "string"},
            }),
            &["prompt"],
        ),
    ]
}

fn kimi_code_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "Shell",
            "Execute a shell command in the workspace.",
            json!({
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout": {"type": "integer"},
            }),
            &["command"],
        ),
        fn_schema(
            "ReadFile",
            "Read lines from a file.",
            json!({
                "path": {"type": "string"},
                "line_offset": {"type": "integer"},
                "n_lines": {"type": "integer"},
            }),
            &["path"],
        ),
        fn_schema(
            "WriteFile",
            "Write or overwrite a file.",
            json!({
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "string"},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "StrReplaceFile",
            "Perform exact string replacements inside a file.",
            json!({
                "path": {"type": "string"},
                "edit": {"type": "object"},
                "old": {"type": "string"},
                "new": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "Grep",
            "Search file contents using ripgrep.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "Glob",
            "Find files matching a glob pattern.",
            json!({
                "pattern": {"type": "string"},
                "directory": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "SearchWeb",
            "Search the web for information.",
            json!({
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            }),
            &["query"],
        ),
        fn_schema(
            "FetchURL",
            "Fetch and extract text from a URL.",
            json!({
                "url": {"type": "string"},
            }),
            &["url"],
        ),
        fn_schema(
            "Task",
            "Spawn a subagent to solve a focused subtask.",
            json!({
                "description": {"type": "string"},
                "prompt": {"type": "string"},
            }),
            &["description", "prompt"],
        ),
    ]
}

fn qwen_code_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "run_shell_command",
            "Execute a shell command.",
            json!({
                "command": {"type": "string"},
                "description": {"type": "string"},
                "directory": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "read_file",
            "Read a file from disk.",
            json!({
                "absolute_path": {"type": "string"},
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &[],
        ),
        fn_schema(
            "write_file",
            "Create or overwrite a file.",
            json!({
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["file_path", "content"],
        ),
        fn_schema(
            "edit",
            "Edit a file by replacing an exact text span.",
            json!({
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            }),
            &["file_path", "old_string", "new_string"],
        ),
        fn_schema(
            "grep_search",
            "Search file contents using regex.",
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
        fn_schema(
            "list_directory",
            "List files in a directory.",
            json!({
                "path": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "web_search",
            "Search the web.",
            json!({
                "query": {"type": "string"},
            }),
            &["query"],
        ),
        fn_schema(
            "web_fetch",
            "Fetch content from a URL.",
            json!({
                "url": {"type": "string"},
                "prompt": {"type": "string"},
            }),
            &["url"],
        ),
        fn_schema(
            "task",
            "Launch a subagent task.",
            json!({
                "description": {"type": "string"},
                "prompt": {"type": "string"},
            }),
            &["description", "prompt"],
        ),
    ]
}

fn mistral_vibe_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "bash",
            "Run a shell command in the workspace.",
            json!({
                "command": {"type": "string", "description": "Shell command to run."},
                "timeout": {"type": "integer"},
            }),
            &["command"],
        ),
        fn_schema(
            "read_file",
            "Read a file from disk.",
            json!({
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &["path"],
        ),
        fn_schema(
            "write_file",
            "Create or overwrite a file.",
            json!({
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "search_replace",
            "Edit a file using search-and-replace blocks.",
            json!({
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["file_path", "content"],
        ),
        fn_schema(
            "grep",
            "Search files by regex pattern.",
            json!({
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            }),
            &["pattern"],
        ),
        fn_schema(
            "todo",
            "Read or update the session todo list.",
            json!({
                "action": {"type": "string"},
                "todos": {"type": "array"},
            }),
            &["action"],
        ),
    ]
}

fn openhands_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "execute_bash",
            "Execute a bash command inside the sandbox environment.",
            json!({
                "command": {"type": "string", "description": "Bash command to execute."},
                "is_input": {"type": "boolean"},
            }),
            &["command"],
        ),
        fn_schema(
            "str_replace_editor",
            "View, create, and edit files with exact string replacement.",
            json!({
                "command": {"type": "string", "description": "view, create, str_replace, insert, or undo_edit."},
                "path": {"type": "string"},
                "file_text": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "view_range": {"type": "array"},
            }),
            &["command", "path"],
        ),
        fn_schema(
            "execute_ipython_cell",
            "Execute a block of Python code in a persistent IPython kernel.",
            json!({
                "code": {"type": "string"},
            }),
            &["code"],
        ),
        fn_schema(
            "cmd_run",
            "Run a shell command in the OpenHands runtime.",
            json!({
                "command": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "file_read",
            "Read a file from the OpenHands workspace.",
            json!({
                "path": {"type": "string"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            }),
            &["path"],
        ),
        fn_schema(
            "file_write",
            "Write content to a file in the OpenHands workspace.",
            json!({
                "path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "file_edit",
            "Edit a file in the OpenHands workspace.",
            json!({
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["path"],
        ),
        fn_schema(
            "browser",
            "Interact with a web browser in the OpenHands sandbox.",
            json!({
                "code": {"type": "string"},
                "url": {"type": "string"},
            }),
            &[],
        ),
        fn_schema(
            "think",
            "Record structured internal reasoning without side effects.",
            json!({
                "thought": {"type": "string"},
            }),
            &["thought"],
        ),
        fn_schema(
            "finish",
            "Signal task completion and present the final summary.",
            json!({
                "message": {"type": "string"},
            }),
            &["message"],
        ),
    ]
}

fn openclaw_tools() -> Vec<Value> {
    vec![
        fn_schema(
            "exec",
            "Execute a shell command in the workspace.",
            json!({
                "command": {"type": "string"},
                "workdir": {"type": "string"},
                "timeout": {"type": "integer"},
            }),
            &["command"],
        ),
        fn_schema(
            "bash",
            "Execute a bash shell command.",
            json!({
                "command": {"type": "string"},
                "workdir": {"type": "string"},
            }),
            &["command"],
        ),
        fn_schema(
            "read",
            "Read a file from disk.",
            json!({
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            }),
            &["path"],
        ),
        fn_schema(
            "write",
            "Write full content to a file.",
            json!({
                "path": {"type": "string"},
                "content": {"type": "string"},
            }),
            &["path", "content"],
        ),
        fn_schema(
            "edit",
            "Edit a file by exact text replacement.",
            json!({
                "path": {"type": "string"},
                "oldText": {"type": "string"},
                "newText": {"type": "string"},
            }),
            &["path", "oldText", "newText"],
        ),
        fn_schema(
            "apply_patch",
            "Apply a multi-file structured patch.",
            json!({
                "input": {"type": "string"},
            }),
            &["input"],
        ),
        fn_schema(
            "process",
            "Inspect or interact with background shell processes.",
            json!({
                "action": {"type": "string"},
                "sessionId": {"type": "string"},
            }),
            &["action"],
        ),
        fn_schema(
            "web_search",
            "Search the web.",
            json!({
                "query": {"type": "string"},
                "count": {"type": "integer"},
            }),
            &["query"],
        ),
        fn_schema(
            "web_fetch",
            "Fetch and extract readable content from a URL.",
            json!({
                "url": {"type": "string"},
            }),
            &["url"],
        ),
        fn_schema(
            "browser",
            "Control an automated browser session.",
            json!({
                "action": {"type": "string"},
                "targetUrl": {"type": "string"},
            }),
            &["action"],
        ),
        fn_schema(
            "memory_search",
            "Search long-term agent memory notes.",
            json!({
                "query": {"type": "string"},
            }),
            &["query"],
        ),
        fn_schema(
            "sessions_spawn",
            "Spawn a subagent session for delegated work.",
            json!({
                "task": {"type": "string"},
                "agentId": {"type": "string"},
            }),
            &["task"],
        ),
    ]
}

/// Return known OpenAI function schemas for the given agent harness.
pub fn get_known_harness_tools(agent: &str) -> Vec<Value> {
    match agent.trim().to_ascii_lowercase().as_str() {
        "claude-code" => claude_code_tools(),
        "zcode" => zcode_tools(),
        "codex" => codex_tools(),
        "opencode" | "kilo" | "omp" | "copilot-cli" => opencode_kilo_tools(),
        "pi" => pi_tools(),
        "antigravity" => antigravity_tools(),
        "hermes" => hermes_tools(),
        "cline" => cline_tools(),
        "gemini-cli" => gemini_cli_tools(),
        "goose" => goose_tools(),
        "crush" => crush_tools(),
        "kimi-code" => kimi_code_tools(),
        "qwen-code" => qwen_code_tools(),
        "mistral-vibe" => mistral_vibe_tools(),
        "openhands" => openhands_tools(),
        "openclaw" => openclaw_tools(),
        _ => Vec::new(),
    }
}
