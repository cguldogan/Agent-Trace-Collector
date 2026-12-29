//! OpenHands conversation directory (`base_state.json` + `events/event-*.json`) and
//! standalone trajectory (`trajectory.json` / `*.jsonl`) parser.
//!
//! Supports both OpenHands v0 event streams (`MessageAction`, `CmdRunAction`, `FileReadAction`,
//! `FileWriteAction`, `FileEditAction`, `IPythonRunCellAction`, `AgentFinishAction`, and
//! observations) and v1 SDK event streams (`MessageEvent`, `ActionEvent`, `ObservationEvent`,
//! `SystemPromptEvent`, `AgentErrorEvent`).

use crate::parsers::{
    finalize_session, parse_iso_ts, to_py_json_string, FinalizeInput, NormalizedSession,
    OrderedCounter, ParseConfig,
};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

pub const AGENT: &str = "openhands";

fn val_to_i64(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(0),
        Some(Value::String(s)) => s.parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

fn val_to_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(other) => to_py_json_string(other),
    }
}

fn update_ts(ts: Option<&Value>, min_ts: &mut Option<String>, max_ts: &mut Option<String>) {
    let Some(iso) = parse_iso_ts(ts) else {
        return;
    };
    if min_ts.as_deref().is_none_or(|m| iso.as_str() < m) {
        *min_ts = Some(iso.clone());
    }
    if max_ts.as_deref().is_none_or(|m| iso.as_str() > m) {
        *max_ts = Some(iso);
    }
}

fn extract_v1_content(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if let Some(obj) = item.as_object() {
                    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                        parts.push(t.to_string());
                    } else if obj.get("type").and_then(|v| v.as_str()) == Some("image") {
                        parts.push("[IMAGE]".to_string());
                    }
                }
            }
            parts.join("\n")
        }
        Some(other) => to_py_json_string(other),
    }
}

fn event_sort_key(path: &Path) -> (u64, String) {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let digits: String = fname
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let num = digits.parse::<u64>().unwrap_or(u64::MAX);
    (num, fname.to_string())
}

fn map_v0_action_tool_name(action: &str, explicit_fn: Option<&str>) -> String {
    if let Some(f) = explicit_fn.filter(|s| !s.is_empty()) {
        return f.to_string();
    }
    match action {
        "run" | "CmdRunAction" => "cmd_run".to_string(),
        "read" | "FileReadAction" => "file_read".to_string(),
        "write" | "FileWriteAction" => "file_write".to_string(),
        "edit" | "FileEditAction" => "file_edit".to_string(),
        "run_ipython" | "IPythonRunCellAction" => "execute_ipython_cell".to_string(),
        "browse" | "BrowseURLAction" | "browse_interactive" | "BrowseInteractiveAction" => {
            "browser".to_string()
        }
        "think" | "ThinkAction" => "think".to_string(),
        "call_tool_mcp" | "MCPAction" => "call_tool_mcp".to_string(),
        other => other.to_string(),
    }
}

#[derive(Default)]
struct TokenState {
    acc_in: i64,
    acc_out: i64,
    acc_cr: i64,
    acc_cw: i64,
}

impl TokenState {
    fn absorb_accumulated(&mut self, obj: &Map<String, Value>) {
        let i = val_to_i64(obj.get("prompt_tokens").or_else(|| obj.get("input_tokens")));
        let o = val_to_i64(
            obj.get("completion_tokens")
                .or_else(|| obj.get("output_tokens")),
        );
        let cr = val_to_i64(
            obj.get("cache_read_tokens")
                .or_else(|| obj.get("cache_read_input_tokens")),
        );
        let cw = val_to_i64(
            obj.get("cache_write_tokens")
                .or_else(|| obj.get("cache_creation_input_tokens")),
        );
        if i > self.acc_in {
            self.acc_in = i;
        }
        if o > self.acc_out {
            self.acc_out = o;
        }
        if cr > self.acc_cr {
            self.acc_cr = cr;
        }
        if cw > self.acc_cw {
            self.acc_cw = cw;
        }
    }
}

fn load_events_from_dir(dir: &Path) -> Vec<Value> {
    let events_dir = dir.join("events");
    let scan_dir = if events_dir.is_dir() {
        events_dir
    } else {
        return Vec::new();
    };
    let Ok(rd) = fs::read_dir(&scan_dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    files.sort_by_key(|p| event_sort_key(p));

    let mut out = Vec::with_capacity(files.len());
    for fp in files {
        if let Ok(raw) = fs::read_to_string(&fp) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                out.push(v);
            }
        }
    }
    out
}

/// Parse an OpenHands conversation directory, `base_state.json`, `trajectory.json`, or `*.jsonl`.
pub fn parse_openhands_path(path: &str, config: &ParseConfig) -> Vec<NormalizedSession> {
    let p = Path::new(path);
    let mut session_id = String::new();
    let mut cwd = String::new();
    let mut title = String::new();
    let mut models = OrderedCounter::new();
    let mut min_ts: Option<String> = None;
    let mut max_ts: Option<String> = None;
    let mut toks = TokenState::default();
    let mut events: Vec<Value> = Vec::new();

    let (conv_dir_opt, base_state_path_opt) = if p.is_dir() {
        let bs = p.join("base_state.json");
        (Some(p.to_path_buf()), bs.is_file().then_some(bs))
    } else if p.file_name().and_then(|s| s.to_str()) == Some("base_state.json") {
        let dir = p.parent().map(|d| d.to_path_buf());
        (dir, Some(p.to_path_buf()))
    } else {
        (None, None)
    };

    if let Some(ref bs_path) = base_state_path_opt {
        if let Ok(raw) = fs::read_to_string(bs_path) {
            if let Ok(Value::Object(bs)) = serde_json::from_str::<Value>(&raw) {
                if let Some(sid) = bs
                    .get("id")
                    .or_else(|| bs.get("conversation_id"))
                    .or_else(|| bs.get("session_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    session_id = sid.to_string();
                }
                if let Some(wd) = bs
                    .get("workspace")
                    .and_then(|w| w.get("working_dir"))
                    .or_else(|| bs.get("working_dir"))
                    .or_else(|| bs.get("cwd"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    cwd = wd.to_string();
                }
                if let Some(t) = bs
                    .get("title")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    title = t.trim().to_string();
                }
                if let Some(m) = bs
                    .get("agent")
                    .and_then(|a| a.get("llm"))
                    .and_then(|l| l.get("model"))
                    .or_else(|| bs.get("llm").and_then(|l| l.get("model")))
                    .or_else(|| bs.get("model"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    models.inc(m);
                }
                update_ts(bs.get("created_at"), &mut min_ts, &mut max_ts);
                update_ts(bs.get("updated_at"), &mut min_ts, &mut max_ts);
                if let Some(atu) = bs
                    .get("metrics")
                    .and_then(|m| m.get("accumulated_token_usage"))
                    .and_then(|v| v.as_object())
                {
                    toks.absorb_accumulated(atu);
                }
                if let Some(utm) = bs
                    .get("stats")
                    .and_then(|s| s.get("usage_to_metrics"))
                    .and_then(|v| v.as_object())
                {
                    for metric in utm.values() {
                        if let Some(atu) = metric
                            .get("accumulated_token_usage")
                            .and_then(|v| v.as_object())
                        {
                            toks.absorb_accumulated(atu);
                        }
                    }
                }
            }
        }
    }

    if let Some(ref cdir) = conv_dir_opt {
        if session_id.is_empty() {
            session_id = cdir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("openhands_conv")
                .to_string();
        }
        events = load_events_from_dir(cdir);
        if events.is_empty() {
            let traj = cdir.join("trajectory.json");
            if traj.is_file() {
                if let Ok(raw) = fs::read_to_string(&traj) {
                    if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&raw) {
                        events = arr;
                    }
                }
            }
        }
    } else if p.is_file() {
        if session_id.is_empty() {
            session_id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("openhands_traj")
                .to_string();
        }
        let Ok(raw) = fs::read_to_string(p) else {
            return Vec::new();
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            match parsed {
                Value::Array(arr) => events = arr,
                Value::Object(obj) => {
                    if let Some(sid) = obj
                        .get("session_id")
                        .or_else(|| obj.get("conversation_id"))
                        .or_else(|| obj.get("instance_id"))
                        .or_else(|| obj.get("id"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        session_id = sid.to_string();
                    }
                    if let Some(m) = obj
                        .get("model")
                        .or_else(|| obj.get("metadata").and_then(|md| md.get("model")))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        models.inc(m);
                    }
                    if let Some(wd) = obj
                        .get("working_dir")
                        .or_else(|| obj.get("cwd"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        cwd = wd.to_string();
                    }
                    if let Some(arr) = obj
                        .get("history")
                        .or_else(|| obj.get("events"))
                        .or_else(|| obj.get("trajectory"))
                        .and_then(|v| v.as_array())
                    {
                        events = arr.clone();
                    }
                }
                _ => {}
            }
        } else {
            for line in trimmed.lines() {
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(l) {
                    events.push(v);
                }
            }
        }
    } else {
        return Vec::new();
    }

    if events.is_empty() {
        return Vec::new();
    }

    let mut raw_messages: Vec<Value> = Vec::new();
    let mut call_id_by_event_id: HashMap<i64, String> = HashMap::new();
    let mut pending_call_queue: VecDeque<String> = VecDeque::new();
    let mut call_seq: usize = 0;

    for ev_val in &events {
        let Some(ev) = ev_val.as_object() else {
            continue;
        };
        update_ts(ev.get("timestamp"), &mut min_ts, &mut max_ts);

        // Extract model & token usage from event llm_metrics
        if let Some(lm) = ev.get("llm_metrics").and_then(|v| v.as_object()) {
            if let Some(m) = lm
                .get("model_name")
                .or_else(|| lm.get("model"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                models.inc(m);
            }
            if let Some(atu) = lm
                .get("accumulated_token_usage")
                .and_then(|v| v.as_object())
            {
                toks.absorb_accumulated(atu);
            }
        }
        if let Some(m) = ev
            .get("tool_call_metadata")
            .and_then(|t| t.get("model_response"))
            .and_then(|r| r.get("model"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            models.inc(m);
        }

        // Handle OpenHands v1 SDK events (`kind` discriminator)
        if let Some(kind) = ev.get("kind").and_then(|v| v.as_str()) {
            match kind {
                "SystemPromptEvent" => {
                    let txt = extract_v1_content(ev.get("system_prompt"));
                    if !txt.trim().is_empty() {
                        raw_messages.push(json!({"role": "system", "content": txt.trim()}));
                    }
                    continue;
                }
                "MessageEvent" => {
                    let llm_msg = ev.get("llm_message").and_then(|v| v.as_object());
                    let source = ev.get("source").and_then(|v| v.as_str()).unwrap_or("");
                    let role = llm_msg
                        .and_then(|m| m.get("role"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(if source == "user" { "user" } else { "assistant" });
                    let txt = extract_v1_content(
                        llm_msg
                            .and_then(|m| m.get("content"))
                            .or_else(|| ev.get("content")),
                    )
                    .trim()
                    .to_string();
                    if !txt.is_empty() && matches!(role, "user" | "assistant" | "system") {
                        raw_messages.push(json!({"role": role, "content": txt}));
                    }
                    continue;
                }
                "ActionEvent" => {
                    let thought = extract_v1_content(ev.get("thought")).trim().to_string();
                    let tc_obj = ev.get("tool_call").and_then(|v| v.as_object());
                    let tname = val_to_str(
                        ev.get("tool_name")
                            .or_else(|| tc_obj.and_then(|t| t.get("name"))),
                    );
                    let cid = ev
                        .get("tool_call_id")
                        .or_else(|| tc_obj.and_then(|t| t.get("id")))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| {
                            let id = format!("oh_call_{call_seq}");
                            call_seq += 1;
                            id
                        });
                    let raw_args = tc_obj
                        .and_then(|t| t.get("arguments"))
                        .or_else(|| ev.get("action"));
                    let args_str = match raw_args {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) if !v.is_null() => to_py_json_string(v),
                        _ => "{}".to_string(),
                    };
                    if !tname.is_empty() {
                        pending_call_queue.push_back(cid.clone());
                        let mut am = Map::new();
                        am.insert("role".to_string(), Value::String("assistant".to_string()));
                        am.insert("content".to_string(), Value::String(String::new()));
                        if !thought.is_empty() {
                            am.insert("reasoning_content".to_string(), Value::String(thought));
                        }
                        am.insert(
                            "tool_calls".to_string(),
                            json!([{
                                "id": cid,
                                "type": "function",
                                "function": {"name": tname, "arguments": args_str},
                            }]),
                        );
                        raw_messages.push(Value::Object(am));
                    }
                    continue;
                }
                "ObservationEvent" | "AgentErrorEvent" => {
                    let cid = ev
                        .get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .or_else(|| pending_call_queue.pop_front())
                        .unwrap_or_default();
                    if !cid.is_empty() {
                        let is_err = kind == "AgentErrorEvent"
                            || ev
                                .get("observation")
                                .and_then(|o| o.get("is_error"))
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                        let content = if kind == "AgentErrorEvent" {
                            val_to_str(ev.get("error").or_else(|| ev.get("content")))
                        } else {
                            let obs = ev.get("observation");
                            if let Some(oo) = obs.and_then(|v| v.as_object()) {
                                extract_v1_content(
                                    oo.get("content")
                                        .or_else(|| oo.get("text"))
                                        .or_else(|| oo.get("output")),
                                )
                            } else {
                                extract_v1_content(obs.or_else(|| ev.get("content")))
                            }
                        };
                        raw_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": content,
                            "is_error": is_err,
                        }));
                    }
                    continue;
                }
                _ => {}
            }
        }

        // Classic OpenHands v0 event (`action` or `observation`)
        if let Some(action) = ev.get("action").and_then(|v| v.as_str()) {
            let source = ev.get("source").and_then(|v| v.as_str()).unwrap_or("");
            let empty_args = Map::new();
            let args = ev
                .get("args")
                .and_then(|v| v.as_object())
                .unwrap_or(&empty_args);

            match action {
                "system" | "SystemMessageAction" => {
                    let c = val_to_str(args.get("content").or_else(|| ev.get("message")))
                        .trim()
                        .to_string();
                    if !c.is_empty() {
                        raw_messages.push(json!({"role": "system", "content": c}));
                    }
                }
                "message" | "MessageAction" => {
                    let c = val_to_str(args.get("content").or_else(|| ev.get("message")))
                        .trim()
                        .to_string();
                    if !c.is_empty() {
                        let role = if source == "user" {
                            "user"
                        } else {
                            "assistant"
                        };
                        raw_messages.push(json!({"role": role, "content": c}));
                    }
                }
                "finish" | "AgentFinishAction" => {
                    let thought = val_to_str(args.get("thought").or_else(|| ev.get("thought")))
                        .trim()
                        .to_string();
                    let final_txt = val_to_str(
                        args.get("final_thought")
                            .or_else(|| args.get("outputs").and_then(|o| o.get("content")))
                            .or_else(|| ev.get("message")),
                    )
                    .trim()
                    .to_string();
                    if !final_txt.is_empty() || !thought.is_empty() {
                        let mut am = Map::new();
                        am.insert("role".to_string(), Value::String("assistant".to_string()));
                        am.insert("content".to_string(), Value::String(final_txt));
                        if !thought.is_empty() {
                            am.insert("reasoning_content".to_string(), Value::String(thought));
                        }
                        raw_messages.push(Value::Object(am));
                    }
                }
                _ => {
                    let thought = val_to_str(args.get("thought").or_else(|| ev.get("thought")))
                        .trim()
                        .to_string();
                    let tcm = ev.get("tool_call_metadata").and_then(|v| v.as_object());
                    let tname = map_v0_action_tool_name(
                        action,
                        tcm.and_then(|t| t.get("function_name"))
                            .and_then(|v| v.as_str()),
                    );
                    let cid = tcm
                        .and_then(|t| t.get("tool_call_id"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| {
                            let id = format!("oh_v0_{call_seq}");
                            call_seq += 1;
                            id
                        });
                    if let Some(eid) = ev.get("id").and_then(|v| v.as_i64()) {
                        call_id_by_event_id.insert(eid, cid.clone());
                    }
                    pending_call_queue.push_back(cid.clone());

                    let mut clean_args = args.clone();
                    clean_args.remove("thought");
                    let mut am = Map::new();
                    am.insert("role".to_string(), Value::String("assistant".to_string()));
                    am.insert("content".to_string(), Value::String(String::new()));
                    if !thought.is_empty() {
                        am.insert("reasoning_content".to_string(), Value::String(thought));
                    }
                    am.insert(
                        "tool_calls".to_string(),
                        json!([{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": to_py_json_string(&Value::Object(clean_args)),
                            }
                        }]),
                    );
                    raw_messages.push(Value::Object(am));
                }
            }
            continue;
        }

        if let Some(obs) = ev.get("observation").and_then(|v| v.as_str()) {
            let cid = ev
                .get("tool_call_metadata")
                .and_then(|t| t.get("tool_call_id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .or_else(|| {
                    ev.get("cause")
                        .and_then(|v| v.as_i64())
                        .and_then(|cause_id| call_id_by_event_id.get(&cause_id).cloned())
                })
                .or_else(|| pending_call_queue.pop_front())
                .unwrap_or_default();
            if !cid.is_empty() {
                let content = val_to_str(ev.get("content").or_else(|| ev.get("message")));
                let exit_code_err = ev
                    .get("extras")
                    .and_then(|e| e.get("exit_code"))
                    .and_then(|v| v.as_i64())
                    .is_some_and(|code| code != 0);
                let is_err = obs == "error" || exit_code_err;
                raw_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": content,
                    "is_error": is_err,
                }));
            }
        }
    }

    finalize_session(
        FinalizeInput {
            agent: AGENT,
            raw_session_id: &session_id,
            source_key: path,
            raw_messages,
            parent_session_id: None,
            is_subagent: false,
            raw_cwd: &cwd,
            raw_title: &title,
            models_counter: models,
            started_at: min_ts.map(Value::String),
            updated_at: max_ts.map(Value::String),
            input_tokens: toks.acc_in,
            output_tokens: toks.acc_out,
            cache_read_tokens: toks.acc_cr,
            cache_write_tokens: toks.acc_cw,
            captured_tools: Vec::new(),
            extra_metadata: Map::new(),
        },
        config,
    )
    .into_iter()
    .collect()
}
