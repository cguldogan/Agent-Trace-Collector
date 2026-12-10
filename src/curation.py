"""Trajectory quality scoring & LLM-judge curation (reused & extended from opencode-export/scripts/curate_dataset.py)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "http://host.docker.internal:4000/v1"
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

UNRESOLVED_RE = re.compile(
    r"(?i)\b(unresolved|still failing|could not fix|unable to (?:fix|resolve)|gave up|"
    r"remains broken|did not (?:work|succeed)|not implemented)\b"
)

SHELL_TOOL_NAMES = {"bash", "run_command", "exec_command", "exec", "shell", "shell_command", "terminal"}

VERIFY_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("pytest", re.compile(r"\bpytest\b")),
    ("unittest", re.compile(r"\bpython3?\s+-m\s+unittest\b")),
    ("playwright", re.compile(r"\bplaywright\s+test\b")),
    ("node_test", re.compile(r"\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b|\bnode\s+--test\b|\b(?:vitest|jest)\b")),
    ("dotnet_test", re.compile(r"\bdotnet\s+(?:test|build)\b")),
    ("go_test", re.compile(r"\bgo\s+test\b")),
    ("cargo_test", re.compile(r"\bcargo\s+(?:test|check)\b")),
    ("swift_test", re.compile(r"\b(?:swift\s+test|xcodebuild\b[^\n]*\b(?:test|build))\b")),
    ("jvm_test", re.compile(r"\b(?:\./gradlew|gradle|mvn)\s+(?:test|check|assemble)\b")),
    ("typecheck", re.compile(r"\b(?:tsc|pyright|mypy)\b")),
    ("linter", re.compile(r"\b(?:ruff|flake8|eslint|biome|swiftlint)\b")),
    ("build", re.compile(r"\b(?:npm|pnpm|yarn|bun|cargo|go)\s+build\b|\bdocker\s+compose\b[^\n]*\bbuild\b")),
    ("http_probe", re.compile(r"\bcurl\b[^\n]*(?:health|localhost|127\.0\.0\.1)")),
]

ERROR_OUTPUT_RE = re.compile(
    r"(?i)(?:traceback \(most recent call last\)|command exited with code [1-9]|"
    r"\bfailed\b.*(?:\d+\s+failed|exit code [1-9])|\berror:\s+|\bexception:\s+)"
)

JUDGE_SYSTEM = (
    "You are a strict data-quality judge AND privacy scrubber for coding-agent SFT training data. "
    "Reply with ONLY a JSON object matching this exact structure:\n"
    '{"score": <1-5>, "completed": <true|false>, '
    '"task_type": "<bugfix|feature|refactor|devops|testing|research|config|other>", '
    '"difficulty": "<easy|medium|hard>", '
    '"topic": "<2-5 word task summary>", '
    '"reason": "<one concise sentence>", '
    '"pii_clean": <true|false>, '
    '"pii_findings": ["<short description of any real leaked PII/secret>"], '
    '"pii_replacements": [{"find": "<exact literal substring from transcript>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|hostname|secret>"}]}\n\n'
    "Scoring rubric:\n"
    "- 5: Task clearly completed, clean tool usage, and verified (or undeniably correct & complete).\n"
    "- 4: Solidly completed with sensible tool/code steps, minor or no explicit test run.\n"
    "- 3: Plausibly completed or decent Q&A, some inefficiency or unverified assumptions.\n"
    "- 2: Partial, repetitive flailing, or uncertain outcome.\n"
    "- 1: Failed, abandoned mid-task, empty stub, or broken loop.\n\n"
    "Privacy & Auto-Scrubbing rubric (`pii_clean` & `pii_replacements`):\n"
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`, `pii_replacements: []`): "
    "`/workspace/project`, `dev`, `dev1@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, "
    "`local_dev_pw`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, `test_secret_*`, "
    "`tok_test_0000*`, git commit SHAs, and UUIDs.\n"
    "- Set `pii_clean: false` ONLY if you see REAL unsanitized personal names, private client/company domains or names, "
    "real passwords, or live unmasked credentials remaining in the text.\n"
    "- Whenever `pii_clean` is `false`, populate `pii_replacements` with EVERY exact literal substring (`find`, >= 4 chars) "
    "and a valid format-preserving surrogate (`replace`, e.g. `Alex Dev`, `ExampleCorp`, `service.example.com`, `test_secret_demo01`) "
    "so the trajectory can be automatically scrubbed without breaking code syntax."
)


def extract_shell_command(tool_name: str, args_str: str) -> str:
    if (tool_name or "").lower() not in SHELL_TOOL_NAMES:
        return ""
    try:
        obj = json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
    except Exception:
        return str(args_str or "")
    if isinstance(obj, dict):
        for k in ("command", "cmd", "CommandLine", "script", "input"):
            v = obj.get(k)
            if isinstance(v, str):
                return v
            if isinstance(v, list):
                return " ".join(str(x) for x in v)
    return ""


def detect_verification(
    messages: List[Dict[str, Any]],
    tool_outcomes: Dict[str, str],
) -> Dict[str, Any]:
    """Check whether any shell tool call ran tests/builds/linters and succeeded."""
    call_methods: Dict[str, List[str]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            cid = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            cmd = extract_shell_command(str(fn.get("name") or ""), fn.get("arguments", "{}"))
            if not cmd:
                continue
            matched = [label for label, pat in VERIFY_PATTERNS if pat.search(cmd)]
            if matched and cid:
                call_methods[cid] = matched

    if not call_methods:
        return {"has_verification": False, "status": "none", "methods": []}

    tool_outputs = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }

    passed_methods = set()
    any_failed = False
    # Walk chronologically so a later passing test run overrides an earlier failing test run!
    last_status = "none"
    for cid, methods in call_methods.items():
        outcome = tool_outcomes.get(cid, "completed")
        out_text = tool_outputs.get(cid, "")
        failed = outcome == "error" or bool(ERROR_OUTPUT_RE.search(out_text[:3000]))
        if failed:
            any_failed = True
            last_status = "failed"
        else:
            passed_methods.update(methods)
            last_status = "passed"

    has_verif = last_status == "passed"
    return {
        "has_verification": has_verif,
        "status": last_status,
        "methods": sorted(passed_methods),
        "recovered_after_failure": bool(has_verif and any_failed),
    }


def derive_outcome_and_verdict(
    messages: List[Dict[str, Any]],
    tool_outcomes: Dict[str, str],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Compute (outcome, verification_info, heuristic_judge_verdict)."""
    verif = detect_verification(messages, tool_outcomes)
    has_verification = verif["has_verification"]

    final_msg = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    final_raw = (final_msg or {}).get("content") or ""
    final_clean = THINK_BLOCK_RE.sub("", str(final_raw)).strip()
    ended_mid_tool = bool(final_msg and final_msg.get("tool_calls") and not final_clean)

    errors = sum(1 for v in tool_outcomes.values() if v == "error")
    successes = sum(1 for v in tool_outcomes.values() if v == "completed")
    tool_calls = sum(len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant")
    user_turns = sum(1 for m in messages if m.get("role") == "user")

    substantive = len(final_clean) >= 30
    unresolved = bool(UNRESOLVED_RE.search(final_clean))

    # Heuristic 1-5 score (faithful to opencode-export/scripts/curate_dataset.py)
    score = 3
    signals: List[str] = []
    if has_verification:
        score += 1
        signals.append(f"verified ({', '.join(verif['methods'][:3])})")
    if tool_calls > 0 and substantive and errors == 0:
        score += 1
        signals.append("clean tool run, substantive final")
    elif tool_calls >= 2 and substantive and verif.get("recovered_after_failure"):
        score += 1
        signals.append("recovered from failure & verified")
    if not substantive:
        score -= 1
        signals.append("final message not substantive")
    if ended_mid_tool:
        score -= 1
        signals.append("ended mid-tool call")
    if tool_calls == 0 and user_turns <= 1 and len(final_clean) < 120:
        score -= 1
        signals.append("trivial non-agentic turn")
    if errors > successes and tool_calls > 0:
        score -= 1
        signals.append(f"{errors} tool error(s) vs {successes} success(es)")
    if unresolved or verif["status"] == "failed":
        score = min(score, 2)
        signals.append("unresolved or failing verification")

    score = max(1, min(5, score))

    if unresolved or ended_mid_tool or score <= 1:
        outcome = "failure" if (errors > 0 or unresolved or verif["status"] == "failed") else "unknown"
    elif score >= 4 or (substantive and errors <= successes):
        outcome = "success"
    elif score == 3:
        outcome = "partial"
    else:
        outcome = "failure"

    verdict = {
        "score": score,
        "completed": bool(substantive and not unresolved and not ended_mid_tool and score >= 3),
        "topic": "",
        "reason": "heuristic: " + ("; ".join(signals) if signals else "standard trajectory"),
        "method": "heuristic",
    }
    return outcome, verif, verdict


VALID_TASK_TYPES = {"bugfix", "feature", "refactor", "devops", "testing", "research", "config", "other"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def condense_for_judge(
    messages: List[Dict[str, Any]],
    tool_error_count: int,
    max_chars: int = 24000,
    include_pii_samples: bool = True,
) -> str:
    users = [str(m.get("content") or "") for m in messages if m.get("role") == "user" and m.get("content")]
    tool_seq: List[str] = []
    assistant_steps: List[str] = []
    tool_samples: List[str] = []

    for idx, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            txt = THINK_BLOCK_RE.sub("", str(m.get("content") or "")).strip()
            calls = m.get("tool_calls") or []
            call_summaries = []
            for call in calls:
                fn = call.get("function") or {}
                tname = fn.get("name", "?")
                tool_seq.append(tname)
                args_preview = str(fn.get("arguments") or "")[:350]
                call_summaries.append(f"{tname}({args_preview})")
            step_line = f"[Turn {idx}] "
            if txt:
                step_line += txt[:600]
            if call_summaries:
                step_line += (" | calls: " if txt else "calls: ") + "; ".join(call_summaries[:5])
            if txt or call_summaries:
                assistant_steps.append(step_line)
        elif role == "tool" and include_pii_samples and len(tool_samples) < 12:
            out = str(m.get("content") or "").strip()
            if out:
                tool_samples.append(f"[ToolOut {idx}] {out[:400]}")

    final_msg = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    final = THINK_BLOCK_RE.sub("", str((final_msg or {}).get("content") or "")).strip()

    user_budget = max(1200, max_chars // 5)
    steps_budget = max(1500, int(max_chars * 0.45))
    tools_budget = max(800, int(max_chars * 0.15))
    final_budget = max(1000, max_chars // 5)

    verif_info = detect_verification(messages, {})
    if len(assistant_steps) > 36:
        sampled_steps = (
            assistant_steps[:18]
            + [f"... ({len(assistant_steps) - 36} intermediate assistant steps omitted) ..."]
            + assistant_steps[-18:]
        )
    else:
        sampled_steps = assistant_steps

    parts = [
        (
            f"TOTAL MESSAGES: {len(messages)} | TOOL CALLS: {len(tool_seq)} | TOOL ERRORS: {tool_error_count} | "
            f"VERIFICATION DETECTED: {verif_info['has_verification']} ({', '.join(verif_info['methods']) or 'none'})"
        ),
        "USER REQUEST(S):\n" + "\n---\n".join(u[: user_budget // max(1, min(4, len(users)))] for u in users[:4])[:user_budget],
        f"TOOL SEQUENCE ({len(tool_seq)}): " + " > ".join(tool_seq[:30] + (["..."] + tool_seq[-30:] if len(tool_seq) > 60 else tool_seq[30:60])),
        "ASSISTANT STEPS & ARGUMENTS (HEAD + TAIL):\n" + "\n".join(sampled_steps)[:steps_budget],
    ]
    if include_pii_samples and tool_samples:
        parts.append("TOOL OUTPUT SAMPLES:\n" + "\n".join(tool_samples)[:tools_budget])
    parts.append("FINAL ASSISTANT MESSAGE:\n" + final[:final_budget])
    return "\n\n".join(parts)[:max_chars]


def parse_verdict(text: str, model_name: str = "") -> Optional[Dict[str, Any]]:
    m = JSON_BLOCK_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    score = obj.get("score")
    if not isinstance(score, (int, float)) or not 1 <= score <= 5:
        return None
    ttype = str(obj.get("task_type") or "other").lower().strip()
    if ttype not in VALID_TASK_TYPES:
        ttype = "other"
    diff = str(obj.get("difficulty") or "medium").lower().strip()
    if diff not in VALID_DIFFICULTIES:
        diff = "medium"
    pii_clean = obj.get("pii_clean")
    if not isinstance(pii_clean, bool):
        pii_clean = True
    raw_findings = obj.get("pii_findings")
    findings = [str(x)[:200] for x in raw_findings[:10]] if isinstance(raw_findings, list) else []
    raw_repls = obj.get("pii_replacements")
    replacements: List[Dict[str, str]] = []
    if isinstance(raw_repls, list):
        for r in raw_repls[:20]:
            if isinstance(r, dict) and r.get("find") and r.get("replace"):
                replacements.append({
                    "find": str(r["find"])[:120],
                    "replace": str(r["replace"])[:80],
                    "category": str(r.get("category") or "semantic_pii")[:40],
                })
    if pii_clean:
        findings = []
        replacements = []
    return {
        "score": int(score),
        "completed": bool(obj.get("completed")),
        "task_type": ttype,
        "difficulty": diff,
        "topic": str(obj.get("topic", ""))[:90],
        "reason": str(obj.get("reason", ""))[:350],
        "pii_clean": pii_clean,
        "pii_findings": findings,
        "pii_replacements": replacements,
        "method": "llm",
        "model": model_name,
    }


class JudgeClient:
    """Model-agnostic OpenAI-compatible LLM judge & semantic PII auditor."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "GLM-5.3-Flash-EXL3",
        api_key: Optional[str] = None,
        reasoning_effort: str = "low",
        timeout: int = 120,
        max_chars: int = 24000,
        enable_pii_audit: bool = True,
        system_prompt: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.models_url = self.base_url + "/models"
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_chars = max_chars
        self.enable_pii_audit = enable_pii_audit
        self.system_prompt = (system_prompt or "").strip() or JUDGE_SYSTEM

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "JudgeClient":
        return cls(
            base_url=str(cfg.get("base_url") or DEFAULT_BASE_URL),
            model=str(cfg.get("model") or "GLM-5.3-Flash-EXL3"),
            api_key=cfg.get("api_key") or None,
            reasoning_effort=str(cfg.get("reasoning_effort") or "low"),
            max_chars=int(cfg.get("max_input_chars") or 24000),
            enable_pii_audit=bool(cfg.get("enable_pii_audit", True)),
            system_prompt=cfg.get("system_prompt") or None,
        )

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def list_models(self) -> List[Dict[str, Any]]:
        req = urllib.request.Request(self.models_url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("data") if isinstance(payload, dict) else []
        models: List[Dict[str, Any]] = []
        for item in items or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            mode = str(item.get("mode") or "")
            if mode in ("image_generation", "embedding", "audio_transcription", "tts"):
                continue
            models.append({
                "id": str(item["id"]),
                "max_input_tokens": item.get("max_input_tokens"),
                "max_output_tokens": item.get("max_output_tokens"),
            })
        return models

    def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            # Automatic fallback if a newly configured model/backend rejects `reasoning_effort` or `response_format`
            if err.code in (400, 422) and ("reasoning_effort" in payload or "response_format" in payload):
                fallback = {k: v for k, v in payload.items() if k not in ("reasoning_effort", "response_format")}
                req2 = urllib.request.Request(
                    self.url, data=json.dumps(fallback).encode("utf-8"), headers=self._headers(), method="POST"
                )
                with urllib.request.urlopen(req2, timeout=self.timeout) as resp2:
                    return json.loads(resp2.read().decode("utf-8"))
            raise

    def test_connection(self) -> Dict[str, Any]:
        import time as _time

        t0 = _time.monotonic()
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": 'Reply ONLY with JSON: {"ok": true, "score": 5}'},
                {"role": "user", "content": "Health probe"},
            ],
        }
        if self.reasoning_effort and self.reasoning_effort != "default":
            payload["reasoning_effort"] = self.reasoning_effort
        data = self._post_chat(payload)
        elapsed_ms = int((_time.monotonic() - t0) * 1000)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        return {
            "ok": True,
            "model": data.get("model") or self.model,
            "latency_ms": elapsed_ms,
            "reply_preview": str(msg.get("content") or "")[:160],
            "usage": data.get("usage") or {},
        }

    def judge_messages(self, messages: List[Dict[str, Any]], tool_error_count: int = 0) -> Optional[Dict[str, Any]]:
        condensed = condense_for_judge(
            messages,
            tool_error_count,
            max_chars=self.max_chars,
            include_pii_samples=self.enable_pii_audit,
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 600,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": condensed},
            ],
        }
        if self.reasoning_effort and self.reasoning_effort != "default":
            payload["reasoning_effort"] = self.reasoning_effort
        data = self._post_chat(payload)
        reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        verdict = parse_verdict(THINK_BLOCK_RE.sub("", reply), model_name=self.model)
        if verdict and not self.enable_pii_audit:
            verdict["pii_clean"] = True
            verdict["pii_findings"] = []
        return verdict
