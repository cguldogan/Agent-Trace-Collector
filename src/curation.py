"""Trajectory quality scoring & LLM-judge curation (reused & extended from opencode-export/scripts/curate_dataset.py)."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import re
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_BASE_URL = "http://host.docker.internal:4000/v1"
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

UNRESOLVED_RE = re.compile(
    r"(?i)\b(unresolved|still failing|could not fix|unable to (?:fix|resolve)|gave up|"
    r"remains broken|did not (?:work|succeed)|not implemented)\b"
)

SHELL_TOOL_NAMES = {"bash", "run_command", "exec_command", "exec", "shell", "shell_command", "local_shell", "terminal"}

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

LEGACY_JUDGE_SYSTEM_V1 = (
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

LEGACY_JUDGE_SYSTEM_V2 = (
    "You are a strict coding-SFT data-quality judge, domain classifier, AND semantic PII auditor. "
    "Reply with ONLY a JSON object matching this exact structure:\n"
    '{"score": <1-5>, "completed": <true|false>, '
    '"task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", '
    '"difficulty": "<easy|medium|hard>", '
    '"sensitive_domain": <true|false>, '
    '"topic": "<2-5 word generic task summary — NO real names>", '
    '"reason": "<one concise sentence — NO real names or IDs>", '
    '"pii_clean": <true|false>, '
    '"pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], '
    '"pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}\n\n'
    "Coding-SFT Quality & Domain Rubric:\n"
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n"
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n"
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n"
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n"
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n"
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n"
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n"
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): "
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, "
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, "
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, "
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n"
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n"
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
)

LEGACY_JUDGE_SYSTEM_V3 = (
    "You are a strict coding-SFT data-quality judge, multi-axis trajectory evaluator, domain classifier, AND semantic PII auditor. "
    "Reply with ONLY a JSON object matching this exact structure (write `reason` BEFORE `score`):\n"
    '{"reason": "<one concise sentence explaining the verdict — NO real names or IDs>", '
    '"score": <1-5>, "completed": <true|false>, '
    '"goal_completeness": "<full|partial|failed>", '
    '"tool_efficiency": "<high|medium|low>", '
    '"tool_correctness": "<yes|partial|no>", '
    '"user_frustration": "<none|resolved|unresolved>", '
    '"task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", '
    '"difficulty": "<easy|medium|hard>", '
    '"sensitive_domain": <true|false>, '
    '"topic": "<2-5 word generic task summary — NO real names>", '
    '"pii_clean": <true|false>, '
    '"pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], '
    '"pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}\n\n'
    "Coding-SFT Quality & Domain Rubric:\n"
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n"
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n"
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n"
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n"
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n"
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n"
    "Multi-Axis Evaluation Rubric:\n"
    "- `tool_efficiency` (`high|medium|low`): Penalize duplicate cache-blind file reads, missed batching, or doom-loops; exempt legitimate retries after transient tool errors.\n"
    "- `tool_correctness` (`yes|partial|no`): Judge tool choice, schema-valid arguments, and logical carry-over from prior tool outputs.\n"
    "- `user_frustration` (`none|resolved|unresolved`): Judge STRICTLY from explicit user turns (repeated corrections, impatience, abandonment) — never infer satisfaction just because the assistant's sign-off is polite.\n"
    "- `goal_completeness` (`full|partial|failed`): Whether the user's objective was fully satisfied, only partially completed, or failed.\n\n"
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n"
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): "
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, "
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, "
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, "
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n"
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n"
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
)

CANONICAL_TECH_SLUGS_DOC = (
    "python, mlx, pytorch, swift, android-kotlin, java, dotnet, react, typescript, javascript, web-html-css, "
    "rust, go, cpp-c, godot, blender-3d, unity, flutter-dart, ruby, php, elixir, zig, lua, shaders-gpu, "
    "terraform-iac, docker-devops, sql-db, scala, clojure, haskell, julia, solidity, astro, svelte, vue, r-lang, nim, ocaml"
)

TECH_VERIFY_VERSION = 1

JUDGE_SYSTEM = (
    "You are a strict coding-SFT data-quality judge, multi-axis trajectory evaluator, SFT tech-stack curator, domain classifier, AND semantic PII auditor. "
    "Reply with ONLY a JSON object matching this exact structure (write `reason` BEFORE `score`):\n"
    '{"reason": "<one concise sentence explaining the verdict — NO real names or IDs>", '
    '"score": <1-5>, "completed": <true|false>, '
    '"goal_completeness": "<full|partial|failed>", '
    '"tool_efficiency": "<high|medium|low>", '
    '"tool_correctness": "<yes|partial|no>", '
    '"user_frustration": "<none|resolved|unresolved>", '
    '"task_type": "<bugfix|feature|refactor|devops|testing|research|config|non_coding|other>", '
    '"difficulty": "<easy|medium|hard>", '
    '"tech_stacks": ["<canonical_slug>"], '
    '"sensitive_domain": <true|false>, '
    '"topic": "<2-5 word generic task summary — NO real names>", '
    '"pii_clean": <true|false>, '
    '"pii_findings": ["<category-only description of leaked PII/domain — NEVER repeat raw names/IDs>"], '
    '"pii_replacements": [{"find": "<exact literal substring from transcript, >= 4 chars>", "replace": "<realistic format-preserving surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}\n\n'
    "Coding-SFT Quality & Domain Rubric:\n"
    "- 5: Software engineering task clearly completed, clean tool usage, and verified with passing tests/builds.\n"
    "- 4: Software engineering task solidly completed with sensible code/tool steps, minor or no explicit test run.\n"
    "- 3: Plausibly completed coding work or technical Q&A, some inefficiency or unverified assumptions.\n"
    "- 2: Partial coding attempt, repetitive flailing, OR non-software personal/office task (not suitable for coding SFT).\n"
    "- 1: Failed, abandoned mid-task, broken loop, OR sensitive personal/client admin run.\n"
    "- NON-CODING & SENSITIVE DOMAIN RULE: If the trajectory is personal/client accounting, tax/VAT filing, bank statement (`.ofx`/CSV) reconciliation, customer invoice filing, personal webmail/Gmail/Drive admin, HR/payroll, medical, or legal paperwork rather than software engineering, MUST set `\"task_type\": \"non_coding\"`, cap `\"score\"` at `1` or `2`, set `\"tech_stacks\": []`, and set `\"sensitive_domain\": true`. (Note: writing C#/React/Python application code or tests for a fintech/ledger/billing app using dummy test data IS valid software engineering -> `\"sensitive_domain\": false`.)\n\n"
    "Strict SFT Tech-Stack Relevance Rubric (`tech_stacks`):\n"
    f"- Prefer exact canonical slugs from: `{CANONICAL_TECH_SLUGS_DOC}`.\n"
    "- INCLUDE a stack ONLY if this trajectory substantively writes, edits, debugs, builds/tests, or deeply analyzes code/queries/manifests in that stack such that it is genuinely useful training data for a model specialized in that stack.\n"
    "- EXCLUDE: (1) speculative probes (`cat package.json 2>/dev/null`, `rg -g Cargo.toml`, missing files), (2) untouched sibling stacks in a monorepo (e.g., pure C#/`dotnet` backend fix where `AGENTS.md` mentions React/npm, or pure `.ts`/`.tsx` TypeScript work where no vanilla JS was written -> tag `typescript`/`react`, NOT `javascript`), (3) one-liner shell helpers (`python3 -c`, `node -e`) used only to parse JSON/text for another stack, (4) string literals/prompts describing other languages, and (5) pure operational app-launch / process-check / non-coding runs with zero software engineering (`[]`).\n\n"
    "Multi-Axis Evaluation Rubric:\n"
    "- `tool_efficiency` (`high|medium|low`): Penalize duplicate cache-blind file reads, missed batching, or doom-loops; exempt legitimate retries after transient tool errors.\n"
    "- `tool_correctness` (`yes|partial|no`): Judge tool choice, schema-valid arguments, and logical carry-over from prior tool outputs.\n"
    "- `user_frustration` (`none|resolved|unresolved`): Judge STRICTLY from explicit user turns (repeated corrections, impatience, abandonment) — never infer satisfaction just because the assistant's sign-off is polite.\n"
    "- `goal_completeness` (`full|partial|failed`): Whether the user's objective was fully satisfied, only partially completed, or failed.\n\n"
    "Privacy & Semantic PII Rubric (`pii_clean` & `pii_replacements`):\n"
    "- Known safe synthetic surrogates are ALREADY sanitized and MUST be treated as clean (`pii_clean: true`): "
    "`/workspace/project`, `dev`, `dev1@example.com`, `user*@example.com`, `10.10.0.x`, `127.0.0.1`, `localhost`, "
    "`local_dev_pw`, `GB000000000`, `GB00EXAM00000000000000`, `0000_example_doc_id`, `4111-1111-1111-1111`, "
    "`QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `AKIA00000000*`, "
    "`test_secret_*`, `tok_test_0000*`, git commit SHAs, UUIDs, and open-source library/framework/code identifiers (e.g. `.NET`, `React`, `xUnit`, `MediatR`, `Polly`, `FluentValidation`, C#/TS class & variable names).\n"
    "- Set `pii_clean: false` if ANY real unsanitized person names, private client/employer/vendor/accountant organization names, street addresses, bank/tax/VAT/invoice/company numbers, private internal domains, or live secrets appear.\n"
    "- STRICT ZERO-ECHO RULE: NEVER write raw real names, companies, or account numbers inside `topic`, `reason`, or `pii_findings` (describe only the category, e.g. `\"Private client company name in invoice table\"`). Put exact literal substrings ONLY inside `pii_replacements`."
)

TECH_VERIFY_SYSTEM = (
    "You are a strict SFT dataset tech-stack verifier for coding-agent trajectories. "
    "Your job is to determine WHICH programming languages/frameworks this trajectory would genuinely train a stack-specialized coding model on. "
    "Reply with ONLY a JSON object matching this exact structure:\n"
    '{"reason": "<one concise sentence explaining which stacks were substantively worked on vs dropped>", '
    '"tech_stacks": ["<canonical_slug>"]}\n\n'
    f"Canonical slugs (use these exact names whenever applicable):\n`{CANONICAL_TECH_SLUGS_DOC}`\n\n"
    "Strict SFT Training Relevance Rules:\n"
    "1. INCLUDE a stack ONLY if the agent substantively wrote, edited, debugged, architected, queried, or actively built/tested code or technical configuration IN that stack.\n"
    "2. DROP speculative discovery probes (`cat package.json 2>/dev/null`, `ls`, `rg -g Cargo.toml`, non-existent files).\n"
    "3. DROP untouched monorepo sibling stacks: e.g., if a monorepo contains both C# (`.cs`/`.csproj`) and React/TS (`web/`), but THIS trajectory ONLY modified/debugged C# backend files (even if `AGENTS.md` mentions React or `npm run build` ran as a passive repo check), output ONLY `[\"dotnet\"]` (plus `\"sql-db\"` ONLY if SQL/EF queries or migrations were actually worked on).\n"
    "4. TypeScript vs JavaScript precision: if a frontend task writes `.ts`/`.tsx` TypeScript/React code without writing vanilla `.js`/`.mjs`/`.cjs` code, tag `\"typescript\"` (and `\"react\"` if React/JSX/TSX), NOT `\"javascript\"` just because `package.json` or `npm` was used.\n"
    "5. DROP ephemeral shell helper one-liners (`python3 -c`, `python3 - <<EOF`, `node -e`) when used merely as `jq`/`sed`/regex utilities while working on another language.\n"
    "6. DROP stacks that only appear inside prompt templates, benchmark descriptions, regex tables, documentation strings, or passing comparisons.\n"
    "7. If the trajectory is a pure operational app launch/stop (e.g., launching a game binary without writing, editing, or debugging code/scripts), general web/shopping research, SSH/OS housekeeping, or `non_coding`, output `\"tech_stacks\": []`.\n"
    "8. Keep internal thinking ultra-brief (<35 words) and output the JSON object immediately."
)

_LLM_CANONICAL_TECH_ALIASES: Dict[str, str] = {
    "py": "python", "python3": "python", "fastapi": "python", "django": "python", "flask": "python", "pytest": "python",
    "mlx-lm": "mlx", "mlx_lm": "mlx", "mlx-vlm": "mlx", "mflux": "mlx", "coreml": "mlx",
    "torch": "pytorch", "vllm": "pytorch",
    "swiftui": "swift", "ios": "swift", "xcode": "swift", "uikit": "swift", "appkit": "swift", "macos-swift": "swift",
    "kotlin": "android-kotlin", "android": "android-kotlin", "jetpack-compose": "android-kotlin", "gradle": "android-kotlin",
    "jvm": "java", "maven": "java", "spring": "java", "spring-boot": "java", "springboot": "java",
    ".net": "dotnet", "c#": "dotnet", "csharp": "dotnet", "f#": "dotnet", "fsharp": "dotnet",
    "asp.net": "dotnet", "aspnet": "dotnet", "asp.net-core": "dotnet", "efcore": "dotnet", "ef-core": "dotnet", "blazor": "dotnet", "xunit": "dotnet",
    "reactjs": "react", "react.js": "react", "nextjs": "react", "next.js": "react", "react-native": "react", "jsx": "react", "tsx": "react",
    "ts": "typescript", "vitest": "typescript",
    "js": "javascript", "node": "javascript", "nodejs": "javascript", "node.js": "javascript", "vite": "javascript", "playwright": "javascript",
    "html": "web-html-css", "css": "web-html-css", "scss": "web-html-css", "html-css": "web-html-css", "html/css": "web-html-css",
    "tailwind": "web-html-css", "tailwindcss": "web-html-css", "tailwind-css": "web-html-css",
    "cargo": "rust", "rs": "rust",
    "golang": "go",
    "c": "cpp-c", "c++": "cpp-c", "cpp": "cpp-c", "c/c++": "cpp-c", "c-cpp": "cpp-c", "cmake": "cpp-c", "objc": "cpp-c", "objective-c": "cpp-c",
    "gdscript": "godot", "godot4": "godot", "godot-4": "godot",
    "blender": "blender-3d", "bpy": "blender-3d",
    "unity3d": "unity",
    "flutter": "flutter-dart", "dart": "flutter-dart",
    "rails": "ruby", "ruby-on-rails": "ruby", "homebrew": "ruby",
    "laravel": "php", "mediawiki": "php",
    "phoenix": "elixir",
    "luajit": "lua",
    "cuda": "shaders-gpu", "metal": "shaders-gpu", "wgsl": "shaders-gpu", "glsl": "shaders-gpu", "hlsl": "shaders-gpu", "shaders": "shaders-gpu", "webgpu": "shaders-gpu",
    "terraform": "terraform-iac", "hcl": "terraform-iac", "iac": "terraform-iac", "bicep": "terraform-iac",
    "docker": "docker-devops", "dockerfile": "docker-devops", "docker-compose": "docker-devops",
    "kubernetes": "docker-devops", "k8s": "docker-devops", "github-actions": "docker-devops", "ci-cd": "docker-devops", "devops": "docker-devops",
    "sql": "sql-db", "postgres": "sql-db", "postgresql": "sql-db", "sqlite": "sql-db", "sqlite3": "sql-db", "mysql": "sql-db", "database": "sql-db",
    "r": "r-lang",
    "vue.js": "vue", "vuejs": "vue", "nuxt": "vue", "nuxt.js": "vue",
    "sveltekit": "svelte",
}
_LLM_IGNORED_GENERIC_TAGS: Set[str] = {
    "", "none", "null", "n/a", "na", "unknown", "other", "non_coding", "non-coding", "general",
    "bash", "sh", "zsh", "shell", "powershell", "terminal", "cli", "git", "github", "gitlab",
    "json", "jsonl", "yaml", "yml", "toml", "xml", "markdown", "md", "text", "txt", "csv",
    "linux", "macos", "windows", "unix", "ssh", "http", "https", "rest", "api", "regex",
}
_LLM_SLUG_VALID_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]{0,23}$")


def normalize_llm_tech_tag(raw: Any) -> Optional[str]:
    """Map an LLM-emitted tech stack string onto a canonical collector slug, rejecting generic non-stack labels."""
    if not isinstance(raw, str):
        return None
    s = re.sub(r"\s+", " ", raw.strip().lower())
    if not s or s in _LLM_IGNORED_GENERIC_TAGS:
        return None
    if s in _LLM_CANONICAL_TECH_ALIASES:
        return _LLM_CANONICAL_TECH_ALIASES[s]
    s_dash = s.replace(" ", "-").replace("/", "-")
    if s_dash in _LLM_IGNORED_GENERIC_TAGS:
        return None
    if s_dash in _LLM_CANONICAL_TECH_ALIASES:
        return _LLM_CANONICAL_TECH_ALIASES[s_dash]
    if _LLM_SLUG_VALID_RE.match(s_dash):
        return s_dash
    return None


def normalize_llm_tech_list(raw_list: Any) -> Optional[List[str]]:
    """Return deduplicated canonical tech slugs if `raw_list` is a list, or `None` if absent."""
    if not isinstance(raw_list, list):
        return None
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_list[:20]:
        norm = normalize_llm_tech_tag(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out

PII_CHUNK_SYSTEM = (
    "You are a dedicated full-coverage semantic PII & sensitive-domain scanner for software-agent trajectories "
    "(modeled on Presidio + Faker entity shielding). Inspect EVERY line of this transcript chunk and reply with ONLY JSON:\n"
    '{"pii_clean": <true|false>, '
    '"sensitive_domain": <true|false>, '
    '"pii_findings": ["<category-only description — NEVER echo raw names, companies, or digits here>"], '
    '"pii_replacements": [{"find": "<exact literal substring from chunk, >= 4 chars>", "replace": "<realistic synthetic surrogate>", "category": "<person_name|org_name|location|financial_id|hostname|secret>"}]}\n\n'
    "Rules:\n"
    "1. Ignore programming syntax, C#/TypeScript/Python class/method/package names (`MediatR`, `Polly`, `FluentValidation`, `React`, `Tailwind`, `xUnit`, `Scalar`), UUIDs, git SHAs, and ALREADY-sanitized surrogates (`/workspace/project`, `dev`, `*@example.com`, `*.example.com`, `10.10.0.*`, `GB000000000`, `GB00EXAM*`, `0000_example_doc_id`, `00000000`, `EXAMPLE_REDACTED`, `4111-1111-1111-1111`, `QQ123456C`, `+44 1632 960*`, `REF-0000-*`, `sk-test-0000*`, `sk-ant-test0000*`, `ghp_0000*`, `test_secret_*`, `tok_test_0000*`, `local_dev_pw`).\n"
    "2. Flag `pii_clean: false` and list EVERY exact raw literal in `pii_replacements` if you see ANY real person name (`person_name`), private client/vendor/employer/accountant company (`org_name`), street/postal address (`location`), real bank/tax/VAT/company/invoice number (`financial_id`), private non-example hostname/domain (`hostname`), or live password/credential (`secret`).\n"
    "3. Set `sensitive_domain: true` ONLY if this chunk contains REAL personal or client banking transactions, `.ofx`/bank statements, real tax/VAT accounting filings, real customer/supplier invoices, payroll/HR, medical/legal records, or personal webmail/inbox messages (NOT source code or unit tests for a ledger/billing software project using synthetic test data).\n"
    "4. NEVER repeat raw names or numbers inside `pii_findings`. Keep internal thinking brief (<80 words) and output JSON immediately."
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


_EDIT_SIGNAL_TOOLS = frozenset({
    "edit", "edit_file", "multiedit", "str_replace", "str_replace_editor", "replace_string",
})
_READ_ONLY_SIGNAL_TOOLS = frozenset({"read", "read_file", "view", "view_file", "cat"})
_SEARCH_SIGNAL_TOOLS = frozenset({
    "grep", "rg", "grep_search", "ripgrep", "search_files", "glob", "find_by_name", "list_files", "ls",
})
_WRITE_SIGNAL_TOOLS = frozenset({"write", "write_file", "create", "create_file"})
_READ_TOUCH_SIGNAL_TOOLS = _READ_ONLY_SIGNAL_TOOLS | _SEARCH_SIGNAL_TOOLS | _WRITE_SIGNAL_TOOLS
_FILE_MUTATING_SIGNAL_TOOLS = (
    _WRITE_SIGNAL_TOOLS
    | _EDIT_SIGNAL_TOOLS
    | frozenset({"apply_patch", "patch"})
)
_PATH_ARG_KEYS = ("path", "file_path", "filePath", "Path", "file", "AbsolutePath", "TargetFile", "filename")


def _normalize_signal_path(raw_path: Any) -> str:
    if not isinstance(raw_path, str):
        return ""
    p = raw_path.strip().replace("\\", "/")
    if not p:
        return ""
    while p.startswith("/workspace/project/"):
        p = p[len("/workspace/project/"):]
    if p == "/workspace/project":
        return ""
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _parse_signal_tool_args(raw_args: Any) -> Tuple[Dict[str, Any], str]:
    if isinstance(raw_args, dict):
        obj = raw_args
        norm_str = json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
    elif isinstance(raw_args, str):
        stripped = raw_args.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                obj = parsed
                norm_str = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            else:
                obj = {}
                norm_str = stripped
        except Exception:
            obj = {}
            norm_str = stripped
    else:
        obj = {}
        norm_str = ""
    return obj, hashlib.sha1(norm_str.encode("utf-8", errors="ignore")).hexdigest()


def _extract_signal_file_path(args_obj: Dict[str, Any]) -> str:
    for k in _PATH_ARG_KEYS:
        val = args_obj.get(k)
        if isinstance(val, str) and val.strip():
            norm = _normalize_signal_path(val)
            if norm:
                return norm
    return ""


def _record_search_output_paths(out_text: str, touched_paths: Set[str]) -> None:
    if not out_text:
        return
    for line in out_text.splitlines()[:200]:
        s = line.strip()
        if not s or len(s) > 300:
            continue
        cand = s.split(":", 1)[0].strip() if ":" in s else s
        if not cand or " " in cand:
            continue
        norm = _normalize_signal_path(cand)
        if norm and ("/" in norm or "." in norm):
            touched_paths.add(norm)


_USER_CORRECTION_RE = re.compile(
    r"(?i)(?:^|\b)(?:"
    r"no[,.!]?\s+(?:don't|do\s+not|stop|that'?s|it'?s|wait|revert|undo|not\s+that|actually|instead)"
    r"|that(?:'s|\s+is)\s+(?:wrong|incorrect|broken|not\s+what\s+i|not\s+right)"
    r"|you\s+(?:broke|missed|forgot|changed\s+the\s+wrong|edited\s+the\s+wrong|deleted\s+the\s+wrong)"
    r"|(?:please\s+)?(?:undo|revert)\s+(?:that|this|those|your\s+(?:change|edit|last))"
    r"|still\s+(?:failing|broken|getting\s+the\s+same\s+error|not\s+working)"
    r"|i\s+(?:asked|meant|said)\s+(?:you\s+)?to\b"
    r"|don't\s+(?:touch|edit|modify|change|delete|remove)\b"
    r")"
)

_JSON_TYPE_PY_MAP = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_tool_call_args_against_schema(
    tool_name: str,
    args_obj: Dict[str, Any],
    tool_schemas_by_name: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Lightweight stdlib JSON-Schema validator (NeMo Compass `Tool Issues` signal).
    Returns a list of schema violation codes (empty list = valid)."""
    violations: List[str] = []
    if "__unparseable_arguments__" in args_obj:
        return ["unparseable_arguments"]
    schema = tool_schemas_by_name.get(tool_name) or tool_schemas_by_name.get(tool_name.lower())
    if not isinstance(schema, dict):
        return []
    fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
    params = fn.get("parameters") if isinstance(fn, dict) else None
    if not isinstance(params, dict):
        return []
    req_keys = params.get("required") or []
    for rk in req_keys:
        if isinstance(rk, str) and rk not in args_obj:
            violations.append(f"missing_required:{rk}")
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    for k, v in args_obj.items():
        if k not in props or v is None:
            continue
        expected_t = props[k].get("type") if isinstance(props[k], dict) else None
        if not isinstance(expected_t, str) or expected_t not in _JSON_TYPE_PY_MAP:
            continue
        if expected_t == "integer" and isinstance(v, bool):
            violations.append(f"type_mismatch:{k}:integer")
        elif expected_t == "number" and isinstance(v, bool):
            violations.append(f"type_mismatch:{k}:number")
        elif not isinstance(v, _JSON_TYPE_PY_MAP[expected_t]):
            violations.append(f"type_mismatch:{k}:{expected_t}")
    return violations


def detect_cache_busting(turn_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect mid-session prompt-cache invalidation (`NeMo Compass` Cost Efficiency signal).
    Flags sudden >75% drops in `cache_read_tokens` when context stayed steady or grew."""
    bust_turns: List[int] = []
    prev_cr = 0
    prev_in = 0
    for idx, tm in enumerate(turn_metrics or ()):
        if not isinstance(tm, dict):
            continue
        cr = int(tm.get("cache_read_tokens") or 0)
        in_t = int(tm.get("input_tokens") or 0) + cr
        if prev_cr >= 2000 and in_t >= int(prev_in * 0.80) and cr < int(prev_cr * 0.25):
            bust_turns.append(idx)
        if cr > 0 or in_t > 0:
            prev_cr = cr
            prev_in = in_t
    return {"cache_bust_turns": bust_turns, "cache_bust_count": len(bust_turns)}


def detect_user_corrections(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, int]]:
    """Locate explicit user-correction spans `(rejected_assistant_idx, correction_user_idx, recovery_assistant_idx)`
    for preference-pair mining and NeMo Gym `corrected_turn_item_range`."""
    out: List[Dict[str, int]] = []
    n = len(messages)
    for idx, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        txt = str(m.get("content") or "").strip()
        if len(txt) < 6 or not _USER_CORRECTION_RE.search(txt[:600]):
            continue
        # Find the immediately preceding assistant turn
        rej_idx = -1
        for p in range(idx - 1, -1, -1):
            r = messages[p].get("role")
            if r == "assistant":
                rej_idx = p
                break
            if r == "user":
                break
        if rej_idx < 0:
            continue
        # Find the subsequent recovery assistant turn (before the next user turn)
        rec_idx = -1
        for q in range(idx + 1, n):
            r = messages[q].get("role")
            if r == "user":
                break
            if r == "assistant":
                rec_idx = q
        if rec_idx > idx:
            out.append({
                "rejected_assistant_idx": rej_idx,
                "correction_user_idx": idx,
                "recovery_assistant_idx": rec_idx,
            })
    return out


def detect_trajectory_signals(
    messages: Sequence[Dict[str, Any]],
    tool_outcomes: Optional[Dict[str, str]] = None,
    *,
    verification_info: Optional[Dict[str, Any]] = None,
    tool_definitions: Optional[Sequence[Dict[str, Any]]] = None,
    turn_metrics: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Detect deterministic O(N) trajectory anti-pattern signals."""
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    rust_mode = get_rust_mode("ATC_RUST_CURATION")
    if rust_mode == "on":
        native = get_native_module()
        if native is not None and hasattr(native, "detect_trajectory_signals_json"):
            return json.loads(
                native.detect_trajectory_signals_json(
                    json.dumps(list(messages), ensure_ascii=False),
                    json.dumps(tool_outcomes, ensure_ascii=False) if tool_outcomes is not None else None,
                    json.dumps(verification_info, ensure_ascii=False) if verification_info is not None else None,
                    json.dumps(list(tool_definitions), ensure_ascii=False) if tool_definitions is not None else None,
                    json.dumps(list(turn_metrics), ensure_ascii=False) if turn_metrics is not None else None,
                )
            )
    py_res = _detect_trajectory_signals_py(
        messages,
        tool_outcomes,
        verification_info=verification_info,
        tool_definitions=tool_definitions,
        turn_metrics=turn_metrics,
    )
    if rust_mode == "shadow":
        try:
            native = get_native_module()
            if native is not None and hasattr(native, "detect_trajectory_signals_json"):
                rs_res = json.loads(
                    native.detect_trajectory_signals_json(
                        json.dumps(list(messages), ensure_ascii=False),
                        json.dumps(tool_outcomes, ensure_ascii=False) if tool_outcomes is not None else None,
                        json.dumps(verification_info, ensure_ascii=False) if verification_info is not None else None,
                        json.dumps(list(tool_definitions), ensure_ascii=False) if tool_definitions is not None else None,
                        json.dumps(list(turn_metrics), ensure_ascii=False) if turn_metrics is not None else None,
                    )
                )
                if rs_res != py_res:
                    _rust_log.warning("ATC_RUST_CURATION shadow diff (signals) py=%s rs=%s", py_res, rs_res)
        except Exception as exc:
            _rust_log.warning("ATC_RUST_CURATION shadow error (signals): %s", exc)
    return py_res


def _detect_trajectory_signals_py(
    messages: Sequence[Dict[str, Any]],
    tool_outcomes: Optional[Dict[str, str]] = None,
    *,
    verification_info: Optional[Dict[str, Any]] = None,
    tool_definitions: Optional[Sequence[Dict[str, Any]]] = None,
    turn_metrics: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Pure-Python deterministic O(N) trajectory anti-pattern detector."""
    tool_out_by_id: Dict[str, str] = {}
    tool_msg_err_by_id: Dict[str, bool] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            cid = str(m["tool_call_id"])
            tool_out_by_id[cid] = str(m.get("content") or "")
            tool_msg_err_by_id[cid] = bool(m.get("is_error"))

    effective_outcomes: Dict[str, str] = dict(tool_outcomes) if tool_outcomes is not None else {}

    doom_loop_turns_set: Set[int] = set()
    thrash_turns_set: Set[int] = set()
    blind_edit_turns_set: Set[int] = set()
    invalid_arg_turns_set: Set[int] = set()

    tool_schemas_by_name: Dict[str, Dict[str, Any]] = {}
    for td in tool_definitions or ():
        if not isinstance(td, dict):
            continue
        fn_d = td.get("function") if isinstance(td.get("function"), dict) else td
        nm = str((fn_d or {}).get("name") or "").strip()
        if nm:
            tool_schemas_by_name[nm] = td
            tool_schemas_by_name[nm.lower()] = td

    consec_sig: Optional[Tuple[str, str]] = None
    consec_run: List[Tuple[int, bool, Optional[str]]] = []
    sig_window: Dict[Tuple[str, str], List[Tuple[int, int, bool, Optional[str]]]] = defaultdict(list)

    consec_err_turns: List[int] = []
    touched_paths: Set[str] = set()
    read_counts: Counter = Counter()
    duplicate_read_count = 0
    has_file_mutation = False

    assistant_step_idx = 0

    for msg_idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        if not tcs:
            continue
        assistant_step_idx += 1

        for tc in tcs:
            cid = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            tname_low = str(fn.get("name") or "").strip().lower()
            raw_args = fn.get("arguments", "{}")
            args_obj, args_sha1 = _parse_signal_tool_args(raw_args)
            if tool_schemas_by_name or "__unparseable_arguments__" in args_obj:
                tname_orig = str(fn.get("name") or "").strip()
                if validate_tool_call_args_against_schema(tname_orig, args_obj, tool_schemas_by_name):
                    invalid_arg_turns_set.add(msg_idx)

            has_out = cid in tool_out_by_id if cid else False
            out_text = tool_out_by_id.get(cid, "") if has_out else ""
            out_hash = (
                hashlib.sha1(out_text.strip()[:4000].encode("utf-8", errors="ignore")).hexdigest()
                if has_out
                else None
            )

            if tool_outcomes is not None and cid in tool_outcomes:
                is_err = tool_outcomes[cid] == "error"
            else:
                is_err = tool_msg_err_by_id.get(cid, False)
                if not is_err and tool_outcomes is None and tname_low in SHELL_TOOL_NAMES and out_text:
                    is_err = bool(ERROR_OUTPUT_RE.search(out_text[:1500]))
                if tool_outcomes is None and cid:
                    effective_outcomes[cid] = "error" if is_err else "completed"

            # 1. Doom loop: >= 3 consecutive OR >= 4 within 8-assistant-step sliding window
            sig = (tname_low, args_sha1)
            if sig == consec_sig:
                consec_run.append((msg_idx, is_err, out_hash))
            else:
                consec_sig = sig
                consec_run = [(msg_idx, is_err, out_hash)]

            if len(consec_run) >= 3:
                err_idxs = [mi for mi, e, _ in consec_run if e]
                if len(err_idxs) >= 3:
                    doom_loop_turns_set.update(err_idxs)
                else:
                    by_out: Dict[str, List[int]] = defaultdict(list)
                    for mi, _, oh in consec_run:
                        if oh is not None:
                            by_out[oh].append(mi)
                    for idxs in by_out.values():
                        if len(idxs) >= 3:
                            doom_loop_turns_set.update(idxs)

            win = sig_window[sig]
            win.append((assistant_step_idx, msg_idx, is_err, out_hash))
            min_step = assistant_step_idx - 7
            if win and win[0][0] < min_step:
                win = [item for item in win if item[0] >= min_step]
                sig_window[sig] = win
            if len(win) >= 4:
                win_err_idxs = [mi for _, mi, e, _ in win if e]
                if len(win_err_idxs) >= 4:
                    doom_loop_turns_set.update(win_err_idxs)
                else:
                    win_by_out: Dict[str, List[int]] = defaultdict(list)
                    for _, mi, _, oh in win:
                        if oh is not None:
                            win_by_out[oh].append(mi)
                    for idxs in win_by_out.values():
                        if len(idxs) >= 4:
                            doom_loop_turns_set.update(idxs)

            # 2. Tool thrash: >= 5 consecutive errored tool calls without an intervening success
            if is_err:
                consec_err_turns.append(msg_idx)
                if len(consec_err_turns) >= 5:
                    thrash_turns_set.update(consec_err_turns)
            else:
                consec_err_turns.clear()

            # 3. Edit without read & 4. Redundant reads & 5. Unverified edits
            norm_path = _extract_signal_file_path(args_obj)

            if tname_low in _READ_TOUCH_SIGNAL_TOOLS:
                if norm_path:
                    touched_paths.add(norm_path)
                if tname_low in _SEARCH_SIGNAL_TOOLS and out_text:
                    _record_search_output_paths(out_text, touched_paths)

            if tname_low in _EDIT_SIGNAL_TOOLS:
                if norm_path:
                    if norm_path not in touched_paths:
                        blind_edit_turns_set.add(msg_idx)
                    touched_paths.add(norm_path)

            if tname_low in _READ_ONLY_SIGNAL_TOOLS:
                if norm_path:
                    raw_offset = args_obj.get("offset", args_obj.get("StartLine", args_obj.get("start_line")))
                    raw_limit = args_obj.get("limit", args_obj.get("EndLine", args_obj.get("end_line")))
                    offset = raw_offset if isinstance(raw_offset, (int, float, str, type(None))) else str(raw_offset)
                    limit = raw_limit if isinstance(raw_limit, (int, float, str, type(None))) else str(raw_limit)
                    rkey = (tname_low, norm_path, offset, limit)
                    read_counts[rkey] += 1
                    if read_counts[rkey] >= 3:
                        duplicate_read_count += 1
            elif tname_low in _FILE_MUTATING_SIGNAL_TOOLS:
                if norm_path:
                    for rk in [k for k in read_counts if k[1] == norm_path]:
                        del read_counts[rk]
                else:
                    raw_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    for rk in [k for k in read_counts if k[1] in raw_str or os.path.basename(k[1]) in raw_str]:
                        del read_counts[rk]
            elif tname_low in SHELL_TOOL_NAMES and read_counts:
                cmd = extract_shell_command(tname_low, raw_args if isinstance(raw_args, str) else json.dumps(raw_args))
                if cmd:
                    for rk in [k for k in read_counts if k[1] in cmd or os.path.basename(k[1]) in cmd]:
                        del read_counts[rk]

            if tname_low in _FILE_MUTATING_SIGNAL_TOOLS:
                has_file_mutation = True

    flags: List[str] = []
    doom_loop_turns = sorted(doom_loop_turns_set)
    thrash_turns = sorted(thrash_turns_set)
    blind_edit_turns = sorted(blind_edit_turns_set)
    invalid_arg_turns = sorted(invalid_arg_turns_set)
    cache_bust_info = detect_cache_busting(turn_metrics or ())
    corrected_turns = detect_user_corrections(messages)

    if doom_loop_turns:
        flags.append("doom_loop")
    if thrash_turns:
        flags.append("tool_thrash")
    if blind_edit_turns:
        flags.append("edit_without_read")
    if duplicate_read_count > 0:
        flags.append("redundant_reads")
    if invalid_arg_turns:
        flags.append("invalid_tool_args")
    if cache_bust_info["cache_bust_count"] > 0:
        flags.append("cache_busting")
    if corrected_turns:
        flags.append("user_correction")
    if has_file_mutation:
        verif_obj = verification_info if verification_info is not None else detect_verification(list(messages), effective_outcomes)
        if not verif_obj.get("has_verification"):
            flags.append("unverified_edits")

    return {
        "flags": flags,
        "doom_loop_turns": doom_loop_turns,
        "thrash_turns": thrash_turns,
        "blind_edit_turns": blind_edit_turns,
        "invalid_arg_turns": invalid_arg_turns,
        "duplicate_read_count": duplicate_read_count,
        "cache_bust_turns": cache_bust_info["cache_bust_turns"],
        "cache_bust_count": cache_bust_info["cache_bust_count"],
        "corrected_turns": corrected_turns,
    }


def derive_outcome_and_verdict(
    messages: List[Dict[str, Any]],
    tool_outcomes: Dict[str, str],
    *,
    tool_definitions: Optional[Sequence[Dict[str, Any]]] = None,
    turn_metrics: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Compute (outcome, verification_info, heuristic_judge_verdict)."""
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    rust_mode = get_rust_mode("ATC_RUST_CURATION")
    if rust_mode == "on":
        native = get_native_module()
        if native is not None and hasattr(native, "derive_outcome_and_verdict_json"):
            rs_obj = json.loads(
                native.derive_outcome_and_verdict_json(
                    json.dumps(list(messages), ensure_ascii=False),
                    json.dumps(tool_outcomes, ensure_ascii=False),
                    json.dumps(list(tool_definitions), ensure_ascii=False) if tool_definitions is not None else None,
                    json.dumps(list(turn_metrics), ensure_ascii=False) if turn_metrics is not None else None,
                )
            )
            return rs_obj["outcome"], rs_obj["verification"], rs_obj["verdict"]

    verif = detect_verification(messages, tool_outcomes)
    has_verification = verif["has_verification"]
    sig_info = _detect_trajectory_signals_py(
        messages,
        tool_outcomes,
        verification_info=verif,
        tool_definitions=tool_definitions,
        turn_metrics=turn_metrics,
    )
    sig_flags = sig_info["flags"]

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
    if "doom_loop" in sig_flags or "tool_thrash" in sig_flags:
        score -= 1
        signals.append("doom-loop / tool thrashing detected")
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

    tool_efficiency = (
        "low"
        if any(f in sig_flags for f in ("doom_loop", "tool_thrash", "redundant_reads"))
        else ("high" if tool_calls > 0 and errors == 0 else "medium")
    )
    tool_correctness = (
        "no"
        if (tool_calls > 0 and errors > successes)
        else ("partial" if errors > 0 else "yes")
    )
    goal_completeness = "full" if score >= 4 else ("partial" if score == 3 else "failed")

    verdict = {
        "score": score,
        "completed": bool(substantive and not unresolved and not ended_mid_tool and score >= 3),
        "topic": "",
        "reason": "heuristic: " + ("; ".join(signals) if signals else "standard trajectory"),
        "method": "heuristic",
        "signals": sig_flags,
        "tool_efficiency": tool_efficiency,
        "tool_correctness": tool_correctness,
        "user_frustration": "none",
        "goal_completeness": goal_completeness,
        "_signals_detail": sig_info,
    }
    if rust_mode == "shadow":
        try:
            native = get_native_module()
            if native is not None and hasattr(native, "derive_outcome_and_verdict_json"):
                rs_obj = json.loads(
                    native.derive_outcome_and_verdict_json(
                        json.dumps(list(messages), ensure_ascii=False),
                        json.dumps(tool_outcomes, ensure_ascii=False),
                        json.dumps(list(tool_definitions), ensure_ascii=False) if tool_definitions is not None else None,
                        json.dumps(list(turn_metrics), ensure_ascii=False) if turn_metrics is not None else None,
                    )
                )
                if (rs_obj["outcome"], rs_obj["verification"], rs_obj["verdict"]) != (outcome, verif, verdict):
                    _rust_log.warning(
                        "ATC_RUST_CURATION shadow diff (verdict) py=%s rs=%s",
                        (outcome, verif, verdict),
                        (rs_obj["outcome"], rs_obj["verification"], rs_obj["verdict"]),
                    )
        except Exception as exc:
            _rust_log.warning("ATC_RUST_CURATION shadow error (verdict): %s", exc)
    return outcome, verif, verdict


VALID_TASK_TYPES = {"bugfix", "feature", "refactor", "devops", "testing", "research", "config", "non_coding", "other"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_TOOL_EFFICIENCY = {"high", "medium", "low"}
VALID_TOOL_CORRECTNESS = {"yes", "partial", "no"}
VALID_USER_FRUSTRATION = {"none", "resolved", "unresolved"}
VALID_GOAL_COMPLETENESS = {"full", "partial", "failed"}

PII_SIGNAL_RE = re.compile(
    r"(?i)(?:\b(?:invoice|vat|hmrc|statement|acctid|iban|sort\s*code|payroll|gmail|mail\.google|drive\.google|"
    r"dear\s+[a-z]|kind\s+regards|limited|ltd\b|llc\b|plc\b|account\s*number|remittance)\b|[£€]|\bGBP\b)"
)
PROPER_NOUN_PAIR_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b")
BOILERPLATE_BUILD_LINE_RE = re.compile(
    r"(?i)^\s*(?:Determining projects to restore|Restored\s+/|All projects are up-to-date|"
    r"Build succeeded\.|0 Warning\(s\)|0 Error\(s\)|Time Elapsed\s+\d|node_modules/|dist/assets/)"
)
BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=]{220,}")


def _pii_domain_signal_score(text: str) -> int:
    if not text:
        return 0
    sample = text[:4000]
    score = len(PII_SIGNAL_RE.findall(sample)) * 3
    if "@" in sample and "@example." not in sample:
        score += 4
    score += min(6, len(PROPER_NOUN_PAIR_RE.findall(sample)))
    return score


def _even_indices(total: int, count: int) -> List[int]:
    if total <= 0 or count <= 0:
        return []
    if total <= count:
        return list(range(total))
    if count == 1:
        return [total // 2]
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


def condense_for_judge(
    messages: List[Dict[str, Any]],
    tool_error_count: int,
    max_chars: int = 24000,
    include_pii_samples: bool = True,
    *,
    project: str = "",
    cwd: str = "",
    title: str = "",
) -> str:
    users = [str(m.get("content") or "") for m in messages if m.get("role") == "user" and m.get("content")]
    tool_seq: List[str] = []
    assistant_steps: List[str] = []
    all_tool_outputs: List[Tuple[int, int, str]] = []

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
        elif role == "tool" and include_pii_samples:
            out = str(m.get("content") or "").strip()
            if out:
                sig = _pii_domain_signal_score(out)
                all_tool_outputs.append((idx, sig, f"[ToolOut {idx}] {out[:450]}"))

    # Select up to 16 tool outputs across the ENTIRE session: top 10 highest PII/domain signal + 6 evenly spaced!
    tool_samples: List[str] = []
    if all_tool_outputs:
        top_by_sig = sorted(
            range(len(all_tool_outputs)),
            key=lambda i: (all_tool_outputs[i][1], -i),
            reverse=True,
        )[:10]
        even_pos = _even_indices(len(all_tool_outputs), 6)
        chosen_positions = sorted(set(top_by_sig) | set(even_pos))[:16]
        tool_samples = [all_tool_outputs[i][2] for i in chosen_positions]

    final_msg = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    final = THINK_BLOCK_RE.sub("", str((final_msg or {}).get("content") or "")).strip()

    user_budget = max(1200, max_chars // 5)
    steps_budget = max(1500, int(max_chars * 0.43))
    tools_budget = max(900, int(max_chars * 0.17))
    final_budget = max(1000, max_chars // 5)

    verif_info = detect_verification(messages, {})
    if len(assistant_steps) > 36:
        mid_pool = assistant_steps[12:-12]
        mid_picks = [mid_pool[i] for i in _even_indices(len(mid_pool), 12)]
        sampled_steps = (
            assistant_steps[:12]
            + [f"... (stratified middle sample: {len(mid_picks)} of {len(mid_pool)} middle turns) ..."]
            + mid_picks
            + ["... (tail turns) ..."]
            + assistant_steps[-12:]
        )
    else:
        sampled_steps = assistant_steps

    # Include first 2 + last 2 user turns if multi-turn so late instructions aren't missed
    if len(users) > 4:
        sampled_users = users[:2] + users[-2:]
    else:
        sampled_users = users[:4]

    tech_header = ""
    try:
        from .db import extract_tech_evidence, format_tech_evidence_header

        ev = extract_tech_evidence(messages, project=project, title=title, cwd=cwd)
        tech_header = format_tech_evidence_header(ev, project=project, cwd=cwd, title=title)
    except Exception:
        tech_header = ""

    parts = [
        (
            f"TOTAL MESSAGES: {len(messages)} | TOOL CALLS: {len(tool_seq)} | TOOL ERRORS: {tool_error_count} | "
            f"VERIFICATION DETECTED: {verif_info['has_verification']} ({', '.join(verif_info['methods']) or 'none'})"
        ),
    ]
    if tech_header:
        parts.append(tech_header)
    parts.extend([
        "USER REQUEST(S):\n" + "\n---\n".join(u[: user_budget // max(1, len(sampled_users))] for u in sampled_users)[:user_budget],
        f"TOOL SEQUENCE ({len(tool_seq)}): " + " > ".join(tool_seq[:30] + (["..."] + tool_seq[-30:] if len(tool_seq) > 60 else tool_seq[30:60])),
        "ASSISTANT STEPS & ARGUMENTS (HEAD + MIDDLE + TAIL):\n" + "\n".join(sampled_steps)[:steps_budget],
    ])
    if include_pii_samples and tool_samples:
        parts.append("TOOL OUTPUT SAMPLES (HIGH-SIGNAL + STRATIFIED):\n" + "\n".join(tool_samples)[:tools_budget])
    parts.append("FINAL ASSISTANT MESSAGE:\n" + final[:final_budget])
    return "\n\n".join(parts)[:max_chars]


def condense_for_tech_verify(
    messages: List[Dict[str, Any]],
    *,
    project: str = "",
    cwd: str = "",
    title: str = "",
    topic: str = "",
    judge_reason: str = "",
    task_type: str = "",
    current_tags: Sequence[str] = (),
    max_chars: int = 5600,
) -> str:
    """Build a compact (~3K-5.5K char) 100%-file-coverage evidence digest for fast 1-shot LLM tech-stack verification."""
    from .db import extract_tech_evidence, format_tech_evidence_header

    ev = extract_tech_evidence(messages, project=project, title=title, cwd=cwd, topic=topic)
    ev_header = format_tech_evidence_header(ev, project=project, cwd=cwd, title=title)

    users = [
        str(m.get("content") or "").strip()
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content") or "").strip()
    ]
    asst_samples: List[str] = []
    for idx, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        txt = THINK_BLOCK_RE.sub("", str(m.get("content") or "")).strip()
        calls = m.get("tool_calls") or []
        c_prev = []
        for tc in calls[:4]:
            fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
            c_prev.append(f"{fn.get('name', '?')}({str(fn.get('arguments') or '')[:160]})")
        line = f"[Turn {idx}] "
        if txt:
            line += txt[:280]
        if c_prev:
            line += (" | " if txt else "") + "; ".join(c_prev)
        if txt or c_prev:
            asst_samples.append(line)

    if len(asst_samples) > 12:
        picks = _even_indices(len(asst_samples), 12)
        sampled_asst = [asst_samples[i] for i in picks]
    else:
        sampled_asst = asst_samples

    final_msg = next(
        (
            THINK_BLOCK_RE.sub("", str(m.get("content") or "")).strip()
            for m in reversed(messages)
            if isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content") or "").strip()
        ),
        "",
    )

    meta_lines = [
        f"TASK TYPE: {task_type or 'unknown'} | PRIOR JUDGE TOPIC: {topic or '(none)'}",
        f"PRIOR JUDGE SUMMARY: {judge_reason or '(none)'}",
        f"HEURISTIC CANDIDATE TAGS: {', '.join(current_tags) if current_tags else '(none)'}",
    ]
    blocks = [
        "\n".join(meta_lines),
        ev_header,
        "INITIAL USER PROMPT:\n" + (users[0][:900] if users else "(none)"),
    ]
    if len(users) > 1:
        blocks.append("LAST USER PROMPT:\n" + users[-1][:500])
    if sampled_asst:
        blocks.append("SAMPLED ASSISTANT & TOOL ACTIONS:\n" + "\n".join(sampled_asst)[:2000])
    if final_msg:
        blocks.append("FINAL ASSISTANT RESPONSE:\n" + final_msg[:800])
    return "\n\n".join(b for b in blocks if b)[:max_chars]


def parse_tech_verify_verdict(text: str, model_name: str = "") -> Optional[Dict[str, Any]]:
    m = JSON_BLOCK_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_stacks = obj.get("tech_stacks")
    if raw_stacks is None:
        raw_stacks = obj.get("tech_tags")
    stacks = normalize_llm_tech_list(raw_stacks)
    if stacks is None:
        return None
    return {
        "tech_stacks": stacks,
        "reason": str(obj.get("reason") or "")[:300],
        "model": model_name,
    }


NORM_DOM_REF_RE = re.compile(r"\b(?:ref|uid)[_=-]?\d+(?:_\d+)?\b")
LONG_LINE_PII_SIGNAL_RE = re.compile(
    r"(?i)(?:@|https?://|/users/|/home/|\\users\\|"
    r"\b(?:name|author|owner|client|company|ltd|limited|inc|gmbh|corp|email|phone|mobile|tel|"
    r"address|street|road|postcode|iban|vat|utr|hmrc|invoice|account|secret|token|apikey|api_key|password|passwd|bearer)\b)"
)


def _compact_oversized_machine_line(line: str, max_line_chars: int = 2500) -> str:
    """Compact 10KB-500KB single-line minified JS/JSON/SVG/hex tool dumps so they don't explode
    a coding session into 1,000+ redundant LLM chunks, while preserving head, tail, and +/-140-char
    context windows around every PII/identity/secret signal inside the line."""
    if len(line) <= max_line_chars:
        return line
    head_end = 900
    tail_start = max(head_end, len(line) - 500)
    spans: List[Tuple[int, int]] = []
    for m in LONG_LINE_PII_SIGNAL_RE.finditer(line, head_end, tail_start):
        s = max(head_end, m.start() - 140)
        e = min(tail_start, m.end() + 140)
        if spans and s <= spans[-1][1] + 40:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
        if len(spans) >= 8:
            break
    parts = [line[:head_end]]
    for s, e in spans:
        parts.append(line[s:e])
    parts.append(line[tail_start:])
    return " ...<MACHINE_BLOB_ELIDED>... ".join(parts)


def _clean_text_for_pii_scan(raw: str, seen_long_lines: Optional[ set ] = None) -> str:
    if not raw:
        return ""
    cleaned = BASE64_BLOB_RE.sub("<BASE64_BLOB>", raw)
    kept_lines: List[str] = []
    for line in cleaned.splitlines():
        if BOILERPLATE_BUILD_LINE_RE.match(line):
            continue
        if len(line) > 2500:
            line = _compact_oversized_machine_line(line)
        if seen_long_lines is not None:
            stripped = line.strip()
            if len(stripped) >= 20:
                dedup_key = NORM_DOM_REF_RE.sub("REF", stripped)
                if dedup_key in seen_long_lines:
                    continue
                seen_long_lines.add(dedup_key)
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def build_pii_scan_chunks(
    messages: List[Dict[str, Any]],
    chunk_chars: int = 28000,
) -> Tuple[List[str], bool]:
    """Build 100%-unique-line sliding chunks across ALL user prompts, assistant turns, thinking blocks,
    tool call arguments, and tool outputs so zero middle turns are ever skipped during PII scanning,
    while deduplicating repeated DOM/file-read lines across turns for 5-8x faster scanning.
    Returns `(chunks, needs_multi_pass)`."""
    chunk_chars = max(6000, int(chunk_chars))
    segments: List[str] = []
    had_truncation_vs_pass1 = len(messages) > 20
    seen_long_lines: set = set()

    for idx, m in enumerate(messages):
        role = str(m.get("role") or "unknown")
        pieces: List[str] = []
        reasoning = _clean_text_for_pii_scan(str(m.get("reasoning_content") or ""), seen_long_lines)
        if reasoning:
            if len(reasoning) > 400:
                had_truncation_vs_pass1 = True
            pieces.append(f"[Think {idx}] {reasoning}")
        content = _clean_text_for_pii_scan(str(m.get("content") or ""), seen_long_lines)
        if content:
            if (role == "assistant" and len(content) > 600) or (role == "tool" and len(content) > 450):
                had_truncation_vs_pass1 = True
            pieces.append(f"[{role.upper()} {idx}] {content}")
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "?")
                targs = _clean_text_for_pii_scan(str(fn.get("arguments") or ""), seen_long_lines)
                if len(targs) > 350:
                    had_truncation_vs_pass1 = True
                if targs:
                    pieces.append(f"[ToolCall {idx}:{tname}] {targs}")
        if not pieces:
            continue
        block = "\n".join(pieces)
        # Split any single oversized block cleanly along line/chunk boundaries
        if len(block) <= chunk_chars:
            segments.append(block)
        else:
            had_truncation_vs_pass1 = True
            start = 0
            while start < len(block):
                end = min(len(block), start + chunk_chars)
                if end < len(block):
                    nl = block.rfind("\n", start + chunk_chars // 2, end)
                    if nl > start:
                        end = nl + 1
                segments.append(block[start:end])
                start = end

    chunks: List[str] = []
    cur_buf: List[str] = []
    cur_len = 0
    for seg in segments:
        sep_len = 2 if cur_buf else 0
        if cur_buf and (cur_len + sep_len + len(seg) > chunk_chars):
            chunks.append("\n\n".join(cur_buf))
            cur_buf = [seg]
            cur_len = len(seg)
        else:
            cur_buf.append(seg)
            cur_len += sep_len + len(seg)
    if cur_buf:
        chunks.append("\n\n".join(cur_buf))

    needs_multi_pass = bool(len(chunks) > 1 or had_truncation_vs_pass1)
    return chunks, needs_multi_pass


def _extract_replacements_list(raw_repls: Any, limit: int = 60) -> List[Dict[str, str]]:
    replacements: List[Dict[str, str]] = []
    if not isinstance(raw_repls, list):
        return replacements
    for r in raw_repls[:limit]:
        if isinstance(r, dict) and r.get("find"):
            find_val = str(r["find"]).strip()[:120]
            if len(find_val) >= 4:
                replacements.append({
                    "find": find_val,
                    "replace": str(r.get("replace") or "").strip()[:80],
                    "category": str(r.get("category") or "semantic_pii").strip()[:40],
                })
    return replacements


def parse_pii_chunk_verdict(text: str) -> Optional[Dict[str, Any]]:
    m = JSON_BLOCK_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    replacements = _extract_replacements_list(obj.get("pii_replacements"), limit=60)
    raw_clean = obj.get("pii_clean")
    pii_clean = bool(raw_clean) if isinstance(raw_clean, bool) else (len(replacements) == 0)
    if replacements:
        pii_clean = False
    sensitive_domain = bool(obj.get("sensitive_domain", False))
    raw_findings = obj.get("pii_findings")
    findings = [str(x)[:200] for x in raw_findings[:15]] if isinstance(raw_findings, list) else []
    if pii_clean and not sensitive_domain:
        findings = []
        replacements = []
    return {
        "pii_clean": pii_clean,
        "sensitive_domain": sensitive_domain,
        "pii_findings": findings,
        "pii_replacements": replacements,
    }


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
    sensitive_domain = bool(obj.get("sensitive_domain", False))
    int_score = int(score)
    if ttype == "non_coding":
        int_score = min(int_score, 2)
    replacements = _extract_replacements_list(obj.get("pii_replacements"), limit=60)
    pii_clean = obj.get("pii_clean")
    if not isinstance(pii_clean, bool):
        pii_clean = len(replacements) == 0
    if replacements:
        pii_clean = False
    raw_findings = obj.get("pii_findings")
    findings = [str(x)[:200] for x in raw_findings[:20]] if isinstance(raw_findings, list) else []
    if pii_clean and not sensitive_domain:
        findings = []
        replacements = []
    completed = bool(obj.get("completed"))
    tool_eff = str(obj.get("tool_efficiency") or "").lower().strip()
    if tool_eff not in VALID_TOOL_EFFICIENCY:
        tool_eff = "high" if int_score >= 4 else "medium"
    tool_corr = str(obj.get("tool_correctness") or "").lower().strip()
    if tool_corr not in VALID_TOOL_CORRECTNESS:
        tool_corr = "yes" if int_score >= 4 else "partial"
    user_frust = str(obj.get("user_frustration") or "").lower().strip()
    if user_frust not in VALID_USER_FRUSTRATION:
        user_frust = "none"
    goal_comp = str(obj.get("goal_completeness") or "").lower().strip()
    if goal_comp not in VALID_GOAL_COMPLETENESS:
        goal_comp = "full" if completed else "partial"
    tech_stacks = normalize_llm_tech_list(obj.get("tech_stacks"))
    if ttype == "non_coding" and tech_stacks is not None:
        tech_stacks = []
    res_verdict: Dict[str, Any] = {
        "score": int_score,
        "completed": completed,
        "task_type": ttype,
        "difficulty": diff,
        "sensitive_domain": sensitive_domain,
        "topic": str(obj.get("topic", ""))[:90],
        "reason": str(obj.get("reason", ""))[:350],
        "tool_efficiency": tool_eff,
        "tool_correctness": tool_corr,
        "user_frustration": user_frust,
        "goal_completeness": goal_comp,
        "pii_clean": pii_clean,
        "pii_findings": findings,
        "pii_replacements": replacements,
        "method": "llm",
        "model": model_name,
    }
    if tech_stacks is not None:
        res_verdict["tech_stacks"] = tech_stacks
    return res_verdict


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
        max_pii_chunks: int = 128,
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
        raw_mpc = int(max_pii_chunks if max_pii_chunks is not None else 128)
        self.max_pii_chunks = 10000 if raw_mpc <= 0 else max(1, raw_mpc)
        self._tls_local = threading.local()
        self._parsed_url = urllib.parse.urlsplit(self.url)

    def _get_keepalive_conn(self) -> http.client.HTTPConnection:
        p = self._parsed_url
        scheme = (p.scheme or "http").lower()
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if scheme == "https" else 80)
        key = (scheme, host, port)
        conn = getattr(self._tls_local, "conn", None)
        conn_key = getattr(self._tls_local, "conn_key", None)
        if conn is not None and conn_key == key:
            return conn
        self._close_keepalive_conn()
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=self.timeout, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        self._tls_local.conn = conn
        self._tls_local.conn_key = key
        return conn

    def _close_keepalive_conn(self) -> None:
        conn = getattr(self._tls_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._tls_local.conn = None
        self._tls_local.conn_key = None

    def _post_json_keepalive(self, body: bytes) -> Dict[str, Any]:
        p = self._parsed_url
        req_path = p.path or "/"
        if p.query:
            req_path = f"{req_path}?{p.query}"
        headers = {**self._headers(), "Connection": "keep-alive"}
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            conn = self._get_keepalive_conn()
            try:
                conn.request("POST", req_path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        self.url, status, resp.reason, resp.headers, io.BytesIO(raw)
                    )
                return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError:
                raise
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                ConnectionResetError,
                BrokenPipeError,
            ) as exc:
                self._close_keepalive_conn()
                last_exc = exc
                if attempt == 0:
                    continue
                raise
            except Exception:
                self._close_keepalive_conn()
                raise
        raise last_exc or RuntimeError("keep-alive request failed")

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "JudgeClient":
        raw_sp = str(cfg.get("system_prompt") or "").strip()
        if raw_sp in (LEGACY_JUDGE_SYSTEM_V1, LEGACY_JUDGE_SYSTEM_V2, LEGACY_JUDGE_SYSTEM_V3):
            raw_sp = JUDGE_SYSTEM
        raw_mpc = cfg.get("max_pii_chunks")
        mpc = 128 if raw_mpc is None else int(raw_mpc)
        return cls(
            base_url=str(cfg.get("base_url") or DEFAULT_BASE_URL),
            model=str(cfg.get("model") or "GLM-5.3-Flash-EXL3"),
            api_key=cfg.get("api_key") or None,
            reasoning_effort=str(cfg.get("reasoning_effort") or "low"),
            max_chars=int(cfg.get("max_input_chars") or 24000),
            enable_pii_audit=bool(cfg.get("enable_pii_audit", True)),
            system_prompt=raw_sp or None,
            max_pii_chunks=mpc,
        )

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def probe_reachable(self, timeout_sec: float = 2.0) -> Tuple[bool, str]:
        """Fast non-destructive HTTP/TCP preflight against `/models` so background sweeps skip cleanly
        when no Local/API LLM Judge server is running instead of failing every session in a batch."""
        if not self.base_url or self.base_url.strip().lower() in ("none", "off", "disabled"):
            return False, "empty or disabled base_url"
        req = urllib.request.Request(self.models_url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=max(0.5, float(timeout_sec))) as resp:
                _ = getattr(resp, "status", 200)
            return True, ""
        except urllib.error.HTTPError:
            # Server accepted TCP + HTTP (e.g. 401/404 on /models while /chat/completions is active)
            return True, ""
        except Exception as exc:
            return False, str(exc)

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
        try:
            return self._post_json_keepalive(body)
        except urllib.error.HTTPError as err:
            # Automatic fallback if a newly configured model/backend rejects `reasoning_effort` or `response_format`
            if err.code in (400, 422) and ("reasoning_effort" in payload or "response_format" in payload):
                fallback = {k: v for k, v in payload.items() if k not in ("reasoning_effort", "response_format")}
                return self._post_json_keepalive(json.dumps(fallback).encode("utf-8"))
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

    def verify_tech_stacks(
        self,
        messages: List[Dict[str, Any]],
        *,
        project: str = "",
        cwd: str = "",
        title: str = "",
        topic: str = "",
        judge_reason: str = "",
        task_type: str = "",
        current_tags: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """Fast 1-shot LLM tech-stack SFT-relevance verifier (~1.2K input tokens, ~60 output tokens, zero PII/score mutation)."""
        digest = condense_for_tech_verify(
            messages,
            project=project,
            cwd=cwd,
            title=title,
            topic=topic,
            judge_reason=judge_reason,
            task_type=task_type,
            current_tags=current_tags,
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 384,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": TECH_VERIFY_SYSTEM},
                {"role": "user", "content": digest},
            ],
        }
        if self.reasoning_effort and self.reasoning_effort != "default":
            payload["reasoning_effort"] = self.reasoning_effort
        for attempt in range(2):
            try:
                data = self._post_chat(payload)
                reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                parsed = parse_tech_verify_verdict(THINK_BLOCK_RE.sub("", reply), model_name=self.model)
                if parsed is not None:
                    if str(task_type or "").strip().lower() == "non_coding":
                        parsed["tech_stacks"] = []
                    return parsed
            except Exception:
                if attempt == 1:
                    raise
        return None

    def scan_pii_chunk(self, chunk_text: str, chunk_idx: int, total_chunks: int) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": PII_CHUNK_SYSTEM},
                {
                    "role": "user",
                    "content": f"TRANSCRIPT CHUNK {chunk_idx + 1} OF {total_chunks}:\n\n{chunk_text}",
                },
            ],
        }
        if self.reasoning_effort and self.reasoning_effort != "default":
            payload["reasoning_effort"] = self.reasoning_effort
        for attempt in range(2):
            try:
                data = self._post_chat(payload)
                reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                parsed = parse_pii_chunk_verdict(THINK_BLOCK_RE.sub("", reply))
                if parsed is not None:
                    return parsed
            except Exception:
                if attempt == 1:
                    raise
        return None

    def judge_messages(
        self,
        messages: List[Dict[str, Any]],
        tool_error_count: int = 0,
        chunk_workers: int = 1,
        progress_cb: Optional[Any] = None,
        skip_pass2_if_unusable: bool = False,
        cancel_check: Optional[Any] = None,
        *,
        project: str = "",
        cwd: str = "",
        title: str = "",
        known_clean_chunk_hashes: Optional[Sequence[str]] = None,
        chunk_semaphore: Optional[threading.Semaphore] = None,
    ) -> Optional[Dict[str, Any]]:
        condensed = condense_for_judge(
            messages,
            tool_error_count,
            max_chars=self.max_chars,
            include_pii_samples=self.enable_pii_audit,
            project=project,
            cwd=cwd,
            title=title,
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 1500,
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
        if not verdict:
            return None
        if not self.enable_pii_audit:
            verdict["pii_clean"] = True
            verdict["sensitive_domain"] = False
            verdict["pii_findings"] = []
            verdict["pii_replacements"] = []
            verdict["pii_chunks_scanned"] = 0
            verdict["pii_chunks_total"] = 0
            verdict["pii_full_coverage"] = False
            return verdict

        # Short-circuit Pass 2 if Pass 1 already determined this trajectory is non-coding or a sensitive personal/admin domain
        # (it will remain Quarantined / excluded from coding exports regardless, so scanning 10-128 chunks wastes GPU queue time).
        if skip_pass2_if_unusable and (
            bool(verdict.get("sensitive_domain"))
            or str(verdict.get("task_type") or "") == "non_coding"
            or int(verdict.get("score") or 3) <= 2
        ):
            verdict["pii_chunks_scanned"] = 0
            verdict["pii_chunks_total"] = 0
            verdict["pii_full_coverage"] = False
            verdict["pii_pass2_skipped"] = (
                "sensitive_domain"
                if verdict.get("sensitive_domain")
                else ("non_coding" if str(verdict.get("task_type") or "") == "non_coding" else "low_score_quarantined")
            )
            return verdict

        # Pass 2: SparkShield-style Full-Coverage Chunked Semantic PII Sweep across 100% of unique middle turns & tool outputs
        chunk_budget = max(12000, min(36000, int((self.max_chars or 24000) * 1.25)))
        chunks, needs_multi_pass = build_pii_scan_chunks(messages, chunk_chars=chunk_budget)
        total_chunks = max(1, len(chunks))

        if not needs_multi_pass:
            verdict["pii_chunks_scanned"] = total_chunks
            verdict["pii_chunks_total"] = total_chunks
            verdict["pii_full_coverage"] = True
            return verdict

        all_repls: List[Dict[str, str]] = list(verdict.get("pii_replacements") or [])
        seen_repl_keys = {(r["find"].lower(), r["category"].lower()) for r in all_repls}
        all_findings: List[str] = list(verdict.get("pii_findings") or [])
        seen_findings = {f.lower() for f in all_findings}
        any_pii = not bool(verdict.get("pii_clean", True))
        any_sensitive_domain = bool(verdict.get("sensitive_domain", False))

        chunks_to_scan = chunks[: self.max_pii_chunks]
        chunk_hashes = [hashlib.sha256(ct.encode("utf-8", errors="ignore")).hexdigest()[:20] for ct in chunks_to_scan]
        known_clean_set = {str(h) for h in (known_clean_chunk_hashes or ()) if h}
        scanned_ok = 0
        chunk_results: List[Optional[Dict[str, Any]]] = [None] * len(chunks_to_scan)
        active_indices: List[int] = []
        clean_chunk_hashes_out: List[str] = []
        for i, ct in enumerate(chunks_to_scan):
            if len(ct.strip()) < 16:
                scanned_ok += 1
            elif chunk_hashes[i] in known_clean_set:
                scanned_ok += 1
                clean_chunk_hashes_out.append(chunk_hashes[i])
            else:
                active_indices.append(i)
        if active_indices and callable(progress_cb):
            progress_cb(0, len(active_indices))

        def _scan_one_chunk(idx: int) -> Optional[Dict[str, Any]]:
            if chunk_semaphore is not None:
                with chunk_semaphore:
                    return self.scan_pii_chunk(chunks_to_scan[idx], idx, len(chunks))
            return self.scan_pii_chunk(chunks_to_scan[idx], idx, len(chunks))

        if chunk_workers > 1 and len(active_indices) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            done_chunks = 0
            with ThreadPoolExecutor(max_workers=min(4, chunk_workers)) as pool:
                futs = {
                    pool.submit(_scan_one_chunk, i): i
                    for i in active_indices
                }
                for fut in as_completed(futs):
                    i = futs[fut]
                    done_chunks += 1
                    if callable(cancel_check) and cancel_check():
                        for pending_f in futs:
                            pending_f.cancel()
                        verdict["pii_cancelled"] = True
                        return verdict
                    try:
                        chunk_results[i] = fut.result()
                    except Exception:
                        chunk_results[i] = None
                    if callable(progress_cb):
                        progress_cb(done_chunks, len(active_indices))
        else:
            for step_n, i in enumerate(active_indices, start=1):
                if callable(cancel_check) and cancel_check():
                    verdict["pii_cancelled"] = True
                    return verdict
                try:
                    chunk_results[i] = _scan_one_chunk(i)
                except Exception:
                    chunk_results[i] = None
                if callable(progress_cb):
                    progress_cb(step_n, len(active_indices))

        for i in active_indices:
            cv = chunk_results[i]
            if cv is None:
                continue
            scanned_ok += 1
            if not cv["pii_clean"]:
                any_pii = True
            if cv.get("sensitive_domain"):
                any_sensitive_domain = True
            if cv.get("pii_clean") and not cv.get("sensitive_domain"):
                clean_chunk_hashes_out.append(chunk_hashes[i])
            for f in cv.get("pii_findings") or []:
                fl = f.strip()
                if fl and fl.lower() not in seen_findings:
                    seen_findings.add(fl.lower())
                    all_findings.append(fl)
            for r in cv.get("pii_replacements") or []:
                rk = (r["find"].lower(), r["category"].lower())
                if rk not in seen_repl_keys:
                    seen_repl_keys.add(rk)
                    all_repls.append(r)
                    any_pii = True

        full_coverage = (scanned_ok == len(chunks)) and (len(chunks_to_scan) == len(chunks))
        verdict["pii_clean"] = not any_pii
        verdict["sensitive_domain"] = any_sensitive_domain
        verdict["pii_findings"] = all_findings[:30]
        verdict["pii_replacements"] = all_repls[:200]
        verdict["pii_chunks_scanned"] = scanned_ok
        verdict["pii_chunks_total"] = len(chunks)
        verdict["pii_full_coverage"] = full_coverage
        if clean_chunk_hashes_out:
            verdict["pii_clean_chunk_hashes"] = list(dict.fromkeys(clean_chunk_hashes_out))[:256]
        return verdict
