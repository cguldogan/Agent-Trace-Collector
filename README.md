# Agent Trace Collector — Multi-Agent SFT Dataset Platform

[![CI](https://github.com/cguldogan/Agent-Trace-Collector/actions/workflows/ci.yml/badge.svg)](https://github.com/cguldogan/Agent-Trace-Collector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/cguldogan/Agent-Trace-Collector?color=58a6ff&label=release)](https://github.com/cguldogan/Agent-Trace-Collector/releases)
[![GHCR Package](https://img.shields.io/badge/GHCR-ghcr.io%2Fcguldogan%2Fagent--trace--collector-bc8cff?logo=docker&logoColor=white)](https://github.com/cguldogan/Agent-Trace-Collector/pkgs/container/agent-trace-collector)
[![Docs / Pages](https://img.shields.io/badge/Website-GitHub%20Pages-3fb950)](https://cguldogan.github.io/Agent-Trace-Collector/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Continuously archives coding-agent trajectories from **19 coding agents** (**Claude Code**, **Codex**, **OpenCode**, **Kilo Code**, **Oh-My-Pi (`omp`)**, **Pi**, **Antigravity CLI & Desktop**, **GitHub Copilot CLI**, **Hermes**, **ZCode**, **Cline**, **Gemini CLI**, **Goose**, **Crush**, **Kimi Code**, **Qwen Code**, **Mistral Vibe**, **OpenHands**, and **OpenClaw**) into **PostgreSQL 16 (`JSONB`)** via a single standalone **Pure Rust binary (`atc`)** (~5 MiB steady-state web RAM, ~39 MiB idle worker RAM, zero Python or OpenSSL runtime dependencies) — scrubbing PII/secrets *before* database storage using SIMD format-preserving surrogates, curating with an optional web-configurable **Local LLM Judge & Semantic PII Auto-Scrubber** *(or running 100% LLM-free in deterministic heuristic mode)*, and exporting validated datasets across **17 post-training formats + native Apache Parquet + 6 NVIDIA-NeMo YAML config sidecars** ready for **NVIDIA CUDA (NeMo / TRL / Unsloth / Axolotl / LLaMA-Factory / veRL)** and **Apple Silicon (`mlx_lm.lora`)**.

![Agent Trace Collector — Corpus Overview Dashboard](docs/assets/dashboard-overview.jpg)
*Corpus Overview Dashboard — multi-agent trajectory archiving & CLI cleanup rescue, SFT-Safe Privacy Firewall scrubbing, 1–5★ quality distribution, clickable Tech Stack Pins, anti-pattern health checks, and API-equivalent spend & prompt-cache savings.*

---

## Quick Start

### Option A — 1-Prompt Install with Your AI Coding Agent

Paste this single prompt into **Claude Code**, **Codex**, **OpenCode**, **Kilo Code**, **Antigravity / Gemini CLI**, **Oh-My-Pi (`omp`)**, **GitHub Copilot CLI**, **Cursor**, or **Windsurf**:

```text
Install and start https://github.com/cguldogan/Agent-Trace-Collector on my machine by following the "AI Agent Autonomous Install Playbook" in its README.md: verify Docker is running, pre-create user-owned trace directories, generate random secrets in .env, auto-detect if I have a local OpenAI-compatible LLM running (Ollama :11434, LiteLLM :4000, LM Studio :1234/:3456, vLLM :8000) or set LLM_ENABLED=false for Heuristic-Only Mode if none is running, launch the stack, verify /healthz and /api/stats, and share my live dashboard URL.
```

<details>
<summary><strong>🤖 AI Agent Autonomous Install Playbook (Machine-Readable Step-by-Step)</strong></summary>

If you are an AI coding agent asked to install or start **Agent Trace Collector**, execute these exact non-interactive steps:

1. **Preflight Checks (`docker` & port `8430`):**
   - Run `docker info >/dev/null && docker compose version`. (On macOS, if the daemon is stopped, launch OrbStack / Docker Desktop first and wait until `docker info` succeeds.)
   - Check if host port `8430` is free (`lsof -iTCP:8430 -sTCP:LISTEN` or `ss -ltnp | grep :8430`).
2. **Pre-Create User-Owned Host Trace Directories (Critical on Linux):**
   - Run as the normal user **before** `docker compose up` so `dockerd` never creates `root`-owned folders in `$HOME`:
     ```bash
     mkdir -p ~/.claude/projects ~/.codex ~/.local/share/opencode ~/.local/share/kilo ~/.omp ~/.gemini/antigravity-cli/brain ~/.gemini/antigravity/brain ~/.copilot ~/.hermes ~/.zcode ~/.cline ~/.pi ~/.gemini/tmp ~/.local/share/goose ~/.local/share/crush ~/.kimi ~/.qwen ~/.vibe ~/.openhands ~/.openclaw
     ```
3. **Clone & Bootstrap `.env` Non-Interactively (Secrets + Auto-Detect Local LLM vs Heuristic Mode):**
   ```bash
   git clone https://github.com/cguldogan/Agent-Trace-Collector.git ~/src/agent-trace-collector
   cd ~/src/agent-trace-collector
   cp -n .env.example .env
   python3 - <<'PY'
   import json, pathlib, secrets, urllib.request

   env_path = pathlib.Path(".env")
   txt = env_path.read_text(encoding="utf-8")
   txt = txt.replace("replace-with-32-char-random-hex-token", secrets.token_hex(16))
   txt = txt.replace("replace-with-random-surrogate-hmac-salt", secrets.token_hex(16))
   txt = txt.replace("POSTGRES_PASSWORD=traces_local_pw", f"POSTGRES_PASSWORD={secrets.token_hex(12)}")

   # Auto-detect any running local OpenAI-compatible LLM server for optional Judge mode
   detected_url, detected_model = "", ""
   for port in (4000, 11434, 1234, 3456, 8000):
       try:
           with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1.2) as r:
               data = json.loads(r.read().decode("utf-8"))
               models = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
               if models:
                   detected_url = f"http://host.docker.internal:{port}/v1"
                   detected_model = models[0]
                   break
       except Exception:
           continue

   if detected_url and detected_model:
       txt = txt.replace("LLM_ENABLED=true", "LLM_ENABLED=true")
       txt = txt.replace("LLM_BASE_URL=http://host.docker.internal:4000/v1", f"LLM_BASE_URL={detected_url}")
       txt = txt.replace("LLM_MODEL=GLM-5.3-Flash-EXL3", f"LLM_MODEL={detected_model}")
       print(f"Detected local LLM Judge: {detected_model} @ {detected_url}")
   else:
       txt = txt.replace("LLM_ENABLED=true", "LLM_ENABLED=false")
       print("No local LLM endpoint detected -> configured LLM_ENABLED=false (100% deterministic Heuristic-Only Mode)")

   env_path.write_text(txt, encoding="utf-8")
   PY
   ```
4. **Start Stack (Prebuilt GHCR Image or Local Build) & Verify Health:**
   ```bash
   # Pull prebuilt multi-arch image (linux/amd64 + linux/arm64) or fall back to local build:
   COLLECTOR_IMAGE=ghcr.io/cguldogan/agent-trace-collector:latest docker compose pull || true
   COLLECTOR_IMAGE=ghcr.io/cguldogan/agent-trace-collector:latest docker compose up -d --build

   # Wait for HTTP healthcheck & trigger immediate background ingestion scan:
   for i in 1 2 3 4 5 6 7 8 9 10; do
     curl -fsS http://127.0.0.1:8430/healthz >/dev/null 2>&1 && break
     sleep 1
   done
   curl -fsS -X POST http://127.0.0.1:8430/api/wake -H "Content-Type: application/json" -d '{}'
   curl -fsS http://127.0.0.1:8430/api/stats | python3 -c "import json,sys; d=json.load(sys.stdin); t=d.get('totals',{}); print('Dashboard ready at http://127.0.0.1:8430 | Sessions:', t.get('total_sessions',0), '| Scoring:', 'LLM Judge' if d.get('llm_config',{}).get('enabled') else 'Heuristic-Only')"
   ```
5. **Optional Follow-Ups (Only When Requested by User):**
   - **LAN / Phone / Tailscale Browser-Trusted HTTPS:** Set `BIND_HOST=0.0.0.0` in `.env`, run `docker compose up -d web`, then run `./scripts/setup-trusted-ssl.sh --tailscale` (Let's Encrypt `*.ts.net`) or `./scripts/setup-trusted-ssl.sh --trust-macos` (365-day Local Root CA + iOS `.mobileconfig`).
   - **Real-Time `<1s` Claude Code Hook:** Add `~/src/agent-trace-collector/hooks/notify-collector.sh` to `Stop` / `SessionEnd` in `~/.claude/settings.json`.

</details>

### Option B — Manual 30-Second Quick Start

```bash
git clone https://github.com/cguldogan/Agent-Trace-Collector.git
cd Agent-Trace-Collector

# 1. Pre-create user-owned trace dirs & generate .env with random INGEST_TOKEN / salt
mkdir -p ~/.claude/projects ~/.codex ~/.local/share/opencode ~/.local/share/kilo ~/.omp ~/.gemini/antigravity-cli/brain ~/.gemini/antigravity/brain ~/.copilot ~/.hermes ~/.zcode ~/.cline ~/.pi ~/.gemini/tmp ~/.local/share/goose ~/.local/share/crush ~/.kimi ~/.qwen ~/.vibe ~/.openhands ~/.openclaw
cp -n .env.example .env
python3 -c '
import pathlib, secrets
p = pathlib.Path(".env")
t = p.read_text()
t = t.replace("replace-with-32-char-random-hex-token", secrets.token_hex(16))
t = t.replace("replace-with-random-surrogate-hmac-salt", secrets.token_hex(16))
p.write_text(t)
'

# 2. Build & start PostgreSQL 16, background collector worker, and Web UI
docker compose up -d --build
open http://127.0.0.1:8430
```

**Or pull the prebuilt multi-arch (`linux/amd64` + `linux/arm64`) image from GitHub Container Registry (GHCR):**

```bash
COLLECTOR_IMAGE=ghcr.io/cguldogan/agent-trace-collector:latest docker compose pull
COLLECTOR_IMAGE=ghcr.io/cguldogan/agent-trace-collector:latest docker compose up -d
```

- **Web UI & REST API:** `http://127.0.0.1:8430` (or browser-trusted HTTPS across LAN / Tailscale via `./scripts/setup-trusted-ssl.sh --trust-macos` or `--tailscale` when `BIND_HOST=0.0.0.0` in `.env`)
- **PostgreSQL 16:** `postgresql://traces:<POSTGRES_PASSWORD>@127.0.0.1:5433/agent_traces` (always bound strictly to `127.0.0.1`)

---

## Running Without an LLM Judge (Heuristic-Only Mode)

An external or local LLM Judge endpoint is **completely optional**. If you do not run a local OpenAI-compatible server (vLLM, TabbyAPI/EXL3, llama.cpp, Ollama, LiteLLM) or prefer zero background model inference:

1. **Via `.env`:** Set `LLM_ENABLED=false` in `.env` before starting `docker compose up -d`.
2. **Live in the Web UI:** Open the **`Local LLM Judge & PII Config`** tab and toggle **No LLM Judge — Heuristic & Deterministic Firewall Only** (persisted immediately without restarting containers).

When `LLM_ENABLED=false`, background LLM calls are disabled while every deterministic pipeline subsystem continues at full fidelity:
- **1–5★ Deterministic Heuristic Trajectory Scoring:** Scores every session automatically from build/test/lint verification signals, paired tool-call success/error ratios, turn completion, and anti-pattern penalties (`unverified_edits`, `edit_without_read`, `redundant_reads`, `doom_loop`, `tool_thrash`).
- **SFT-Safe Privacy Firewall (`atc-core/src/privacy.rs`):** Full pre-ingest format-preserving surrogate scrubbing, credential-file blanking/quarantine, and export-time zero-leak verification (`verify_zero_leaks()`).
- **Tech-Stack Detector v3 (38 Stacks):** Automatic stack classification and clickable Tech Stack Pins across Corpus Overview, Trajectory Explorer, and Dataset Builder.
- **All 17 Dataset Builder Export Formats + Parquet:** Every SFT, preference (`DPO`/`ORPO`/`CPO`), `GRPO`, `KTO`, `veRL`, `LLaMA-Factory`, `PRM`, `Online RL`, `ATIF-v1.7`, and 8 NVIDIA-NeMo (`nemo_rl_preference`, `nemo_gym_pivot`, `nemo_gym_turn_sim`, `nemo_steerlm`, `nemo_energon`, `megatron_packed`, `tool_eval`, `polar_trace`) exporter + pure-Rust Apache Parquet works out of the box via `filters.score_source`:
  - `"effective"` *(default)* — Uses `llm_score` when available and falls back seamlessly to deterministic heuristic `quality_score`.
  - `"heuristic"` — Evaluates `min_score` and export labels strictly from deterministic heuristic `quality_score`.
  - `"llm_only"` — Includes only trajectories explicitly scored by an LLM Judge (`llm_score IS NOT NULL`).

---

## System Architecture

1. **`agent-trace-db` (`postgres:16-alpine`):**
   - Stores normalized multi-turn trajectories in TOAST-compressed `JSONB` (handling 150+ MB agent sessions cleanly without BSON size caps) with `GIN` indexes on tools/metadata and full-text search.
2. **`agent-trace-worker` (`atc worker`, Rust):**
   - Dedicated background collector (`SCAN_INTERVAL_SEC=3600` = 1h by default; adjustable live in the Web UI, plus `<1s` Postgres `LISTEN/NOTIFY` wakeups via `POST /api/wake` or `hooks/notify-collector.sh`).
   - **Never-Delete Retention & Mount-Drop Guard:** When any CLI deletes or rotates old transcripts on disk, Postgres marks `source_deleted = TRUE` (**Rescued**) and preserves 100% of the archived conversation (with a VirtioFS empty-mount safety check so transient macOS sleep/wake mount blips never trigger false tombstones).
   - **Monotonic & Mid-Stream Growth Protection:** Truncated files never overwrite richer stored trajectories, while mid-stream response completions (same turn count, more tokens) automatically update and re-queue for LLM judging.
   - **Automatic Rolling Disaster-Recovery Snapshots:** Writes atomic gzipped JSONL snapshots (`./exports/_archive_backup/sessions-latest.jsonl.gz` + 7 daily rolling snapshots) on the host filesystem so rescued trajectories and LLM judgments survive even if the Docker DB volume is ever wiped.
3. **SFT-Safe Privacy Firewall (`atc-core/src/privacy.rs`):**
   - Runs **on ingest before Postgres `INSERT`** using session-consistent, format-preserving surrogates (`dev1@example.com`, `10.10.0.10`, `/workspace/project`, `dev`, `local_dev_pw`, test-shaped vendor tokens) so URLs, JSON arguments, and code syntax remain valid for the learner model.
   - Blanks `.env*`, `*.pem`, `*.key`, `.ssh/*`, `auth.json`, and credential file reads while preserving git SHAs, UUIDs, and lockfile hashes.
   - Quarantines genuine credential-file writes (`privacy_quarantine = TRUE`), while promoting incidental surrogate-scrubbed coding sessions to `Scrubbed`.
4. **Optional Web-Configurable Local LLM Judge & Semantic PII Auto-Scrubber (`atc-core/src/curation.rs` & `atc-cli/src/judge.rs`):**
   - Connects to any OpenAI-compatible local endpoint (`/v1/models` discovery, model switcher, editable system prompt + one-click factory reset), or can be disabled anytime via `LLM_ENABLED=false` / the Web UI toggle for pure deterministic heuristic mode.
   - Scores trajectories `1–5★`, labels `task_type` and `difficulty`, and extracts `{find, replace}` surrogate spans for semantic PII (real personal/company/domain names) to auto-scrub and promote quarantined trajectories in-place.

---

## SFT Dataset Builder (`atc-core/src/exporters/`)

Raw CLI logs across 7 different agents have incompatible event schemas, missing tool JSON Schemas, orphaned tool calls, and 100k+ char terminal dumps. The **SFT Dataset Builder** runs a 6-stage preparation pipeline whenever an export is triggered from the Web UI or `POST /api/export`:

1. **Multi-Agent Normalization:** Unifies Claude Code (+ `subagents/`), Codex (+ `state_*.sqlite` metadata), OpenCode (`opencode.db` v1 & v2), Kilo Code (`kilo.db`), OMP, Antigravity, and GitHub Copilot CLI into canonical OpenAI `messages` (`system` → `user` → `assistant` → `tool`).
2. **OpenAI Tool-Schema Synthesis (`synthesize_tool_schemas`):** Reconstructs valid `type: "function"` JSON Schemas for every tool invoked in the trajectory so HuggingFace / vLLM / SGLang / MLX `apply_chat_template(..., tools=record["tools"])` renders tool declarations accurately.
3. **Strict Call/Result Pairing (`normalize_call_result_pairing`):** Guarantees every `assistant.tool_calls[i].id` is followed in exact order by a matching `role: "tool"` message with valid JSON object `arguments` (dropping trailing aborted calls or orphaned tool outputs that crash strict chat templates).
4. **Smart Context Budgeting (`sanitize_and_cap_messages`):** Strips base64 `data:` URIs, `<svg>` blocks, and binary noise, then smart-truncates oversized tool outputs (**35% head + middle `error/traceback/fail` lines + 25% tail**) scaled proportionally to `student_context` (`16k` / `32k` / `64k` / `128k`).
5. **Non-Destructive Reasoning Policy (`apply_reasoning_mode`):**
   - `inline`: Wraps teacher reasoning inside `<think>\n...\n</think>` in `assistant.content` (recommended for reasoning students: Qwen3, DeepSeek-R1, GLM-Z1/5, Nemotron).
   - `drop`: Strips thinking blocks (recommended for standard non-thinking instruct models).
   - `field`: Preserves `reasoning_content` as a separate JSON field on assistant turns.
6. **Zero-Leak Gate & Seeded Session Split:** Runs `validate_record()` + `verify_zero_leaks()` on every line and performs a deterministic session-level split (`train.jsonl` + `valid.jsonl` + `report.json`) so turns from the same session never leak between train and validation.

### Builder Filter & Parameter Reference

> **Non-Destructive Archive Guarantee:** PostgreSQL stores your canonical trajectories losslessly (native tool names, separate raw thinking, tool error flags, and all `1–5★` sessions stay intact). Trainer-specific projections are generated purely at export time so your collected corpus remains 100% general-purpose.

| Option / API Key | Default | Purpose |
| :--- | :--- | :--- |
| `dataset_format` | `"sft"` | `"sft"`, `"preference"`, `"grpo"`, `"online_rl"`, `"kto"`, `"verl"`, `"llama_factory"`, `"prm"`, or `"nemo_steerlm"` |
| `name` | `sft-export-<ts>` | Output folder under `./exports/<name>/` |
| `filters.agent` | `"all"` | `"all"` or one of `claude-code`, `codex`, `opencode`, `kilo`, `omp`, `antigravity`, `copilot-cli` |
| `filters.model_prefix` | `""` | Filter teacher prefix or comma-separated prefixes (e.g. `"claude-opus, claude-sonnet, gpt-5, gpt-6"`) |
| `filters.exclude_local_models` | `true` (UI) | Excludes local/quantized student runs (`GLM-*`, `litellm/*`, `*-exl3*`, `*-4bit*`, `7B–35B`) |
| `filters.min_score` | `4` | Minimum trajectory score (`1–5`) evaluated using `filters.score_source` |
| `filters.score_source` | `"effective"` | `"effective"` (`llm_score` when present, else deterministic heuristic `quality_score`), `"heuristic"` (heuristic score only), or `"llm_only"` (requires LLM judgment) |
| `filters.min_tool_calls` | `1` | Minimum paired tool calls per session (`≥ 1` skips plain Q&A chat) |
| `filters.exclude_quarantined` | `true` | Excludes unapproved `privacy_quarantine = TRUE` sessions (`Clean` & `Scrubbed` are included) |
| `filters.include_subagents` | `false` | Whether to include delegated subagent trajectories |
| `filters.has_verification` | `unset` | Set `true` to keep only trajectories with test/build/lint verification |
| `reasoning_mode` | `"inline"` | `"inline"` (`<think>...</think>`), `"drop"`, or `"field"` (`reasoning_content`) |
| `tool_mode` | `"native"` | `"native"` (keep per-agent tool names) or `"unified"` (canonical `bash`, `read_file`, `write_file`, `edit_file`, `grep`, `glob`, `web_search`, `web_fetch`) |
| `split_strategy` | `"repo_grouped"` | `"repo_grouped"` (hold out whole repos for `valid.jsonl`) or `"random"` (session shuffle) |
| `deduplicate_prefixes` | `true` | Drops shorter forked/resumed sessions whose turns are an exact prefix of a longer trajectory |
| `split_long_sessions` | `true` | Splits `> student_context` multi-turn sessions at user-turn/step checkpoints with workspace file handoff headers |
| `student_context` | `32768` | Target student sequence length (`16384`, `32768`, `65536`, `131072`) |
| `valid_ratio` | `0.05` | Holdout fraction written to `valid.jsonl` (`0.0` – `0.5`) |
| `test_ratio` | `0.0` | Optional holdout fraction written to `test.jsonl` (`0.0` – `0.25`, for `mlx_lm_lora.train --test`) |

---

## Exported Record Schema (`opencode-sft/v2`)

Every line in `train.jsonl` and `valid.jsonl` is a standalone JSON object conforming to `opencode-sft/v2` — directly consumable by external Python dataset libraries, HuggingFace `datasets.load_dataset("json", ...)`, PyTorch `DataLoader`s, or MLX:

```json
{
  "schema_version": "opencode-sft/v2",
  "messages": [
    {
      "role": "system",
      "content": "You are an expert software engineering agent. Explore the repository, use tools carefully, verify your changes with tests or builds when possible, and respond concisely."
    },
    {
      "role": "user",
      "content": "Fix the failing parser test in /workspace/project/tests/test_app.py"
    },
    {
      "role": "assistant",
      "content": "<think>\nLet's run pytest first to inspect the failure.\n</think>\n",
      "tool_calls": [
        {
          "id": "toolu_01",
          "type": "function",
          "function": {
            "name": "Bash",
            "arguments": "{\"command\": \"pytest -q\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "toolu_01",
      "content": "1 failed, 4 passed in 0.14s ..."
    },
    {
      "role": "assistant",
      "content": "<think>\nThe assertion failed on empty input; let's patch it.\n</think>\nFixed the edge case and verified all 5 tests pass."
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "Bash",
        "description": "Invoke Bash.",
        "parameters": {
          "type": "object",
          "properties": {
            "command": { "type": "string" }
          }
        }
      }
    }
  ],
  "metadata": {
    "conversation_id": "<sha256-of-agent-and-session-id>",
    "source_kind": "claude-code-sft",
    "agent": "claude-code",
    "model": "claude-opus-4-6",
    "is_subagent": false,
    "message_count": 5,
    "tool_call_count": 1,
    "tool_success_count": 1,
    "tool_error_count": 0,
    "tool_outcomes": { "toolu_01": "completed" },
    "has_verification": true,
    "total_tool_tokens": 112,
    "token_estimate": {
      "method": "characters_div_4",
      "payload_tokens": 420,
      "tool_tokens": 112
    },
    "labels": {
      "outcome": "verified",
      "quality_score": 5
    }
  }
}
```

Each export directory `./exports/<dataset-name>/` contains:
- `train.jsonl` — Training split
- `valid.jsonl` — Validation split
- `report.json` — Export audit manifest (filter recipe, record/token counts, tool-call totals, truncation counts, and zero-leak verification summary)

---

## Programmatic API (Pulling Datasets to NVIDIA / Remote Nodes)

Any training rig or Python library on your LAN / Tailnet can trigger builds and stream JSONL splits directly over HTTP without SSH/SCP:

```bash
COLLECTOR_URL="http://<your-tailscale-ip>:8430"   # or http://127.0.0.1:8430 locally

# 1. Trigger a fresh SFT export programmatically
curl -sS -X POST "$COLLECTOR_URL/api/export" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "opus-cuda-32k-v1",
    "reasoning_mode": "inline",
    "student_context": 32768,
    "valid_ratio": 0.05,
    "filters": {
      "agent": "all",
      "model_prefix": "claude-opus",
      "min_score": 4,
      "min_tool_calls": 1,
      "exclude_quarantined": true,
      "include_subagents": false
    }
  }' | jq '.export_run.id, .report'

# 2. Download train.jsonl, valid.jsonl, and report.json by export ID (e.g. ID=1)
mkdir -p ./data/opus-cuda-32k-v1
curl -fSL "$COLLECTOR_URL/api/exports/1/download?file=train"  -o ./data/opus-cuda-32k-v1/train.jsonl
curl -fSL "$COLLECTOR_URL/api/exports/1/download?file=valid"  -o ./data/opus-cuda-32k-v1/valid.jsonl
curl -fSL "$COLLECTOR_URL/api/exports/1/download?file=report" -o ./data/opus-cuda-32k-v1/report.json
```

Other useful endpoints for custom libraries:
- `GET /api/stats` — Corpus totals, per-agent/per-model token counts, worker heartbeat, and `recent_exports` list (with export IDs).
- `GET /api/sessions?min_score=4&exclude_quarantined=1&limit=100&offset=0` — Paginated trajectory index.
- `GET /api/sessions/<urlencoded-id>?reasoning=inline` — Full session row + live `sft_preview` (`opencode-sft/v2` record).

---

## Training Guides (NVIDIA CUDA & Apple Silicon)

### 1. NVIDIA GPUs / DGX — HuggingFace `datasets` + TRL (`SFTTrainer`) / Unsloth

Because every JSONL row already carries standard OpenAI `messages` and `tools`, HuggingFace tokenizers (`Qwen2.5/Qwen3`, `Llama-3.x`, `GLM-4/5`, `Mistral`, `DeepSeek`) format tool calls natively via `tokenizer.apply_chat_template`:

```python
import json
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-14B"  # or any tool-calling base/instruct checkpoint
DATA_DIR = "./data/opus-cuda-32k-v1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def parse_tool_args(messages):
    """HuggingFace Jinja chat templates accept dict arguments on tool_calls;
    opencode-sft/v2 stores OpenAI-spec JSON strings, so normalize cleanly for Jinja."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out

def format_row(example):
    text = tokenizer.apply_chat_template(
        parse_tool_args(example["messages"]),
        tools=example["tools"] or None,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

ds = load_dataset(
    "json",
    data_files={"train": f"{DATA_DIR}/train.jsonl", "validation": f"{DATA_DIR}/valid.jsonl"},
)
ds = ds.map(format_row, remove_columns=ds["train"].column_names)
```

Pass `ds["train"]` and `ds["validation"]` directly into **Unsloth** (`FastLanguageModel` + `SFTTrainer(..., dataset_text_field="text", max_seq_length=32768, packing=False)`) or standard **TRL `SFTTrainer`** with FlashAttention-2 / Liger-Kernel and assistant-only completion masking (`DataCollatorForCompletionOnlyLM` or TRL's `assistant_only_loss=True`).

### 2. NVIDIA GPUs — Axolotl / LLaMA-Factory

- **Axolotl (`chat_template` + `field_messages: messages`, `field_tools: tools`):**
  ```yaml
  datasets:
    - path: ./data/opus-cuda-32k-v1/train.jsonl
      type: chat_template
      field_messages: messages
      field_tools: tools
      roles_to_train: ["assistant"]
  test_datasets:
    - path: ./data/opus-cuda-32k-v1/valid.jsonl
      type: chat_template
      field_messages: messages
      field_tools: tools
  sequence_len: 32768
  flash_attention: true
  sample_packing: false
  ```
- **LLaMA-Factory Native Multi-Turn Agent Format (`dataset_format="llama_factory"`):** Exports strict even/odd alternating `human` / `function_call` / `observation` / `gpt` turns, stringified `tools`, and an auto-generated `dataset_info.json` sidecar so `llamafactory-cli train --dataset_dir ./data/<name> --dataset <name>_train --eval_dataset <name>_valid` runs with zero glue code.

### 3. NVIDIA-NeMo Ecosystem (`RL`, `Automodel`, `Gym`, `Megatron-Bridge`, `Compass`, `Polar`) & Specialized CUDA Formats

| `dataset_format` | JSONL Schema & Sidecars Emitted | Target Framework |
| :--- | :--- | :--- |
| **`sft`** *(with `emit_loss_mask`, `tool_args_format="object"`, `reasoning_history_mode`)* | `{"messages", "tools", "message_loss_mask"?}` + **`nemo_rl_sft.yaml`** + **`nemo_automodel_sft.yaml`** | `NVIDIA-NeMo/RL` (`openai_format` + `use_preserving_dataset: true`), `NVIDIA-NeMo/Automodel` (`make_agent_chat_dataset`), `labs-molt`, TRL, Unsloth, Axolotl |
| **`nemo_rl_preference`** | `{"context": [...], "completions": [{"rank": 0, ...}, {"rank": 1, ...}], "tools", "task_name"}` + **`nemo_rl_dpo.yaml`** | `NVIDIA-NeMo/RL` (`PreferenceDataset` — DPO / RM, mined from error-recovery, user-corrections & retried prompts) |
| **`nemo_gym_pivot`** | `{"responses_create_params": {"input", "tools"}, "expected_action": {"type": "message\|function_call\|function_call_batch"}}` + **`nemo_rl_grpo_gym.yaml`** | `NVIDIA-NeMo/Gym` + `RL` Stage-1 **PivotRL** (`single_step_tool_use_with_argument_comparison`, sandbox-free!) |
| **`nemo_gym_turn_sim`** | `{"responses_create_params", "verifier_metadata": {"harness", "reference_turn", "corrected_turn_item_range"?}, "agent_ref"}` + **`nemo_rl_grpo_gym.yaml`** | `NVIDIA-NeMo/Gym` Whole-Turn Simulation (`agentic_turn_simulation`) |
| **`atif`** | Strict **`ATIF-v1.7`** (`steps[]`, `agent.tool_definitions`, `observation.results[]`, `metrics`, `final_metrics`) + **`compass_config.yaml`** | `NVIDIA-NeMo/nemo-compass`, `NVIDIA-NeMo/Gym` (`reverify`), `eval-author`, Harbor |
| **`megatron_packed`** | Offline greedy first-fit-decreasing **`train.jsonl.packed`** + **`nemo_rl_megatron_packed.yaml`** | `NVIDIA-NeMo/RL` (`megatron_sft_packed`) & `NVIDIA-NeMo/Megatron-Bridge` |
| **`tool_eval`** | `{"prompt_messages", "tools", "gt_tool_calls", "example_id", "turn_index"}` | `NVIDIA-NeMo/Automodel` (`make_agent_chat_eval_samples`) |
| **`polar_trace`** | `{"prompt_ids", "response_ids", "loss_mask", "response_logprobs", "tools", "engine_data", "reward"}` | `NVIDIA-NeMo/ProRL-Agent-Server` (Polar) & `labs-molt` (populated with exact token IDs/logprobs when Capture Proxy is enabled) |
| **`nemo_energon`** | `{"messages", "media": [{"type": "image", "member": "media/..."}], "tools"}` *(when `MEDIA_CAPTURE_ENABLED=true` & `include_media=true`)* | `NVIDIA-NeMo/RL` Energon Multimodal SFT |
| **`kto`** | `{"prompt": [...], "completion": [...], "label": true\|false}` *(uses 100% of unpaired `4–5★` positives + `1–2★`/errored-step negatives)* | HuggingFace TRL `KTOTrainer`, Unsloth KTO, LLaMA-Factory KTO |
| **`verl`** | `{"data_source", "prompt", "tools", "ability": "code", "reward_model": {"style": "rule", "ground_truth"}, "extra_info": {"verification_commands": [...]}}` | [`veRL`](https://github.com/volcengine/verl) (vLLM/SGLang + FSDP/Megatron), `OpenRLHF`, `SkyRL`, `labs-molt` |
| **`llama_factory`** | `{"system", "tools": "[...]", "conversations": [{"from": "human\|function_call\|observation\|gpt", "value": "..."}]}` + **`dataset_info.json`** | `LLaMA-Factory` multi-turn ShareGPT agent tool-use SFT |
| **`prm`** | `{"prompt": str, "completions": [step_1, step_2, ...], "labels": [true, false, ...]}` *(step-level binary tool-outcome & verification supervision)* | HuggingFace TRL `PRMTrainer` (Process Reward Models for test-time Best-of-N / search) |
| **`nemo_steerlm`** | `{"system", "mask": "User", "type": "VALUE_TO_TEXT", "conversations": [..., {"from": "Assistant", "value": "...", "label": "quality:5,..."}]}` | Legacy NVIDIA `NeMo-Aligner` / `SteerLM` (`nvcr.io/nvidia/nemo`) |

**Optional Opt-In Capabilities (disabled by default — zero impact on existing archives):**
- **Token-First Capture Proxy (`CAPTURE_PROXY_ENABLED=true`):** Exposes `/proxy/v1/chat/completions`, `/proxy/v1/responses`, `/proxy/v1/messages`, and `/proxy/v1/models` pointing at local vLLM/SGLang/MLX/LiteLLM/Switchyard to record exact `prompt_token_ids`, `completion_token_ids`, `logprobs`, `nvext.engine_data`, prefix-merged traces (splitting on context compaction), and TTFT. External `ATIF-v1.7` trajectories can also be pushed to `POST /api/ingest/atif`.
- **Multimodal Media Sidecar (`MEDIA_CAPTURE_ENABLED=true`):** Strips PNG/JPEG EXIF/text metadata in pure Python and stores content-addressed screenshots under `./exports/_media/` for `nemo_energon` / VLM exports.
- **Local NER PII Fallback (`LOCAL_NER_PII_ENABLED=true`):** Bridges Heuristic-Only Mode (`LLM_ENABLED=false`) with `pip install .[ner]` (`gliner`) or an external `LOCAL_NER_PII_URL` sidecar (`NeMo Anonymizer` / Presidio) using code-identifier allowlisting and session-consistent surrogates.

### 4. Apple Silicon — `Goekdeniz-Guelmez/mlx-lm-lora` (All 14 Training Modes) & `mlx_lm.lora`

The Dataset Builder natively exports all four JSONL dataset schemas (`train.jsonl`, `valid.jsonl`, and optional `test.jsonl`) consumed by [`Goekdeniz-Guelmez/mlx-lm-lora`](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) (**and** the matching HuggingFace TRL trainers on NVIDIA CUDA):

| `dataset_format` | JSONL Fields Emitted | Supported `mlx-lm-lora` Modes | Matching NVIDIA CUDA Trainers |
| :--- | :--- | :--- | :--- |
| **`sft`** | `{"messages": [...], "tools": [...], "metadata": {...}}` | `sft` (LoRA, DoRA, Full, QLoRA 4/6/8-bit, **QAT** `--qat-enable`, **DFT** `--sft-loss-type dft`) | TRL `SFTTrainer`, Unsloth, Axolotl, LLaMA-Factory |
| **`preference`** | `{"system", "prompt", "chosen", "rejected", "preference_score"}` *(mined from real in-session error→recovery steps & retried prompts)* | `dpo`, `cpo`, `orpo`, `dsla` (`--dsla-loss dpo\|orpo\|cpo`), **QAT**, & custom judge (`python -m mlx_lm_lora.train_judge`) | TRL `DPOTrainer`, `ORPOTrainer`, `CPOTrainer`, `RewardTrainer` |
| **`grpo`** | `{"system", "prompt", "answer", "type"}` | `grpo`, **GSPO** (`--importance-sampling-level sequence`), **Dr. GRPO** (`--grpo-loss-type dr_grpo`), **BNPO**, **DAPO** (`--epsilon-high`), & **KLPO** (`--train-mode klpo`) | TRL `GRPOTrainer`, Unsloth GRPO, veRL |
| **`online_rl`** | `{"prompt": [{"role": "system", ...}, {"role": "user", ...}]}` | `online_dpo`, `xpo`, `rlhf-reinforce`, `ppo` | TRL `OnlineDPOTrainer`, `XPOTrainer`, `PPOTrainer`, `RLOOTrainer` |

*(Note: `ftpo` / Liquid AI Antidoom requires single-token logit distributions from live doom-loop rollouts rather than static CLI transcripts.)*

```bash
# 1. SFT (with Dynamic Fine-Tuning loss or QAT) — dataset_format="sft"
mlx_lm_lora.train \
  --model <your-model> \
  --train --train-mode sft --sft-loss-type dft --mask-prompt \
  --data ./exports/<sft-dataset> \
  --max-seq-length 32768

# 2. Preference: ORPO / DPO / CPO / DSLA / Custom Judge — dataset_format="preference"
mlx_lm_lora.train --model <your-model> --train --train-mode orpo --data ./exports/<pref-dataset> --beta 0.1
mlx_lm_lora.train --model <your-model> --train --train-mode dsla --dsla-loss orpo --data ./exports/<pref-dataset> --batch-size 2
python -m mlx_lm_lora.train_judge --model <judge-base> --data ./exports/<pref-dataset> --train-type lora

# 3. Group & Critic-Free Policy RL: GRPO / GSPO / Dr. GRPO / DAPO / KLPO — dataset_format="grpo"
mlx_lm_lora.train --model <your-model> --train --train-mode grpo --grpo-loss-type dr_grpo --group-size 4 --data ./exports/<grpo-dataset>
mlx_lm_lora.train --model <your-model> --train --train-mode klpo --beta 0.1 --data ./exports/<grpo-dataset>

# 4. Online Judge / Reward RL: Online DPO / XPO / PPO / RLHF — dataset_format="online_rl"
mlx_lm_lora.train --model <your-model> --train --train-mode online_dpo --judge <judge-model> --alpha 1e-5 --data ./exports/<online-dataset>
```

---

## Optional: Instant Capture, Remote Laptop Push & Disaster Recovery

- **Claude Code `SessionEnd` Hook (`<1s` wakeup):** Add `~/src/agent-trace-collector/hooks/notify-collector.sh` (`chmod +x`) to `~/.claude/settings.json`.
- **Push Traces from Another Machine:** Use `atc push --server https://<host>:8430 --token <INGEST_TOKEN>` against `POST /api/ingest` (gzip-compressed batched ingest with incremental state tracking).
- **Automatic Archive Backup & Restore (`./exports/_archive_backup/`):** The worker automatically writes atomic gzipped snapshots (`sessions-latest.jsonl.gz` + 7 daily snapshots) onto your host folder whenever sessions are ingested, rescued, or LLM-judged. To restore or merge a snapshot into a fresh PostgreSQL volume:
  ```bash
  docker exec agent-trace-worker atc worker --restore-backup /app/exports/_archive_backup/sessions-latest.jsonl.gz
  ```

## Tests

```bash
(cd rust && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)
node --test tests/test_dashboard.mjs
```

## Security & License

- **Security & Privacy Policy:** See [SECURITY.md](SECURITY.md) for details on the pre-ingest SFT-Safe Privacy Firewall and responsible vulnerability disclosure.
- **License:** Released under the [MIT License](LICENSE).
