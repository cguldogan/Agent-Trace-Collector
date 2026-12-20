"""PostgreSQL 16 (`JSONB`) storage layer with anti-deletion tombstoning and monotonic anti-truncation upserts."""

from __future__ import annotations

import gzip
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import curation as _curation
from .curation import JUDGE_SYSTEM, LEGACY_JUDGE_SYSTEM_V1
from .parsers import NormalizedSession
from .privacy import (
    SessionPrivacyFirewall,
    apply_llm_pii_replacements,
    scrub_strings_with_replacements,
)

try:
    from .pricing import estimate_session_cost as _estimate_session_cost
except ImportError:
    _estimate_session_cost = None  # type: ignore[assignment]


def _legacy_judge_prompts() -> Set[str]:
    prompts: Set[str] = set()
    for attr in ("LEGACY_JUDGE_SYSTEM_V1", "LEGACY_JUDGE_SYSTEM_V2"):
        val = getattr(_curation, attr, "")
        if isinstance(val, str) and val.strip():
            prompts.add(val.strip())
    return prompts


def _detect_signals(
    messages: Sequence[Dict[str, Any]],
    tool_outcomes: Any = None,
) -> Dict[str, Any]:
    fn = getattr(_curation, "detect_trajectory_signals", None)
    if callable(fn):
        try:
            res = fn(messages, tool_outcomes=tool_outcomes)
            if isinstance(res, dict):
                return res
        except TypeError:
            res = fn(messages)
            if isinstance(res, dict):
                return res
    return {"flags": []}


def _estimate_cost_safe(
    model_name: str,
    *,
    agent: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    assistant_turn_count: int = 1,
    usage_breakdown: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    fn = _estimate_session_cost
    if fn is None:
        try:
            from .pricing import estimate_session_cost as fn  # type: ignore[no-redef]
        except ImportError:
            return {"estimated_cost_usd": 0.0, "cache_savings_usd": 0.0}
    try:
        res = fn(
            model_name,
            agent=agent,
            input_tokens=int(input_tokens or 0),
            output_tokens=int(output_tokens or 0),
            cache_read_tokens=int(cache_read_tokens or 0),
            cache_write_tokens=int(cache_write_tokens or 0),
            assistant_turn_count=max(1, int(assistant_turn_count or 1)),
            usage_breakdown=usage_breakdown,
            overrides=overrides,
        )
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {"estimated_cost_usd": 0.0, "cache_savings_usd": 0.0}

LOCAL_STUDENT_MODEL_PATTERNS: Tuple[str, ...] = (
    "%glm%",
    "litellm/%",
    "%-exl3%",
    "%-4bit%",
    "%-8bit%",
    "%-gguf%",
    "%-mlx%",
    "%-awq%",
    "%35b%",
    "%27b%",
    "%14b%",
    "%7b%",
    "%8b%",
)


def is_local_student_model(model_name: str) -> bool:
    """Return True if `model_name` matches a local/quantized student model or unknown label."""
    low = (model_name or "").strip().lower()
    if not low or low == "unknown" or low.startswith("litellm/"):
        return True
    substrs = ("glm", "-exl3", "-4bit", "-8bit", "-gguf", "-mlx", "-awq", "35b", "27b", "14b", "7b", "8b")
    return any(sub in low for sub in substrs)


_TECH_TAG_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("python", re.compile(r"(?i)(?:\.py\b|\bpyproject\.toml\b|\bpytest\b|\bpython3?\s+|\buv\s+(?:pip|run)\b|\bfastapi\b)")),
    ("mlx", re.compile(r"(?i)(?:\bmlx\b|\bmlx[_-]lm\b|\bmlx[_-]vlm\b|\bcoreml\b)")),
    ("pytorch", re.compile(r"(?i)(?:\bimport\s+torch\b|\btorch\.nn\b|\btransformers\b|\bvllm\b)")),
    ("swift", re.compile(r"(?i)(?:\.swift\b|\bPackage\.swift\b|\.xcodeproj\b|\bxcodebuild\b|\bswift\s+(?:build|test|package)\b|\bswiftui\b)")),
    ("android-kotlin", re.compile(r"(?i)(?:\.kts?\b|\bbuild\.gradle\b|\bgradlew\b|\bjetpack\s+compose\b|\bandroidmanifest\.xml\b)")),
    ("java", re.compile(r"(?i)(?:\.java\b|\bpom\.xml\b|\bmvn\s+(?:test|package|compile)\b|\bspring\s*boot\b)")),
    ("dotnet", re.compile(r"(?i)(?:\.(?:cs|csproj|sln|fs|razor)\b|\bdotnet\s+(?:build|test|run|restore)\b|\bxunit\b|\baspnet|\befcore\b)")),
    ("react", re.compile(r"(?i)(?:\.tsx\b|\.jsx\b|\breact\b|\bnextjs\b|\bnext\.config)")),
    ("typescript", re.compile(r"(?i)(?:\.tsx?\b|\btsconfig\.json\b|\btsc\b|\bvitest\b)")),
    ("javascript", re.compile(r"(?i)(?:\.(?:mjs|cjs)\b|\bpackage\.json\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run|test|install)\b|\bvite\b|\bplaywright\b)")),
    ("web-html-css", re.compile(r"(?i)(?:\.(?:html|css|vue|svelte)\b|\btailwind)")),
    ("rust", re.compile(r"(?i)(?:\.rs\b|\bCargo\.toml\b|\bcargo\s+(?:build|test|check|clippy)\b)")),
    ("go", re.compile(r"(?i)(?:\bgo\.mod\b|\bgo\s+(?:build|test|run)\b|\.go\b)")),
    ("cpp-c", re.compile(r"(?i)(?:\.(?:cpp|cc|cxx|hpp|mm)\b|\bCMakeLists\.txt\b|\bcmake\b)")),
    ("godot", re.compile(r"(?i)(?:\.gd\b|\.tscn\b|\bproject\.godot\b|\bgodot\b)")),
    ("blender-3d", re.compile(r"(?i)(?:\bmcp__blender\b|\bbpy\.|\bblender\b)")),
    ("unity", re.compile(r"(?i)(?:\bUnityEngine\b|\.unity\b|\bMonoBehaviour\b)")),
    ("flutter-dart", re.compile(r"(?i)(?:\.dart\b|\bpubspec\.yaml\b|\bflutter\s+(?:test|build|run)\b)")),
    ("ruby", re.compile(r"(?i)(?:\.rb\b|\bGemfile\b|\bbundle\s+exec\b|\brspec\b)")),
    ("php", re.compile(r"(?i)(?:\.php\b|\bcomposer\.json\b|\bphpunit\b|\blaravel\b)")),
    ("elixir", re.compile(r"(?i)(?:\.exs?\b|\bmix\.exs\b|\bmix\s+test\b)")),
    ("zig", re.compile(r"(?i)(?:\.zig\b|\bzig\s+(?:build|test)\b)")),
    ("lua", re.compile(r"(?i)(?:\.lua\b|\bluajit\b)")),
    ("shaders-gpu", re.compile(r"(?i)(?:\.(?:metal|wgsl|glsl|hlsl|cu)\b|\bnvcc\b)")),
    ("terraform-iac", re.compile(r"(?i)(?:\.tf\b|\bterraform\s+(?:plan|apply|init)\b)")),
    ("docker-devops", re.compile(r"(?i)(?:\bDockerfile\b|\bdocker[- ]compose\b|\.github/workflows\b|\bkubectl\b)")),
    ("sql-db", re.compile(r"(?i)(?:\bpostgresql\b|\bpsycopg\b|\bsqlite3?\b|\.sql\b)")),
)

_DYNAMIC_EXT_TO_TAG: Dict[str, str] = {
    "scala": "scala",
    "clj": "clojure",
    "hs": "haskell",
    "jl": "julia",
    "sol": "solidity",
    "astro": "astro",
    "svelte": "svelte",
    "vue": "vue",
    "r": "r-lang",
    "nim": "nim",
    "ocaml": "ocaml",
    "ml": "ocaml",
}
_TOOL_PATH_EXT_RE = re.compile(r"\.([a-zA-Z][a-zA-Z0-9]{0,9})(?:[\"'\s,}]|$)")


def detect_tech_tags(
    messages: Sequence[Dict[str, Any]],
    *,
    project: str = "",
    title: str = "",
    cwd: str = "",
    topic: str = "",
) -> List[str]:
    """Open-ended, stack-agnostic detector that tags trajectories across any programming language,
    framework, or file extension observed in metadata and tool calls."""
    chunks: List[str] = [str(project or ""), str(title or ""), str(cwd or ""), str(topic or "")]
    dyn_tags: Set[str] = set()
    for m in (messages or ())[:120]:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str) and c:
            chunks.append(c[:1800])
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
                args = fn.get("arguments")
                if isinstance(args, str) and args:
                    snip = args[:1000]
                    chunks.append(snip)
                    for ext_m in _TOOL_PATH_EXT_RE.finditer(snip):
                        mapped = _DYNAMIC_EXT_TO_TAG.get(ext_m.group(1).lower())
                        if mapped:
                            dyn_tags.add(mapped)
    blob = "\n".join(x for x in chunks if x)
    found: List[str] = []
    if blob:
        for tag, rx in _TECH_TAG_PATTERNS:
            if rx.search(blob):
                found.append(tag)
    for dt in sorted(dyn_tags):
        if dt not in found:
            found.append(dt)
    return found


_TECH_TAG_ALIASES: Dict[str, str] = {
    ".net": "dotnet",
    "dotnet": "dotnet",
    "c#": "dotnet",
    "csharp": "dotnet",
    "f#": "dotnet",
    "fsharp": "dotnet",
    "asp.net": "dotnet",
    "aspnet": "dotnet",
    "next.js": "nextjs",
    "nextjs": "nextjs",
    "c++": "cpp",
    "cpp": "cpp",
    "tailwind css": "tailwind",
    "tailwindcss": "tailwind",
    "tailwind": "tailwind",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "vue.js": "vue",
    "react.js": "react",
    "nuxt.js": "nuxt",
    "three.js": "threejs",
}
_TECH_TAG_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]{0,23}$")


def normalize_tech_tag(raw: Any) -> Optional[str]:
    """Normalize a user-supplied tech stack tag into a canonical slug matching collector conventions.
    Returns `None` if the tag is empty or contains invalid characters."""
    if not isinstance(raw, str):
        return None
    s = re.sub(r"\s+", " ", raw.strip().lower())
    if not s:
        return None
    if s in _TECH_TAG_ALIASES:
        return _TECH_TAG_ALIASES[s]
    s = s.replace(" ", "-")
    if s in _TECH_TAG_ALIASES:
        return _TECH_TAG_ALIASES[s]
    if _TECH_TAG_SLUG_RE.match(s):
        return s
    return None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS worker_config (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    scan_interval_sec INT NOT NULL DEFAULT 3600,
    next_scan_at TIMESTAMPTZ,
    mode TEXT NOT NULL DEFAULT 'idle',
    current_agent TEXT,
    cycles_completed BIGINT NOT NULL DEFAULT 0,
    files_ingested BIGINT NOT NULL DEFAULT 0,
    sessions_upserted BIGINT NOT NULL DEFAULT 0,
    files_rescued BIGINT NOT NULL DEFAULT 0,
    last_cycle_ms INT NOT NULL DEFAULT 0,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS ingest_sources (
    source_key TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    mtime_ns BIGINT NOT NULL,
    size_bytes BIGINT NOT NULL,
    session_count INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_scanned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_on_host_at TIMESTAMPTZ,
    last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingest_sources_agent_status ON ingest_sources (agent, status);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    raw_session_id TEXT NOT NULL,
    parent_session_id TEXT,
    is_subagent BOOLEAN NOT NULL DEFAULT FALSE,
    source_key TEXT,
    source_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    source_deleted_at TIMESTAMPTZ,
    project TEXT NOT NULL DEFAULT '',
    cwd TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    primary_model TEXT NOT NULL DEFAULT 'unknown',
    models_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    started_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    message_count INT NOT NULL DEFAULT 0,
    user_turn_count INT NOT NULL DEFAULT 0,
    assistant_turn_count INT NOT NULL DEFAULT 0,
    tool_call_count INT NOT NULL DEFAULT 0,
    tool_success_count INT NOT NULL DEFAULT 0,
    tool_error_count INT NOT NULL DEFAULT 0,
    has_thinking BOOLEAN NOT NULL DEFAULT FALSE,
    has_verification BOOLEAN NOT NULL DEFAULT FALSE,
    outcome TEXT NOT NULL DEFAULT 'unknown',
    heuristic_score SMALLINT NOT NULL DEFAULT 3,
    llm_score SMALLINT,
    effective_score SMALLINT GENERATED ALWAYS AS (COALESCE(llm_score, heuristic_score)) STORED,
    privacy_quarantine BOOLEAN NOT NULL DEFAULT FALSE,
    privacy_approved BOOLEAN NOT NULL DEFAULT FALSE,
    privacy_risk TEXT NOT NULL DEFAULT 'clean',
    judged_by_model TEXT,
    judged_at TIMESTAMPTZ,
    task_type TEXT,
    difficulty TEXT,
    llm_pii_clean BOOLEAN,
    llm_pii_findings JSONB NOT NULL DEFAULT '[]'::jsonb,
    judge JSONB NOT NULL DEFAULT '{}'::jsonb,
    input_tokens BIGINT NOT NULL DEFAULT 0,
    output_tokens BIGINT NOT NULL DEFAULT 0,
    cache_read_tokens BIGINT NOT NULL DEFAULT 0,
    cache_write_tokens BIGINT NOT NULL DEFAULT 0,
    estimated_sft_tokens INT NOT NULL DEFAULT 0,
    tools_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    tool_definitions JSONB NOT NULL DEFAULT '[]'::jsonb,
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_sessions_filter
    ON sessions (agent, primary_model, effective_score DESC, is_subagent, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_rescued ON sessions (source_deleted) WHERE source_deleted = TRUE;
CREATE INDEX IF NOT EXISTS idx_sessions_privacy ON sessions (privacy_quarantine, privacy_approved);
CREATE INDEX IF NOT EXISTS idx_sessions_tools_gin ON sessions USING GIN (tools_used);
CREATE INDEX IF NOT EXISTS idx_sessions_meta_gin ON sessions USING GIN (metadata);
CREATE INDEX IF NOT EXISTS idx_sessions_fts ON sessions
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(project, '')));

CREATE TABLE IF NOT EXISTS export_runs (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    filters JSONB NOT NULL DEFAULT '{}'::jsonb,
    options JSONB NOT NULL DEFAULT '{}'::jsonb,
    train_records INT NOT NULL DEFAULT 0,
    valid_records INT NOT NULL DEFAULT 0,
    rejected_records INT NOT NULL DEFAULT 0,
    output_dir TEXT NOT NULL,
    report JSONB NOT NULL DEFAULT '{}'::jsonb
);

ALTER TABLE sessions ADD COLUMN IF NOT EXISTS judged_by_model TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS judged_at TIMESTAMPTZ;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS task_type TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS difficulty TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS llm_pii_clean BOOLEAN;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS llm_pii_findings JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS tech_tags JSONB;
CREATE INDEX IF NOT EXISTS idx_sessions_tech_tags_gin ON sessions USING GIN (tech_tags);
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS signals JSONB;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS estimated_cost_usd DOUBLE PRECISION;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS cache_savings_usd DOUBLE PRECISION;
CREATE INDEX IF NOT EXISTS idx_sessions_signals_gin ON sessions USING GIN (signals);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions (parent_session_id) WHERE parent_session_id IS NOT NULL;
ALTER TABLE worker_heartbeats ADD COLUMN IF NOT EXISTS active_items JSONB NOT NULL DEFAULT '[]'::jsonb;
"""


def default_llm_config() -> Dict[str, Any]:
    return {
        "enabled": True,
        "base_url": os.environ.get("LLM_BASE_URL", "http://host.docker.internal:4000/v1"),
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "model": os.environ.get("LLM_MODEL", "GLM-5.3-Flash-EXL3"),
        "reasoning_effort": "low",
        "max_input_chars": 24000,
        "max_pii_chunks": 128,
        "concurrency": 2,
        "batch_size": 25,
        "enable_pii_audit": True,
        "auto_scrub_pii": True,
        "quarantine_on_llm_pii": True,
        "rejudge_outdated_models": False,
        "include_subagents": True,
        "system_prompt": JUDGE_SYSTEM,
    }


def mask_llm_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cfg)
    key = str(out.get("api_key") or "")
    out["has_api_key"] = bool(key)
    if len(key) > 8:
        out["api_key_preview"] = f"{key[:5]}...{key[-4:]}"
    elif key:
        out["api_key_preview"] = "***"
    else:
        out["api_key_preview"] = "(none)"
    out["api_key"] = ""
    raw_sp = str(out.get("system_prompt") or "").strip()
    if not raw_sp or raw_sp in _legacy_judge_prompts():
        raw_sp = JUDGE_SYSTEM
    out["system_prompt"] = raw_sp
    out["default_system_prompt"] = JUDGE_SYSTEM
    out["is_custom_prompt"] = out["system_prompt"] != JUDGE_SYSTEM
    return out


def _import_psycopg():
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb

    return psycopg, dict_row, Jsonb


class PostgresTraceStore:
    """Production PostgreSQL 16 JSONB repository."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or os.environ["DATABASE_URL"]
        self._psycopg, self._dict_row, self._Jsonb = _import_psycopg()

    def connect(self, autocommit: bool = False):
        return self._psycopg.connect(
            self.database_url,
            autocommit=autocommit,
            row_factory=self._dict_row,
        )

    def init_schema(self, default_interval_sec: int = 3600) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA_SQL)
                cur.execute(
                    """
                    INSERT INTO worker_config (key, value, updated_at)
                    VALUES ('scan_interval_sec', %s, NOW())
                    ON CONFLICT (key) DO NOTHING
                    """,
                    (self._Jsonb(int(default_interval_sec)),),
                )
                cur.execute(
                    """
                    INSERT INTO worker_config (key, value, updated_at)
                    VALUES ('llm_config', %s, NOW())
                    ON CONFLICT (key) DO NOTHING
                    """,
                    (self._Jsonb(default_llm_config()),),
                )
            conn.commit()

    def backfill_session_enrichment(self, batch_size: int = 120) -> int:
        """Idempotent batched backfill of `tech_tags`, `signals` (plus `metadata->'signals_detail'`),
        `estimated_cost_usd`, and `cache_savings_usd` for pre-existing rows."""
        updated = 0
        Jsonb = self._Jsonb
        while True:
            with self.connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, agent, project, title, cwd, primary_model,
                           input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                           assistant_turn_count, judge->>'topic' AS topic,
                           tech_tags, signals, estimated_cost_usd, cache_savings_usd,
                           messages, metadata
                    FROM sessions
                    WHERE tech_tags IS NULL
                       OR signals IS NULL
                       OR estimated_cost_usd IS NULL
                       OR cache_savings_usd IS NULL
                    LIMIT %s
                    """,
                    (int(batch_size),),
                ).fetchall()
                if not rows:
                    break
                with conn.cursor() as cur:
                    for r in rows:
                        msgs = r.get("messages") or []
                        meta = dict(r.get("metadata") or {})

                        tags = r.get("tech_tags")
                        if tags is None:
                            auto_tags = detect_tech_tags(
                                msgs,
                                project=str(r.get("project") or ""),
                                title=str(r.get("title") or ""),
                                cwd=str(r.get("cwd") or ""),
                                topic=str(r.get("topic") or ""),
                            )
                            pinned_t = [
                                str(t).strip().lower()
                                for t in (meta.get("pinned_tech_tags") or [])
                                if isinstance(t, str) and t.strip()
                            ]
                            hidden_t = {
                                str(t).strip().lower()
                                for t in (meta.get("hidden_tech_tags") or [])
                                if isinstance(t, str) and t.strip()
                            }
                            tags = sorted((set(auto_tags) | set(pinned_t)) - hidden_t)

                        sig_list = r.get("signals")
                        meta_changed = False
                        if sig_list is None:
                            sig_info = _detect_signals(msgs)
                            sig_list = list(sig_info.get("flags") or [])
                            meta["signals_detail"] = sig_info
                            meta_changed = True

                        est_cost = r.get("estimated_cost_usd")
                        cache_sav = r.get("cache_savings_usd")
                        if est_cost is None or cache_sav is None:
                            cost_info = _estimate_cost_safe(
                                str(r.get("primary_model") or "unknown"),
                                agent=str(r.get("agent") or ""),
                                input_tokens=int(r.get("input_tokens") or 0),
                                output_tokens=int(r.get("output_tokens") or 0),
                                cache_read_tokens=int(r.get("cache_read_tokens") or 0),
                                cache_write_tokens=int(r.get("cache_write_tokens") or 0),
                                assistant_turn_count=max(1, int(r.get("assistant_turn_count") or 1)),
                                usage_breakdown=meta.get("usage_breakdown"),
                            )
                            est_cost = float(cost_info.get("estimated_cost_usd") or 0.0)
                            cache_sav = float(cost_info.get("cache_savings_usd") or 0.0)

                        if meta_changed:
                            cur.execute(
                                """
                                UPDATE sessions
                                SET tech_tags = %s,
                                    signals = %s,
                                    estimated_cost_usd = %s,
                                    cache_savings_usd = %s,
                                    metadata = %s
                                WHERE id = %s
                                """,
                                (
                                    Jsonb(tags),
                                    Jsonb(sig_list),
                                    float(est_cost),
                                    float(cache_sav),
                                    Jsonb(meta),
                                    r["id"],
                                ),
                            )
                        else:
                            cur.execute(
                                """
                                UPDATE sessions
                                SET tech_tags = %s,
                                    signals = %s,
                                    estimated_cost_usd = %s,
                                    cache_savings_usd = %s
                                WHERE id = %s
                                """,
                                (
                                    Jsonb(tags),
                                    Jsonb(sig_list),
                                    float(est_cost),
                                    float(cache_sav),
                                    r["id"],
                                ),
                            )
                        updated += 1
                conn.commit()
        return updated

    def backfill_missing_tech_tags(self, batch_size: int = 120) -> int:
        """Backward-compatible alias for `backfill_session_enrichment`."""
        return self.backfill_session_enrichment(batch_size=batch_size)

    def get_llm_config(self, mask_secret: bool = False, conn: Any = None) -> Dict[str, Any]:
        cfg = default_llm_config()
        if conn is not None:
            row = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'llm_config'"
            ).fetchone()
        else:
            with self.connect() as _conn:
                row = _conn.execute(
                    "SELECT value FROM worker_config WHERE key = 'llm_config'"
                ).fetchone()
        if row and isinstance(row["value"], dict):
            cfg.update(row["value"])
        raw_sp = str(cfg.get("system_prompt") or "").strip()
        if not raw_sp or raw_sp in _legacy_judge_prompts():
            cfg["system_prompt"] = JUDGE_SYSTEM
        return mask_llm_config(cfg) if mask_secret else cfg

    def set_llm_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.get_llm_config(mask_secret=False)
        for k in (
            "enabled", "base_url", "model", "reasoning_effort",
            "max_input_chars", "max_pii_chunks", "concurrency", "batch_size",
            "enable_pii_audit", "auto_scrub_pii", "quarantine_on_llm_pii",
            "rejudge_outdated_models", "include_subagents",
        ):
            if k in patch and patch[k] is not None:
                cur[k] = patch[k]
        # Preserve stored api_key unless a non-empty new key (or explicit clear_api_key) was supplied
        if patch.get("clear_api_key"):
            cur["api_key"] = ""
        elif isinstance(patch.get("api_key"), str) and patch["api_key"].strip():
            cur["api_key"] = patch["api_key"].strip()

        cur["enabled"] = bool(cur["enabled"])
        cur["base_url"] = str(cur["base_url"]).strip().rstrip("/")
        cur["model"] = str(cur["model"]).strip()
        cur["reasoning_effort"] = str(cur.get("reasoning_effort") or "low")
        cur["max_input_chars"] = max(2000, min(400000, int(cur.get("max_input_chars") or 24000)))
        raw_mpc = int(cur.get("max_pii_chunks") if cur.get("max_pii_chunks") is not None else 128)
        cur["max_pii_chunks"] = 0 if raw_mpc <= 0 else min(5000, raw_mpc)
        cur["concurrency"] = max(1, min(8, int(cur.get("concurrency") or 2)))
        cur["batch_size"] = max(1, min(500, int(cur.get("batch_size") or 25)))
        cur["enable_pii_audit"] = bool(cur.get("enable_pii_audit", True))
        cur["auto_scrub_pii"] = bool(cur.get("auto_scrub_pii", True))
        cur["quarantine_on_llm_pii"] = bool(cur.get("quarantine_on_llm_pii", True))
        cur["rejudge_outdated_models"] = bool(cur.get("rejudge_outdated_models", False))
        cur["include_subagents"] = bool(cur.get("include_subagents", False))
        if patch.get("reset_system_prompt"):
            cur["system_prompt"] = JUDGE_SYSTEM
        elif "system_prompt" in patch:
            raw_sp = str(patch.get("system_prompt") or "").strip()
            cur["system_prompt"] = raw_sp[:16000] if raw_sp else JUDGE_SYSTEM
        else:
            cur["system_prompt"] = str(cur.get("system_prompt") or "").strip() or JUDGE_SYSTEM

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_config (key, value, updated_at)
                VALUES ('llm_config', %s, NOW())
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                """,
                (self._Jsonb(cur),),
            )
            conn.execute("SELECT pg_notify('trace_scan_wake', 'config_updated')")
            conn.commit()
        return mask_llm_config(cur)

    def get_scan_interval(self, fallback: int = 3600, conn: Any = None, *, default_sec: Optional[int] = None) -> int:
        eff_default = fallback if default_sec is None else default_sec
        if conn is not None:
            row = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'scan_interval_sec'"
            ).fetchone()
        else:
            with self.connect() as _conn:
                row = _conn.execute(
                    "SELECT value FROM worker_config WHERE key = 'scan_interval_sec'"
                ).fetchone()
        if row and isinstance(row["value"], int) and row["value"] >= 60:
            return int(row["value"])
        return eff_default

    def set_scan_interval(self, interval_sec: int) -> int:
        clamped = max(60, min(86400 * 7, int(interval_sec)))
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_config (key, value, updated_at)
                VALUES ('scan_interval_sec', %s, NOW())
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                """,
                (self._Jsonb(clamped),),
            )
            conn.execute("SELECT pg_notify('trace_scan_wake', 'config_updated')")
            conn.commit()
        return clamped

    def get_seen_version(self) -> Dict[str, str]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'ui_seen_version'"
            ).fetchone()
        val = row["value"] if (row and isinstance(row.get("value"), dict)) else {}
        return {
            "seen_version": str(val.get("version") or ""),
            "seen_remote_version": str(val.get("remote_version") or ""),
        }

    def set_seen_version(self, version: str, remote_version: str = "") -> Dict[str, str]:
        clean_v = str(version or "").strip()[:32]
        clean_r = str(remote_version or "").strip()[:32]
        with self.connect() as conn:
            prev = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'ui_seen_version'"
            ).fetchone()
            prev_val = prev["value"] if (prev and isinstance(prev.get("value"), dict)) else {}
            merged = {
                "version": clean_v or str(prev_val.get("version") or ""),
                "remote_version": clean_r or str(prev_val.get("remote_version") or ""),
            }
            conn.execute(
                """
                INSERT INTO worker_config (key, value, updated_at)
                VALUES ('ui_seen_version', %s, NOW())
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                """,
                (self._Jsonb(merged),),
            )
            conn.commit()
        return {
            "seen_version": merged["version"],
            "seen_remote_version": merged["remote_version"],
        }

    def notify_wake(self, reason: str = "manual_scan") -> None:
        with self.connect(autocommit=True) as conn:
            conn.execute("SELECT pg_notify('trace_scan_wake', %s)", (reason,))

    def load_source_signatures(self, agent: Optional[str] = None) -> Dict[str, Tuple[int, int, str]]:
        sql = "SELECT source_key, mtime_ns, size_bytes, status FROM ingest_sources"
        params: Tuple[Any, ...] = ()
        if agent:
            sql += " WHERE agent = %s"
            params = (agent,)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return {
            r["source_key"]: (int(r["mtime_ns"]), int(r["size_bytes"]), str(r["status"]))
            for r in rows
        }

    def upsert_source_and_sessions(
        self,
        *,
        source_key: str,
        agent: str,
        mtime_ns: int,
        size_bytes: int,
        sessions: Sequence[NormalizedSession],
        error: Optional[str] = None,
    ) -> int:
        """Atomically upsert extracted sessions for a source file with per-session SAVEPOINT isolation,
        mid-stream growth capture, and monotonic anti-truncation protection."""
        Jsonb = self._Jsonb
        upserted = 0
        first_err: Optional[str] = error
        with self.connect() as conn:
            with conn.cursor() as cur:
                for idx, s in enumerate(sessions):
                    sp_name = f"sp_sess_{idx}"
                    cur.execute(f"SAVEPOINT {sp_name}")
                    try:
                        raw_signals = getattr(s, "signals", None)
                        if raw_signals is not None:
                            sig_list = list(raw_signals)
                        else:
                            sig_list = list(_detect_signals(s.messages).get("flags") or [])
                        cost_info = _estimate_cost_safe(
                            s.primary_model,
                            agent=s.agent,
                            input_tokens=s.input_tokens,
                            output_tokens=s.output_tokens,
                            cache_read_tokens=s.cache_read_tokens,
                            cache_write_tokens=s.cache_write_tokens,
                            assistant_turn_count=max(1, s.assistant_turn_count),
                            usage_breakdown=(s.metadata or {}).get("usage_breakdown"),
                        )
                        est_cost_usd = float(cost_info.get("estimated_cost_usd") or 0.0)
                        cache_sav_usd = float(cost_info.get("cache_savings_usd") or 0.0)
                        cur.execute(
                            """
                            INSERT INTO sessions (
                                id, agent, raw_session_id, parent_session_id, is_subagent,
                                source_key, source_deleted, source_deleted_at,
                                project, cwd, title, primary_model, models_used,
                                started_at, updated_at, ingested_at,
                                message_count, user_turn_count, assistant_turn_count,
                                tool_call_count, tool_success_count, tool_error_count,
                                has_thinking, has_verification, outcome, heuristic_score,
                                privacy_quarantine, privacy_risk, judge,
                                input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                                estimated_sft_tokens, estimated_cost_usd, cache_savings_usd,
                                tools_used, tool_definitions, tech_tags, signals, messages, metadata
                            ) VALUES (
                                %(id)s, %(agent)s, %(raw_session_id)s, %(parent_session_id)s, %(is_subagent)s,
                                %(source_key)s, FALSE, NULL,
                                %(project)s, %(cwd)s, %(title)s, %(primary_model)s, %(models_used)s,
                                %(started_at)s, %(updated_at)s, NOW(),
                                %(message_count)s, %(user_turn_count)s, %(assistant_turn_count)s,
                                %(tool_call_count)s, %(tool_success_count)s, %(tool_error_count)s,
                                %(has_thinking)s, %(has_verification)s, %(outcome)s, %(heuristic_score)s,
                                %(privacy_quarantine)s, %(privacy_risk)s, %(judge)s,
                                %(input_tokens)s, %(output_tokens)s, %(cache_read_tokens)s, %(cache_write_tokens)s,
                                %(estimated_sft_tokens)s, %(estimated_cost_usd)s, %(cache_savings_usd)s,
                                %(tools_used)s, %(tool_definitions)s, %(tech_tags)s, %(signals)s, %(messages)s, %(metadata)s
                            )
                            ON CONFLICT (id) DO UPDATE SET
                                source_key = COALESCE(EXCLUDED.source_key, sessions.source_key),
                                source_deleted = FALSE,
                                source_deleted_at = NULL,
                                parent_session_id = COALESCE(EXCLUDED.parent_session_id, sessions.parent_session_id),
                                is_subagent = sessions.is_subagent OR EXCLUDED.is_subagent,
                                project = CASE WHEN EXCLUDED.project <> '' AND (sessions.project = '' OR EXCLUDED.message_count > sessions.message_count) THEN EXCLUDED.project ELSE sessions.project END,
                                cwd = CASE WHEN EXCLUDED.cwd <> '' AND (sessions.cwd = '' OR EXCLUDED.message_count > sessions.message_count) THEN EXCLUDED.cwd ELSE sessions.cwd END,
                                title = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR sessions.title = '') AND EXCLUDED.title <> '' THEN EXCLUDED.title ELSE sessions.title END,
                                primary_model = CASE WHEN EXCLUDED.primary_model <> 'unknown' THEN EXCLUDED.primary_model ELSE sessions.primary_model END,
                                models_used = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR sessions.models_used = '[]'::jsonb OR sessions.primary_model = 'unknown') AND EXCLUDED.models_used <> '[]'::jsonb THEN EXCLUDED.models_used ELSE sessions.models_used END,
                                updated_at = GREATEST(sessions.updated_at, EXCLUDED.updated_at),
                                ingested_at = NOW(),
                                -- Monotonic, streaming-aware & scrub-preserving guard (`is_richer`):
                                -- 1) Never overwrite a richer stored trajectory with fewer turns (<).
                                -- 2) Preserve in-place LLM semantic PII scrubs on unchanged re-scans (= turns and <= +32 tokens).
                                -- 3) Capture BOTH new turns (>) AND finished mid-stream responses (= turns, > +32 tokens), resetting stale mid-run LLM scores!
                                messages = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)))) THEN EXCLUDED.messages ELSE sessions.messages END,
                                tool_definitions = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_definitions ELSE sessions.tool_definitions END,
                                tools_used = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tools_used ELSE sessions.tools_used END,
                                tech_tags = CASE
                                    WHEN sessions.tech_tags IS NULL OR (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN
                                        COALESCE(
                                            (
                                                SELECT jsonb_agg(DISTINCT t ORDER BY t)
                                                FROM (
                                                    SELECT jsonb_array_elements_text(COALESCE(EXCLUDED.tech_tags, '[]'::jsonb)) AS t
                                                    UNION
                                                    SELECT jsonb_array_elements_text(
                                                        CASE
                                                            WHEN jsonb_typeof(sessions.metadata->'pinned_tech_tags') = 'array' THEN sessions.metadata->'pinned_tech_tags'
                                                            ELSE '[]'::jsonb
                                                        END
                                                    ) AS t
                                                ) AS combined_tags
                                                WHERE NOT (
                                                    (CASE
                                                        WHEN jsonb_typeof(sessions.metadata->'hidden_tech_tags') = 'array' THEN sessions.metadata->'hidden_tech_tags'
                                                        ELSE '[]'::jsonb
                                                    END) ? t
                                                )
                                            ),
                                            '[]'::jsonb
                                        )
                                    ELSE sessions.tech_tags
                                END,
                                signals = CASE WHEN sessions.signals IS NULL OR (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.signals ELSE sessions.signals END,
                                metadata = CASE
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)))) THEN
                                        EXCLUDED.metadata
                                        || CASE WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) THEN '{"judge_skipped": true}'::jsonb ELSE '{}'::jsonb END
                                        || CASE WHEN jsonb_typeof(sessions.metadata->'pinned_tech_tags') = 'array' THEN jsonb_build_object('pinned_tech_tags', sessions.metadata->'pinned_tech_tags') ELSE '{}'::jsonb END
                                        || CASE WHEN jsonb_typeof(sessions.metadata->'hidden_tech_tags') = 'array' THEN jsonb_build_object('hidden_tech_tags', sessions.metadata->'hidden_tech_tags') ELSE '{}'::jsonb END
                                    ELSE sessions.metadata
                                END,
                                message_count = GREATEST(sessions.message_count, EXCLUDED.message_count),
                                user_turn_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.user_turn_count ELSE sessions.user_turn_count END,
                                assistant_turn_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.assistant_turn_count ELSE sessions.assistant_turn_count END,
                                tool_call_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_call_count ELSE sessions.tool_call_count END,
                                tool_success_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_success_count ELSE sessions.tool_success_count END,
                                tool_error_count = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.tool_error_count ELSE sessions.tool_error_count END,
                                has_thinking = sessions.has_thinking OR EXCLUDED.has_thinking,
                                has_verification = CASE
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.has_verification
                                    ELSE sessions.has_verification OR EXCLUDED.has_verification
                                END,
                                outcome = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.outcome ELSE sessions.outcome END,
                                heuristic_score = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.heuristic_score ELSE sessions.heuristic_score END,
                                llm_score = CASE
                                    WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.llm_score
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
                                    ELSE sessions.llm_score
                                END,
                                judged_by_model = CASE
                                    WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.judged_by_model
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
                                    ELSE sessions.judged_by_model
                                END,
                                judged_at = CASE
                                    WHEN COALESCE((sessions.metadata->>'judge_skipped')::boolean, FALSE) OR sessions.judged_by_model = 'skipped_by_user' OR (sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((sessions.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE))) THEN sessions.judged_at
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL
                                    ELSE sessions.judged_at
                                END,
                                llm_pii_clean = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN NULL ELSE sessions.llm_pii_clean END,
                                llm_pii_findings = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN '[]'::jsonb ELSE sessions.llm_pii_findings END,
                    privacy_quarantine = CASE
                        WHEN COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE) THEN TRUE
                        WHEN sessions.privacy_quarantine AND (sessions.task_type = 'non_coding' OR COALESCE((sessions.metadata->'privacy'->>'llm_sensitive_domain')::boolean, FALSE)) THEN TRUE
                        WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.privacy_quarantine
                        ELSE sessions.privacy_quarantine
                    END,
                                privacy_risk = CASE
                                    WHEN COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE) OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE) THEN 'quarantined'
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.privacy_risk
                                    ELSE sessions.privacy_risk
                                END,
                                judge = CASE
                                    WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32) OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine)) THEN EXCLUDED.judge
                                    ELSE sessions.judge - 'pii_replacements'
                                END,
                                input_tokens = GREATEST(sessions.input_tokens, EXCLUDED.input_tokens),
                                output_tokens = GREATEST(sessions.output_tokens, EXCLUDED.output_tokens),
                                cache_read_tokens = GREATEST(sessions.cache_read_tokens, EXCLUDED.cache_read_tokens),
                                cache_write_tokens = GREATEST(sessions.cache_write_tokens, EXCLUDED.cache_write_tokens),
                                estimated_sft_tokens = CASE WHEN (EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.estimated_sft_tokens ELSE sessions.estimated_sft_tokens END,
                                estimated_cost_usd = CASE WHEN (sessions.estimated_cost_usd IS NULL OR EXCLUDED.estimated_cost_usd > COALESCE(sessions.estimated_cost_usd, 0) OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens OR EXCLUDED.input_tokens > sessions.input_tokens OR EXCLUDED.output_tokens > sessions.output_tokens OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown') OR EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.estimated_cost_usd ELSE sessions.estimated_cost_usd END,
                                cache_savings_usd = CASE WHEN (sessions.cache_savings_usd IS NULL OR EXCLUDED.cache_savings_usd > COALESCE(sessions.cache_savings_usd, 0) OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens OR EXCLUDED.input_tokens > sessions.input_tokens OR EXCLUDED.output_tokens > sessions.output_tokens OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown') OR EXCLUDED.message_count > sessions.message_count OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)) THEN EXCLUDED.cache_savings_usd ELSE sessions.cache_savings_usd END
                            """,
                            {
                                "id": s.id,
                                "agent": s.agent,
                                "raw_session_id": s.raw_session_id,
                                "parent_session_id": s.parent_session_id,
                                "is_subagent": s.is_subagent,
                                "source_key": s.source_key,
                                "project": s.project,
                                "cwd": s.cwd,
                                "title": s.title,
                                "primary_model": s.primary_model,
                                "models_used": Jsonb(s.models_used),
                                "started_at": s.started_at,
                                "updated_at": s.updated_at,
                                "message_count": s.message_count,
                                "user_turn_count": s.user_turn_count,
                                "assistant_turn_count": s.assistant_turn_count,
                                "tool_call_count": s.tool_call_count,
                                "tool_success_count": s.tool_success_count,
                                "tool_error_count": s.tool_error_count,
                                "has_thinking": s.has_thinking,
                                "has_verification": s.has_verification,
                                "outcome": s.outcome,
                                "heuristic_score": s.heuristic_score,
                                "privacy_quarantine": s.privacy_quarantine,
                                "privacy_risk": s.privacy_risk,
                                "judge": Jsonb(s.judge),
                                "input_tokens": s.input_tokens,
                                "output_tokens": s.output_tokens,
                                "cache_read_tokens": s.cache_read_tokens,
                                "cache_write_tokens": s.cache_write_tokens,
                                "estimated_sft_tokens": s.estimated_sft_tokens,
                                "estimated_cost_usd": est_cost_usd,
                                "cache_savings_usd": cache_sav_usd,
                                "tools_used": Jsonb(s.tools_used),
                                "tool_definitions": Jsonb(s.tool_definitions),
                                "tech_tags": Jsonb(
                                    detect_tech_tags(
                                        s.messages,
                                        project=s.project,
                                        title=s.title,
                                        cwd=s.cwd,
                                    )
                                ),
                                "signals": Jsonb(sig_list),
                                "messages": Jsonb(s.messages),
                                "metadata": Jsonb(s.metadata),
                            },
                        )
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        upserted += 1
                    except Exception as sess_exc:
                        cur.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        if not first_err:
                            first_err = f"{s.id}: {str(sess_exc)[:300]}"

                cur.execute(
                    """
                    INSERT INTO ingest_sources (
                        source_key, agent, mtime_ns, size_bytes, session_count,
                        status, first_seen_at, last_scanned_at, deleted_on_host_at, last_error
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, NOW(), NOW(), NULL, %s
                    )
                    ON CONFLICT (source_key) DO UPDATE SET
                        mtime_ns = EXCLUDED.mtime_ns,
                        size_bytes = EXCLUDED.size_bytes,
                        session_count = EXCLUDED.session_count,
                        status = EXCLUDED.status,
                        last_scanned_at = NOW(),
                        deleted_on_host_at = NULL,
                        last_error = EXCLUDED.last_error
                    """,
                    (
                        source_key,
                        agent,
                        int(mtime_ns),
                        int(size_bytes),
                        upserted,
                        "error" if (first_err and upserted == 0) else "active",
                        first_err,
                    ),
                )
            conn.commit()
        return upserted

    def mark_missing_sources_deleted(self, agent: str, seen_keys: Set[str]) -> int:
        """Never-delete tombstone rule: when host files disappear, mark them rescued in Postgres."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT source_key FROM ingest_sources WHERE agent = %s AND status = 'active' AND source_key NOT LIKE 'remote:%%'",
                (agent,),
            ).fetchall()
            missing = [r["source_key"] for r in rows if r["source_key"] not in seen_keys]
            if not missing:
                return 0
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE ingest_sources
                    SET status = 'deleted_on_host',
                        deleted_on_host_at = COALESCE(deleted_on_host_at, NOW()),
                        last_scanned_at = NOW()
                    WHERE source_key = ANY(%s)
                    """,
                    (missing,),
                )
                cur.execute(
                    """
                    UPDATE sessions
                    SET source_deleted = TRUE,
                        source_deleted_at = COALESCE(source_deleted_at, NOW())
                    WHERE source_key = ANY(%s)
                    """,
                    (missing,),
                )
            conn.commit()
            return len(missing)

    def update_heartbeat(
        self,
        *,
        worker_id: str = "primary",
        scan_interval_sec: int = 3600,
        next_scan_at: Optional[datetime] = None,
        mode: str = "idle",
        current_agent: Optional[str] = None,
        active_items: Optional[Sequence[Dict[str, Any]]] = None,
        cycles_delta: int = 0,
        files_ingested_delta: int = 0,
        sessions_upserted_delta: int = 0,
        files_rescued_delta: int = 0,
        last_cycle_ms: Optional[int] = None,
        last_error: Optional[str] = None,
    ) -> None:
        effective_items: List[Dict[str, Any]]
        if active_items is not None:
            effective_items = list(active_items)
        elif mode == "idle":
            effective_items = []
        else:
            effective_items = None  # type: ignore[assignment]

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_heartbeats (
                    worker_id, started_at, last_heartbeat_at, scan_interval_sec, next_scan_at,
                    mode, current_agent, active_items, cycles_completed, files_ingested, sessions_upserted,
                    files_rescued, last_cycle_ms, last_error
                ) VALUES (
                    %s, NOW(), NOW(), %s, %s,
                    %s, %s, COALESCE(%s, '[]'::jsonb), %s, %s, %s,
                    %s, COALESCE(%s, 0), %s
                )
                ON CONFLICT (worker_id) DO UPDATE SET
                    last_heartbeat_at = NOW(),
                    scan_interval_sec = EXCLUDED.scan_interval_sec,
                    next_scan_at = COALESCE(EXCLUDED.next_scan_at, worker_heartbeats.next_scan_at),
                    mode = EXCLUDED.mode,
                    current_agent = EXCLUDED.current_agent,
                    active_items = COALESCE(%s, worker_heartbeats.active_items),
                    cycles_completed = worker_heartbeats.cycles_completed + %s,
                    files_ingested = worker_heartbeats.files_ingested + %s,
                    sessions_upserted = worker_heartbeats.sessions_upserted + %s,
                    files_rescued = worker_heartbeats.files_rescued + %s,
                    last_cycle_ms = COALESCE(%s, worker_heartbeats.last_cycle_ms),
                    last_error = %s
                """,
                (
                    worker_id,
                    scan_interval_sec,
                    next_scan_at,
                    mode,
                    current_agent,
                    self._Jsonb(effective_items) if effective_items is not None else None,
                    cycles_delta,
                    files_ingested_delta,
                    sessions_upserted_delta,
                    files_rescued_delta,
                    last_cycle_ms,
                    last_error,
                    self._Jsonb(effective_items) if effective_items is not None else None,
                    cycles_delta,
                    files_ingested_delta,
                    sessions_upserted_delta,
                    files_rescued_delta,
                    last_cycle_ms,
                    last_error,
                ),
            )
            conn.commit()

    def check_worker_healthy(self, max_age_sec: int = 180) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT (last_heartbeat_at > NOW() - (%s * INTERVAL '1 second')) AS ok
                FROM worker_heartbeats
                WHERE worker_id = 'primary'
                """,
                (max_age_sec,),
            ).fetchone()
            return bool(row and row["ok"])

    def _build_session_where(self, filters: Dict[str, Any]) -> Tuple[str, List[Any]]:
        clauses: List[str] = ["1=1"]
        params: List[Any] = []

        agents = filters.get("agents") or ([filters["agent"]] if filters.get("agent") else [])
        agents = [a for a in agents if a and a != "all"]
        if agents:
            clauses.append("agent = ANY(%s)")
            params.append(agents)

        models = filters.get("models") or ([filters["model"]] if filters.get("model") else [])
        models = [m for m in models if m and m != "all"]
        if models:
            clauses.append("primary_model = ANY(%s)")
            params.append(models)

        raw_prefixes = str(filters.get("model_prefix") or "").strip()
        if raw_prefixes:
            prefs = [p.strip() for p in raw_prefixes.split(",") if p.strip()]
            if prefs:
                # Match both bare prefixes (`claude-opus%`) and vendor-prefixed IDs (`anthropic/claude-opus%`)
                or_parts: List[str] = []
                for p in prefs:
                    or_parts.append("primary_model ILIKE %s")
                    params.append(p + "%")
                    if "/" not in p:
                        or_parts.append("primary_model ILIKE %s")
                        params.append("%/" + p + "%")
                clauses.append(f"({' OR '.join(or_parts)})")

        if filters.get("exclude_local_models"):
            clauses.append("primary_model <> 'unknown'")
            for pat in LOCAL_STUDENT_MODEL_PATTERNS:
                clauses.append("primary_model NOT ILIKE %s")
                params.append(pat)

        min_score = filters.get("min_score")
        if min_score is not None and str(min_score) != "":
            clauses.append("effective_score >= %s")
            params.append(int(min_score))

        max_score = filters.get("max_score")
        if max_score is not None and str(max_score) != "":
            clauses.append("effective_score <= %s")
            params.append(int(max_score))

        outcome = filters.get("outcome")
        if outcome and outcome != "all":
            clauses.append("outcome = %s")
            params.append(str(outcome))

        if filters.get("exclude_failed_outcomes"):
            clauses.append("COALESCE(outcome, '') <> 'failure'")

        if filters.get("exclude_doom_loops"):
            clauses.append("NOT (COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash'])")

        sig = str(filters.get("signal") or "").strip()
        if sig == "any_issue":
            clauses.append("jsonb_array_length(COALESCE(signals, '[]'::jsonb)) > 0")
        elif sig and sig != "all":
            clauses.append("COALESCE(signals, '[]'::jsonb) ? %s")
            params.append(sig)

        if filters.get("exclude_frustrated"):
            clauses.append("COALESCE(judge->>'user_frustration', 'none') <> 'unresolved'")

        min_eff = str(filters.get("min_tool_efficiency") or "").strip().lower()
        if min_eff == "high":
            clauses.append("COALESCE(judge->>'tool_efficiency', 'high') = 'high'")
        elif min_eff == "medium":
            clauses.append("COALESCE(judge->>'tool_efficiency', 'medium') <> 'low'")

        raw_tt = filters.get("task_types")
        if raw_tt is None or raw_tt == "" or raw_tt == []:
            raw_tt = filters.get("task_type")
        task_types_list: List[str] = []
        if isinstance(raw_tt, (list, tuple, set)):
            task_types_list = [str(t).strip() for t in raw_tt if str(t).strip() and str(t).strip() != "all"]
        elif isinstance(raw_tt, str) and raw_tt.strip():
            task_types_list = [t.strip() for t in raw_tt.split(",") if t.strip() and t.strip() != "all"]

        if len(task_types_list) > 1:
            clauses.append("task_type = ANY(%s)")
            params.append(task_types_list)
        elif len(task_types_list) == 1:
            clauses.append("task_type = %s")
            params.append(task_types_list[0])
        elif filters.get("exclude_non_coding", False):
            clauses.append("COALESCE(task_type, '') <> 'non_coding'")

        if not filters.get("include_subagents", False):
            clauses.append("is_subagent = FALSE")

        if filters.get("only_rescued"):
            clauses.append("source_deleted = TRUE")

        if filters.get("only_quarantined"):
            clauses.append("privacy_quarantine = TRUE AND privacy_approved = FALSE")
        elif filters.get("exclude_quarantined", False):
            clauses.append("(privacy_quarantine = FALSE OR privacy_approved = TRUE)")

        if filters.get("has_thinking") is True:
            clauses.append("has_thinking = TRUE")

        if filters.get("has_verification") is True:
            clauses.append("has_verification = TRUE")

        min_tools = filters.get("min_tool_calls")
        if min_tools is not None and str(min_tools) != "":
            clauses.append("tool_call_count >= %s")
            params.append(int(min_tools))

        tool = filters.get("tool")
        if tool and tool != "all":
            clauses.append("tools_used @> %s::jsonb")
            params.append(json.dumps([str(tool)]))

        raw_stacks = filters.get("tech_tags")
        if raw_stacks is None or raw_stacks == "" or raw_stacks == []:
            raw_stacks = filters.get("tech_stack")
        stack_tokens: List[str] = []
        if isinstance(raw_stacks, (list, tuple, set)):
            stack_tokens = [str(s).strip().lower() for s in raw_stacks if str(s).strip() and str(s).strip().lower() != "all"]
        elif isinstance(raw_stacks, str) and raw_stacks.strip():
            stack_tokens = [s.strip().lower() for s in raw_stacks.split(",") if s.strip() and s.strip().lower() != "all"]
        if stack_tokens:
            # Match ANY listed auto-discovered tech_tags via GIN (`?|`), OR fallback substring match on project/title/topic
            # so arbitrary custom stacks, frameworks, or project names not in the preset list also work seamlessly.
            or_stack_clauses: List[str] = ["COALESCE(tech_tags, '[]'::jsonb) ?| %s::text[]"]
            params.append(stack_tokens)
            for tok in stack_tokens:
                like_tok = f"%{tok}%"
                or_stack_clauses.append("(project ILIKE %s OR title ILIKE %s OR COALESCE(judge->>'topic', '') ILIKE %s)")
                params.extend([like_tok, like_tok, like_tok])
            clauses.append(f"({' OR '.join(or_stack_clauses)})")

        q = str(filters.get("q") or "").strip()
        if q:
            clauses.append(
                "(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(project, '')) @@ plainto_tsquery('english', %s) "
                "OR title ILIKE %s OR project ILIKE %s OR primary_model ILIKE %s OR COALESCE(judge->>'topic', '') ILIKE %s)"
            )
            like = f"%{q}%"
            params.extend([q, like, like, like, like])

        return " AND ".join(clauses), params

    def list_sessions(self, filters: Dict[str, Any], limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        where_sql, params = self._build_session_where(filters)
        with self.connect() as conn:
            tot = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS cnt,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS sft_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::float AS total_cost_usd,
                    COALESCE(SUM(cache_savings_usd), 0)::float AS total_cache_savings_usd
                FROM sessions WHERE {where_sql}
                """,
                params,
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT
                    id, agent, raw_session_id, parent_session_id, is_subagent,
                    source_deleted, source_deleted_at, project, title, primary_model, models_used,
                    started_at, updated_at, message_count, user_turn_count, assistant_turn_count,
                    tool_call_count, tool_success_count, tool_error_count,
                    has_thinking, has_verification, outcome,
                    heuristic_score, llm_score, effective_score,
                    judged_by_model, task_type, difficulty, llm_pii_clean, llm_pii_findings,
                    privacy_quarantine, privacy_approved, privacy_risk, judge,
                    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, estimated_sft_tokens,
                    COALESCE(estimated_cost_usd, 0)::float AS estimated_cost_usd,
                    COALESCE(cache_savings_usd, 0)::float AS cache_savings_usd,
                    tools_used, COALESCE(tech_tags, '[]'::jsonb) AS tech_tags,
                    COALESCE(metadata->'pinned_tech_tags', '[]'::jsonb) AS pinned_tech_tags,
                    COALESCE(signals, '[]'::jsonb) AS signals,
                    metadata->'privacy' AS privacy_audit,
                    COALESCE((metadata->>'judge_skipped')::boolean, FALSE) AS judge_skipped
                FROM sessions
                WHERE {where_sql}
                ORDER BY COALESCE(started_at, ingested_at) DESC
                LIMIT %s OFFSET %s
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
            hb = conn.execute(
                "SELECT mode, current_agent, active_items FROM worker_heartbeats WHERE worker_id = 'primary'"
            ).fetchone()
        active_items = (
            list((hb or {}).get("active_items") or [])
            if isinstance((hb or {}).get("active_items"), list)
            else []
        )
        return {
            "total": int(tot["cnt"] or 0),
            "total_estimated_sft_tokens": int(tot["sft_tokens"] or 0),
            "total_cost_usd": float(tot["total_cost_usd"] or 0.0),
            "total_cache_savings_usd": float(tot["total_cache_savings_usd"] or 0.0),
            "worker_mode": (hb or {}).get("mode") or "idle",
            "active_items": active_items,
            "sessions": rows,
        }

    def fetch_sessions_for_export(self, filters: Dict[str, Any], limit: int = 50000) -> List[Dict[str, Any]]:
        export_filters = {
            **filters,
            "exclude_quarantined": filters.get("exclude_quarantined", True),
            "exclude_non_coding": filters.get("exclude_non_coding", True),
        }
        where_sql, params = self._build_session_where(export_filters)
        with self.connect() as conn:
            return conn.execute(
                f"""
                SELECT
                    id, agent, raw_session_id, is_subagent, cwd, project, primary_model,
                    has_verification, outcome, heuristic_score, llm_score, effective_score,
                    task_type, difficulty, judge,
                    privacy_quarantine, privacy_approved,
                    COALESCE(tech_tags, '[]'::jsonb) AS tech_tags,
                    COALESCE(signals, '[]'::jsonb) AS signals,
                    tool_definitions, messages, metadata
                FROM sessions
                WHERE {where_sql}
                ORDER BY COALESCE(started_at, ingested_at) ASC
                LIMIT %s
                """,
                [*params, int(limit)],
            ).fetchall()

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM sessions WHERE id = %s", (session_id,)).fetchone()

    def get_session_family(
        self,
        session_id: str,
        parent_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return parent summary, child subagent summaries, and sibling count for Parent <-> Subagent navigation."""
        summary_cols = (
            "id, agent, title, project, primary_model, is_subagent, "
            "started_at, message_count, tool_call_count, tool_error_count, "
            "effective_score, outcome, COALESCE(estimated_cost_usd, 0)::float AS estimated_cost_usd"
        )
        parent_row: Optional[Dict[str, Any]] = None
        siblings_count = 0
        with self.connect() as conn:
            if parent_session_id:
                parent_row = conn.execute(
                    f"SELECT {summary_cols} FROM sessions WHERE id = %s",
                    (parent_session_id,),
                ).fetchone()
                sib = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM sessions WHERE parent_session_id = %s AND id <> %s",
                    (parent_session_id, session_id),
                ).fetchone()
                siblings_count = int((sib or {}).get("cnt") or 0)
            child_rows = conn.execute(
                f"""
                SELECT {summary_cols}
                FROM sessions
                WHERE parent_session_id = %s
                ORDER BY COALESCE(started_at, ingested_at) ASC
                LIMIT 60
                """,
                (session_id,),
            ).fetchall()
        return {
            "parent": parent_row,
            "children": child_rows,
            "siblings_count": siblings_count,
        }

    def set_privacy_approval(self, session_id: str, approved: bool) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET privacy_approved = %s WHERE id = %s",
                (bool(approved), session_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_session_tech_tags(
        self,
        session_id: str,
        add_tags: Optional[Sequence[str]] = None,
        remove_tags: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Manually pin (`add_tags`) or remove (`remove_tags`) tech stack tags on a session.
        Persists `metadata.pinned_tech_tags` and `metadata.hidden_tech_tags` so manual pins
        and removals survive future re-ingests."""
        norm_add = sorted({t for raw in (add_tags or ()) if (t := normalize_tech_tag(raw))})
        norm_remove = sorted({t for raw in (remove_tags or ()) if (t := normalize_tech_tag(raw))})
        add_set = set(norm_add)
        remove_set = set(norm_remove)

        with self.connect() as conn:
            row = conn.execute(
                "SELECT tech_tags, metadata FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            if not row:
                return None

            current_tags = {
                str(t).strip().lower()
                for t in (row.get("tech_tags") or [])
                if isinstance(t, str) and t.strip()
            }
            meta = dict(row.get("metadata") or {})
            pinned = {
                str(t).strip().lower()
                for t in (meta.get("pinned_tech_tags") or [])
                if isinstance(t, str) and t.strip()
            }
            hidden = {
                str(t).strip().lower()
                for t in (meta.get("hidden_tech_tags") or [])
                if isinstance(t, str) and t.strip()
            }

            effective_add = add_set - remove_set
            pinned = (pinned | effective_add) - remove_set
            hidden = (hidden - effective_add) | remove_set
            updated_tags = sorted((current_tags | effective_add) - remove_set)
            pinned_list = sorted(pinned)
            hidden_list = sorted(hidden)

            meta["pinned_tech_tags"] = pinned_list
            meta["hidden_tech_tags"] = hidden_list

            conn.execute(
                "UPDATE sessions SET tech_tags = %s, metadata = %s WHERE id = %s",
                (self._Jsonb(updated_tags), self._Jsonb(meta), session_id),
            )
            conn.commit()
            return {
                "id": session_id,
                "tech_tags": updated_tags,
                "pinned_tech_tags": pinned_list,
            }

    def set_session_judge_skip(self, session_id: str, skipped: bool) -> bool:
        """Mark or unmark a session as skipped from automatic Local LLM queue scanning (also aborts in-flight Pass-2 chunks)."""
        with self.connect() as conn:
            if skipped:
                cur = conn.execute(
                    """
                    UPDATE sessions
                    SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{judge_skipped}', 'true'::jsonb),
                        judged_by_model = CASE
                            WHEN judged_by_model IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan')
                            THEN 'skipped_by_user'
                            ELSE judged_by_model
                        END
                    WHERE id = %s
                    """,
                    (session_id,),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE sessions
                    SET metadata = COALESCE(metadata, '{}'::jsonb) - 'judge_skipped',
                        judged_by_model = CASE
                            WHEN judged_by_model = 'skipped_by_user' AND llm_score IS NULL THEN NULL
                            WHEN judged_by_model = 'skipped_by_user' THEN 'heuristic'
                            ELSE judged_by_model
                        END
                    WHERE id = %s
                    """,
                    (session_id,),
                )
            conn.commit()
            return cur.rowcount > 0

    def is_session_judge_skipped(self, session_id: str) -> bool:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) OR COALESCE(judged_by_model, '') = 'skipped_by_user') AS sk FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            return bool(r and r["sk"])

    def fetch_unjudged_sessions(
        self,
        *,
        limit: int = 25,
        target_model: str = "",
        rejudge_outdated: bool = False,
        include_subagents: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses = [
            "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))"
        ]
        params: List[Any] = []
        if not include_subagents:
            clauses.append("(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')")
        if rejudge_outdated and target_model:
            clauses.append(
                "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM %s)"
            )
            params.append(target_model)
        else:
            clauses.append("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))")
        params.append(int(limit))
        where_sql = " AND ".join(clauses)
        with self.connect() as conn:
            return conn.execute(
                f"""
                SELECT id, agent, primary_model, project, title, judged_by_model, privacy_quarantine, is_subagent, tool_error_count, messages, metadata
                FROM sessions
                WHERE {where_sql}
                ORDER BY (COALESCE(judged_by_model, '') = 'pending_single_rejudge') DESC,
                         (privacy_quarantine = FALSE) DESC,
                         (COALESCE(estimated_sft_tokens, 0) <= 65536) DESC,
                         (is_subagent = FALSE) DESC,
                         (COALESCE(judged_by_model, '') = 'pending_privacy_rescan') DESC,
                         COALESCE(estimated_sft_tokens, 0) ASC,
                         COALESCE(started_at, ingested_at) DESC
                LIMIT %s
                """,
                params,
            ).fetchall()

    def count_pending_llm_sessions(self, *, target_model: str = "", rejudge_outdated: bool = False, include_subagents: bool = False) -> int:
        clauses = [
            "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))"
        ]
        params: List[Any] = []
        if not include_subagents:
            clauses.append("(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')")
        if rejudge_outdated and target_model:
            clauses.append(
                "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM %s)"
            )
            params.append(target_model)
        else:
            clauses.append("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))")
        with self.connect() as conn:
            r = conn.execute(f"SELECT COUNT(*) AS c FROM sessions WHERE {' AND '.join(clauses)}", params).fetchone()
            return int((r or {}).get("c") or 0)

    def rescrub_all_stored_sessions(
        self,
        *,
        queue_llm_rejudge: bool = True,
        force_rejudge_all: bool = False,
        include_subagents: bool = False,
        progress_cb: Any = None,
    ) -> Dict[str, int]:
        """Re-run the deterministic Presidio/surrogate firewall across ALL stored PostgreSQL sessions
        (including `source_deleted = TRUE` rescued archives) in low-memory 20-session batches, and queue
        eligible sessions for the 2-pass Chunked LLM PII & Sensitive-Domain Scanner."""
        scanned = 0
        modified = 0
        new_redactions = 0
        newly_quarantined = 0
        queued_llm = 0

        with self.connect() as conn:
            all_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM sessions ORDER BY id").fetchall()
            ]

        total_count = len(all_ids)
        batch_size = 20
        for start_idx in range(0, total_count, batch_size):
            batch_ids = all_ids[start_idx : start_idx + batch_size]
            last_title = ""
            last_sid = ""
            with self.connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, cwd, title, project, is_subagent, judged_by_model,
                           privacy_quarantine, privacy_risk, messages, metadata
                    FROM sessions
                    WHERE id = ANY(%s)
                    ORDER BY id
                    """,
                    (batch_ids,),
                ).fetchall()

                with conn.cursor() as cur:
                    for row in rows:
                        scanned += 1
                        sid = row["id"]
                        last_sid = sid
                        last_title = (row.get("title") or sid)[:80]
                        fw = SessionPrivacyFirewall(session_id=sid, cwd=row.get("cwd") or None)
                        orig_msgs = row["messages"] or []
                        orig_title = row["title"] or ""
                        orig_proj = row["project"] or ""

                        new_msgs = fw.scrub_messages(orig_msgs)
                        new_title = fw.scrub_text(orig_title)
                        new_proj = fw.scrub_text(orig_proj)
                        delta_red = sum(fw.audit.counts.values())

                        meta = dict(row["metadata"] or {})
                        priv = dict(meta.get("privacy") or {})
                        prev_counts = dict(priv.get("redaction_counts") or {})
                        if delta_red > 0:
                            for k, v in fw.audit.counts.items():
                                prev_counts[k] = int(prev_counts.get(k) or 0) + int(v)
                            priv["redaction_counts"] = dict(sorted(prev_counts.items()))
                            priv["total_redactions"] = int(priv.get("total_redactions") or 0) + delta_red

                        if fw.audit.financial_records_detected:
                            priv["financial_records_detected"] = True
                        if fw.audit.personal_mail_detected:
                            priv["personal_mail_detected"] = True
                        if fw.audit.sensitive_files_read:
                            priv["sensitive_files_read"] = sorted(
                                set(priv.get("sensitive_files_read") or []) | set(fw.audit.sensitive_files_read)
                            )
                        if fw.audit.sensitive_files_written:
                            priv["sensitive_files_written"] = sorted(
                                set(priv.get("sensitive_files_written") or []) | set(fw.audit.sensitive_files_written)
                            )

                        was_quarantined = bool(row["privacy_quarantine"])
                        must_q = bool(
                            was_quarantined
                            or fw.audit.privacy_quarantine
                            or priv.get("financial_records_detected")
                            or priv.get("personal_mail_detected")
                            or priv.get("llm_sensitive_domain")
                        )
                        if must_q and not was_quarantined:
                            newly_quarantined += 1

                        if must_q:
                            new_risk = "quarantined"
                        elif row["privacy_risk"] == "scrubbed" or int(priv.get("total_redactions") or 0) > 0 or priv.get("llm_scrubbed_spans"):
                            new_risk = "scrubbed"
                        else:
                            new_risk = "clean"

                        priv["privacy_quarantine"] = must_q
                        priv["privacy_risk"] = new_risk
                        meta["privacy"] = priv

                        should_queue_llm = bool(
                            queue_llm_rejudge
                            and (include_subagents or not row["is_subagent"])
                            and (force_rejudge_all or "pii_chunks_total" not in priv)
                        )
                        new_judged_by = "pending_privacy_rescan" if should_queue_llm else row["judged_by_model"]
                        if should_queue_llm:
                            queued_llm += 1

                        row_changed = (
                            delta_red > 0
                            or must_q != was_quarantined
                            or new_risk != row["privacy_risk"]
                            or new_title != orig_title
                            or new_proj != orig_proj
                            or new_judged_by != row["judged_by_model"]
                        )
                        if row_changed:
                            if delta_red > 0 or must_q != was_quarantined:
                                modified += 1
                            new_redactions += delta_red
                            cur.execute(
                                """
                                UPDATE sessions
                                SET title = %s,
                                    project = %s,
                                    messages = %s,
                                    metadata = %s,
                                    privacy_quarantine = %s,
                                    privacy_risk = %s,
                                    judged_by_model = %s
                                WHERE id = %s
                                """,
                                (
                                    new_title,
                                    new_proj,
                                    self._Jsonb(new_msgs),
                                    self._Jsonb(meta),
                                    must_q,
                                    new_risk,
                                    new_judged_by,
                                    sid,
                                ),
                            )
                conn.commit()
            if callable(progress_cb):
                try:
                    progress_cb(scanned, total_count, last_title, last_sid)
                except TypeError:
                    progress_cb(scanned, total_count, last_title)

        return {
            "sessions_scanned": scanned,
            "sessions_modified": modified,
            "new_redactions": new_redactions,
            "newly_quarantined": newly_quarantined,
            "queued_for_llm": queued_llm,
        }

    def fetch_quarantined_sessions(self, limit: int = 500) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT id, agent, primary_model, project, title, assistant_turn_count,
                       tool_error_count, llm_score, task_type, llm_pii_clean, llm_pii_findings,
                       messages, metadata
                FROM sessions
                WHERE privacy_quarantine = TRUE AND privacy_approved = FALSE
                ORDER BY effective_score DESC, COALESCE(started_at, ingested_at) DESC
                LIMIT %s
                """,
                (int(limit),),
            ).fetchall()

    def promote_quarantined_to_scrubbed(self, session_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET privacy_quarantine = FALSE,
                    privacy_risk = 'scrubbed'
                WHERE id = %s
                """,
                (session_id,),
            )
            conn.commit()

    def queue_single_session_rejudge(self, session_id: str) -> bool:
        """Queue ONE specific session at Priority #1 for uncapped 2-pass Local LLM quality + chunked PII evaluation."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, cwd, title, project, messages, metadata FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            if not row:
                return False
            fw = SessionPrivacyFirewall(session_id=session_id, cwd=row.get("cwd") or None)
            new_msgs = fw.scrub_messages(row["messages"] or [])
            new_title = fw.scrub_text(row["title"] or "")
            new_proj = fw.scrub_text(row["project"] or "")
            delta_red = sum(fw.audit.counts.values())
            meta = dict(row["metadata"] or {})
            meta.pop("judge_skipped", None)
            if delta_red > 0:
                priv = dict(meta.get("privacy") or {})
                priv["total_redactions"] = int(priv.get("total_redactions") or 0) + delta_red
                meta["privacy"] = priv
            conn.execute(
                """
                UPDATE sessions
                SET title = %s,
                    project = %s,
                    messages = %s,
                    metadata = %s,
                    judged_by_model = 'pending_single_rejudge'
                WHERE id = %s
                """,
                (new_title, new_proj, self._Jsonb(new_msgs), self._Jsonb(meta), session_id),
            )
            conn.commit()
            return True

    def queue_partial_coverage_sessions(
        self,
        *,
        exclude_ids: Sequence[str] = (),
        include_subagents: bool = False,
    ) -> Dict[str, Any]:
        """Queue ONLY coding sessions held in Quarantine due to partial chunk coverage (>32 chunks or transient drop),
        excluding real sensitive-domain/non_coding/credential-write quarantines."""
        excluded = set(exclude_ids or ())
        queued_ids: List[str] = []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, is_subagent, task_type, llm_pii_findings, judge, metadata
                FROM sessions
                WHERE privacy_quarantine = TRUE AND privacy_approved = FALSE
                ORDER BY COALESCE(estimated_sft_tokens, 0) ASC
                """
            ).fetchall()
            for r in rows:
                sid = r["id"]
                if sid in excluded:
                    continue
                if r["is_subagent"] and not include_subagents:
                    continue
                if str(r.get("task_type") or "") == "non_coding":
                    continue
                meta = r.get("metadata") or {}
                priv = meta.get("privacy") or {}
                if (
                    priv.get("llm_sensitive_domain")
                    or priv.get("financial_records_detected")
                    or priv.get("personal_mail_detected")
                    or priv.get("sensitive_files_written")
                ):
                    continue
                findings = [str(x) for x in (r.get("llm_pii_findings") or (r.get("judge") or {}).get("pii_findings") or [])]
                is_partial = any("partial chunk coverage" in f.lower() for f in findings) or (
                    priv.get("pii_full_coverage") is False and int(priv.get("pii_chunks_total") or 0) > 1
                )
                if is_partial:
                    queued_ids.append(sid)
            if queued_ids:
                conn.execute(
                    "UPDATE sessions SET judged_by_model = 'pending_single_rejudge' WHERE id = ANY(%s)",
                    (queued_ids,),
                )
                conn.commit()
        return {"queued_count": len(queued_ids), "session_ids": queued_ids}

    def save_llm_verdict(
        self,
        session_id: str,
        verdict: Dict[str, Any],
        *,
        judge_model: str = "",
        quarantine_on_pii: bool = True,
        auto_scrub_pii: bool = True,
        allow_regex_promotion: bool = False,
    ) -> bool:
        """Save LLM judge verdict and optionally auto-scrub semantic PII spans in-place.
        Returns True if the session ended clean/scrubbed (not quarantined)."""
        pii_clean = verdict.get("pii_clean")
        if pii_clean is not None:
            pii_clean = bool(pii_clean)
        pii_findings = verdict.get("pii_findings") if isinstance(verdict.get("pii_findings"), list) else []
        replacements = verdict.get("pii_replacements") if isinstance(verdict.get("pii_replacements"), list) else []
        sensitive_domain = bool(verdict.get("sensitive_domain", False))

        with self.connect() as conn:
            existing = conn.execute(
                "SELECT title, project, assistant_turn_count, privacy_quarantine, privacy_risk, messages, metadata FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            if not existing:
                return False

            msgs = existing["messages"] or []
            title = existing["title"] or ""
            project = existing["project"] or ""
            meta = dict(existing["metadata"] or {})
            priv = dict(meta.get("privacy") or {})
            applied_spans: List[Dict[str, Any]] = []
            full_transcript_chars = len(json.dumps(msgs, ensure_ascii=False))
            pii_full_coverage = bool(verdict.get("pii_full_coverage", full_transcript_chars <= 48000))

            priv["llm_sensitive_domain"] = sensitive_domain
            if "pii_chunks_scanned" in verdict:
                priv["pii_chunks_scanned"] = int(verdict.get("pii_chunks_scanned") or 0)
                priv["pii_chunks_total"] = int(verdict.get("pii_chunks_total") or 0)
                priv["pii_full_coverage"] = pii_full_coverage

            # Scrub diagnostic text (`pii_findings`, `reason`, `topic`) using HMAC-seeded Faker vault
            # and NEVER store raw `pii_replacements.find` in Postgres!
            if replacements:
                pii_findings = scrub_strings_with_replacements(
                    [str(x) for x in pii_findings], replacements, session_id=session_id
                )
                scrubbed_diag = scrub_strings_with_replacements(
                    [str(verdict.get("reason") or ""), str(verdict.get("topic") or "")],
                    replacements,
                    session_id=session_id,
                )
                verdict = {**verdict, "reason": scrubbed_diag[0], "topic": scrubbed_diag[1], "pii_findings": pii_findings}
            verdict = {k: v for k, v in verdict.items() if k != "pii_replacements"}

            if pii_clean is False and auto_scrub_pii and replacements:
                msgs, title, project, applied_spans = apply_llm_pii_replacements(
                    msgs, title, project, replacements, session_id=session_id
                )
                if applied_spans:
                    prev_spans = list(priv.get("llm_scrubbed_spans") or [])
                    priv["llm_scrubbed_spans"] = prev_spans + applied_spans
                    priv["llm_scrubbed_findings"] = pii_findings
                    meta["privacy"] = priv
                    if pii_full_coverage and not sensitive_domain:
                        pii_clean = True
                        pii_findings = []
                        verdict = {**verdict, "pii_clean": True, "pii_auto_scrubbed": applied_spans, "pii_findings": []}
                    elif sensitive_domain:
                        note = "Sensitive non-coding domain flagged by LLM Judge (held in Quarantine)"
                        if not any("sensitive non-coding domain" in str(f).lower() for f in pii_findings):
                            pii_findings = list(pii_findings) + [note]
                        verdict = {**verdict, "pii_clean": False, "pii_auto_scrubbed": applied_spans, "pii_findings": pii_findings}
                    else:
                        pii_findings = list(pii_findings) + [
                            f"Partial chunk coverage ({priv.get('pii_chunks_scanned', 1)}/{priv.get('pii_chunks_total', '?')} chunks, {full_transcript_chars:,} chars); held in Quarantine for manual verification"
                        ]
                        verdict = {**verdict, "pii_clean": False, "pii_auto_scrubbed": applied_spans, "pii_findings": pii_findings}

            if sensitive_domain and not any("sensitive" in str(f).lower() for f in pii_findings):
                pii_findings = list(pii_findings) + ["Sensitive non-coding domain flagged by LLM Judge (held in Quarantine)"]
                verdict = {**verdict, "pii_findings": pii_findings}

            # Determine whether regex-level or LLM sensitive-domain/financial/personal-mail rules strictly require quarantine
            sens_written = bool(priv.get("sensitive_files_written"))
            fin_or_mail = bool(
                priv.get("financial_records_detected")
                or priv.get("personal_mail_detected")
                or sensitive_domain
            )
            asst_turns = int(existing["assistant_turn_count"] or 1)
            asst_hits = int(priv.get("assistant_secret_hits") or 0)
            asst_sec_turns = int(priv.get("assistant_secret_turns") or (1 if asst_hits > 0 else 0))
            regex_must_quarantine = (
                sens_written
                or fin_or_mail
                or (asst_turns <= 2 and asst_hits > 0)
                or (asst_sec_turns >= 3 and (asst_sec_turns / max(1, asst_turns)) > 0.30)
            )

            flag_llm_quarantine = bool(quarantine_on_pii and (pii_clean is False or sensitive_domain))
            if allow_regex_promotion or applied_spans or (pii_full_coverage and pii_clean is True and not sensitive_domain):
                new_quarantine = bool(regex_must_quarantine or flag_llm_quarantine)
            else:
                new_quarantine = bool(existing["privacy_quarantine"] or flag_llm_quarantine)

            if new_quarantine:
                new_risk = "quarantined"
            elif applied_spans or existing["privacy_risk"] in ("scrubbed", "quarantined") or int(priv.get("total_redactions") or 0) > 0:
                new_risk = "scrubbed"
            else:
                new_risk = "clean"

            priv["privacy_quarantine"] = new_quarantine
            priv["privacy_risk"] = new_risk
            meta["privacy"] = priv

            conn.execute(
                """
                UPDATE sessions
                SET title = %s,
                    project = %s,
                    messages = %s,
                    metadata = %s,
                    llm_score = %s,
                    judged_by_model = %s,
                    judged_at = NOW(),
                    task_type = COALESCE(%s, task_type),
                    difficulty = COALESCE(%s, difficulty),
                    llm_pii_clean = COALESCE(%s, llm_pii_clean),
                    llm_pii_findings = %s,
                    privacy_quarantine = %s,
                    privacy_risk = %s,
                    judge = %s
                WHERE id = %s
                """,
                (
                    title,
                    project,
                    self._Jsonb(msgs),
                    self._Jsonb(meta),
                    int(verdict["score"]),
                    judge_model or verdict.get("model") or "llm",
                    verdict.get("task_type") or None,
                    verdict.get("difficulty") or None,
                    pii_clean,
                    self._Jsonb(pii_findings),
                    new_quarantine,
                    new_risk,
                    self._Jsonb(verdict),
                    session_id,
                ),
            )
            conn.commit()
            return not new_quarantine

    def record_export_run(
        self,
        *,
        name: str,
        filters: Dict[str, Any],
        options: Dict[str, Any],
        report: Dict[str, Any],
        output_dir: str,
    ) -> Dict[str, Any]:
        Jsonb = self._Jsonb
        with self.connect() as conn:
            row = conn.execute(
                """
                INSERT INTO export_runs (
                    name, filters, options, train_records, valid_records, rejected_records, output_dir, report
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    name,
                    Jsonb(filters),
                    Jsonb(options),
                    int(report.get("train_records") or 0),
                    int(report.get("valid_records") or 0),
                    int(report.get("rejected_records") or 0),
                    output_dir,
                    Jsonb(report),
                ),
            ).fetchone()
            conn.commit()
            return row

    def get_export_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM export_runs WHERE id = %s", (int(run_id),)).fetchone()

    def delete_export_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "DELETE FROM export_runs WHERE id = %s RETURNING *",
                (int(run_id),),
            ).fetchone()
            if row and row.get("output_dir"):
                rem = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM export_runs WHERE output_dir = %s",
                    (row["output_dir"],),
                ).fetchone()
                row = {**row, "shared_dir_remaining": int((rem or {}).get("cnt") or 0)}
            conn.commit()
            return row

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level_sessions,
                    COUNT(*) FILTER (WHERE is_subagent) AS subagent_sessions,
                    COUNT(*) FILTER (WHERE effective_score >= 4 AND NOT is_subagent AND (NOT privacy_quarantine OR privacy_approved)) AS sft_ready_sessions,
                    COUNT(*) FILTER (WHERE source_deleted) AS rescued_sessions,
                    COUNT(*) FILTER (WHERE privacy_quarantine AND NOT privacy_approved) AS quarantined_sessions,
                    COUNT(*) FILTER (WHERE privacy_risk = 'scrubbed') AS scrubbed_sessions,
                    COUNT(*) FILTER (WHERE has_thinking) AS thinking_sessions,
                    COUNT(*) FILTER (WHERE has_verification) AS verified_sessions,
                    COUNT(*) FILTER (WHERE llm_score IS NOT NULL) AS llm_judged_sessions,
                    COUNT(*) FILTER (WHERE llm_pii_clean = FALSE) AS llm_pii_flagged_sessions,
                    COUNT(*) FILTER (WHERE COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash']) AS doom_loop_sessions,
                    COALESCE(SUM(tool_call_count), 0) AS total_tool_calls,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS total_sft_tokens,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS total_api_tokens,
                    COALESCE(SUM(cache_read_tokens), 0) AS total_cache_read_tokens,
                    COALESCE(SUM(cache_write_tokens), 0) AS total_cache_write_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::float AS total_cost_usd,
                    COALESCE(SUM(cache_savings_usd), 0)::float AS total_cache_savings_usd
                FROM sessions
                """
            ).fetchone()

            by_agent = conn.execute(
                """
                SELECT
                    agent,
                    COUNT(*) AS sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                    COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                    COUNT(*) FILTER (WHERE source_deleted) AS rescued,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS sft_tokens,
                    COALESCE(SUM(tool_call_count), 0) AS tool_calls,
                    COALESCE(SUM(estimated_cost_usd), 0)::float AS cost_usd,
                    COALESCE(SUM(cache_savings_usd), 0)::float AS cache_savings_usd
                FROM sessions
                GROUP BY agent
                ORDER BY sessions DESC
                """
            ).fetchall()

            by_model = conn.execute(
                """
                SELECT
                    primary_model AS model,
                    agent,
                    COUNT(*) AS sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                    COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                    ROUND(AVG(effective_score), 2)::float AS avg_score,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS sft_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::float AS cost_usd,
                    COALESCE(SUM(cache_savings_usd), 0)::float AS cache_savings_usd
                FROM sessions
                GROUP BY primary_model, agent
                ORDER BY sessions DESC
                LIMIT 30
                """
            ).fetchall()

            by_signal = conn.execute(
                """
                SELECT sig AS signal, COUNT(*) AS count
                FROM sessions, jsonb_array_elements_text(COALESCE(signals, '[]'::jsonb)) AS sig
                GROUP BY sig
                ORDER BY count DESC
                """
            ).fetchall()

            by_tech = conn.execute(
                """
                SELECT
                    tag,
                    tag AS tech,
                    COUNT(*) AS sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                    COUNT(*) FILTER (WHERE COALESCE(llm_score, heuristic_score) >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS sft_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::float AS cost_usd
                FROM sessions, jsonb_array_elements_text(COALESCE(tech_tags, '[]'::jsonb)) AS tag
                GROUP BY tag
                ORDER BY sessions DESC, sft_tokens DESC
                LIMIT 30
                """
            ).fetchall()

            by_score = conn.execute(
                """
                SELECT effective_score AS score, COUNT(*) AS count
                FROM sessions
                WHERE NOT is_subagent
                GROUP BY effective_score
                ORDER BY effective_score DESC
                """
            ).fetchall()

            top_tools = conn.execute(
                """
                SELECT tool_name, COUNT(*) AS session_count
                FROM sessions, jsonb_array_elements_text(tools_used) AS tool_name
                GROUP BY tool_name
                ORDER BY session_count DESC
                LIMIT 20
                """
            ).fetchall()

            top_tech_tags = conn.execute(
                """
                SELECT
                    tag,
                    COUNT(*) AS session_count,
                    COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS clean_high_score
                FROM sessions, jsonb_array_elements_text(COALESCE(tech_tags, '[]'::jsonb)) AS tag
                GROUP BY tag
                ORDER BY session_count DESC
                LIMIT 32
                """
            ).fetchall()

            worker = conn.execute(
                "SELECT * FROM worker_heartbeats WHERE worker_id = 'primary'"
            ).fetchone()

            exports = conn.execute(
                """
                SELECT id, name, created_at, filters, options, train_records, valid_records, rejected_records, output_dir,
                       (report - 'rejected_details') AS report
                FROM export_runs
                ORDER BY created_at DESC
                LIMIT 15
                """
            ).fetchall()

            scan_interval = self.get_scan_interval(conn=conn)
            llm_cfg = self.get_llm_config(mask_secret=True, conn=conn)
            by_task = conn.execute(
                """
                SELECT task_type, COUNT(*) AS count
                FROM sessions
                WHERE task_type IS NOT NULL AND task_type <> ''
                GROUP BY task_type
                ORDER BY count DESC
                """
            ).fetchall()

            # Build live Worker & LLM Judge Queue Preview for hover popover
            active_items = list((worker or {}).get("active_items") or []) if isinstance((worker or {}).get("active_items"), list) else []
            active_ids = {str(it.get("id")) for it in active_items if isinstance(it, dict) and it.get("id")}
            q_clauses = [
                "(COALESCE(judged_by_model, '') = 'pending_single_rejudge' OR (COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE AND COALESCE(judged_by_model, '') <> 'skipped_by_user'))"
            ]
            q_params: List[Any] = []
            if not llm_cfg.get("include_subagents", False):
                q_clauses.append("(is_subagent = FALSE OR judged_by_model = 'pending_single_rejudge')")
            target_m = str(llm_cfg.get("model") or "")
            if llm_cfg.get("rejudge_outdated_models", False) and target_m:
                q_clauses.append(
                    "(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan') OR judged_by_model IS DISTINCT FROM %s)"
                )
                q_params.append(target_m)
            elif llm_cfg.get("enabled", True):
                q_clauses.append("(llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan'))")
            else:
                q_clauses.append("judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan')")

            q_where = " AND ".join(q_clauses)
            q_tot_row = conn.execute(f"SELECT COUNT(*) AS c FROM sessions WHERE {q_where}", q_params).fetchone()
            pending_total = int((q_tot_row or {}).get("c") or 0)
            raw_next = conn.execute(
                f"""
                SELECT id, agent, project, title, primary_model, privacy_quarantine, is_subagent, message_count, estimated_sft_tokens
                FROM sessions
                WHERE {q_where}
                ORDER BY (COALESCE(judged_by_model, '') = 'pending_single_rejudge') DESC,
                         (privacy_quarantine = FALSE) DESC,
                         (COALESCE(estimated_sft_tokens, 0) <= 65536) DESC,
                         (is_subagent = FALSE) DESC,
                         (COALESCE(judged_by_model, '') = 'pending_privacy_rescan') DESC,
                         COALESCE(estimated_sft_tokens, 0) ASC,
                         COALESCE(started_at, ingested_at) DESC
                LIMIT 14
                """,
                q_params,
            ).fetchall()
            next_up = [r for r in raw_next if r["id"] not in active_ids][:10]
            worker_queue = {
                "pending_total": pending_total,
                "active_items": active_items,
                "next_up": next_up,
            }

        return {
            "totals": totals,
            "by_agent": by_agent,
            "by_model": by_model,
            "by_score": by_score,
            "by_signal": by_signal,
            "by_tech": by_tech,
            "by_task_type": by_task,
            "top_tools": top_tools,
            "top_tech_tags": top_tech_tags,
            "worker": worker,
            "worker_queue": worker_queue,
            "scan_interval_sec": scan_interval,
            "llm_config": llm_cfg,
            "recent_exports": exports,
        }

    def get_corpus_health_checks(self) -> Dict[str, Any]:
        """Run a single fast SQL diagnostic pass over `sessions` + `worker_heartbeats` for self-healing alerts."""
        with self.connect() as conn:
            r = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level_sessions,
                    COUNT(*) FILTER (WHERE NOT is_subagent AND primary_model = 'unknown') AS unknown_model_count,
                    COUNT(*) FILTER (
                        WHERE message_count >= 4
                          AND input_tokens = 0
                          AND output_tokens = 0
                          AND cache_read_tokens = 0
                    ) AS zero_token_count,
                    COUNT(*) FILTER (
                        WHERE is_subagent = TRUE
                          AND parent_session_id IS NOT NULL
                          AND NOT EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id)
                    ) AS orphaned_subagent_count,
                    COUNT(*) FILTER (
                        WHERE COALESCE(signals, '[]'::jsonb) ?| ARRAY['doom_loop', 'tool_thrash']
                    ) AS doom_loop_count,
                    COUNT(*) FILTER (
                        WHERE NOT is_subagent
                          AND llm_score IS NULL
                          AND (NOT privacy_quarantine OR privacy_approved)
                          AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                          AND COALESCE(judged_by_model, '') <> 'skipped_by_user'
                    ) AS unjudged_backlog_count,
                    (SELECT COUNT(*) FROM worker_heartbeats WHERE worker_id = 'primary') AS has_worker_hb,
                    (SELECT (last_heartbeat_at > NOW() - INTERVAL '3 minutes') FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_fresh,
                    (SELECT EXTRACT(EPOCH FROM (NOW() - last_heartbeat_at))::int FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_age_sec,
                    (SELECT mode FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_mode
                FROM sessions
                """
            ).fetchone() or {}

        total_n = int(r.get("total_sessions") or 0)
        top_n = int(r.get("top_level_sessions") or 0)
        checks: List[Dict[str, Any]] = []

        # 1. unknown_model
        unk_cnt = int(r.get("unknown_model_count") or 0)
        unk_pct = round((unk_cnt / top_n) * 100.0, 1) if top_n > 0 else 0.0
        unk_status = "ok" if unk_cnt == 0 else ("warn" if unk_pct >= 25.0 else "info")
        checks.append({
            "id": "unknown_model",
            "label": "Unknown Model Attribution",
            "status": unk_status,
            "count": unk_cnt,
            "pct": unk_pct,
            "message": (
                f"{unk_cnt} top-level session(s) ({unk_pct}%) have primary_model='unknown'"
                if unk_cnt > 0
                else "All top-level sessions have attributed models"
            ),
        })

        # 2. zero_token_usage (advisory/info unless >80%)
        zt_cnt = int(r.get("zero_token_count") or 0)
        zt_pct = round((zt_cnt / total_n) * 100.0, 1) if total_n > 0 else 0.0
        zt_status = "ok" if zt_cnt == 0 else ("warn" if (total_n >= 10 and zt_pct > 80.0) else "info")
        checks.append({
            "id": "zero_token_usage",
            "label": "Zero Token Usage",
            "status": zt_status,
            "count": zt_cnt,
            "pct": zt_pct,
            "message": (
                f"{zt_cnt} session(s) ({zt_pct}%) have >=4 turns with zero token counters (advisory for harnesses without token telemetry)"
                if zt_cnt > 0
                else "All multi-turn sessions report token telemetry"
            ),
        })

        # 3. orphaned_subagents
        orph_cnt = int(r.get("orphaned_subagent_count") or 0)
        orph_status = "ok" if orph_cnt == 0 else ("warn" if orph_cnt >= 25 else "info")
        checks.append({
            "id": "orphaned_subagents",
            "label": "Orphaned Subagents",
            "status": orph_status,
            "count": orph_cnt,
            "pct": round((orph_cnt / total_n) * 100.0, 1) if total_n > 0 else 0.0,
            "message": (
                f"{orph_cnt} subagent session(s) reference a missing parent_session_id"
                if orph_cnt > 0
                else "All subagent sessions link cleanly to a parent session"
            ),
        })

        # 4. doom_loops
        dl_cnt = int(r.get("doom_loop_count") or 0)
        dl_pct = round((dl_cnt / total_n) * 100.0, 1) if total_n > 0 else 0.0
        dl_status = "ok" if dl_cnt == 0 else ("warn" if dl_pct >= 15.0 else "info")
        checks.append({
            "id": "doom_loops",
            "label": "Doom Loops & Tool Thrashing",
            "status": dl_status,
            "count": dl_cnt,
            "pct": dl_pct,
            "message": (
                f"{dl_cnt} session(s) ({dl_pct}%) flagged with doom_loop or tool_thrash signals"
                if dl_cnt > 0
                else "No doom_loop or tool_thrash trajectories detected"
            ),
        })

        # 5. unjudged_backlog
        unj_cnt = int(r.get("unjudged_backlog_count") or 0)
        unj_pct = round((unj_cnt / top_n) * 100.0, 1) if top_n > 0 else 0.0
        unj_status = "ok" if unj_cnt == 0 else ("warn" if unj_cnt >= 50 else "info")
        checks.append({
            "id": "unjudged_backlog",
            "label": "Unjudged Clean Backlog",
            "status": unj_status,
            "count": unj_cnt,
            "pct": unj_pct,
            "message": (
                f"{unj_cnt} clean top-level session(s) awaiting LLM Judge scoring"
                if unj_cnt > 0
                else "All clean top-level sessions have been scored"
            ),
        })

        # 6. worker_alive
        has_hb = int(r.get("has_worker_hb") or 0) > 0
        worker_fresh = bool(r.get("worker_fresh"))
        worker_age = int(r["worker_age_sec"]) if r.get("worker_age_sec") is not None else None
        worker_mode = str(r.get("worker_mode") or "unknown")
        if not has_hb:
            w_status = "info"
            w_count = 0
            w_msg = "No worker heartbeat recorded yet (advisory)"
        elif worker_fresh:
            w_status = "ok"
            w_count = 0
            w_msg = f"Worker alive (mode={worker_mode}, heartbeat {worker_age}s ago)"
        else:
            w_status = "warn"
            w_count = 1
            w_msg = f"Worker heartbeat stale ({worker_age}s ago, mode={worker_mode})"
        checks.append({
            "id": "worker_alive",
            "label": "Worker Heartbeat",
            "status": w_status,
            "count": w_count,
            "pct": 0.0,
            "message": w_msg,
        })

        statuses = {c["status"] for c in checks}
        if "error" in statuses:
            overall_status = "error"
        elif "warn" in statuses:
            overall_status = "warn"
        else:
            overall_status = "healthy"

        return {
            "status": overall_status,
            "checked_sessions": total_n,
            "checks": checks,
        }

    def sync_corpus_verification_results(self, results_path: str) -> int:
        """Link deterministic build/test verification flags from `corpus-results.jsonl` onto
        matching `claude-code:<session_id>` rows in PostgreSQL."""
        if not results_path or not os.path.isfile(results_path):
            return 0
        latest_by_sid: Dict[str, Dict[str, Any]] = {}
        try:
            with open(results_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    sid = rec.get("session_id")
                    if isinstance(sid, str) and sid.strip():
                        latest_by_sid[sid.strip()] = rec
        except OSError:
            return 0

        if not latest_by_sid:
            return 0

        Jsonb = self._Jsonb
        updated = 0
        with self.connect() as conn:
            with conn.cursor() as cur:
                for sid, rec in latest_by_sid.items():
                    passed = bool(rec.get("passed_verification"))
                    payload = {
                        "passed": passed,
                        "checks": rec.get("checks") or {},
                        "category": rec.get("category") or "",
                        "project_id": rec.get("id") or "",
                    }
                    candidate_ids = list({
                        f"{rec.get('agent') or 'claude-code'}:{sid}",
                        f"claude-code:{sid}",
                        f"codex:{sid}",
                    })
                    cur.execute(
                        """
                        UPDATE sessions
                        SET metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object('corpus_verification', %s::jsonb),
                            has_verification = CASE WHEN %s THEN TRUE ELSE has_verification END,
                            outcome = CASE WHEN %s THEN 'success' ELSE outcome END,
                            heuristic_score = CASE WHEN %s THEN GREATEST(heuristic_score, 5) ELSE heuristic_score END
                        WHERE id = ANY(%s)
                        """,
                        (Jsonb(payload), passed, passed, passed, candidate_ids),
                    )
                    updated += cur.rowcount
            conn.commit()
        return updated

    def export_backup_snapshot(self, out_path: str, keep_daily: int = 7) -> int:
        """Atomically stream all archived sessions (including rescued `source_deleted=TRUE` rows
        and LLM curation judgments) to a gzipped JSONL snapshot on the host-mounted volume.
        Refuses to overwrite an existing non-empty snapshot if the database is unexpectedly empty."""
        abs_out = os.path.abspath(out_path)
        bdir = os.path.dirname(abs_out)
        os.makedirs(bdir, exist_ok=True)

        def _json_default(val: Any) -> Any:
            if isinstance(val, datetime):
                return val.isoformat()
            return str(val)

        with self.connect() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()
            total_count = int((total_row or {}).get("c") or 0)
            if total_count == 0 and os.path.isfile(abs_out) and os.path.getsize(abs_out) > 64:
                return 0

            tmp_path = f"{abs_out}.tmp.{os.getpid()}"
            written = 0
            try:
                with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as gz:
                    with conn.cursor(name="backup_stream_cursor") as cur:
                        cur.itersize = 100
                        cur.execute("SELECT * FROM sessions ORDER BY id")
                        for row in cur:
                            rec = dict(row)
                            rec.pop("effective_score", None)
                            gz.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
                            written += 1
                os.replace(tmp_path, abs_out)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

        # Maintain one immutable daily snapshot (`sessions-YYYY-MM-DD.jsonl.gz`) for disaster recovery
        if written > 0 and keep_daily > 0:
            day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            daily_path = os.path.join(bdir, f"sessions-{day_tag}.jsonl.gz")
            if not os.path.isfile(daily_path):
                try:
                    import shutil
                    shutil.copy2(abs_out, daily_path)
                except OSError:
                    pass
            try:
                dailies = sorted(
                    os.path.join(bdir, fn)
                    for fn in os.listdir(bdir)
                    if fn.startswith("sessions-20") and fn.endswith(".jsonl.gz")
                )
                for old_p in dailies[:-keep_daily]:
                    try:
                        os.remove(old_p)
                    except OSError:
                        pass
            except OSError:
                pass

        return written

    def restore_backup_snapshot(self, backup_path: str) -> int:
        """Non-destructively restore/merge archived sessions from a `.jsonl.gz` (or `.jsonl`) snapshot."""
        if not os.path.isfile(backup_path):
            raise FileNotFoundError(f"Backup snapshot not found: {backup_path}")

        Jsonb = self._Jsonb
        opener = gzip.open if backup_path.endswith(".gz") else open
        restored = 0

        with self.connect() as conn:
            with conn.cursor() as cur, opener(backup_path, "rt", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict) or not rec.get("id"):
                        continue
                    sp_name = f"sp_rest_{idx}"
                    cur.execute(f"SAVEPOINT {sp_name}")
                    try:
                        cur.execute(
                            """
                            INSERT INTO sessions (
                                id, agent, raw_session_id, parent_session_id, is_subagent,
                                source_key, source_deleted, source_deleted_at,
                                project, cwd, title, primary_model, models_used,
                                started_at, updated_at, ingested_at,
                                message_count, user_turn_count, assistant_turn_count,
                                tool_call_count, tool_success_count, tool_error_count,
                                has_thinking, has_verification, outcome, heuristic_score, llm_score,
                                privacy_quarantine, privacy_approved, privacy_risk,
                                judged_by_model, judged_at, task_type, difficulty,
                                llm_pii_clean, llm_pii_findings, judge,
                                input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                                estimated_sft_tokens, tools_used, tool_definitions, messages, metadata
                            ) VALUES (
                                %(id)s, %(agent)s, %(raw_session_id)s, %(parent_session_id)s, %(is_subagent)s,
                                %(source_key)s, %(source_deleted)s, %(source_deleted_at)s,
                                %(project)s, %(cwd)s, %(title)s, %(primary_model)s, %(models_used)s,
                                %(started_at)s, %(updated_at)s, COALESCE(%(ingested_at)s, NOW()),
                                %(message_count)s, %(user_turn_count)s, %(assistant_turn_count)s,
                                %(tool_call_count)s, %(tool_success_count)s, %(tool_error_count)s,
                                %(has_thinking)s, %(has_verification)s, %(outcome)s, %(heuristic_score)s, %(llm_score)s,
                                %(privacy_quarantine)s, %(privacy_approved)s, %(privacy_risk)s,
                                %(judged_by_model)s, %(judged_at)s, %(task_type)s, %(difficulty)s,
                                %(llm_pii_clean)s, %(llm_pii_findings)s, %(judge)s,
                                %(input_tokens)s, %(output_tokens)s, %(cache_read_tokens)s, %(cache_write_tokens)s,
                                %(estimated_sft_tokens)s, %(tools_used)s, %(tool_definitions)s, %(messages)s, %(metadata)s
                            )
                            ON CONFLICT (id) DO UPDATE SET
                                messages = CASE WHEN EXCLUDED.message_count > sessions.message_count THEN EXCLUDED.messages ELSE sessions.messages END,
                                message_count = GREATEST(sessions.message_count, EXCLUDED.message_count),
                                estimated_sft_tokens = GREATEST(sessions.estimated_sft_tokens, EXCLUDED.estimated_sft_tokens),
                                llm_score = COALESCE(sessions.llm_score, EXCLUDED.llm_score),
                                judged_by_model = COALESCE(sessions.judged_by_model, EXCLUDED.judged_by_model),
                                judged_at = COALESCE(sessions.judged_at, EXCLUDED.judged_at),
                                task_type = COALESCE(sessions.task_type, EXCLUDED.task_type),
                                difficulty = COALESCE(sessions.difficulty, EXCLUDED.difficulty),
                                llm_pii_clean = COALESCE(sessions.llm_pii_clean, EXCLUDED.llm_pii_clean),
                                judge = CASE WHEN sessions.judge = '{}'::jsonb THEN EXCLUDED.judge ELSE sessions.judge END,
                                privacy_approved = sessions.privacy_approved OR EXCLUDED.privacy_approved
                            """,
                            {
                                "id": rec["id"],
                                "agent": rec.get("agent", "unknown"),
                                "raw_session_id": rec.get("raw_session_id", rec["id"]),
                                "parent_session_id": rec.get("parent_session_id"),
                                "is_subagent": bool(rec.get("is_subagent", False)),
                                "source_key": rec.get("source_key"),
                                "source_deleted": bool(rec.get("source_deleted", False)),
                                "source_deleted_at": rec.get("source_deleted_at"),
                                "project": rec.get("project", ""),
                                "cwd": rec.get("cwd", ""),
                                "title": rec.get("title", ""),
                                "primary_model": rec.get("primary_model", "unknown"),
                                "models_used": Jsonb(rec.get("models_used") or []),
                                "started_at": rec.get("started_at"),
                                "updated_at": rec.get("updated_at"),
                                "ingested_at": rec.get("ingested_at"),
                                "message_count": int(rec.get("message_count") or 0),
                                "user_turn_count": int(rec.get("user_turn_count") or 0),
                                "assistant_turn_count": int(rec.get("assistant_turn_count") or 0),
                                "tool_call_count": int(rec.get("tool_call_count") or 0),
                                "tool_success_count": int(rec.get("tool_success_count") or 0),
                                "tool_error_count": int(rec.get("tool_error_count") or 0),
                                "has_thinking": bool(rec.get("has_thinking", False)),
                                "has_verification": bool(rec.get("has_verification", False)),
                                "outcome": rec.get("outcome", "unknown"),
                                "heuristic_score": int(rec.get("heuristic_score") or 3),
                                "llm_score": rec.get("llm_score"),
                                "privacy_quarantine": bool(rec.get("privacy_quarantine", False)),
                                "privacy_approved": bool(rec.get("privacy_approved", False)),
                                "privacy_risk": rec.get("privacy_risk", "clean"),
                                "judged_by_model": rec.get("judged_by_model"),
                                "judged_at": rec.get("judged_at"),
                                "task_type": rec.get("task_type"),
                                "difficulty": rec.get("difficulty"),
                                "llm_pii_clean": rec.get("llm_pii_clean"),
                                "llm_pii_findings": Jsonb(rec.get("llm_pii_findings") or []),
                                "judge": Jsonb(rec.get("judge") or {}),
                                "input_tokens": int(rec.get("input_tokens") or 0),
                                "output_tokens": int(rec.get("output_tokens") or 0),
                                "cache_read_tokens": int(rec.get("cache_read_tokens") or 0),
                                "cache_write_tokens": int(rec.get("cache_write_tokens") or 0),
                                "estimated_sft_tokens": int(rec.get("estimated_sft_tokens") or 0),
                                "tools_used": Jsonb(rec.get("tools_used") or []),
                                "tool_definitions": Jsonb(rec.get("tool_definitions") or []),
                                "messages": Jsonb(rec.get("messages") or []),
                                "metadata": Jsonb(rec.get("metadata") or {}),
                            },
                        )
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        restored += 1
                    except Exception:
                        cur.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
            conn.commit()
        return restored
