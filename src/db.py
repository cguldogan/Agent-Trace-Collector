"""PostgreSQL 16 (`JSONB`) storage layer with anti-deletion tombstoning and monotonic anti-truncation upserts."""

from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import curation as _curation
from .curation import (
    JUDGE_SYSTEM,
    TECH_VERIFY_VERSION,
    normalize_llm_tech_list,
)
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
    for attr in ("LEGACY_JUDGE_SYSTEM_V1", "LEGACY_JUDGE_SYSTEM_V2", "LEGACY_JUDGE_SYSTEM_V3"):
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


TECH_TAGS_ALGO_VERSION = 3

_URL_STRIP_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
_TECH_NOISE_STRIP_RE = re.compile(
    r"(?i)(?:"
    r"homebrew-(?:core|cask)/[^\s\"']*|"
    r"/(?:Casks|Formula)/[a-z0-9._-]+/[^\s\"']*\.rb\b|"
    r"\b(?:Blender|Godot|Unity)\.app\b|"
    r"['\"]blender:(?:connected|disconnected|needs-auth)['\"]|"
    r"\.gitnexus/run\.cjs\b|"
    r"\bAVAudio(?:EngineGraph|File)\.mm\b|"
    r"\bbase/process/process_[a-z0-9_]+\.cc\b|"
    r"\bmodules/enet/[a-z0-9_]+\.cpp\b|"
    r"\b(?:llama|whisper)\.cpp\b"
    r")"
)
_NEG_SCOPE_INSTRUCTION_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|never|avoid)\s+(?:touch|edit|modify|change|update|run|execute|use)\b(?:[^\n.;]|\.[A-Za-z0-9_-]){1,180}"
)
_INLINE_PY_HELPER_RE = re.compile(
    r"(?i)(?:^|[|;&\s\"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+(?:-c\b|-(?:\s+[\"']?\$?[^\s\"']+)?\s*<<)"
)
_INLINE_PY_ONELINER_STRIP_RE = re.compile(
    r"(?i)(?:^|[|;&\s\"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+-c\s+(?:'[^']*'|\"[^\"]*\")"
)
_TMP_PY_RE = re.compile(r"(?i)(?:/private)?/tmp/[^\s\"']*\.py\b")

_TECH_TAG_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("python", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:py|pyi|ipynb)(?![A-Za-z0-9_.\-(/?])"
        r"|\b(?:pyproject\.toml|requirements(?:-[a-z0-9_]+)?\.txt|Pipfile|uv\.lock|poetry\.lock|setup\.py)\b"
        r"|\b(?:pytest|pyright|mypy|ruff|fastapi|uvicorn|pydantic|alembic)\b"
        r"|\bpython3?\b|\bpip3?\s+install\b|\buv\s+(?:pip|run|sync|add|venv)\b)"
    )),
    ("mlx", re.compile(r"(?i)(?:\bmlx\b|\bmlx[_-]lm\b|\bmlx[_-]vlm\b|\bmflux\b|\bcoreml\b)")),
    ("pytorch", re.compile(
        r"(?i)(?:\bimport\s+torch\b|\bfrom\s+torch(?:\.[a-z0-9_]+)?\s+import\b"
        r"|\btorch\.(?:nn|cuda|tensor|optim|autograd|compile|distributed|device|load|save|no_grad|inference_mode|backends)\b"
        r"|\b(?:torchvision|torchaudio|torchrun|pytorch)\b"
        r"|\b(?:from\s+transformers\s+import|import\s+transformers|import\s+vllm|vllm\s+serve)\b)"
    )),
    ("swift", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.swift(?![A-Za-z0-9_.\-(/?])"
        r"|\bPackage\.swift\b|(?<=[A-Za-z0-9_/*-])\.(?:xcodeproj|xcworkspace)(?![A-Za-z0-9_.\-(?])"
        r"|\bxcodebuild\b|\bxcrun\s+simctl\b|\bswift\s+(?:build|test|package|run)\b"
        r"|\b(?:swiftui|uikit|appkit|avkit|swiftdata|widgetkit|storekit|realitykit|spritekit)\b)"
    )),
    ("android-kotlin", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.kts?(?![A-Za-z0-9_.\-(/?])"
        r"|\bbuild\.gradle(?:\.kts)?\b|\bsettings\.gradle(?:\.kts)?\b|\bgradlew\b"
        r"|\bjetpack\s+compose\b|\bandroidmanifest\.xml\b|\bandroidx\.)"
    )),
    ("java", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.java(?![A-Za-z0-9_.\-(/?])"
        r"|\bpom\.xml\b|\bmvn\s+(?:test|package|compile|verify|install)\b|\bspring\s*boot\b)"
    )),
    ("dotnet", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:cs|csproj|sln|slnx|fsproj|razor)(?![A-Za-z0-9_.\-(/?])"
        r"|(?<=[A-Za-z0-9_-]{2})\.fs(?![A-Za-z0-9_.\-(/?])"
        r"|\bDirectory\.Build\.props\b|\bdotnet\s+(?:build|test|run|restore|publish|ef|add|new|watch)\b"
        r"|\b(?:xunit|nunit|mstest|efcore|aspnet|asp\.net|entityframeworkcore|mediatr|blazor)\b"
        r"|(?<![A-Za-z0-9_./-])\.net\s+(?:\d+|core|sdk|framework|asp)\b)"
    )),
    ("react", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.[tj]sx(?![A-Za-z0-9_.\-(/?])"
        r"|\b(?:nextjs|next\.js|next\.config|react-dom|react-router|react-native|create-react-app)\b"
        r"|@vitejs/plugin-react\b|from\s+['\"]react['\"]|\buse(?:State|Effect|Memo|Callback|Ref|Context)\s*\("
        r"|(?<!\bcan\s)(?<!\bcould\s)(?<!\bshould\s)(?<!\bwould\s)(?<!\bcannot\s)(?<!\bpost,\s)(?<!\be\.g\.,\s)(?<!\be\.g\.\s)"
        r"\breact(?![\s,]+(?:to|when|if|on|upon|with|well|badly|properly|gracefully|quickly|immediately|accordingly|differently|inspect|or\s+change)\b)\b)"
    )),
    ("typescript", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.tsx?(?![A-Za-z0-9_.\-(/?])"
        r"|\btsconfig(?:\.[a-z0-9_-]+)?\.json\b|\btsc\b|\bvitest\b|\btypescript\b)"
    )),
    ("javascript", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:mjs|cjs)(?![A-Za-z0-9_.\-(/?])"
        r"|\bpackage\.json\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run|test|install|build|exec|create|ci)\b"
        r"|\bnode\s+(?:--test\b|[A-Za-z0-9_./-]+\.m?c?js\b)"
        r"|\bvite(?:\.config)?\b|\bplaywright\s+test\b|\beslint\.config\b)"
    )),
    ("web-html-css", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:html|css|scss|vue|svelte)(?![A-Za-z0-9_.\-(/?])|\btailwind(?:css|\.config)?\b)"
    )),
    ("rust", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.rs(?![A-Za-z0-9_.\-(/?])"
        r"|\bCargo\.(?:toml|lock)\b|\bcargo\s+(?:build|test|check|clippy|run|bench)\b|\brustc\b)"
    )),
    ("go", re.compile(
        r"(?i)(?:\bgo\.(?:mod|sum)\b|(?<!no-)(?<!no\s)\bgo\s+(?:build|test|run|mod|vet|generate)\b"
        r"|(?<=[A-Za-z0-9_/*-])\.go(?![A-Za-z0-9_.\-(/?])|\bgolang\b)"
    )),
    ("cpp-c", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:cpp|cxx|hpp|hxx)(?![A-Za-z0-9_.\-(/?])"
        r"|(?<=[A-Za-z0-9_-]{2})\.(?:cc|mm)(?![A-Za-z0-9_.\-(/?])"
        r"|#include\s*[<\"][A-Za-z0-9_./-]+\.h[>\"]"
        r"|\bCMakeLists\.txt\b|\bcmake\s+(?:-[A-Za-z]|--build|\.\.)|\b(?:clang\+\+|g\+\+)\b)"
    )),
    ("godot", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:gd|tscn|tres)(?![A-Za-z0-9_.\-(/?])|\bproject\.godot\b|\bgdscript\b|\bgodot\b)"
    )),
    ("blender-3d", re.compile(
        r"(?i)(?:\bmcp__blender\w*\b|\bbpy\.[a-z_]+|(?<=[A-Za-z0-9_/*-])\.blend(?![A-Za-z0-9_.\-(/?])|\bblender\b)"
    )),
    ("unity", re.compile(
        r"(?i)(?:\bUnityEngine\b|(?<=[A-Za-z0-9_/*-])\.unity(?![A-Za-z0-9_.\-(/?])|\bMonoBehaviour\b)"
    )),
    ("flutter-dart", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.dart(?![A-Za-z0-9_.\-(/?])|\bpubspec\.yaml\b|\bflutter\s+(?:test|build|run|pub)\b)"
    )),
    ("ruby", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.rb(?![A-Za-z0-9_.\-(/?])|\bGemfile(?:\.lock)?\b|\bbundle\s+exec\b|\brspec\b)"
    )),
    ("php", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.php(?![A-Za-z0-9_.\-(/?])|\bcomposer\.json\b|\bphpunit\b|\blaravel\b|<\?php\b)"
    )),
    ("elixir", re.compile(
        r"(?:(?<=[a-z0-9_-]{2})\.exs(?![A-Za-z0-9_.\-(/?])|/[a-z0-9_-]+\.ex(?![A-Za-z0-9_.\-(/?])|(?i:\bmix\.exs\b|\bmix\s+(?:test|compile|deps|phx)\b))"
    )),
    ("zig", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.zig(?![A-Za-z0-9_.\-(/?])|\bbuild\.zig\b|\bzig\s+(?:build|test|cc)\b)"
    )),
    ("lua", re.compile(
        r"(?i)(?:(?<!context)(?<!\.block)(?<=[A-Za-z0-9_-]{2})\.lua(?![A-Za-z0-9_.\-(/?])|\bluajit\b)"
    )),
    ("shaders-gpu", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:metal|wgsl|glsl|hlsl|cu|cuh)(?![A-Za-z0-9_.\-(/?])|\bnvcc\b)"
    )),
    ("terraform-iac", re.compile(
        r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.(?:tf|tfvars)(?![A-Za-z0-9_.\-(/?])|\bterraform\s+(?:plan|apply|init|validate|destroy)\b)"
    )),
    ("docker-devops", re.compile(
        r"(?i)(?:\bDockerfile(?:\.[a-z0-9_-]+)?\b|\bdocker[- ]compose(?:\.[a-z0-9_-]+)?\b|\bdocker\s+(?:build|compose)\b|\.github/workflows\b|\bkubectl\b)"
    )),
    ("sql-db", re.compile(
        r"(?i)(?:\b(?:postgresql|psycopg2?|psycopg_pool|sqlite3?|npgsql|sqlalchemy)\b|(?<=[A-Za-z0-9_/*-])\.sql(?![A-Za-z0-9_.\-(/?]))"
    )),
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

_DYNAMIC_TAG_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("scala", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.scala(?![A-Za-z0-9_.\-(/?])|\bbuild\.sbt\b|\bscala\b)")),
    ("clojure", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.cljc?s?(?![A-Za-z0-9_.\-(/?])|\bdeps\.edn\b|\bproject\.clj\b)")),
    ("haskell", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.hs(?![A-Za-z0-9_.\-(/?])|\bcabal\s+(?:build|test)\b|\bstack\.yaml\b)")),
    ("julia", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.jl(?![A-Za-z0-9_.\-(/?]))")),
    ("solidity", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.sol(?![A-Za-z0-9_.\-(/?])|\bforge\s+(?:build|test)\b|\bhardhat\b)")),
    ("astro", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.astro(?![A-Za-z0-9_.\-(/?])|\bastro\.config\b)")),
    ("svelte", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.svelte(?![A-Za-z0-9_.\-(/?])|\bsvelte\.config\b|\bsveltekit\b)")),
    ("vue", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.vue(?![A-Za-z0-9_.\-(/?])|\bvue\.config\b|\bnuxt\.config\b)")),
    ("r-lang", re.compile(r"(?:(?i:\bRscript\b|\blibrary\s*\(\s*(?:ggplot2|dplyr|tidyverse|shiny)\s*\))|(?<=[A-Za-z0-9_-]{2})\.(?:R|Rmd)(?![A-Za-z0-9_.\-(/?]))")),
    ("nim", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_/*-])\.nim(?![A-Za-z0-9_.\-(/?])|\bnim\s+(?:c|compile|test)\b)")),
    ("ocaml", re.compile(r"(?i)(?:(?<=[A-Za-z0-9_-]{2})\.mli?(?![A-Za-z0-9_.\-(/?])|\bdune\s+(?:build|runtest)\b)")),
)
_ALL_TECH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = _TECH_TAG_PATTERNS + _DYNAMIC_TAG_PATTERNS

_TECH_TAG_FAMILY: Dict[str, str] = {
    "python": "py", "mlx": "py", "pytorch": "py",
    "swift": "swift",
    "android-kotlin": "jvm", "java": "jvm", "scala": "jvm", "clojure": "jvm",
    "dotnet": "dotnet",
    "react": "web", "typescript": "web", "javascript": "web", "web-html-css": "web", "vue": "web", "svelte": "web", "astro": "web",
    "rust": "rust", "go": "go", "cpp-c": "cpp", "shaders-gpu": "cpp",
    "godot": "gamedev", "blender-3d": "gamedev", "unity": "unity", "flutter-dart": "dart",
    "ruby": "ruby", "php": "php", "elixir": "elixir", "zig": "zig", "lua": "lua",
    "haskell": "fp", "ocaml": "fp", "r-lang": "sci", "julia": "sci", "solidity": "web3", "nim": "nim",
}

_DIRECT_PATH_EXT_TAGS: Dict[str, Tuple[str, ...]] = {
    "py": ("python",), "pyi": ("python",), "ipynb": ("python",),
    "swift": ("swift",),
    "kt": ("android-kotlin",), "kts": ("android-kotlin",),
    "java": ("java",),
    "cs": ("dotnet",), "csproj": ("dotnet",), "sln": ("dotnet",), "slnx": ("dotnet",), "fs": ("dotnet",), "fsproj": ("dotnet",), "razor": ("dotnet",),
    "tsx": ("react", "typescript"), "jsx": ("react", "javascript"),
    "ts": ("typescript",), "mts": ("typescript",), "cts": ("typescript",),
    "js": ("javascript",), "mjs": ("javascript",), "cjs": ("javascript",),
    "html": ("web-html-css",), "htm": ("web-html-css",), "css": ("web-html-css",), "scss": ("web-html-css",),
    "vue": ("web-html-css", "vue"), "svelte": ("web-html-css", "svelte"), "astro": ("astro",),
    "rs": ("rust",),
    "go": ("go",),
    "c": ("cpp-c",), "h": ("cpp-c",), "cpp": ("cpp-c",), "cc": ("cpp-c",), "cxx": ("cpp-c",), "hpp": ("cpp-c",), "hh": ("cpp-c",), "mm": ("cpp-c",),
    "gd": ("godot",), "tscn": ("godot",), "tres": ("godot",),
    "blend": ("blender-3d",),
    "unity": ("unity",),
    "dart": ("flutter-dart",),
    "rb": ("ruby",),
    "php": ("php",),
    "ex": ("elixir",), "exs": ("elixir",),
    "zig": ("zig",),
    "lua": ("lua",),
    "metal": ("shaders-gpu",), "wgsl": ("shaders-gpu",), "glsl": ("shaders-gpu",), "hlsl": ("shaders-gpu",), "cu": ("shaders-gpu",), "cuh": ("shaders-gpu",),
    "tf": ("terraform-iac",), "tfvars": ("terraform-iac",),
    "sql": ("sql-db",),
    "scala": ("scala",), "clj": ("clojure",), "cljs": ("clojure",), "hs": ("haskell",),
    "jl": ("julia",), "sol": ("solidity",), "r": ("r-lang",), "rmd": ("r-lang",),
    "nim": ("nim",), "ml": ("ocaml",), "mli": ("ocaml",),
}

_DIRECT_BASENAME_TAGS: Dict[str, Tuple[str, ...]] = {
    "pyproject.toml": ("python",), "requirements.txt": ("python",), "pipfile": ("python",), "uv.lock": ("python",), "poetry.lock": ("python",),
    "package.swift": ("swift",),
    "build.gradle": ("android-kotlin",), "build.gradle.kts": ("android-kotlin",), "androidmanifest.xml": ("android-kotlin",),
    "pom.xml": ("java",),
    "directory.build.props": ("dotnet",), "global.json": ("dotnet",),
    "package.json": ("javascript",), "tsconfig.json": ("typescript",),
    "next.config.js": ("react", "javascript"), "next.config.mjs": ("react", "javascript"), "next.config.ts": ("react", "typescript"),
    "cargo.toml": ("rust",),
    "go.mod": ("go",), "go.sum": ("go",),
    "cmakelists.txt": ("cpp-c",),
    "project.godot": ("godot",),
    "pubspec.yaml": ("flutter-dart",),
    "gemfile": ("ruby",),
    "composer.json": ("php",),
    "mix.exs": ("elixir",),
    "build.zig": ("zig",),
    "dockerfile": ("docker-devops",), "docker-compose.yml": ("docker-devops",), "docker-compose.yaml": ("docker-devops",),
    "compose.yml": ("docker-devops",), "compose.yaml": ("docker-devops",),
}

_CODE_FENCE_LANG_RE = re.compile(r"```([a-zA-Z0-9_+#-]+)\s*\n")
_FENCE_LANG_TO_TAGS: Dict[str, Tuple[str, ...]] = {
    "python": ("python",), "py": ("python",),
    "swift": ("swift",),
    "kotlin": ("android-kotlin",), "kt": ("android-kotlin",),
    "java": ("java",),
    "csharp": ("dotnet",), "cs": ("dotnet",), "c#": ("dotnet",), "fsharp": ("dotnet",), "razor": ("dotnet",),
    "tsx": ("react", "typescript"), "jsx": ("react", "javascript"),
    "typescript": ("typescript",), "ts": ("typescript",),
    "javascript": ("javascript",), "js": ("javascript",),
    "html": ("web-html-css",), "css": ("web-html-css",), "scss": ("web-html-css",),
    "vue": ("web-html-css", "vue"), "svelte": ("web-html-css", "svelte"),
    "rust": ("rust",), "rs": ("rust",),
    "go": ("go",), "golang": ("go",),
    "cpp": ("cpp-c",), "c++": ("cpp-c",), "c": ("cpp-c",), "objc": ("cpp-c",),
    "gdscript": ("godot",), "gd": ("godot",),
    "dart": ("flutter-dart",),
    "ruby": ("ruby",), "rb": ("ruby",),
    "php": ("php",),
    "elixir": ("elixir",), "ex": ("elixir",),
    "zig": ("zig",),
    "lua": ("lua",),
    "wgsl": ("shaders-gpu",), "glsl": ("shaders-gpu",), "hlsl": ("shaders-gpu",), "metal": ("shaders-gpu",), "cuda": ("shaders-gpu",),
    "hcl": ("terraform-iac",), "terraform": ("terraform-iac",), "tf": ("terraform-iac",),
    "dockerfile": ("docker-devops",),
    "sql": ("sql-db",), "postgresql": ("sql-db",), "pgsql": ("sql-db",), "sqlite": ("sql-db",),
    "scala": ("scala",), "clojure": ("clojure",), "haskell": ("haskell",), "julia": ("julia",),
    "solidity": ("solidity",), "r": ("r-lang",), "nim": ("nim",), "ocaml": ("ocaml",),
}

_TECH_FILE_TOOLS = frozenset({
    "read", "read_file", "view", "view_file", "cat",
    "edit", "edit_file", "multiedit", "str_replace", "str_replace_editor", "replace_string",
    "write", "write_file", "create", "create_file", "notebookedit", "apply_patch", "patch",
})
_TECH_READ_ONLY_FILE_TOOLS = frozenset({"read", "read_file", "view", "view_file", "cat"})
_TECH_SEARCH_TOOLS = frozenset({
    "grep", "rg", "grep_search", "ripgrep", "search_files", "glob", "find_by_name", "list_files", "ls", "list_dir",
})
_TECH_SHELL_TOOLS = frozenset({
    "bash", "run_command", "exec_command", "exec", "shell", "shell_command", "local_shell", "terminal",
})
_TECH_PATH_ARG_KEYS = ("path", "file_path", "filePath", "Path", "TargetFile", "AbsolutePath", "file", "filename", "notebook_path")
_FAST_JSON_PATH_RE = re.compile(
    r'"(?:path|file_path|filePath|Path|TargetFile|AbsolutePath|file|filename|notebook_path)"\s*:\s*"([^"\\]{1,300})"'
)
_APPLY_PATCH_FILE_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+(.+)$", re.MULTILINE)
_SEARCH_SHELL_CMD_RE = re.compile(r"\b(?:rg|ripgrep|find|fd|grep)\b[^\n]{0,240}(?:\s-g\s|--glob|--include|-name\s)")
_FAST_DOT_EXT_RE = re.compile(
    r"\.(py|pyi|ipynb|swift|kts?|java|cs|csproj|slnx?|fs|fsproj|razor|tsx?|jsx|mjs|cjs|js|html?|s?css|vue|svelte|astro|rs|go|cpp|cc|cxx|hpp|hh|mm|c|h|gd|tscn|tres|blend|unity|dart|rb|php|exs?|zig|lua|metal|wgsl|glsl|hlsl|cuh?|tf|tfvars|sql|scala|cljs?|hs|jl|sol|rmd|R|nim|mli?)(?![A-Za-z0-9_.\-(/?])",
    re.IGNORECASE,
)


def _clip_at_boundary(text: str, limit: int = 2400) -> str:
    """Clip long blocks on whitespace/newline boundaries so mid-identifier truncation
    (e.g. `Microsoft.Extensions` -> `Microsoft.Ex`) never creates phantom file extensions."""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    window = text[: limit + 120]
    cut = window.rfind("\n", limit // 2, limit)
    if cut == -1:
        cut = window.rfind(" ", limit // 2, limit)
    return window[: cut if cut != -1 else limit]


def _sanitize_tech_blob(blob: str) -> str:
    if not blob:
        return ""
    if "http" in blob or "HTTP" in blob:
        blob = _URL_STRIP_RE.sub(" ", blob)
    return _TECH_NOISE_STRIP_RE.sub(" ", blob)


def _is_scratch_or_system_path(p: str) -> bool:
    low = p.strip().replace("\\", "/").lower()
    if not low:
        return True
    if low.startswith(("/tmp/", "/private/tmp/", "/var/folders/", "/opt/homebrew/", "/usr/local/homebrew/", "/applications/")):
        return True
    if "/node_modules/" in low or "/.gitnexus/" in low or "homebrew-cask/" in low or "homebrew-core/" in low:
        return True
    return False


def _tags_from_direct_file_path(raw_path: str) -> Tuple[List[str], bool]:
    p = raw_path.strip().strip("\"'`").replace("\\", "/")
    if not p or "*" in p or "?" in p or "{" in p:
        return [], False
    is_scratch = _is_scratch_or_system_path(p)
    base = p.rsplit("/", 1)[-1]
    base_low = base.lower()
    out: List[str] = []
    if base_low in _DIRECT_BASENAME_TAGS:
        out.extend(_DIRECT_BASENAME_TAGS[base_low])
    if ".github/workflows/" in p.lower():
        out.append("docker-devops")
    if "." in base:
        ext = base.rsplit(".", 1)[-1]
        ext_low = ext.lower()
        if ext_low == "r":
            if ext == "R" and len(base) >= 4:
                out.append("r-lang")
        elif ext_low in _DIRECT_PATH_EXT_TAGS:
            out.extend(_DIRECT_PATH_EXT_TAGS[ext_low])
    return out, is_scratch


def _strip_inline_python_helpers(cmd_text: str) -> str:
    """Remove ephemeral `python3 -c '...'` and `python3 - <<'EOF' ... EOF` bash helper blocks
    so JSON/regex one-liners do not masquerade as primary Python project development."""
    cleaned = _INLINE_PY_ONELINER_STRIP_RE.sub(" ", cmd_text)
    if "<<" in cleaned and "python" in cleaned.lower():
        kept_lines: List[str] = []
        delim: Optional[str] = None
        for ln in cleaned.splitlines():
            if delim is not None:
                if ln.strip() == delim:
                    delim = None
                continue
            hm = re.search(r"(?i)\bpython3?\b[^\n]*<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?", ln)
            if hm:
                delim = hm.group(1)
                prefix = re.split(r"(?i)\bpython3?\b", ln, maxsplit=1)[0]
                if prefix.strip():
                    kept_lines.append(prefix)
                continue
            kept_lines.append(ln)
        cleaned = "\n".join(kept_lines)
    return _TMP_PY_RE.sub(" ", _INLINE_PY_HELPER_RE.sub(" ", cleaned))


def _filter_non_polyglot_chunks(
    chunks: Sequence[str],
    candidate_patterns: Sequence[Tuple[str, re.Pattern[str]]],
    max_families: int = 5,
) -> str:
    kept: List[str] = []
    for ch in chunks:
        s = _sanitize_tech_blob(ch)
        fams = {_TECH_TAG_FAMILY[t] for t, rx in candidate_patterns if t in _TECH_TAG_FAMILY and rx.search(s)}
        if len(fams) < max_families:
            kept.append(s)
    return "\n".join(kept)


def _has_at_least_two_matches(rx: re.Pattern[str], text: str) -> bool:
    it = rx.finditer(text)
    first = next(it, None)
    if first is None:
        return False
    return next(it, None) is not None


_INLINE_NODE_HELPER_RE = re.compile(
    r"(?i)(?:^|[|;&\s\"'(])node\s+(?:-[ec]|--eval|--check)\b(?:\s+(?:'[^']*'|\"[^\"]*\"))?"
)
_INLINE_OTHER_HELPER_RE = re.compile(
    r"(?i)(?:^|[|;&\s\"'(])(?:ruby\s+-e|php\s+-r)\b(?:\s+(?:'[^']*'|\"[^\"]*\"))?"
)
_SILENCED_FILE_PROBE_RE = re.compile(
    r"(?i)\b(?:cat|ls|head|tail|stat|file|test|\[)\b[^;&|\n]{0,200}2>\s*/dev/null"
)
_SHELL_REDIRECT_WRITE_RE = re.compile(
    r"(?:cat|tee)\s+(?:<<[-']?\w+['\"]?\s*)?>+\s*['\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})['\"]?"
)
_TOOL_FILE_ERROR_RE = re.compile(
    r"(?i)(?:no such file or directory|\benoent\b|file not found|does not exist|cannot stat|cannot access|not a directory)"
)
_ACTIVE_BUILD_EXEC_RE = re.compile(
    r"(?i)\b(?:"
    r"pytest|pyright|mypy|ruff|uv\s+(?:run|sync|pip|add|venv)|pip3?\s+install|python3?\s+(?:-m\s+\w+|[A-Za-z0-9_./-]+\.py)\b|"
    r"dotnet\s+(?:build|test|run|restore|publish|ef|add|new|watch)|"
    r"cargo\s+(?:build|test|check|clippy|run|bench)|rustc\b|"
    r"(?<!no-)(?<!no\s)go\s+(?:build|test|run|mod|vet|generate)|"
    r"(?:npm|pnpm|yarn|bun)\s+(?:run|test|install|build|exec|create|ci)|"
    r"node\s+(?:--test\b|[A-Za-z0-9_./-]+\.m?c?js\b)|tsc\b|vitest\b|jest\b|playwright\s+test|vite\s+(?:build|dev)|"
    r"xcodebuild\b|xcrun\s+simctl|swift\s+(?:build|test|package|run)|"
    r"(?:\./)?gradlew?\b|mvn\s+(?:test|package|compile|verify|install)|"
    r"cmake\b|clang\+\+|g\+\+|gcc\b|nvcc\b|"
    r"godot\b|blender\b|flutter\s+(?:test|build|run|pub)|"
    r"bundle\s+exec|rspec\b|phpunit\b|artisan\b|mix\s+(?:test|compile|deps|phx)|"
    r"zig\s+(?:build|test|cc)|terraform\s+(?:plan|apply|init|validate|destroy)|"
    r"docker(?:\s+compose|-compose|\s+build)|kubectl\b"
    r")"
)


def _collect_failed_tool_call_ids(messages: Sequence[Dict[str, Any]]) -> Set[str]:
    failed: Set[str] = set()
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        cid = str(m.get("tool_call_id") or "").strip()
        if not cid:
            continue
        if m.get("is_error") is True:
            failed.add(cid)
            continue
        head = str(m.get("content") or "")[:360]
        if head and _TOOL_FILE_ERROR_RE.search(head):
            failed.add(cid)
    return failed


def _normalize_evidence_path(raw_path: str) -> str:
    p = raw_path.strip().strip("\"'`").replace("\\", "/")
    while p.startswith("/workspace/project/"):
        p = p[len("/workspace/project/") :]
    while p.startswith("./"):
        p = p[2:]
    return p


def extract_tech_evidence(
    messages: Sequence[Dict[str, Any]],
    *,
    project: str = "",
    title: str = "",
    cwd: str = "",
    topic: str = "",
) -> Dict[str, Any]:
    """Extract 100%-turn structured tech-stack evidence across mutated files, succeeded reads,
    failed/silenced probes, active build/test commands, and assistant code fences."""
    msg_list = list(messages or ())
    failed_ids = _collect_failed_tool_call_ids(msg_list)

    edited_files: List[str] = []
    seen_edited: Set[str] = set()
    read_files: List[str] = []
    seen_read: Set[str] = set()
    failed_probes: List[str] = []
    seen_failed: Set[str] = set()
    build_cmds: List[str] = []
    seen_cmds: Set[str] = set()
    code_fences: List[str] = []
    seen_fences: Set[str] = set()

    for m in msg_list:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role == "assistant":
            c = m.get("content")
            if isinstance(c, str) and "```" in c:
                for fm in _CODE_FENCE_LANG_RE.finditer(c[:6000]):
                    fl = fm.group(1).lower()
                    if fl in _FENCE_LANG_TO_TAGS and fl not in seen_fences:
                        seen_fences.add(fl)
                        code_fences.append(fl)

        tcs = m.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            cid = str(tc.get("id") or "").strip()
            is_failed = bool(cid and cid in failed_ids)
            fn = (tc.get("function") if isinstance(tc.get("function"), dict) else None) or {}
            tname_low = str(fn.get("name") or "").strip().lower()
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args_obj: Optional[Dict[str, Any]] = raw_args
                args_head = json.dumps(raw_args, ensure_ascii=False)[:2400]
            elif isinstance(raw_args, str):
                args_obj = None
                args_head = raw_args[:2400]
            else:
                args_obj = None
                args_head = ""

            if tname_low in _TECH_FILE_TOOLS:
                paths: List[str] = []
                if args_obj is not None:
                    for pk in _TECH_PATH_ARG_KEYS:
                        pv = args_obj.get(pk)
                        if isinstance(pv, str) and pv:
                            paths.append(pv)
                elif args_head:
                    for pm in _FAST_JSON_PATH_RE.finditer(args_head[:1000]):
                        paths.append(pm.group(1))
                if tname_low in ("apply_patch", "patch") and args_head:
                    paths.extend(_APPLY_PATCH_FILE_RE.findall(args_head.replace("\\n", "\n")))

                is_read_only = tname_low in _TECH_READ_ONLY_FILE_TOOLS
                for p_raw in paths:
                    np = _normalize_evidence_path(p_raw)
                    if not np or _is_scratch_or_system_path(p_raw):
                        continue
                    if is_failed:
                        if np not in seen_failed and len(failed_probes) < 12:
                            seen_failed.add(np)
                            failed_probes.append(np)
                    elif is_read_only:
                        if np not in seen_read and len(read_files) < 28:
                            seen_read.add(np)
                            read_files.append(np)
                    else:
                        if np not in seen_edited and len(edited_files) < 36:
                            seen_edited.add(np)
                            edited_files.append(np)

            elif tname_low in _TECH_SHELL_TOOLS and args_head:
                unesc = args_head.replace("\\n", "\n").replace('\\"', '"')
                if "*** Begin Patch" in unesc:
                    for pf in _APPLY_PATCH_FILE_RE.findall(unesc):
                        np = _normalize_evidence_path(pf)
                        if np and not _is_scratch_or_system_path(pf) and np not in seen_edited and len(edited_files) < 36:
                            seen_edited.add(np)
                            edited_files.append(np)
                for wf in _SHELL_REDIRECT_WRITE_RE.findall(unesc):
                    np = _normalize_evidence_path(wf)
                    if np and not _is_scratch_or_system_path(wf) and np not in seen_edited and len(edited_files) < 36:
                        seen_edited.add(np)
                        edited_files.append(np)
                for sp_m in _SILENCED_FILE_PROBE_RE.finditer(unesc):
                    probe_snip = sp_m.group(0).strip()[:90]
                    if probe_snip not in seen_failed and len(failed_probes) < 12:
                        seen_failed.add(probe_snip)
                        failed_probes.append(probe_snip)
                stripped_cmd = _INLINE_OTHER_HELPER_RE.sub(
                    " ", _INLINE_NODE_HELPER_RE.sub(" ", _strip_inline_python_helpers(unesc))
                )
                stripped_cmd = _SILENCED_FILE_PROBE_RE.sub(" ", stripped_cmd)
                if not is_failed and _ACTIVE_BUILD_EXEC_RE.search(stripped_cmd):
                    first_line = next((ln.strip() for ln in stripped_cmd.splitlines() if ln.strip()), "")[:130]
                    if first_line and first_line not in seen_cmds and len(build_cmds) < 16:
                        seen_cmds.add(first_line)
                        build_cmds.append(first_line)

    cand_tags = detect_tech_tags(msg_list, project=project, title=title, cwd=cwd, topic=topic)
    return {
        "edited_files": edited_files,
        "read_files": [rf for rf in read_files if rf not in seen_edited],
        "failed_probes": failed_probes,
        "build_test_cmds": build_cmds,
        "code_fences": code_fences,
        "candidate_tags": cand_tags,
    }


def format_tech_evidence_header(
    ev: Dict[str, Any],
    *,
    project: str = "",
    cwd: str = "",
    title: str = "",
) -> str:
    lines: List[str] = ["STRUCTURED TECH EVIDENCE (FULL TRAJECTORY):"]
    if project or cwd or title:
        lines.append(f"- Project: {project or '(none)'} | CWD: {cwd or '(none)'} | Title: {(title or '')[:100]}")
    lines.append(
        "- Files Edited/Written: "
        + (", ".join(ev.get("edited_files") or []) if ev.get("edited_files") else "(NONE — zero files edited/created)")
    )
    lines.append(
        "- Files Read (succeeded): "
        + (", ".join((ev.get("read_files") or [])[:20]) if ev.get("read_files") else "(none)")
    )
    if ev.get("failed_probes"):
        lines.append("- Failed/Silenced File Probes (IGNORE for tagging): " + ", ".join(ev["failed_probes"][:8]))
    lines.append(
        "- Active Build/Test/Exec Commands: "
        + (" ; ".join((ev.get("build_test_cmds") or [])[:10]) if ev.get("build_test_cmds") else "(none)")
    )
    if ev.get("code_fences"):
        lines.append("- Assistant Code Fences: " + ", ".join(ev["code_fences"]))
    lines.append(
        "- Heuristic Candidate Tags: "
        + (", ".join(ev.get("candidate_tags") or []) if ev.get("candidate_tags") else "(none)")
    )
    return "\n".join(lines)


_PROJ_IOS_RE = re.compile(r"(?:^|[-_/\s])ios(?:[-_/\s]|$)")
_PROJ_ANDROID_RE = re.compile(r"(?:^|[-_/\s])android(?:[-_/\s]|$)")
_PG_RE_ESCAPE_RE = re.compile(r"([.\\+*?\[\]^$(){}|])")
_ALNUM_START_RE = re.compile(r"^[a-z0-9_]")
_ALNUM_END_RE = re.compile(r"[a-z0-9_]$")


def detect_tech_tags(
    messages: Sequence[Dict[str, Any]],
    *,
    project: str = "",
    title: str = "",
    cwd: str = "",
    topic: str = "",
) -> List[str]:
    """Evidence-weighted, outcome-correlated tech stack detector (v3).
    Correlates `tool_call_id` error/ENOENT outcomes, distinguishes file mutations vs. single-file reads,
    routes passive shell probes (`cat ... 2>/dev/null`, `ls`, `head`, `test -f`) to weak weight,
    and strips ephemeral `python3 -c`, `node -e`, `ruby -e`, and `php -r` shell one-liners."""
    from collections import defaultdict
    from .rust_bridge import get_native_module, get_rust_mode, log as _rust_log

    rust_mode = get_rust_mode("ATC_RUST_TECH_TAGS")
    if rust_mode == "on":
        return list(
            get_native_module().detect_tech_tags_json(
                json.dumps(list(messages or ()), ensure_ascii=False),
                str(project or ""),
                str(title or ""),
                str(cwd or ""),
                str(topic or ""),
            )
        )

    THRESHOLD = 3.0
    base_scores: Dict[str, float] = defaultdict(float)
    read_only_tag_hits: Dict[str, Set[str]] = defaultdict(set)
    has_any_file_mutation = False
    saw_inline_py = False
    saw_inline_node = False

    strong_chunks: List[str] = []
    strong_chars = 0
    edit_chunks: List[str] = []
    edit_chars = 0
    user_chunks: List[str] = []
    user_chars = 0
    asst_chunks: List[str] = []
    asst_chars = 0
    weak_chunks: List[str] = []
    weak_chars = 0
    tool_out_chunks: List[str] = []
    tool_out_chars = 0

    meta_raw = "\n".join(str(x) for x in (project, title, cwd, topic) if x)
    if meta_raw:
        mc = _clip_at_boundary(meta_raw, 2000)
        strong_chunks.append(mc)
        strong_chars += len(mc)
        proj_low = f"{project or ''} {cwd or ''}".lower()
        if "flutter" not in proj_low and "react-native" not in proj_low and "godot" not in proj_low:
            if _PROJ_IOS_RE.search(proj_low):
                base_scores["swift"] += 3.0
            if _PROJ_ANDROID_RE.search(proj_low):
                base_scores["android-kotlin"] += 3.0

    msg_list = list(messages or ())
    failed_tool_ids = _collect_failed_tool_call_ids(msg_list)
    n_msgs = len(msg_list)
    prose_set: Set[int] = set(range(min(n_msgs, 120)))
    if n_msgs > 120:
        prose_set.update(range(max(120, n_msgs - 30), n_msgs))
    tc_set: Optional[Set[int]] = None
    if n_msgs > 400:
        tc_set = set(range(280)) | set(range(n_msgs - 120, n_msgs))

    for idx, m in enumerate(msg_list):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role == "system":
            continue

        if tc_set is None or idx in tc_set:
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "").strip()
                    call_failed = bool(cid and cid in failed_tool_ids)
                    fn = (tc.get("function") if isinstance(tc.get("function"), dict) else None) or {}
                    tname_low = str(fn.get("name") or "").strip().lower()
                    raw_args = fn.get("arguments")
                    if tname_low.startswith("mcp__blender") and not call_failed:
                        base_scores["blender-3d"] += 4.0

                    if isinstance(raw_args, dict):
                        args_obj: Optional[Dict[str, Any]] = raw_args
                        args_head = json.dumps(raw_args, ensure_ascii=False)[:2000]
                    elif isinstance(raw_args, str):
                        args_obj = None
                        args_head = raw_args[:2000]
                    else:
                        args_obj = None
                        args_head = ""

                    if tname_low in _TECH_FILE_TOOLS:
                        if call_failed and tname_low in _TECH_READ_ONLY_FILE_TOOLS:
                            continue
                        paths: List[str] = []
                        if args_obj is not None:
                            for pk in _TECH_PATH_ARG_KEYS:
                                pv = args_obj.get(pk)
                                if isinstance(pv, str) and pv:
                                    paths.append(pv)
                        elif args_head:
                            for pm in _FAST_JSON_PATH_RE.finditer(args_head[:900]):
                                paths.append(pm.group(1))
                        if tname_low in ("apply_patch", "patch") and args_head:
                            paths.extend(_APPLY_PATCH_FILE_RE.findall(args_head.replace("\\n", "\n")))
                        is_read_only = tname_low in _TECH_READ_ONLY_FILE_TOOLS
                        for p_str in paths:
                            p_tags, is_scratch = _tags_from_direct_file_path(p_str)
                            if not p_tags:
                                continue
                            if is_scratch:
                                for t in p_tags:
                                    base_scores[t] += 0.75
                            elif is_read_only:
                                norm_p = _normalize_evidence_path(p_str).lower()
                                for t in p_tags:
                                    read_only_tag_hits[t].add(norm_p)
                            else:
                                has_any_file_mutation = True
                                for t in p_tags:
                                    base_scores[t] += 4.0
                        if not is_read_only and args_head and edit_chars < 20000:
                            bc = _clip_at_boundary(args_head.replace("\\n", "\n").replace('\\"', '"'), 1600)
                            edit_chunks.append(bc)
                            edit_chars += len(bc)

                    elif tname_low in _TECH_SEARCH_TOOLS and args_head and not call_failed:
                        for pm in _FAST_JSON_PATH_RE.finditer(args_head[:700]):
                            p_tags, is_scratch = _tags_from_direct_file_path(pm.group(1))
                            for t in p_tags:
                                base_scores[t] += (0.5 if is_scratch else 1.75)
                        if weak_chars < 12000:
                            sc = _clip_at_boundary(args_head, 700)
                            weak_chunks.append(sc)
                            weak_chars += len(sc)

                    elif tname_low in _TECH_SHELL_TOOLS and args_head:
                        unesc = args_head.replace("\\n", "\n").replace('\\"', '"')
                        if "*** Begin Patch" in unesc:
                            for pf in _APPLY_PATCH_FILE_RE.findall(unesc):
                                p_tags, is_scratch = _tags_from_direct_file_path(pf)
                                if p_tags and not is_scratch:
                                    has_any_file_mutation = True
                                for t in p_tags:
                                    base_scores[t] += (0.75 if is_scratch else 4.0)
                        for wf in _SHELL_REDIRECT_WRITE_RE.findall(unesc):
                            p_tags, is_scratch = _tags_from_direct_file_path(wf)
                            if p_tags and not is_scratch:
                                has_any_file_mutation = True
                            for t in p_tags:
                                base_scores[t] += (0.75 if is_scratch else 4.0)

                        cc = _clip_at_boundary(unesc, 1800)
                        cc_low = cc.lower()
                        if "2>/dev/null" in cc_low or "2> /dev/null" in cc_low:
                            cc = _SILENCED_FILE_PROBE_RE.sub(" ", cc)
                            cc_low = cc.lower()
                        if ("python" in cc_low or "/tmp/" in cc_low) and (
                            _INLINE_PY_HELPER_RE.search(cc) or _TMP_PY_RE.search(cc)
                        ):
                            saw_inline_py = True
                            cc = _strip_inline_python_helpers(cc)
                            cc_low = cc.lower()
                        if "node " in cc_low and _INLINE_NODE_HELPER_RE.search(cc):
                            saw_inline_node = True
                            cc = _INLINE_NODE_HELPER_RE.sub(" ", cc)
                            cc_low = cc.lower()
                        if ("ruby " in cc_low or "php " in cc_low) and _INLINE_OTHER_HELPER_RE.search(cc):
                            cc = _INLINE_OTHER_HELPER_RE.sub(" ", cc)

                        is_search_glob = ("-g " in cc or "--" in cc or "-name " in cc) and bool(
                            _SEARCH_SHELL_CMD_RE.search(cc)
                        )
                        is_active_build = not is_search_glob and bool(_ACTIVE_BUILD_EXEC_RE.search(cc))
                        if is_active_build and strong_chars < 32000:
                            strong_chunks.append(cc)
                            strong_chars += len(cc)
                        elif weak_chars < 14000:
                            # Passive shell inspections (`cat`, `ls`, `head`, `test -f`, `rg`) go to weak_chunks (+1.0)
                            weak_chunks.append(cc)
                            weak_chars += len(cc)

                    elif args_head and weak_chars < 12000:
                        oc = _clip_at_boundary(args_head, 900)
                        oc_low = oc.lower()
                        if "search" not in tname_low and "web" not in tname_low and (
                            "not " in oc_low or "don't" in oc_low or "never " in oc_low or "avoid " in oc_low
                        ):
                            oc = _NEG_SCOPE_INSTRUCTION_RE.sub(" ", oc)
                        weak_chunks.append(oc)
                        weak_chars += len(oc)

        if idx not in prose_set:
            continue
        c_raw = m.get("content")
        if not isinstance(c_raw, str) or not c_raw:
            continue

        if role == "user" and user_chars < 24000:
            uc = _clip_at_boundary(c_raw, 2800)
            uc_low = uc.lower()
            if "not " in uc_low or "don't" in uc_low or "never " in uc_low or "avoid " in uc_low:
                uc = _NEG_SCOPE_INSTRUCTION_RE.sub(" ", uc)
            if "```" in uc:
                for fm in _CODE_FENCE_LANG_RE.finditer(uc):
                    for ft in _FENCE_LANG_TO_TAGS.get(fm.group(1).lower(), ()):
                        base_scores[ft] += 3.5
            user_chunks.append(uc)
            user_chars += len(uc)
        elif role == "assistant" and asst_chars < 22000:
            ac = _clip_at_boundary(c_raw, 2200)
            if "```" in ac:
                for fm in _CODE_FENCE_LANG_RE.finditer(ac):
                    for ft in _FENCE_LANG_TO_TAGS.get(fm.group(1).lower(), ()):
                        base_scores[ft] += 3.5
            asst_chunks.append(ac)
            asst_chars += len(ac)
        elif role == "tool" and tool_out_chars < 28000:
            tc_txt = _clip_at_boundary(c_raw, 2000)
            tool_out_chunks.append(tc_txt)
            tool_out_chars += len(tc_txt)

    # Score succeeded read-only file calls: if code was mutated elsewhere, require >=2 files (+1.75 each)
    # so a single incidental reference read doesn't false-tag; if pure read-only audit, 1 real file read qualifies (+3.25).
    for t, fpaths in read_only_tag_hits.items():
        if has_any_file_mutation:
            base_scores[t] += min(3.5, 1.75 * len(fpaths))
        else:
            base_scores[t] += 3.25 if fpaths else 0.0

    if saw_inline_py:
        base_scores["python"] += 1.0
    if saw_inline_node:
        base_scores["javascript"] += 1.0

    strong_blob = _sanitize_tech_blob("\n".join(strong_chunks))
    edit_blob = _sanitize_tech_blob("\n".join(edit_chunks))
    user_blob = _sanitize_tech_blob("\n".join(user_chunks))
    asst_blob = _sanitize_tech_blob("\n".join(asst_chunks))
    weak_blob = _sanitize_tech_blob("\n".join(weak_chunks))
    tool_out_blob = _sanitize_tech_blob("\n".join(tool_out_chunks))

    union_blob = "\n".join(
        b for b in (strong_blob, edit_blob, user_blob, asst_blob, weak_blob, tool_out_blob) if b
    )
    cand_patterns = [
        (t, rx)
        for t, rx in _ALL_TECH_PATTERNS
        if base_scores.get(t, 0.0) >= THRESHOLD or (union_blob and rx.search(union_blob))
    ]
    cand_fams = {_TECH_TAG_FAMILY[t] for t, _ in cand_patterns if t in _TECH_TAG_FAMILY}

    if len(cand_fams) >= 3 and any(base_scores.get(t, 0.0) < THRESHOLD for t, _ in cand_patterns):
        weak_blob = _filter_non_polyglot_chunks(weak_chunks, cand_patterns, 3)
    if len(cand_fams) >= 5 and any(base_scores.get(t, 0.0) < THRESHOLD for t, _ in cand_patterns):
        strong_blob = _filter_non_polyglot_chunks(strong_chunks, cand_patterns, 5)
        edit_blob = _filter_non_polyglot_chunks(edit_chunks, cand_patterns, 5)
        user_blob = _filter_non_polyglot_chunks(user_chunks, cand_patterns, 5)
        asst_blob = _filter_non_polyglot_chunks(asst_chunks, cand_patterns, 5)
        tool_out_blob = _filter_non_polyglot_chunks(tool_out_chunks, cand_patterns, 5)

    scores = dict(base_scores)
    for tag, rx in cand_patterns:
        if scores.get(tag, 0.0) >= THRESHOLD:
            continue
        if strong_blob and rx.search(strong_blob):
            scores[tag] = scores.get(tag, 0.0) + 3.5
            continue
        if user_blob and rx.search(user_blob):
            scores[tag] = scores.get(tag, 0.0) + 2.5
        if edit_blob and rx.search(edit_blob):
            scores[tag] = scores.get(tag, 0.0) + 2.25
        if asst_blob and rx.search(asst_blob):
            scores[tag] = scores.get(tag, 0.0) + (3.0 if _has_at_least_two_matches(rx, asst_blob) else 1.5)
        if weak_blob and rx.search(weak_blob):
            scores[tag] = scores.get(tag, 0.0) + 1.0
        if scores.get(tag, 0.0) < THRESHOLD and tool_out_blob and rx.search(tool_out_blob):
            scores[tag] = scores.get(tag, 0.0) + 1.25

    # Promote tool-output-only detections when >=2 distinct non-scratch project source files appear in directory/git listings
    if tool_out_blob:
        need_file_promo = {t for t, _ in cand_patterns if 0 < scores.get(t, 0.0) < THRESHOLD}
        if need_file_promo:
            tool_files: Dict[str, Set[str]] = defaultdict(set)
            blob_len = len(tool_out_blob)
            for fm in _FAST_DOT_EXT_RE.finditer(tool_out_blob):
                raw_ext = fm.group(1)
                ext_low = raw_ext.lower()
                if ext_low == "r" and raw_ext != "R":
                    continue
                mapped = _DIRECT_PATH_EXT_TAGS.get(ext_low)
                if not mapped or not any(mt in need_file_promo for mt in mapped):
                    continue
                dot_pos = fm.start()
                start_pos = dot_pos
                while start_pos > 0 and (dot_pos - start_pos) < 100 and (
                    tool_out_blob[start_pos - 1].isalnum() or tool_out_blob[start_pos - 1] in "_./-"
                ):
                    start_pos -= 1
                stem_path = tool_out_blob[start_pos:dot_pos]
                base_stem = stem_path.rsplit("/", 1)[-1]
                if len(base_stem) < 2 or not base_stem[0].isalnum():
                    continue
                full_tok = tool_out_blob[start_pos : min(blob_len, fm.end())]
                if _is_scratch_or_system_path(full_tok):
                    continue
                for mt in mapped:
                    if mt in need_file_promo:
                        tool_files[mt].add(full_tok.lower())
            for mt, fset in tool_files.items():
                if len(fset) >= 2:
                    scores[mt] = max(scores.get(mt, 0.0), THRESHOLD)

    ordered_known = [t for t, _ in _TECH_TAG_PATTERNS if scores.get(t, 0.0) >= THRESHOLD]
    ordered_dyn = sorted(
        t for t, _ in _DYNAMIC_TAG_PATTERNS if scores.get(t, 0.0) >= THRESHOLD and t not in ordered_known
    )
    py_tags = ordered_known + ordered_dyn
    if rust_mode == "shadow":
        try:
            rs_tags = list(
                get_native_module().detect_tech_tags_json(
                    json.dumps(msg_list, ensure_ascii=False),
                    str(project or ""),
                    str(title or ""),
                    str(cwd or ""),
                    str(topic or ""),
                )
            )
            if rs_tags != py_tags:
                _rust_log.warning("ATC_RUST_TECH_TAGS shadow diff project=%s py=%s rs=%s", project, py_tags, rs_tags)
        except Exception as exc:
            _rust_log.warning("ATC_RUST_TECH_TAGS shadow error: %s", exc)
    return py_tags


def _merge_pinned_and_hidden_tech_tags(auto_tags: Iterable[str], meta: Optional[Dict[str, Any]]) -> List[str]:
    meta_dict = meta if isinstance(meta, dict) else {}
    pinned_t = {
        str(t).strip().lower()
        for t in (meta_dict.get("pinned_tech_tags") or [])
        if isinstance(t, str) and str(t).strip()
    }
    hidden_t = {
        str(t).strip().lower()
        for t in (meta_dict.get("hidden_tech_tags") or [])
        if isinstance(t, str) and str(t).strip()
    }
    clean_auto = {str(t).strip().lower() for t in (auto_tags or ()) if isinstance(t, str) and str(t).strip()}
    return sorted((clean_auto | pinned_t) - hidden_t)


_KNOWN_AUTO_TECH_TAGS: Set[str] = {t for t, _ in _ALL_TECH_PATTERNS}
_FILTER_TECH_TAG_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "cpp": ("cpp", "cpp-c"),
    "c++": ("cpp", "cpp-c"),
    "c": ("c", "cpp-c"),
    "kotlin": ("kotlin", "android-kotlin"),
    "android": ("android", "android-kotlin"),
    "sql": ("sql", "sql-db"),
    "postgres": ("postgres", "postgresql", "sql-db"),
    "postgresql": ("postgresql", "postgres", "sql-db"),
    "sqlite": ("sqlite", "sql-db"),
    "docker": ("docker", "docker-devops"),
    "kubernetes": ("kubernetes", "k8s", "docker-devops"),
    "k8s": ("k8s", "kubernetes", "docker-devops"),
    "devops": ("devops", "docker-devops"),
    "html": ("html", "web-html-css"),
    "css": ("css", "web-html-css"),
    "tailwind": ("tailwind", "web-html-css"),
    "flutter": ("flutter", "flutter-dart"),
    "dart": ("dart", "flutter-dart"),
    "terraform": ("terraform", "terraform-iac"),
    "blender": ("blender", "blender-3d"),
    "golang": ("golang", "go"),
    "js": ("js", "javascript"),
    "ts": ("ts", "typescript"),
    "r": ("r", "r-lang"),
}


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
CREATE INDEX IF NOT EXISTS idx_sessions_timeline
    ON sessions (is_subagent, COALESCE(started_at, ingested_at) DESC)
    INCLUDE (effective_score, estimated_sft_tokens, estimated_cost_usd, cache_savings_usd);
CREATE INDEX IF NOT EXISTS idx_sessions_activity
    ON sessions (is_subagent, COALESCE(updated_at, started_at, ingested_at) DESC)
    INCLUDE (effective_score, estimated_sft_tokens, estimated_cost_usd, cache_savings_usd);
CREATE INDEX IF NOT EXISTS idx_sessions_unjudged_queue
    ON sessions (is_subagent, privacy_quarantine, COALESCE(estimated_sft_tokens, 0))
    WHERE llm_score IS NULL OR judged_by_model IN ('pending_single_rejudge', 'pending_privacy_rescan');
CREATE INDEX IF NOT EXISTS idx_sessions_rescued ON sessions (source_deleted) WHERE source_deleted = TRUE;
CREATE INDEX IF NOT EXISTS idx_sessions_privacy ON sessions (privacy_quarantine, privacy_approved);
CREATE INDEX IF NOT EXISTS idx_sessions_tools_gin ON sessions USING GIN (tools_used);
DROP INDEX IF EXISTS idx_sessions_meta_gin;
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


def _parse_llm_enabled_env() -> bool:
    raw_en = os.environ.get("LLM_ENABLED")
    if raw_en is not None and raw_en.strip() != "":
        return raw_en.strip().lower() not in ("0", "false", "no", "off", "disabled", "none")
    raw_url = os.environ.get("LLM_BASE_URL")
    if raw_url is not None and raw_url.strip().lower() in ("", "none", "off", "disabled"):
        return False
    return True


def default_llm_config() -> Dict[str, Any]:
    raw_url = os.environ.get("LLM_BASE_URL", "http://host.docker.internal:4000/v1")
    clean_url = "" if raw_url.strip().lower() in ("none", "off", "disabled") else raw_url
    return {
        "enabled": _parse_llm_enabled_env(),
        "base_url": clean_url,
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
    try:
        from psycopg_pool import ConnectionPool
    except ImportError:
        ConnectionPool = None  # type: ignore[assignment]

    return psycopg, dict_row, Jsonb, ConnectionPool


_BACKFILL_ADVISORY_LOCK_ID = 84302027


class PostgresTraceStore:
    """Production PostgreSQL 16 JSONB repository backed by a thread-safe connection pool."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or os.environ["DATABASE_URL"]
        self._psycopg, self._dict_row, self._Jsonb, self._ConnectionPool = _import_psycopg()
        self._pool_lock = threading.Lock()
        self._pool: Any = None
        self._stats_cache_lock = threading.Lock()
        self._stats_cache: Dict[str, Any] = {"sig": None, "fetched_at": 0.0, "rollups": None}

    def _invalidate_stats_cache(self) -> None:
        cache_lock = getattr(self, "_stats_cache_lock", None)
        cache_dict = getattr(self, "_stats_cache", None)
        if cache_lock is not None and cache_dict is not None:
            with cache_lock:
                cache_dict["sig"] = None
                cache_dict["fetched_at"] = 0.0
                cache_dict["rollups"] = None

    def _get_pool(self) -> Any:
        if self._ConnectionPool is None:
            return None
        pool = self._pool
        if pool is not None:
            return pool
        with self._pool_lock:
            if self._pool is None:
                min_sz = max(1, int(os.environ.get("PG_POOL_MIN", "2")))
                max_sz = max(min_sz, int(os.environ.get("PG_POOL_MAX", "12")))
                self._pool = self._ConnectionPool(
                    self.database_url,
                    min_size=min_sz,
                    max_size=max_sz,
                    kwargs={"row_factory": self._dict_row},
                    open=True,
                )
            return self._pool

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.close()
                finally:
                    self._pool = None

    @contextmanager
    def _pooled_connection(self, autocommit: bool = False):
        pool = self._get_pool()
        with pool.connection() as conn:
            prev_ac = bool(getattr(conn, "autocommit", False))
            if prev_ac != autocommit:
                conn.autocommit = autocommit
            try:
                yield conn
            except Exception:
                if not autocommit:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                raise
            finally:
                if bool(getattr(conn, "autocommit", False)) != False:
                    try:
                        conn.autocommit = False
                    except Exception:
                        pass

    def connect(self, autocommit: bool = False, direct: bool = False):
        if direct or self._ConnectionPool is None:
            return self._psycopg.connect(
                self.database_url,
                autocommit=autocommit,
                row_factory=self._dict_row,
            )
        return self._pooled_connection(autocommit=autocommit)

    def init_schema(self, default_interval_sec: int = 3600) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                # Serialize concurrent container startups (worker + web) so ALTER TABLE DDL never deadlocks
                cur.execute("SELECT pg_advisory_xact_lock(8430002)")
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

    def recompute_all_tech_tags(self, batch_size: int = 80) -> Dict[str, int]:
        """Re-evaluate `detect_tech_tags` (v2) across all stored sessions in low-memory batches
        while preserving manual `metadata.pinned_tech_tags` and `metadata.hidden_tech_tags`."""
        Jsonb = self._Jsonb
        scanned = 0
        changed = 0
        with self.connect() as conn:
            all_ids = [r["id"] for r in conn.execute("SELECT id FROM sessions ORDER BY id").fetchall()]

        step = max(1, int(batch_size))
        for start_idx in range(0, len(all_ids), step):
            batch_ids = all_ids[start_idx : start_idx + step]
            with self.connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, project, title, cwd, COALESCE(judge->>'topic', '') AS topic,
                           tech_tags, messages, metadata
                    FROM sessions
                    WHERE id = ANY(%s)
                    """,
                    (batch_ids,),
                ).fetchall()
                with conn.cursor() as cur:
                    for r in rows:
                        scanned += 1
                        meta = r.get("metadata") or {}
                        llm_verified = meta.get("llm_tech_tags")
                        if isinstance(llm_verified, list):
                            base_tags = normalize_llm_tech_list(llm_verified) or []
                        else:
                            base_tags = detect_tech_tags(
                                r.get("messages") or [],
                                project=str(r.get("project") or ""),
                                title=str(r.get("title") or ""),
                                cwd=str(r.get("cwd") or ""),
                                topic=str(r.get("topic") or ""),
                            )
                        merged = _merge_pinned_and_hidden_tech_tags(base_tags, meta)
                        prev = sorted({
                            str(t).strip().lower()
                            for t in (r.get("tech_tags") or [])
                            if isinstance(t, str) and str(t).strip()
                        })
                        if merged != prev or r.get("tech_tags") is None:
                            cur.execute(
                                "UPDATE sessions SET tech_tags = %s WHERE id = %s",
                                (Jsonb(merged), r["id"]),
                            )
                            changed += 1
                conn.commit()

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_config (key, value, updated_at)
                VALUES ('tech_tags_algo_version', %s, NOW())
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                """,
                (Jsonb({"version": TECH_TAGS_ALGO_VERSION, "scanned": scanned, "updated": changed}),),
            )
            conn.commit()
        return {"scanned": scanned, "updated": changed, "version": TECH_TAGS_ALGO_VERSION}

    def backfill_session_enrichment(self, batch_size: int = 120) -> int:
        """Idempotent batched backfill of `tech_tags`, `signals` (plus `metadata->'signals_detail'`),
        `estimated_cost_usd`, and `cache_savings_usd` for pre-existing rows (including automatic one-time
        upgrade when `TECH_TAGS_ALGO_VERSION` advances). Protected by a non-blocking PG advisory lock so
        `web` and `worker` containers never run concurrent backfills."""
        lock_conn = self.connect(autocommit=True, direct=True)
        try:
            got_lock = bool(
                (
                    lock_conn.execute(
                        "SELECT pg_try_advisory_lock(%s) AS ok",
                        (_BACKFILL_ADVISORY_LOCK_ID,),
                    ).fetchone()
                    or {}
                ).get("ok")
            )
            if not got_lock:
                return 0
            return self._run_backfill_session_enrichment_locked(batch_size=batch_size)
        finally:
            try:
                lock_conn.execute("SELECT pg_advisory_unlock(%s)", (_BACKFILL_ADVISORY_LOCK_ID,))
            except Exception:
                pass
            try:
                lock_conn.close()
            except Exception:
                pass

    def _run_backfill_session_enrichment_locked(self, batch_size: int = 120) -> int:
        updated = 0
        Jsonb = self._Jsonb
        needs_algo_upgrade = False
        with self.connect() as conn:
            ver_row = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'tech_tags_algo_version'"
            ).fetchone()
            stored_ver = int(((ver_row or {}).get("value") or {}).get("version") or 0)
            if stored_ver < TECH_TAGS_ALGO_VERSION:
                needs_algo_upgrade = True
        if needs_algo_upgrade:
            res = self.recompute_all_tech_tags(batch_size=min(max(20, int(batch_size)), 80))
            updated += int(res.get("updated") or 0)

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
                            tags = _merge_pinned_and_hidden_tech_tags(auto_tags, meta)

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

    def get_ssl_prompt_state(self) -> Dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM worker_config WHERE key = 'ui_ssl_prompt'"
            ).fetchone()
        val = row["value"] if (row and isinstance(row.get("value"), dict)) else {}
        return {
            "rejected": bool(val.get("rejected")),
            "updated_at": str(val.get("updated_at") or ""),
        }

    def set_ssl_prompt_state(self, rejected: bool) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "rejected": bool(rejected),
            "updated_at": now_iso,
        }
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_config (key, value, updated_at)
                VALUES ('ui_ssl_prompt', %s, NOW())
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                """,
                (self._Jsonb(payload),),
            )
            conn.commit()
        return payload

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

    def load_session_watermarks(self, agent: str) -> Dict[str, Tuple[Optional[str], int]]:
        """Return `{session_id: (updated_at_iso, message_count)}` for incremental SQLite ingestion."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, updated_at, message_count FROM sessions WHERE agent = %s",
                (agent,),
            ).fetchall()
        out: Dict[str, Tuple[Optional[str], int]] = {}
        for r in rows:
            upd = r.get("updated_at")
            if isinstance(upd, datetime):
                upd_iso: Optional[str] = upd.astimezone(timezone.utc).isoformat()
            elif upd is not None:
                upd_iso = str(upd)
            else:
                upd_iso = None
            out[str(r["id"])] = (upd_iso, int(r.get("message_count") or 0))
        return out

    def upsert_source_and_sessions(
        self,
        *,
        source_key: str,
        agent: str,
        mtime_ns: int,
        size_bytes: int,
        sessions: Sequence[NormalizedSession],
        error: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> int:
        """Atomically upsert extracted sessions for a source file with per-session SAVEPOINT isolation,
        mid-stream growth capture, and monotonic anti-truncation protection."""
        if conn is not None:
            return self._upsert_source_and_sessions_on_conn(
                conn,
                source_key=source_key,
                agent=agent,
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
                sessions=sessions,
                error=error,
            )
        with self.connect() as pooled_conn:
            upserted = self._upsert_source_and_sessions_on_conn(
                pooled_conn,
                source_key=source_key,
                agent=agent,
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
                sessions=sessions,
                error=error,
            )
            pooled_conn.commit()
        return upserted

    def upsert_remote_sessions_batch(
        self,
        items: Sequence[Tuple[str, str, int, int, NormalizedSession]],
    ) -> int:
        """Upsert a batch of remote `/api/ingest` sessions inside ONE PostgreSQL connection & transaction."""
        if not items:
            return 0
        total = 0
        with self.connect() as conn:
            for source_key, agent, mtime_ns, size_bytes, norm in items:
                total += self._upsert_source_and_sessions_on_conn(
                    conn,
                    source_key=source_key,
                    agent=agent,
                    mtime_ns=mtime_ns,
                    size_bytes=size_bytes,
                    sessions=[norm],
                )
            conn.commit()
        return total

    def _upsert_source_and_sessions_on_conn(
        self,
        conn: Any,
        *,
        source_key: str,
        agent: str,
        mtime_ns: int,
        size_bytes: int,
        sessions: Sequence[NormalizedSession],
        error: Optional[str] = None,
    ) -> int:
        Jsonb = self._Jsonb
        upserted = 0
        first_err: Optional[str] = error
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
                                        || CASE WHEN jsonb_typeof(sessions.metadata->'pii_clean_chunks') = 'object' THEN jsonb_build_object('pii_clean_chunks', sessions.metadata->'pii_clean_chunks') ELSE '{}'::jsonb END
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
                            WHERE (
                                sessions.source_deleted = TRUE
                                OR (sessions.source_key IS NULL AND EXCLUDED.source_key IS NOT NULL)
                                OR EXCLUDED.message_count > sessions.message_count
                                OR (EXCLUDED.message_count = sessions.message_count AND EXCLUDED.estimated_sft_tokens > sessions.estimated_sft_tokens + 32)
                                OR (EXCLUDED.privacy_quarantine AND NOT sessions.privacy_quarantine AND (
                                    COALESCE((EXCLUDED.metadata->'privacy'->>'financial_records_detected')::boolean, FALSE)
                                    OR COALESCE((EXCLUDED.metadata->'privacy'->>'personal_mail_detected')::boolean, FALSE)
                                ))
                                OR (sessions.parent_session_id IS NULL AND EXCLUDED.parent_session_id IS NOT NULL)
                                OR (NOT sessions.is_subagent AND EXCLUDED.is_subagent)
                                OR (sessions.project = '' AND EXCLUDED.project <> '')
                                OR (sessions.cwd = '' AND EXCLUDED.cwd <> '')
                                OR (sessions.title = '' AND EXCLUDED.title <> '')
                                OR (sessions.primary_model = 'unknown' AND EXCLUDED.primary_model <> 'unknown')
                                OR (sessions.models_used = '[]'::jsonb AND EXCLUDED.models_used <> '[]'::jsonb)
                                OR sessions.tech_tags IS NULL
                                OR sessions.signals IS NULL
                                OR (NOT sessions.has_thinking AND EXCLUDED.has_thinking)
                                OR (NOT sessions.has_verification AND EXCLUDED.has_verification)
                                OR EXCLUDED.input_tokens > sessions.input_tokens
                                OR EXCLUDED.output_tokens > sessions.output_tokens
                                OR EXCLUDED.cache_read_tokens > sessions.cache_read_tokens
                                OR EXCLUDED.cache_write_tokens > sessions.cache_write_tokens
                                OR sessions.estimated_cost_usd IS NULL
                                OR EXCLUDED.estimated_cost_usd > COALESCE(sessions.estimated_cost_usd, 0)
                                OR sessions.cache_savings_usd IS NULL
                                OR EXCLUDED.cache_savings_usd > COALESCE(sessions.cache_savings_usd, 0)
                                OR (sessions.judge ? 'pii_replacements')
                                OR (EXCLUDED.updated_at IS NOT NULL AND (sessions.updated_at IS NULL OR EXCLUDED.updated_at > sessions.updated_at))
                            )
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
                                    s.tech_tags
                                    if s.tech_tags is not None
                                    else detect_tech_tags(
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
                        row_changed = getattr(cur, "rowcount", 1)
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        if row_changed is None or row_changed > 0:
                            upserted += 1
                    except Exception as sess_exc:
                        cur.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        if not first_err:
                            first_err = f"{s.id}: {str(sess_exc)[:300]}"

                parsed_session_count = len(sessions)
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
                        parsed_session_count,
                        "error" if (first_err and parsed_session_count == 0) else "active",
                        first_err,
                    ),
                )
        if upserted > 0:
            self._invalidate_stats_cache()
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

        score_source = str(filters.get("score_source") or "effective").strip().lower()
        if score_source == "heuristic":
            score_col = "heuristic_score"
        elif score_source in ("llm", "llm_only"):
            score_col = "llm_score"
            clauses.append("llm_score IS NOT NULL")
        else:
            score_col = "effective_score"

        min_score = filters.get("min_score")
        if min_score is not None and str(min_score) != "":
            clauses.append(f"{score_col} >= %s")
            params.append(int(min_score))

        max_score = filters.get("max_score")
        if max_score is not None and str(max_score) != "":
            clauses.append(f"{score_col} <= %s")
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
            # 1) Normalize aliases (e.g. 'C#' / '.NET' -> 'dotnet', 'C++' -> 'cpp'/'cpp-c') for indexed GIN lookup.
            # 2) For known auto-detected stacks, rely strictly on `tech_tags` GIN (`?|`) so short slugs like `go` or `java`
            #    never false-match substrings ('django', 'google', 'javascript') and manual tag removals (`hidden_tech_tags`) hold.
            # 3) For custom non-preset frameworks/project keywords (e.g. 'blazor', 'avalonia', 'oidc-auth'), add a
            #    word-bounded PostgreSQL regex (`~* '\m...\M'`) fallback on project/title/topic.
            gin_tokens: List[str] = []
            seen_gin: Set[str] = set()
            custom_fallback_tokens: List[str] = []
            for raw_tok in stack_tokens:
                norm_tok = normalize_tech_tag(raw_tok) or raw_tok
                candidates: List[str] = []
                for cand in (raw_tok, norm_tok, *_FILTER_TECH_TAG_SYNONYMS.get(norm_tok, ()), *_FILTER_TECH_TAG_SYNONYMS.get(raw_tok, ())):
                    if cand and cand not in seen_gin:
                        seen_gin.add(cand)
                        gin_tokens.append(cand)
                    if cand:
                        candidates.append(cand)
                if not any(c in _KNOWN_AUTO_TECH_TAGS for c in candidates):
                    custom_fallback_tokens.append(raw_tok)

            or_stack_clauses: List[str] = ["COALESCE(tech_tags, '[]'::jsonb) ?| %s::text[]"]
            params.append(gin_tokens)
            for tok in custom_fallback_tokens:
                esc_pg = _PG_RE_ESCAPE_RE.sub(r"\\\1", tok)
                starts_alnum = bool(_ALNUM_START_RE.match(tok))
                ends_alnum = bool(_ALNUM_END_RE.search(tok))
                pg_pat = (r"\m" if starts_alnum else "") + esc_pg + (r"\M" if ends_alnum else "")
                or_stack_clauses.append("(project ~* %s OR title ~* %s OR COALESCE(judge->>'topic', '') ~* %s)")
                params.extend([pg_pat, pg_pat, pg_pat])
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
        eff_limit = int(limit)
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
            if eff_limit <= 0:
                return {
                    "total": int(tot["cnt"] or 0),
                    "total_estimated_sft_tokens": int(tot["sft_tokens"] or 0),
                    "total_cost_usd": float(tot["total_cost_usd"] or 0.0),
                    "total_cache_savings_usd": float(tot["total_cache_savings_usd"] or 0.0),
                    "worker_mode": "idle",
                    "active_items": [],
                    "sessions": [],
                }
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
                ORDER BY COALESCE(updated_at, started_at, ingested_at) DESC, id DESC
                LIMIT %s OFFSET %s
                """,
                [*params, eff_limit, int(offset)],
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

    def iter_sessions_for_export(
        self,
        filters: Dict[str, Any],
        limit: int = 50000,
        batch_size: int = 200,
    ):
        """Stream export sessions via a server-side named Postgres cursor so large corpora
        never materialize all multi-MB JSONB `messages` payloads in RAM simultaneously."""
        export_filters = {
            **filters,
            "exclude_quarantined": filters.get("exclude_quarantined", True),
            "exclude_non_coding": filters.get("exclude_non_coding", True),
        }
        where_sql, params = self._build_session_where(export_filters)
        with self.connect() as conn:
            with conn.cursor(name="export_stream_cursor") as cur:
                cur.itersize = max(20, int(batch_size))
                cur.execute(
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
                )
                for row in cur:
                    yield row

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

    def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Fetch only the `messages` JSONB array for a single session (keeps batch RAM bounded)."""
        with self.connect() as conn:
            row = conn.execute("SELECT messages FROM sessions WHERE id = %s", (session_id,)).fetchone()
            return list((row or {}).get("messages") or [])

    def get_session_slice(
        self,
        session_id: str,
        *,
        turn_offset: int = 0,
        turn_limit: int = 240,
        auto_slice_over: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Fetch session metadata and (when oversized or explicitly requested) slice `messages`
        directly inside PostgreSQL in a single TOAST read with elevated `SET LOCAL work_mem` so
        mega-sessions (7,000+ turns / 30+ MB JSON) open with zero temp-disk spills."""
        off = max(0, int(turn_offset))
        lim = max(1, int(turn_limit))
        with self.connect() as conn:
            meta_row = conn.execute(
                """
                SELECT id, agent, raw_session_id, parent_session_id, is_subagent, source_key,
                       source_deleted, source_deleted_at, project, cwd, title, primary_model, models_used,
                       started_at, updated_at, ingested_at, message_count, user_turn_count, assistant_turn_count,
                       tool_call_count, tool_success_count, tool_error_count, has_thinking, has_verification,
                       outcome, heuristic_score, llm_score, effective_score, judged_by_model, judged_at,
                       task_type, difficulty, llm_pii_clean, llm_pii_findings, privacy_quarantine,
                       privacy_approved, privacy_risk, judge, input_tokens, output_tokens,
                       cache_read_tokens, cache_write_tokens, estimated_sft_tokens,
                       COALESCE(estimated_cost_usd, 0)::float AS estimated_cost_usd,
                       COALESCE(cache_savings_usd, 0)::float AS cache_savings_usd,
                       tools_used, tool_definitions, COALESCE(tech_tags, '[]'::jsonb) AS tech_tags,
                       COALESCE(signals, '[]'::jsonb) AS signals, metadata
                FROM sessions
                WHERE id = %s
                """,
                (session_id,),
            ).fetchone()
            if not meta_row:
                return None

            est_msgs = int(meta_row.get("message_count") or 0)
            if auto_slice_over > 0 and est_msgs <= auto_slice_over and off == 0:
                full_row = conn.execute("SELECT messages FROM sessions WHERE id = %s", (session_id,)).fetchone()
                all_msgs = list((full_row or {}).get("messages") or [])
                total_msgs = len(all_msgs)
                if total_msgs <= auto_slice_over:
                    meta_row["messages"] = all_msgs
                    meta_row["messages_total"] = total_msgs
                    meta_row["messages_sliced"] = False
                    return meta_row
                sl = all_msgs[:lim]
                meta_row["messages"] = sl
                meta_row["messages_total"] = total_msgs
                meta_row["messages_offset"] = 0
                meta_row["messages_limit"] = lim
                meta_row["messages_sliced"] = len(sl) < total_msgs
                return meta_row

            # Elevate work_mem locally for this single slice query so large jsonb_array_elements
            # tuplestores stay in RAM instead of spilling 30+ MB to temp disk.
            try:
                conn.execute("SET LOCAL work_mem = '96MB'")
            except Exception:
                pass
            sl_row = conn.execute(
                """
                SELECT
                    jsonb_array_length(COALESCE(messages, '[]'::jsonb)) AS total_msgs,
                    COALESCE(
                        (
                            SELECT jsonb_agg(elem ORDER BY ord)
                            FROM jsonb_array_elements(COALESCE(messages, '[]'::jsonb)) WITH ORDINALITY AS t(elem, ord)
                            WHERE ord > %s AND ord <= %s
                        ),
                        '[]'::jsonb
                    ) AS sliced_messages
                FROM sessions
                WHERE id = %s
                """,
                (off, off + lim, session_id),
            ).fetchone()
            try:
                conn.commit()
            except Exception:
                pass
            total_msgs = int((sl_row or {}).get("total_msgs") or est_msgs)
            meta_row["messages"] = list((sl_row or {}).get("sliced_messages") or [])
            meta_row["messages_total"] = total_msgs
            meta_row["messages_offset"] = off
            meta_row["messages_limit"] = lim
            meta_row["messages_sliced"] = (off > 0) or (len(meta_row["messages"]) < total_msgs)
            return meta_row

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
            if cur.rowcount > 0:
                self._invalidate_stats_cache()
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
            self._invalidate_stats_cache()
            return {
                "id": session_id,
                "tech_tags": updated_tags,
                "pinned_tech_tags": pinned_list,
            }

    def reset_tech_tag_verification(self) -> int:
        """Clear `tech_tags_verified_version` across all sessions so the 1-shot LLM Tech-Stack Verifier re-evaluates the full corpus."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE sessions
                SET metadata = COALESCE(metadata, '{}'::jsonb) - 'tech_tags_verified_version'
                WHERE metadata ? 'tech_tags_verified_version'
                """
            )
            conn.commit()
            return cur.rowcount

    def count_unverified_tech_tag_sessions(self, *, include_subagents: bool = True) -> int:
        clauses = [
            "COALESCE((metadata->>'tech_tags_verified_version')::int, 0) < %s",
            "COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE",
            "COALESCE(judged_by_model, '') <> 'skipped_by_user'",
        ]
        params: List[Any] = [int(TECH_VERIFY_VERSION)]
        if not include_subagents:
            clauses.append("is_subagent = FALSE")
        with self.connect() as conn:
            r = conn.execute(
                f"SELECT COUNT(*) AS c FROM sessions WHERE {' AND '.join(clauses)}",
                params,
            ).fetchone()
            return int((r or {}).get("c") or 0)

    def fetch_unverified_tech_tag_sessions(
        self,
        *,
        limit: int = 50,
        include_subagents: bool = True,
        include_messages: bool = True,
    ) -> List[Dict[str, Any]]:
        clauses = [
            "COALESCE((metadata->>'tech_tags_verified_version')::int, 0) < %s",
            "COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE",
            "COALESCE(judged_by_model, '') <> 'skipped_by_user'",
        ]
        params: List[Any] = [int(TECH_VERIFY_VERSION)]
        if not include_subagents:
            clauses.append("is_subagent = FALSE")
        params.append(int(limit))
        msg_col = ", messages" if include_messages else ""
        with self.connect() as conn:
            return conn.execute(
                f"""
                SELECT id, agent, primary_model, project, cwd, title, task_type, message_count,
                       COALESCE(judge->>'topic', '') AS topic,
                       COALESCE(judge->>'reason', '') AS judge_reason,
                       COALESCE(tech_tags, '[]'::jsonb) AS tech_tags{msg_col},
                       metadata
                FROM sessions
                WHERE {' AND '.join(clauses)}
                ORDER BY (privacy_quarantine = FALSE) DESC,
                         (effective_score >= 4) DESC,
                         (is_subagent = FALSE) DESC,
                         COALESCE(started_at, ingested_at) DESC
                LIMIT %s
                """,
                params,
            ).fetchall()

    def save_verified_tech_tags(
        self,
        session_id: str,
        verified_tags: Sequence[str],
        *,
        model_name: str = "",
        reason: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Persist 1-shot LLM-verified SFT tech stacks without mutating `llm_score`, `judge`, `messages`, or `privacy_quarantine`."""
        clean_llm = normalize_llm_tech_list(list(verified_tags)) or []
        with self.connect() as conn:
            row = conn.execute(
                "SELECT task_type, tech_tags, metadata FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            if str(row.get("task_type") or "").strip().lower() == "non_coding":
                clean_llm = []
            meta = dict(row.get("metadata") or {})
            meta["llm_tech_tags"] = clean_llm
            meta["tech_tags_verified_by"] = model_name or "llm"
            meta["tech_tags_verified_version"] = int(TECH_VERIFY_VERSION)
            meta["tech_tags_verified_at"] = datetime.now(timezone.utc).isoformat()
            if reason:
                meta["tech_tags_verify_reason"] = str(reason)[:300]
            merged = _merge_pinned_and_hidden_tech_tags(clean_llm, meta)
            conn.execute(
                "UPDATE sessions SET tech_tags = %s, metadata = %s WHERE id = %s",
                (self._Jsonb(merged), self._Jsonb(meta), session_id),
            )
            conn.commit()
            return {
                "id": session_id,
                "tech_tags": merged,
                "llm_tech_tags": clean_llm,
                "pinned_tech_tags": sorted({
                    str(t).strip().lower()
                    for t in (meta.get("pinned_tech_tags") or [])
                    if isinstance(t, str) and str(t).strip()
                }),
                "reason": str(reason)[:300],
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
        include_messages: bool = True,
        settle_sec: int = 0,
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
        if int(settle_sec or 0) > 0:
            clauses.append(
                "(COALESCE(judged_by_model, '') IN ('pending_single_rejudge', 'pending_privacy_rescan') "
                "OR COALESCE(updated_at, started_at, ingested_at) <= NOW() - (%s * INTERVAL '1 second'))"
            )
            params.append(int(settle_sec))
        params.append(int(limit))
        where_sql = " AND ".join(clauses)
        msg_col = ", messages" if include_messages else ""
        with self.connect() as conn:
            return conn.execute(
                f"""
                SELECT id, agent, primary_model, project, cwd, title, message_count, judged_by_model, privacy_quarantine, is_subagent, tool_error_count{msg_col}, metadata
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

    def queue_partial_pii_rescan(self) -> int:
        """Queue sessions previously judged with partial PII chunk coverage for full-coverage re-scan."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE sessions
                SET judged_by_model = 'pending_privacy_rescan'
                WHERE llm_score IS NOT NULL
                  AND COALESCE((metadata->'privacy'->>'pii_full_coverage')::boolean, TRUE) = FALSE
                  AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                  AND COALESCE(judged_by_model, '') NOT IN ('skipped_by_user', 'pending_single_rejudge', 'pending_privacy_rescan')
                """
            )
            queued = int(cur.rowcount or 0)
            if queued > 0:
                conn.execute("SELECT pg_notify('trace_scan_wake', 'run_llm_judge')")
            conn.commit()
            return queued

    def count_pending_llm_sessions(
        self,
        *,
        target_model: str = "",
        rejudge_outdated: bool = False,
        include_subagents: bool = False,
        settle_sec: int = 0,
    ) -> int:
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
        if int(settle_sec or 0) > 0:
            clauses.append(
                "(COALESCE(judged_by_model, '') IN ('pending_single_rejudge', 'pending_privacy_rescan') "
                "OR COALESCE(updated_at, started_at, ingested_at) <= NOW() - (%s * INTERVAL '1 second'))"
            )
            params.append(int(settle_sec))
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

    def fetch_quarantined_sessions(self, limit: int = 500, *, include_messages: bool = True) -> List[Dict[str, Any]]:
        msg_col = ", messages" if include_messages else ""
        with self.connect() as conn:
            return conn.execute(
                f"""
                SELECT id, agent, primary_model, project, title, message_count, assistant_turn_count,
                       tool_error_count, llm_score, task_type, llm_pii_clean, llm_pii_findings{msg_col},
                       metadata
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
            self._invalidate_stats_cache()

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
                """
                SELECT title, project, cwd, assistant_turn_count, estimated_sft_tokens,
                       privacy_quarantine, privacy_risk, metadata
                FROM sessions WHERE id = %s
                """,
                (session_id,),
            ).fetchone()
            if not existing:
                return False

            title = existing["title"] or ""
            project = existing["project"] or ""
            cwd_val = existing.get("cwd") or ""
            meta = dict(existing["metadata"] or {})
            priv = dict(meta.get("privacy") or {})
            applied_spans: List[Dict[str, Any]] = []

            llm_tech_stacks = normalize_llm_tech_list(verdict.get("tech_stacks"))
            if str(verdict.get("task_type") or "").strip().lower() == "non_coding":
                llm_tech_stacks = []
            need_scrub_msgs = bool(pii_clean is False and auto_scrub_pii and replacements)
            need_fallback_tech = llm_tech_stacks is None and not isinstance(meta.get("llm_tech_tags"), list)
            msgs: Optional[List[Dict[str, Any]]] = None
            if need_scrub_msgs or need_fallback_tech:
                msg_row = conn.execute(
                    "SELECT messages FROM sessions WHERE id = %s",
                    (session_id,),
                ).fetchone()
                msgs = list((msg_row or {}).get("messages") or [])

            est_chars = max(0, int(existing.get("estimated_sft_tokens") or 0) * 4)
            full_transcript_chars = (
                len(json.dumps(msgs, ensure_ascii=False))
                if (msgs is not None and ("pii_full_coverage" not in verdict or need_scrub_msgs))
                else est_chars
            )
            pii_full_coverage = bool(verdict.get("pii_full_coverage", full_transcript_chars <= 48000))

            priv["llm_sensitive_domain"] = sensitive_domain
            if "pii_chunks_scanned" in verdict:
                priv["pii_chunks_scanned"] = int(verdict.get("pii_chunks_scanned") or 0)
                priv["pii_chunks_total"] = int(verdict.get("pii_chunks_total") or 0)
                priv["pii_full_coverage"] = pii_full_coverage
            clean_chunk_hashes = verdict.get("pii_clean_chunk_hashes")
            if isinstance(clean_chunk_hashes, list) and clean_chunk_hashes:
                meta["pii_clean_chunks"] = {
                    "model": judge_model or verdict.get("model") or "llm",
                    "hashes": [str(h) for h in clean_chunk_hashes[:256] if h],
                }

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
            verdict = {k: v for k, v in verdict.items() if k not in ("pii_replacements", "pii_clean_chunk_hashes")}

            if need_scrub_msgs and msgs is not None:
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

            if llm_tech_stacks is not None:
                meta["llm_tech_tags"] = llm_tech_stacks
                meta["tech_tags_verified_by"] = judge_model or verdict.get("model") or "llm"
                meta["tech_tags_verified_version"] = TECH_VERIFY_VERSION
                meta["tech_tags_verified_at"] = datetime.now(timezone.utc).isoformat()
                base_tech_tags: Iterable[str] = llm_tech_stacks
            elif isinstance(meta.get("llm_tech_tags"), list):
                base_tech_tags = normalize_llm_tech_list(meta.get("llm_tech_tags")) or []
            else:
                base_tech_tags = detect_tech_tags(
                    msgs or [],
                    project=project,
                    title=title,
                    cwd=cwd_val,
                    topic=str(verdict.get("topic") or ""),
                )

            refreshed_tech_tags = _merge_pinned_and_hidden_tech_tags(base_tech_tags, meta)

            # Only rewrite the multi-MB TOASTed `messages` column when semantic PII spans were actually scrubbed!
            if applied_spans and msgs is not None:
                conn.execute(
                    """
                    UPDATE sessions
                    SET title = %s,
                        project = %s,
                        messages = %s,
                        metadata = %s,
                        tech_tags = %s,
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
                        self._Jsonb(refreshed_tech_tags),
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
            else:
                conn.execute(
                    """
                    UPDATE sessions
                    SET metadata = %s,
                        tech_tags = %s,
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
                        self._Jsonb(meta),
                        self._Jsonb(refreshed_tech_tags),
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
            self._invalidate_stats_cache()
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
        cache_lock = getattr(self, "_stats_cache_lock", None)
        cache_dict = getattr(self, "_stats_cache", None)
        cache_ttl_sec = max(10.0, float(os.environ.get("STATS_CACHE_TTL_SEC", "300")))
        with self.connect() as conn:
            wm = conn.execute(
                """
                SELECT
                    COUNT(*) AS wm_cnt,
                    MAX(ingested_at) AS wm_ing,
                    MAX(updated_at) AS wm_upd,
                    MAX(judged_at) AS wm_jud,
                    COUNT(*) FILTER (WHERE llm_score IS NOT NULL) AS wm_llm,
                    COUNT(*) FILTER (WHERE privacy_approved) AS wm_app,
                    COUNT(*) FILTER (WHERE privacy_quarantine) AS wm_quar,
                    COUNT(*) FILTER (WHERE source_deleted) AS wm_del,
                    COALESCE(SUM(effective_score), 0) AS wm_sc,
                    COALESCE(SUM(estimated_sft_tokens), 0) AS wm_tok,
                    COALESCE(SUM(jsonb_array_length(COALESCE(tech_tags, '[]'::jsonb))), 0) AS wm_tags
                FROM sessions
                """
            ).fetchone()
            wm_sig = (
                (
                    wm.get("wm_cnt"),
                    wm.get("wm_ing"),
                    wm.get("wm_upd"),
                    wm.get("wm_jud"),
                    wm.get("wm_llm"),
                    wm.get("wm_app"),
                    wm.get("wm_quar"),
                    wm.get("wm_del"),
                    wm.get("wm_sc"),
                    wm.get("wm_tok"),
                    wm.get("wm_tags"),
                )
                if isinstance(wm, dict) and "wm_cnt" in wm
                else None
            )

            now_mono = time.monotonic()
            rollups: Optional[Dict[str, Any]] = None
            if wm_sig is not None and cache_lock is not None and cache_dict is not None:
                with cache_lock:
                    if (
                        cache_dict.get("rollups") is not None
                        and cache_dict.get("sig") == wm_sig
                        and (now_mono - float(cache_dict.get("fetched_at") or 0.0)) < cache_ttl_sec
                    ):
                        rollups = cache_dict["rollups"]

            if rollups is None:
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

                by_tech_raw = conn.execute(
                    """
                    SELECT
                        tag,
                        tag AS tech,
                        COUNT(*) AS sessions,
                        COUNT(*) FILTER (WHERE NOT is_subagent) AS top_level,
                        COUNT(*) FILTER (WHERE effective_score >= 4 AND (NOT privacy_quarantine OR privacy_approved)) AS high_quality,
                        COALESCE(SUM(estimated_sft_tokens), 0) AS sft_tokens,
                        COALESCE(SUM(estimated_cost_usd), 0)::float AS cost_usd
                    FROM sessions, jsonb_array_elements_text(COALESCE(tech_tags, '[]'::jsonb)) AS tag
                    GROUP BY tag
                    ORDER BY sessions DESC, sft_tokens DESC
                    LIMIT 32
                    """
                ).fetchall()
                by_tech = by_tech_raw[:30]
                top_tech_tags = [
                    {
                        "tag": r["tag"],
                        "session_count": r["sessions"],
                        "clean_high_score": r["high_quality"],
                    }
                    for r in by_tech_raw
                ]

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

                by_task = conn.execute(
                    """
                    SELECT task_type, COUNT(*) AS count
                    FROM sessions
                    WHERE task_type IS NOT NULL AND task_type <> ''
                    GROUP BY task_type
                    ORDER BY count DESC
                    """
                ).fetchall()

                rollups = {
                    "totals": totals,
                    "by_agent": by_agent,
                    "by_model": by_model,
                    "by_score": by_score,
                    "by_signal": by_signal,
                    "by_tech": by_tech,
                    "by_task_type": by_task,
                    "top_tools": top_tools,
                    "top_tech_tags": top_tech_tags,
                }
                if wm_sig is not None and cache_lock is not None and cache_dict is not None:
                    with cache_lock:
                        cache_dict["sig"] = wm_sig
                        cache_dict["fetched_at"] = now_mono
                        cache_dict["rollups"] = rollups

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
            **rollups,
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
                    COUNT(*) FILTER (
                        WHERE llm_score IS NOT NULL
                          AND COALESCE((metadata->'privacy'->>'pii_full_coverage')::boolean, TRUE) = FALSE
                          AND COALESCE((metadata->>'judge_skipped')::boolean, FALSE) = FALSE
                          AND COALESCE(judged_by_model, '') NOT IN ('skipped_by_user', 'pending_single_rejudge', 'pending_privacy_rescan')
                    ) AS partial_pii_cov_count,
                    (SELECT COUNT(*) FROM worker_heartbeats WHERE worker_id = 'primary') AS has_worker_hb,
                    (SELECT (last_heartbeat_at > NOW() - INTERVAL '3 minutes') FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_fresh,
                    (SELECT EXTRACT(EPOCH FROM (NOW() - last_heartbeat_at))::int FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_age_sec,
                    (SELECT mode FROM worker_heartbeats WHERE worker_id = 'primary') AS worker_mode
                FROM sessions
                """
            ).fetchone() or {}
            llm_cfg = self.get_llm_config(mask_secret=True, conn=conn)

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

        # 5. unjudged_backlog (respects Heuristic-Only Mode when LLM Judge is disabled)
        unj_cnt = int(r.get("unjudged_backlog_count") or 0)
        unj_pct = round((unj_cnt / top_n) * 100.0, 1) if top_n > 0 else 0.0
        if not llm_cfg.get("enabled", True):
            checks.append({
                "id": "unjudged_backlog",
                "label": "Heuristic Scoring Mode",
                "status": "ok",
                "count": 0,
                "pct": 0.0,
                "message": "Heuristic-only mode active (LLM Judge disabled) — trajectories scored deterministically",
            })
        else:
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

        # 6. partial_pii_coverage (sessions previously judged under smaller chunk cap)
        part_cnt = int(r.get("partial_pii_cov_count") or 0)
        if llm_cfg.get("enabled", True) and part_cnt > 0:
            part_pct = round((part_cnt / total_n) * 100.0, 1) if total_n > 0 else 0.0
            checks.append({
                "id": "partial_pii_coverage",
                "label": "Partial PII Coverage",
                "status": "info",
                "count": part_cnt,
                "pct": part_pct,
                "message": f"{part_cnt} large session(s) ({part_pct}%) have partial chunk PII coverage — click Re-scan Partial to complete full sweep",
            })

        # 7. worker_alive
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

    def export_backup_snapshot(self, out_path: str, keep_daily: Optional[int] = None) -> int:
        """Atomically stream all archived sessions (including rescued `source_deleted=TRUE` rows
        and LLM curation judgments) to a gzipped JSONL snapshot on the host-mounted volume.
        Refuses to overwrite an existing non-empty snapshot if the database is unexpectedly empty."""
        abs_out = os.path.abspath(out_path)
        bdir = os.path.dirname(abs_out)
        os.makedirs(bdir, exist_ok=True)
        eff_keep_daily = (
            int(keep_daily)
            if keep_daily is not None
            else max(0, int(os.environ.get("BACKUP_KEEP_DAILY", "3")))
        )
        comp_level = max(1, min(9, int(os.environ.get("BACKUP_GZIP_LEVEL", "3"))))
        cursor_itersize = max(1, int(os.environ.get("BACKUP_CURSOR_ITERSIZE", "8")))

        with self.connect() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()
            total_count = int((total_row or {}).get("c") or 0)
            if total_count == 0 and os.path.isfile(abs_out) and os.path.getsize(abs_out) > 64:
                return 0

            tmp_path = f"{abs_out}.tmp.{os.getpid()}"
            written = 0
            try:
                with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=comp_level) as gz:
                    with conn.cursor(name="backup_stream_cursor") as cur:
                        cur.itersize = cursor_itersize
                        cur.execute(
                            "SELECT (to_jsonb(s) - 'effective_score')::text AS line FROM sessions s ORDER BY s.id"
                        )
                        for row in cur:
                            gz.write(row["line"] + "\n")
                            written += 1
                os.replace(tmp_path, abs_out)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

        # Maintain immutable daily snapshots (`sessions-YYYY-MM-DD.jsonl.gz`) using hard-links when
        # on the same filesystem (0 duplicate bytes for today's snapshot), bounded by BACKUP_KEEP_DAILY.
        if written > 0 and eff_keep_daily > 0:
            day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            daily_path = os.path.join(bdir, f"sessions-{day_tag}.jsonl.gz")
            if not os.path.isfile(daily_path):
                try:
                    os.link(abs_out, daily_path)
                except OSError:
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
                for old_p in dailies[:-eff_keep_daily]:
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
