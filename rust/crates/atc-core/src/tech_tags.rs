//! Evidence-weighted, outcome-correlated tech stack detector (v3).
//!
//! 100% linear-time SIMD `regex` Rust port of `detect_tech_tags()` in `src/db.py`
//! (zero `fancy-regex` backtracking overhead, 100% behavioral parity with Python).

use regex::{Regex, RegexSet};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

pub const TECH_TAGS_ALGO_VERSION: u32 = 3;

static URL_STRIP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)https?://[^\s"'<>)\]]+"#).expect("url strip re"));

static TECH_NOISE_STRIP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?:",
        r#"homebrew-(?:core|cask)/[^\s"']*|"#,
        r#"/(?:Casks|Formula)/[a-z0-9._-]+/[^\s"']*\.rb\b|"#,
        r"\b(?:Blender|Godot|Unity)\.app\b|",
        r#"['"]blender:(?:connected|disconnected|needs-auth)['"]|"#,
        r"\.gitnexus/run\.cjs\b|",
        r"\bAVAudio(?:EngineGraph|File)\.mm\b|",
        r"\bbase/process/process_[a-z0-9_]+\.cc\b|",
        r"\bmodules/enet/[a-z0-9_]+\.cpp\b|",
        r"\b(?:llama|whisper)\.cpp\b",
        r")"
    ))
    .expect("tech noise strip re")
});

static NEG_SCOPE_INSTRUCTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:do\s+not|don't|never|avoid)\s+(?:touch|edit|modify|change|update|run|execute|use)\b(?:[^\n.;]|\.[A-Za-z0-9_-]){1,180}")
        .expect("neg scope re")
});

static INLINE_PY_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+(?:-c\b|-(?:\s+["']?\$?[^\s"']+)?\s*<<)"#)
        .expect("inline py helper re")
});

static INLINE_PY_ONELINER_STRIP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:/usr/bin/|/usr/local/bin/)?python3?(?:\s+-[IuBSW]+)*\s+-c\s+(?:'[^']*'|"[^"]*")"#)
        .expect("inline py oneliner re")
});

static INLINE_PY_HEREDOC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\bpython3?\b[^\n]*<<-?\s*['"]?([A-Za-z0-9_]+)['"]?"#).expect("py heredoc re")
});
static INLINE_PY_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bpython3?\b").expect("py split re"));

static TMP_PY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)(?:/private)?/tmp/[^\s"']*\.py\b"#).expect("tmp py re"));

static INLINE_NODE_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])node\s+(?:-[ec]|--eval|--check)\b(?:\s+(?:'[^']*'|"[^"]*"))?"#)
        .expect("inline node re")
});

static INLINE_OTHER_HELPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[|;&\s"'(])(?:ruby\s+-e|php\s+-r)\b(?:\s+(?:'[^']*'|"[^"]*"))?"#)
        .expect("inline other re")
});

static SILENCED_FILE_PROBE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:cat|ls|head|tail|stat|file|test|\[)\b[^;&|\n]{0,200}2>\s*/dev/null")
        .expect("silenced probe re")
});

static SHELL_REDIRECT_WRITE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:cat|tee)\s+(?:<<[-']?\w+['\"]?\s*)?>+\s*['"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})['"]?"#)
        .expect("shell redirect re")
});

static TOOL_FILE_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:no such file or directory|\benoent\b|file not found|does not exist|cannot stat|cannot access|not a directory)")
        .expect("tool file error re")
});

static ACTIVE_BUILD_EXEC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:",
        r"pytest|pyright|mypy|ruff|uv\s+(?:run|sync|pip|add|venv)|pip3?\s+install|python3?\s+(?:-m\s+\w+|[A-Za-z0-9_./-]+\.py)\b|",
        r"dotnet\s+(?:build|test|run|restore|publish|ef|add|new|watch)|",
        r"cargo\s+(?:build|test|check|clippy|run|bench)|rustc\b|",
        r"go\s+(?:build|test|run|mod|vet|generate)|",
        r"(?:npm|pnpm|yarn|bun)\s+(?:run|test|install|build|exec|create|ci)|",
        r"node\s+(?:--test\b|[A-Za-z0-9_./-]+\.m?c?js\b)|tsc\b|vitest\b|jest\b|playwright\s+test|vite\s+(?:build|dev)|",
        r"xcodebuild\b|xcrun\s+simctl|swift\s+(?:build|test|package|run)|",
        r"(?:\./)?gradlew?\b|mvn\s+(?:test|package|compile|verify|install)|",
        r"cmake\b|clang\+\+|g\+\+|gcc\b|nvcc\b|",
        r"godot\b|blender\b|flutter\s+(?:test|build|run|pub)|",
        r"bundle\s+exec|rspec\b|phpunit\b|artisan\b|mix\s+(?:test|compile|deps|phx)|",
        r"zig\s+(?:build|test|cc)|terraform\s+(?:plan|apply|init|validate|destroy)|",
        r"docker(?:\s+compose|-compose|\s+build)|kubectl\b",
        r")"
    ))
    .expect("active build exec re")
});

fn is_active_build_exec(text: &str) -> bool {
    for m in ACTIVE_BUILD_EXEC_RE.find_iter(text) {
        let s = m.as_str();
        if s.len() >= 3
            && s[..2].eq_ignore_ascii_case("go")
            && s.as_bytes()[2].is_ascii_whitespace()
            && m.start() >= 3
        {
            let prev = &text[m.start() - 3..m.start()];
            if prev.eq_ignore_ascii_case("no-")
                || (prev[..2].eq_ignore_ascii_case("no")
                    && prev.as_bytes()[2].is_ascii_whitespace())
            {
                continue;
            }
        }
        return true;
    }
    false
}

static CODE_FENCE_LANG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"```([a-zA-Z0-9_+#-]+)\s*\n").expect("code fence re"));
static FAST_JSON_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""(?:path|file_path|filePath|Path|TargetFile|AbsolutePath|file|filename|notebook_path)"\s*:\s*"([^"\\]{1,300})""#)
        .expect("fast json path re")
});
static APPLY_PATCH_FILE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+(.+)$").expect("apply patch re")
});
static SEARCH_SHELL_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:rg|ripgrep|find|fd|grep)\b[^\n]{0,240}(?:\s-g\s|--glob|--include|-name\s)")
        .expect("search shell cmd re")
});

// Pure linear full-extension matcher (never suffers prefix-shadowing like `cs` vs `css`)
static FULL_DOT_EXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.([A-Za-z0-9]{1,12})").expect("full dot ext re"));

static PROJ_IOS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|[-_/\s])ios(?:[-_/\s]|$)").expect("proj ios re"));
static PROJ_ANDROID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|[-_/\s])android(?:[-_/\s]|$)").expect("proj android re"));

// Special linear matchers for the 4 non-extension lookarounds
static DOTNET_VERSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\.net\s+(?:\d+|core|sdk|framework|asp)\b").expect("dotnet ver re")
});
static REACT_BARE_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\breact\b").expect("react word re"));
static REACT_AFTER_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[\s,]+(?:to|when|if|on|upon|with|well|badly|properly|gracefully|quickly|immediately|accordingly|differently|inspect|or\s+change)\b")
        .expect("react after block re")
});
static GO_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bgo\s+(?:build|test|run|mod|vet|generate)\b").expect("go cmd re")
});
static ELIXIR_SLASH_EX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"/[a-z0-9_-]+\.ex").expect("elixir slash ex re"));

#[inline]
fn is_ext_trail_blocked(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'(' | b'/' | b'?')
}

#[inline]
fn is_xcode_trail_blocked(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'(' | b'?')
}

#[inline]
fn is_prev_path_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'/' | b'*' | b'-')
}

#[inline]
fn is_prev_two_id_chars(bytes: &[u8], dot_pos: usize) -> bool {
    if dot_pos < 2 {
        return false;
    }
    let b1 = bytes[dot_pos - 1];
    let b2 = bytes[dot_pos - 2];
    (b1.is_ascii_alphanumeric() || b1 == b'_' || b1 == b'-')
        && (b2.is_ascii_alphanumeric() || b2 == b'_' || b2 == b'-')
}

#[inline]
fn is_prev_two_lower_id_chars(bytes: &[u8], dot_pos: usize) -> bool {
    if dot_pos < 2 {
        return false;
    }
    let b1 = bytes[dot_pos - 1];
    let b2 = bytes[dot_pos - 2];
    (b1.is_ascii_lowercase() || b1.is_ascii_digit() || b1 == b'_' || b1 == b'-')
        && (b2.is_ascii_lowercase() || b2.is_ascii_digit() || b2 == b'_' || b2 == b'-')
}

#[derive(Debug, Clone, Copy)]
enum SpecialRule {
    None,
    Dotnet,
    React,
    Go,
    SwiftXcode,
    ElixirSlashEx,
}

#[derive(Debug, Clone, Copy)]
enum ExtKind {
    None,
    /// `(?<=[A-Za-z0-9_/*-])\.(ext)(?![A-Za-z0-9_.\-(/?])`, case-insensitive
    PathCi(&'static [&'static str]),
    /// `(?<=[A-Za-z0-9_-]{2})\.(ext)(?![A-Za-z0-9_.\-(/?])`, case-insensitive
    TwoIdCi(&'static [&'static str]),
    /// `dotnet`: PathCi + `.fs` TwoIdCi
    DotnetExt,
    /// `cpp-c`: PathCi(cpp/cxx/hpp/hxx) + TwoIdCi(cc/mm)
    CppExt,
    /// `elixir`: `(?<=[a-z0-9_-]{2})\.exs(?![...])` case-sensitive
    ElixirExs,
    /// `lua`: `(?<!context)(?<!\.block)(?<=[A-Za-z0-9_-]{2})\.lua(?![...])` case-insensitive
    LuaExt,
    /// `r-lang`: `(?<=[A-Za-z0-9_-]{2})\.(?:R|Rmd)(?![...])` case-sensitive
    RLangExt,
}

struct TechSpec {
    idx: usize,
    tag: &'static str,
    is_dynamic: bool,
    kw_rx: Option<Regex>,
    ext_kind: ExtKind,
    special: SpecialRule,
}

const KNOWN_SPECS_DEF: &[(&str, Option<&str>, ExtKind, SpecialRule)] = &[
    (
        "python",
        Some(concat!(
            r"(?i)(?:\b(?:pyproject\.toml|requirements(?:-[a-z0-9_]+)?\.txt|Pipfile|uv\.lock|poetry\.lock|setup\.py)\b",
            r"|\b(?:pytest|pyright|mypy|ruff|fastapi|uvicorn|pydantic|alembic)\b",
            r"|\bpython3?\b|\bpip3?\s+install\b|\buv\s+(?:pip|run|sync|add|venv)\b)"
        )),
        ExtKind::PathCi(&["py", "pyi", "ipynb"]),
        SpecialRule::None,
    ),
    (
        "mlx",
        Some(r"(?i)(?:\bmlx\b|\bmlx[_-]lm\b|\bmlx[_-]vlm\b|\bmflux\b|\bcoreml\b)"),
        ExtKind::None,
        SpecialRule::None,
    ),
    (
        "pytorch",
        Some(concat!(
            r"(?i)(?:\bimport\s+torch\b|\bfrom\s+torch(?:\.[a-z0-9_]+)?\s+import\b",
            r"|\btorch\.(?:nn|cuda|tensor|optim|autograd|compile|distributed|device|load|save|no_grad|inference_mode|backends)\b",
            r"|\b(?:torchvision|torchaudio|torchrun|pytorch)\b",
            r"|\b(?:from\s+transformers\s+import|import\s+transformers|import\s+vllm|vllm\s+serve)\b)"
        )),
        ExtKind::None,
        SpecialRule::None,
    ),
    (
        "swift",
        Some(concat!(
            r"(?i)(?:\bPackage\.swift\b|\bxcodebuild\b|\bxcrun\s+simctl\b|\bswift\s+(?:build|test|package|run)\b",
            r"|\b(?:swiftui|uikit|appkit|avkit|swiftdata|widgetkit|storekit|realitykit|spritekit)\b)"
        )),
        ExtKind::PathCi(&["swift"]),
        SpecialRule::SwiftXcode,
    ),
    (
        "android-kotlin",
        Some(concat!(
            r"(?i)(?:\bbuild\.gradle(?:\.kts)?\b|\bsettings\.gradle(?:\.kts)?\b|\bgradlew\b",
            r"|\bjetpack\s+compose\b|\bandroidmanifest\.xml\b|\bandroidx\.)"
        )),
        ExtKind::PathCi(&["kt", "kts"]),
        SpecialRule::None,
    ),
    (
        "java",
        Some(r"(?i)(?:\bpom\.xml\b|\bmvn\s+(?:test|package|compile|verify|install)\b|\bspring\s*boot\b)"),
        ExtKind::PathCi(&["java"]),
        SpecialRule::None,
    ),
    (
        "dotnet",
        Some(concat!(
            r"(?i)(?:\bDirectory\.Build\.props\b|\bdotnet\s+(?:build|test|run|restore|publish|ef|add|new|watch)\b",
            r"|\b(?:xunit|nunit|mstest|efcore|aspnet|asp\.net|entityframeworkcore|mediatr|blazor)\b)"
        )),
        ExtKind::DotnetExt,
        SpecialRule::Dotnet,
    ),
    (
        "react",
        Some(concat!(
            r"(?i)(?:\b(?:nextjs|next\.js|next\.config|react-dom|react-router|react-native|create-react-app)\b",
            r#"|@vitejs/plugin-react\b|from\s+['"]react['"]|\buse(?:State|Effect|Memo|Callback|Ref|Context)\s*\()"#
        )),
        ExtKind::PathCi(&["tsx", "jsx"]),
        SpecialRule::React,
    ),
    (
        "typescript",
        Some(r"(?i)(?:\btsconfig(?:\.[a-z0-9_-]+)?\.json\b|\btsc\b|\bvitest\b|\btypescript\b)"),
        ExtKind::PathCi(&["ts", "tsx"]),
        SpecialRule::None,
    ),
    (
        "javascript",
        Some(concat!(
            r"(?i)(?:\bpackage\.json\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run|test|install|build|exec|create|ci)\b",
            r"|\bnode\s+(?:--test\b|[A-Za-z0-9_./-]+\.m?c?js\b)",
            r"|\bvite(?:\.config)?\b|\bplaywright\s+test\b|\beslint\.config\b)"
        )),
        ExtKind::PathCi(&["mjs", "cjs"]),
        SpecialRule::None,
    ),
    (
        "web-html-css",
        Some(r"(?i)\btailwind(?:css|\.config)?\b"),
        ExtKind::PathCi(&["html", "css", "scss", "vue", "svelte"]),
        SpecialRule::None,
    ),
    (
        "rust",
        Some(r"(?i)(?:\bCargo\.(?:toml|lock)\b|\bcargo\s+(?:build|test|check|clippy|run|bench)\b|\brustc\b)"),
        ExtKind::PathCi(&["rs"]),
        SpecialRule::None,
    ),
    (
        "go",
        Some(r"(?i)(?:\bgo\.(?:mod|sum)\b|\bgolang\b)"),
        ExtKind::PathCi(&["go"]),
        SpecialRule::Go,
    ),
    (
        "cpp-c",
        Some(concat!(
            r#"(?i)(?:#include\s*[<"][A-Za-z0-9_./-]+\.h[>"]"#,
            r"|\bCMakeLists\.txt\b|\bcmake\s+(?:-[A-Za-z]|--build|\.\.)|\b(?:clang\+\+|g\+\+)\b)"
        )),
        ExtKind::CppExt,
        SpecialRule::None,
    ),
    (
        "godot",
        Some(r"(?i)(?:\bproject\.godot\b|\bgdscript\b|\bgodot\b)"),
        ExtKind::PathCi(&["gd", "tscn", "tres"]),
        SpecialRule::None,
    ),
    (
        "blender-3d",
        Some(r"(?i)(?:\bmcp__blender\w*\b|\bbpy\.[a-z_]+|\bblender\b)"),
        ExtKind::PathCi(&["blend"]),
        SpecialRule::None,
    ),
    (
        "unity",
        Some(r"(?i)(?:\bUnityEngine\b|\bMonoBehaviour\b)"),
        ExtKind::PathCi(&["unity"]),
        SpecialRule::None,
    ),
    (
        "flutter-dart",
        Some(r"(?i)(?:\bpubspec\.yaml\b|\bflutter\s+(?:test|build|run|pub)\b)"),
        ExtKind::PathCi(&["dart"]),
        SpecialRule::None,
    ),
    (
        "ruby",
        Some(r"(?i)(?:\bGemfile(?:\.lock)?\b|\bbundle\s+exec\b|\brspec\b)"),
        ExtKind::PathCi(&["rb"]),
        SpecialRule::None,
    ),
    (
        "php",
        Some(r"(?i)(?:\bcomposer\.json\b|\bphpunit\b|\blaravel\b|<\?php\b)"),
        ExtKind::PathCi(&["php"]),
        SpecialRule::None,
    ),
    (
        "elixir",
        Some(r"(?i)(?:\bmix\.exs\b|\bmix\s+(?:test|compile|deps|phx)\b)"),
        ExtKind::ElixirExs,
        SpecialRule::ElixirSlashEx,
    ),
    (
        "zig",
        Some(r"(?i)(?:\bbuild\.zig\b|\bzig\s+(?:build|test|cc)\b)"),
        ExtKind::PathCi(&["zig"]),
        SpecialRule::None,
    ),
    (
        "lua",
        Some(r"(?i)\bluajit\b"),
        ExtKind::LuaExt,
        SpecialRule::None,
    ),
    (
        "shaders-gpu",
        Some(concat!(
            r"(?i)(?:\bnvcc\b|@triton\.jit\b|\btriton\.language\b",
            r"|\btl\.(?:load|store|program_id|arange|constexpr|atomic_add|dot)\b",
            r"|\b__global__\b|\b__shared__\b|\b__syncthreads\b",
            r"|\b(?:blockIdx|threadIdx)\b|\bcudaMalloc\b",
            r"|\btorch\.utils\.cpp_extension\b|\bload_inline\b)"
        )),
        ExtKind::PathCi(&["metal", "wgsl", "glsl", "hlsl", "cu", "cuh"]),
        SpecialRule::None,
    ),
    (
        "terraform-iac",
        Some(r"(?i)\bterraform\s+(?:plan|apply|init|validate|destroy)\b"),
        ExtKind::PathCi(&["tf", "tfvars"]),
        SpecialRule::None,
    ),
    (
        "docker-devops",
        Some(r"(?i)(?:\bDockerfile(?:\.[a-z0-9_-]+)?\b|\bdocker[- ]compose(?:\.[a-z0-9_-]+)?\b|\bdocker\s+(?:build|compose)\b|\.github/workflows\b|\bkubectl\b)"),
        ExtKind::None,
        SpecialRule::None,
    ),
    (
        "sql-db",
        Some(r"(?i)\b(?:postgresql|psycopg2?|psycopg_pool|sqlite3?|npgsql|sqlalchemy)\b"),
        ExtKind::PathCi(&["sql"]),
        SpecialRule::None,
    ),
];

const DYNAMIC_SPECS_DEF: &[(&str, Option<&str>, ExtKind, SpecialRule)] = &[
    (
        "scala",
        Some(r"(?i)(?:\bbuild\.sbt\b|\bscala\b)"),
        ExtKind::PathCi(&["scala"]),
        SpecialRule::None,
    ),
    (
        "clojure",
        Some(r"(?i)(?:\bdeps\.edn\b|\bproject\.clj\b)"),
        ExtKind::PathCi(&["clj", "cljc", "cljs", "cljcs"]),
        SpecialRule::None,
    ),
    (
        "haskell",
        Some(r"(?i)(?:\bcabal\s+(?:build|test)\b|\bstack\.yaml\b)"),
        ExtKind::PathCi(&["hs"]),
        SpecialRule::None,
    ),
    ("julia", None, ExtKind::PathCi(&["jl"]), SpecialRule::None),
    (
        "solidity",
        Some(r"(?i)(?:\bforge\s+(?:build|test)\b|\bhardhat\b)"),
        ExtKind::PathCi(&["sol"]),
        SpecialRule::None,
    ),
    (
        "astro",
        Some(r"(?i)\bastro\.config\b"),
        ExtKind::PathCi(&["astro"]),
        SpecialRule::None,
    ),
    (
        "svelte",
        Some(r"(?i)(?:\bsvelte\.config\b|\bsveltekit\b)"),
        ExtKind::PathCi(&["svelte"]),
        SpecialRule::None,
    ),
    (
        "vue",
        Some(r"(?i)(?:\bvue\.config\b|\bnuxt\.config\b)"),
        ExtKind::PathCi(&["vue"]),
        SpecialRule::None,
    ),
    (
        "r-lang",
        Some(r"(?i)(?:\bRscript\b|\blibrary\s*\(\s*(?:ggplot2|dplyr|tidyverse|shiny)\s*\))"),
        ExtKind::RLangExt,
        SpecialRule::None,
    ),
    (
        "nim",
        Some(r"(?i)\bnim\s+(?:c|compile|test)\b"),
        ExtKind::PathCi(&["nim"]),
        SpecialRule::None,
    ),
    (
        "ocaml",
        Some(r"(?i)\bdune\s+(?:build|runtest)\b"),
        ExtKind::TwoIdCi(&["ml", "mli"]),
        SpecialRule::None,
    ),
];

static ALL_TECH_SPECS: LazyLock<Vec<TechSpec>> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(KNOWN_SPECS_DEF.len() + DYNAMIC_SPECS_DEF.len());
    for &(tag, kw, ext_kind, special) in KNOWN_SPECS_DEF {
        let idx = out.len();
        out.push(TechSpec {
            idx,
            tag,
            is_dynamic: false,
            kw_rx: kw.map(|p| Regex::new(p).unwrap_or_else(|e| panic!("bad kw {tag}: {e}"))),
            ext_kind,
            special,
        });
    }
    for &(tag, kw, ext_kind, special) in DYNAMIC_SPECS_DEF {
        let idx = out.len();
        out.push(TechSpec {
            idx,
            tag,
            is_dynamic: true,
            kw_rx: kw.map(|p| Regex::new(p).unwrap_or_else(|e| panic!("bad dyn kw {tag}: {e}"))),
            ext_kind,
            special,
        });
    }
    out
});

static KW_REGEX_SET: LazyLock<(RegexSet, Vec<usize>)> = LazyLock::new(|| {
    let mut pats = Vec::new();
    let mut spec_indices = Vec::new();
    for spec in ALL_TECH_SPECS.iter() {
        if let Some(ref rx) = spec.kw_rx {
            pats.push(rx.as_str().to_string());
            spec_indices.push(spec.idx);
        }
    }
    (
        RegexSet::new(pats).expect("kw regex set"),
        spec_indices,
    )
});

/// Single-pass SIMD scan of a blob that collects which of the 38 specs matched at least once
/// into a 64-bit bitmask (exact — zero false positives, zero false negatives!).
#[derive(Clone, Copy, Default)]
struct BlobHits {
    mask: u64,
}

#[inline]
fn ext_lower_stack<'a>(raw_ext: &str, buf: &'a mut [u8; 12]) -> &'a str {
    let bytes = raw_ext.as_bytes();
    let len = bytes.len().min(12);
    for i in 0..len {
        buf[i] = bytes[i].to_ascii_lowercase();
    }
    // Safety: raw_ext matched `[A-Za-z0-9]{1,12}`, so all bytes are valid ASCII/UTF-8.
    std::str::from_utf8(&buf[..len]).unwrap_or("")
}

impl BlobHits {
    #[inline]
    fn has(self, idx: usize) -> bool {
        (self.mask & (1u64 << idx)) != 0
    }

    fn scan(blob: &str) -> Self {
        let mut mask = 0u64;
        if blob.is_empty() {
            return Self { mask };
        }
        // 1. Single SIMD DFA pass for all keyword regexes
        let (kw_set, spec_indices) = &*KW_REGEX_SET;
        for set_idx in kw_set.matches(blob) {
            mask |= 1u64 << spec_indices[set_idx];
        }
        // 2. Single linear pass over `.ext` tokens for all extension rules (0 heap allocs!)
        if blob.contains('.') {
            let bytes = blob.as_bytes();
            let mut ext_buf = [0u8; 12];
            for caps in FULL_DOT_EXT_RE.captures_iter(blob) {
                let (Some(m0), Some(g1)) = (caps.get(0), caps.get(1)) else {
                    continue;
                };
                let dot_pos = m0.start();
                let end_pos = m0.end();
                let raw_ext = g1.as_str();
                let ext_low = ext_lower_stack(raw_ext, &mut ext_buf);

                // Swift .xcodeproj / .xcworkspace (allows trailing '/')
                if matches!(ext_low, "xcodeproj" | "xcworkspace")
                    && dot_pos > 0
                    && is_prev_path_char(bytes[dot_pos - 1])
                    && (end_pos == bytes.len() || !is_xcode_trail_blocked(bytes[end_pos]))
                {
                    mask |= 1u64 << 3; // swift
                    continue;
                }

                // Standard trailing negative lookahead (?![A-Za-z0-9_.\-(/?])
                if end_pos < bytes.len() && is_ext_trail_blocked(bytes[end_pos]) {
                    continue;
                }
                if dot_pos == 0 {
                    continue;
                }

                let has_prev_path = is_prev_path_char(bytes[dot_pos - 1]);
                let has_prev_two = is_prev_two_id_chars(bytes, dot_pos);

                if has_prev_path {
                    match ext_low {
                        "py" | "pyi" | "ipynb" => mask |= 1u64 << 0,
                        "swift" => mask |= 1u64 << 3,
                        "kt" | "kts" => mask |= 1u64 << 4,
                        "java" => mask |= 1u64 << 5,
                        "cs" | "csproj" | "sln" | "slnx" | "fsproj" | "razor" => mask |= 1u64 << 6,
                        "tsx" => mask |= (1u64 << 7) | (1u64 << 8),
                        "jsx" => mask |= 1u64 << 7,
                        "ts" => mask |= 1u64 << 8,
                        "mjs" | "cjs" => mask |= 1u64 << 9,
                        "html" | "css" | "scss" => mask |= 1u64 << 10,
                        "vue" => mask |= (1u64 << 10) | (1u64 << 34),
                        "svelte" => mask |= (1u64 << 10) | (1u64 << 33),
                        "rs" => mask |= 1u64 << 11,
                        "go" => mask |= 1u64 << 12,
                        "cpp" | "cxx" | "hpp" | "hxx" => mask |= 1u64 << 13,
                        "gd" | "tscn" | "tres" => mask |= 1u64 << 14,
                        "blend" => mask |= 1u64 << 15,
                        "unity" => mask |= 1u64 << 16,
                        "dart" => mask |= 1u64 << 17,
                        "rb" => mask |= 1u64 << 18,
                        "php" => mask |= 1u64 << 19,
                        "zig" => mask |= 1u64 << 21,
                        "metal" | "wgsl" | "glsl" | "hlsl" | "cu" | "cuh" => mask |= 1u64 << 23,
                        "tf" | "tfvars" => mask |= 1u64 << 24,
                        "sql" => mask |= 1u64 << 26,
                        "scala" => mask |= 1u64 << 27,
                        "clj" | "cljc" | "cljs" | "cljcs" => mask |= 1u64 << 28,
                        "hs" => mask |= 1u64 << 29,
                        "jl" => mask |= 1u64 << 30,
                        "sol" => mask |= 1u64 << 31,
                        "astro" => mask |= 1u64 << 32,
                        "nim" => mask |= 1u64 << 36,
                        _ => {}
                    }
                }

                if has_prev_two {
                    match ext_low {
                        "fs" => mask |= 1u64 << 6,
                        "cc" | "mm" => mask |= 1u64 << 13,
                        "ml" | "mli" => mask |= 1u64 << 37,
                        "lua" => {
                            let prev_ctx = dot_pos >= 7
                                && blob[dot_pos - 7..dot_pos].eq_ignore_ascii_case("context");
                            let prev_blk = dot_pos >= 6
                                && blob[dot_pos - 6..dot_pos].eq_ignore_ascii_case(".block");
                            if !prev_ctx && !prev_blk {
                                mask |= 1u64 << 22;
                            }
                        }
                        _ => {}
                    }
                    if matches!(raw_ext, "R" | "Rmd") {
                        mask |= 1u64 << 35;
                    }
                }

                if raw_ext == "exs" && is_prev_two_lower_id_chars(bytes, dot_pos) {
                    mask |= 1u64 << 20;
                }
            }
        }

        // 3. Special rules (4 tiny O(n) checks, only if not already matched!)
        if (mask & (1u64 << 6)) == 0 && blob.contains('.') && has_special_dotnet(blob) {
            mask |= 1u64 << 6;
        }
        if (mask & (1u64 << 7)) == 0 && has_special_react(blob) {
            mask |= 1u64 << 7;
        }
        if (mask & (1u64 << 12)) == 0 && has_special_go(blob) {
            mask |= 1u64 << 12;
        }
        if (mask & (1u64 << 20)) == 0 && blob.contains(".ex") && has_special_elixir_slash_ex(blob) {
            mask |= 1u64 << 20;
        }

        Self { mask }
    }
}

fn has_special_dotnet(blob: &str) -> bool {
    let bytes = blob.as_bytes();
    DOTNET_VERSION_RE.find_iter(blob).any(|m| {
        m.start() == 0
            || !(bytes[m.start() - 1].is_ascii_alphanumeric()
                || matches!(bytes[m.start() - 1], b'_' | b'.' | b'/' | b'-'))
    })
}

fn count_special_dotnet(blob: &str) -> usize {
    let bytes = blob.as_bytes();
    DOTNET_VERSION_RE
        .find_iter(blob)
        .filter(|m| {
            m.start() == 0
                || !(bytes[m.start() - 1].is_ascii_alphanumeric()
                    || matches!(bytes[m.start() - 1], b'_' | b'.' | b'/' | b'-'))
        })
        .take(2)
        .count()
}

fn is_react_match_valid(blob: &str, start: usize, end: usize) -> bool {
    // Negative lookbehind: (?<!\bcan\s)(?<!\bcould\s)(?<!\bshould\s)(?<!\bwould\s)(?<!\bcannot\s)(?<!\bpost,\s)(?<!\be\.g\.,\s)(?<!\be\.g\.\s)
    if start >= 4 {
        let before = &blob[..start];
        let b_bytes = before.as_bytes();
        if b_bytes.last().is_some_and(|b| b.is_ascii_whitespace()) {
            let trimmed_end = before.len() - 1;
            let pref = &before[..trimmed_end];
            const BLOCK_PREFS: &[(&str, bool)] = &[
                ("can", true),
                ("could", true),
                ("should", true),
                ("would", true),
                ("cannot", true),
                ("post,", true),
                ("e.g.,", true),
                ("e.g.", true),
            ];
            for &(word, need_wb) in BLOCK_PREFS {
                if pref.len() >= word.len()
                    && pref[pref.len() - word.len()..].eq_ignore_ascii_case(word)
                {
                    let wb_idx = pref.len() - word.len();
                    let wb_ok = !need_wb
                        || wb_idx == 0
                        || !(pref.as_bytes()[wb_idx - 1].is_ascii_alphanumeric()
                            || pref.as_bytes()[wb_idx - 1] == b'_');
                    if wb_ok {
                        return false;
                    }
                }
            }
        }
    }
    // Negative lookahead: (?![\s,]+(?:to|when|if|on|upon|with|well|badly|properly|gracefully|quickly|immediately|accordingly|differently|inspect|or\s+change)\b)
    !(end < blob.len() && REACT_AFTER_BLOCK_RE.is_match(&blob[end..]))
}

fn has_special_react(blob: &str) -> bool {
    REACT_BARE_WORD_RE
        .find_iter(blob)
        .any(|m| is_react_match_valid(blob, m.start(), m.end()))
}

fn count_special_react(blob: &str) -> usize {
    REACT_BARE_WORD_RE
        .find_iter(blob)
        .filter(|m| is_react_match_valid(blob, m.start(), m.end()))
        .take(2)
        .count()
}

fn is_go_cmd_valid(blob: &str, start: usize) -> bool {
    if start >= 3 {
        let prev = &blob[start - 3..start];
        if prev.eq_ignore_ascii_case("no-")
            || (prev[..2].eq_ignore_ascii_case("no") && prev.as_bytes()[2].is_ascii_whitespace())
        {
            return false;
        }
    }
    true
}

fn has_special_go(blob: &str) -> bool {
    GO_CMD_RE
        .find_iter(blob)
        .any(|m| is_go_cmd_valid(blob, m.start()))
}

fn count_special_go(blob: &str) -> usize {
    GO_CMD_RE
        .find_iter(blob)
        .filter(|m| is_go_cmd_valid(blob, m.start()))
        .take(2)
        .count()
}

fn has_special_elixir_slash_ex(blob: &str) -> bool {
    let bytes = blob.as_bytes();
    ELIXIR_SLASH_EX_RE
        .find_iter(blob)
        .any(|m| m.end() == bytes.len() || !is_ext_trail_blocked(bytes[m.end()]))
}

fn count_special_elixir_slash_ex(blob: &str) -> usize {
    let bytes = blob.as_bytes();
    ELIXIR_SLASH_EX_RE
        .find_iter(blob)
        .filter(|m| m.end() == bytes.len() || !is_ext_trail_blocked(bytes[m.end()]))
        .take(2)
        .count()
}

fn count_spec_ext_matches(ext_kind: ExtKind, blob: &str) -> usize {
    if matches!(ext_kind, ExtKind::None) || !blob.contains('.') {
        return 0;
    }
    let bytes = blob.as_bytes();
    let mut ext_buf = [0u8; 12];
    let mut cnt = 0usize;
    for caps in FULL_DOT_EXT_RE.captures_iter(blob) {
        let (Some(m0), Some(g1)) = (caps.get(0), caps.get(1)) else {
            continue;
        };
        let dot_pos = m0.start();
        let end_pos = m0.end();
        if dot_pos == 0 || (end_pos < bytes.len() && is_ext_trail_blocked(bytes[end_pos])) {
            continue;
        }
        let raw_ext = g1.as_str();
        let ext_low = ext_lower_stack(raw_ext, &mut ext_buf);
        let hit = match ext_kind {
            ExtKind::None => false,
            ExtKind::PathCi(exts) => {
                is_prev_path_char(bytes[dot_pos - 1]) && exts.contains(&ext_low)
            }
            ExtKind::TwoIdCi(exts) => {
                is_prev_two_id_chars(bytes, dot_pos) && exts.contains(&ext_low)
            }
            ExtKind::DotnetExt => {
                (is_prev_path_char(bytes[dot_pos - 1])
                    && matches!(
                        ext_low,
                        "cs" | "csproj" | "sln" | "slnx" | "fsproj" | "razor"
                    ))
                    || (is_prev_two_id_chars(bytes, dot_pos) && ext_low == "fs")
            }
            ExtKind::CppExt => {
                (is_prev_path_char(bytes[dot_pos - 1])
                    && matches!(ext_low, "cpp" | "cxx" | "hpp" | "hxx"))
                    || (is_prev_two_id_chars(bytes, dot_pos) && matches!(ext_low, "cc" | "mm"))
            }
            ExtKind::ElixirExs => raw_ext == "exs" && is_prev_two_lower_id_chars(bytes, dot_pos),
            ExtKind::LuaExt => {
                ext_low == "lua"
                    && is_prev_two_id_chars(bytes, dot_pos)
                    && !(dot_pos >= 7
                        && blob[dot_pos - 7..dot_pos].eq_ignore_ascii_case("context"))
                    && !(dot_pos >= 6 && blob[dot_pos - 6..dot_pos].eq_ignore_ascii_case(".block"))
            }
            ExtKind::RLangExt => {
                matches!(raw_ext, "R" | "Rmd") && is_prev_two_id_chars(bytes, dot_pos)
            }
        };
        if hit {
            cnt += 1;
            if cnt >= 2 {
                return 2;
            }
        }
    }
    cnt
}

fn has_at_least_two_matches(spec: &TechSpec, blob: &str) -> bool {
    let mut total = 0usize;
    if let Some(ref rx) = spec.kw_rx {
        total += rx.find_iter(blob).take(2).count();
        if total >= 2 {
            return true;
        }
    }
    total += count_spec_ext_matches(spec.ext_kind, blob);
    if total >= 2 {
        return true;
    }
    match spec.special {
        SpecialRule::None => {}
        SpecialRule::Dotnet => total += count_special_dotnet(blob),
        SpecialRule::React => total += count_special_react(blob),
        SpecialRule::Go => total += count_special_go(blob),
        SpecialRule::ElixirSlashEx => total += count_special_elixir_slash_ex(blob),
        SpecialRule::SwiftXcode => {
            if blob.contains('.') {
                let bytes = blob.as_bytes();
                for caps in FULL_DOT_EXT_RE.captures_iter(blob) {
                    let (Some(m0), Some(g1)) = (caps.get(0), caps.get(1)) else {
                        continue;
                    };
                    let dot_pos = m0.start();
                    let end_pos = m0.end();
                    let ext_low = g1.as_str().to_ascii_lowercase();
                    if matches!(ext_low.as_str(), "xcodeproj" | "xcworkspace")
                        && dot_pos > 0
                        && is_prev_path_char(bytes[dot_pos - 1])
                        && (end_pos == bytes.len() || !is_xcode_trail_blocked(bytes[end_pos]))
                    {
                        total += 1;
                        if total >= 2 {
                            return true;
                        }
                    }
                }
            }
        }
    }
    total >= 2
}

fn tech_family(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "python" | "mlx" | "pytorch" => "py",
        "swift" => "swift",
        "android-kotlin" | "java" | "scala" | "clojure" => "jvm",
        "dotnet" => "dotnet",
        "react" | "typescript" | "javascript" | "web-html-css" | "vue" | "svelte" | "astro" => "web",
        "rust" => "rust",
        "go" => "go",
        "cpp-c" | "shaders-gpu" => "cpp",
        "godot" | "blender-3d" => "gamedev",
        "unity" => "unity",
        "flutter-dart" => "dart",
        "ruby" => "ruby",
        "php" => "php",
        "elixir" => "elixir",
        "zig" => "zig",
        "lua" => "lua",
        "haskell" | "ocaml" => "fp",
        "r-lang" | "julia" => "sci",
        "solidity" => "web3",
        "nim" => "nim",
        _ => return None,
    })
}

fn direct_ext_tags(ext_low: &str) -> &'static [&'static str] {
    match ext_low {
        "py" | "pyi" | "ipynb" => &["python"],
        "swift" => &["swift"],
        "kt" | "kts" => &["android-kotlin"],
        "java" => &["java"],
        "cs" | "csproj" | "sln" | "slnx" | "fs" | "fsproj" | "razor" => &["dotnet"],
        "tsx" => &["react", "typescript"],
        "jsx" => &["react", "javascript"],
        "ts" | "mts" | "cts" => &["typescript"],
        "js" | "mjs" | "cjs" => &["javascript"],
        "html" | "htm" | "css" | "scss" => &["web-html-css"],
        "vue" => &["web-html-css", "vue"],
        "svelte" => &["web-html-css", "svelte"],
        "astro" => &["astro"],
        "rs" => &["rust"],
        "go" => &["go"],
        "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" | "hh" | "mm" => &["cpp-c"],
        "gd" | "tscn" | "tres" => &["godot"],
        "blend" => &["blender-3d"],
        "unity" => &["unity"],
        "dart" => &["flutter-dart"],
        "rb" => &["ruby"],
        "php" => &["php"],
        "ex" | "exs" => &["elixir"],
        "zig" => &["zig"],
        "lua" => &["lua"],
        "metal" | "wgsl" | "glsl" | "hlsl" | "cu" | "cuh" => &["shaders-gpu"],
        "tf" | "tfvars" => &["terraform-iac"],
        "sql" => &["sql-db"],
        "scala" => &["scala"],
        "clj" | "cljs" => &["clojure"],
        "hs" => &["haskell"],
        "jl" => &["julia"],
        "sol" => &["solidity"],
        "r" | "rmd" => &["r-lang"],
        "nim" => &["nim"],
        "ml" | "mli" => &["ocaml"],
        _ => &[],
    }
}

fn direct_basename_tags(base_low: &str) -> &'static [&'static str] {
    match base_low {
        "pyproject.toml" | "requirements.txt" | "pipfile" | "uv.lock" | "poetry.lock" => {
            &["python"]
        }
        "package.swift" => &["swift"],
        "build.gradle" | "build.gradle.kts" | "androidmanifest.xml" => &["android-kotlin"],
        "pom.xml" => &["java"],
        "directory.build.props" | "global.json" => &["dotnet"],
        "package.json" => &["javascript"],
        "tsconfig.json" => &["typescript"],
        "next.config.js" | "next.config.mjs" => &["react", "javascript"],
        "next.config.ts" => &["react", "typescript"],
        "cargo.toml" => &["rust"],
        "go.mod" | "go.sum" => &["go"],
        "cmakelists.txt" => &["cpp-c"],
        "project.godot" => &["godot"],
        "pubspec.yaml" => &["flutter-dart"],
        "gemfile" => &["ruby"],
        "composer.json" => &["php"],
        "mix.exs" => &["elixir"],
        "build.zig" => &["zig"],
        "dockerfile" | "docker-compose.yml" | "docker-compose.yaml" | "compose.yml"
        | "compose.yaml" => &["docker-devops"],
        _ => &[],
    }
}

fn fence_lang_tags(lang_low: &str) -> &'static [&'static str] {
    match lang_low {
        "python" | "py" | "python3" => &["python"],
        "swift" => &["swift"],
        "kotlin" | "kt" => &["android-kotlin"],
        "java" => &["java"],
        "csharp" | "cs" | "c#" | "fsharp" | "fs" | "razor" => &["dotnet"],
        "tsx" => &["react", "typescript"],
        "jsx" => &["react", "javascript"],
        "typescript" | "ts" => &["typescript"],
        "javascript" | "js" => &["javascript"],
        "html" | "css" | "scss" => &["web-html-css"],
        "vue" => &["web-html-css", "vue"],
        "svelte" => &["web-html-css", "svelte"],
        "rust" | "rs" => &["rust"],
        "go" | "golang" => &["go"],
        "cpp" | "c++" | "cxx" | "cc" | "hpp" | "h" | "c" | "objc" => &["cpp-c"],
        "gdscript" | "gd" => &["godot"],
        "dart" => &["flutter-dart"],
        "ruby" | "rb" => &["ruby"],
        "php" => &["php"],
        "elixir" | "ex" => &["elixir"],
        "zig" => &["zig"],
        "lua" => &["lua"],
        "wgsl" | "glsl" | "hlsl" | "metal" | "cuda" | "cu" | "triton" | "ptx" => &["shaders-gpu"],
        "hcl" | "terraform" | "tf" => &["terraform-iac"],
        "dockerfile" => &["docker-devops"],
        "sql" | "postgresql" | "pgsql" | "sqlite" => &["sql-db"],
        "scala" => &["scala"],
        "clojure" => &["clojure"],
        "haskell" => &["haskell"],
        "julia" => &["julia"],
        "solidity" => &["solidity"],
        "r" => &["r-lang"],
        "nim" => &["nim"],
        "ocaml" => &["ocaml"],
        _ => &[],
    }
}

fn is_file_tool(name: &str) -> bool {
    matches!(
        name,
        "read"
            | "read_file"
            | "view"
            | "view_file"
            | "cat"
            | "edit"
            | "edit_file"
            | "multiedit"
            | "str_replace"
            | "str_replace_editor"
            | "replace_string"
            | "write"
            | "write_file"
            | "create"
            | "create_file"
            | "notebookedit"
            | "apply_patch"
            | "patch"
    )
}

fn is_read_only_file_tool(name: &str) -> bool {
    matches!(name, "read" | "read_file" | "view" | "view_file" | "cat")
}

fn is_search_tool(name: &str) -> bool {
    matches!(
        name,
        "grep"
            | "rg"
            | "grep_search"
            | "ripgrep"
            | "search_files"
            | "glob"
            | "find_by_name"
            | "list_files"
            | "ls"
            | "list_dir"
    )
}

fn is_shell_tool(name: &str) -> bool {
    matches!(
        name,
        "bash"
            | "run_command"
            | "exec_command"
            | "exec"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "terminal"
    )
}

const PATH_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "filePath",
    "Path",
    "TargetFile",
    "AbsolutePath",
    "file",
    "filename",
    "notebook_path",
];

fn slice_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn clip_at_boundary(text: &str, limit: usize) -> String {
    if text.is_empty() {
        return String::new();
    }
    if text.len() <= limit {
        return text.to_string();
    }
    let mut half_byte = 0usize;
    let mut lim_byte = None;
    let half_target = limit / 2;
    for (ci, (bi, _)) in text.char_indices().enumerate() {
        if ci == half_target {
            half_byte = bi;
        }
        if ci == limit {
            lim_byte = Some(bi);
            break;
        }
    }
    let Some(lim_b) = lim_byte else {
        return text.to_string();
    };
    let sub = &text[half_byte..lim_b];
    if let Some(rel) = sub.rfind('\n') {
        return text[..half_byte + rel].to_string();
    }
    if let Some(rel) = sub.rfind(' ') {
        return text[..half_byte + rel].to_string();
    }
    text[..lim_b].to_string()
}

fn sanitize_tech_blob(blob: &str) -> String {
    if blob.is_empty() {
        return String::new();
    }
    let step1 = if blob.contains("http") || blob.contains("HTTP") {
        URL_STRIP_RE.replace_all(blob, " ").into_owned()
    } else {
        blob.to_string()
    };
    TECH_NOISE_STRIP_RE.replace_all(&step1, " ").into_owned()
}

fn is_scratch_or_system_path(p: &str) -> bool {
    let low = p.trim().replace('\\', "/").to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    if low.starts_with("/tmp/")
        || low.starts_with("/private/tmp/")
        || low.starts_with("/var/folders/")
        || low.starts_with("/opt/homebrew/")
        || low.starts_with("/usr/local/homebrew/")
        || low.starts_with("/applications/")
    {
        return true;
    }
    low.contains("/node_modules/")
        || low.contains("/.gitnexus/")
        || low.contains("homebrew-cask/")
        || low.contains("homebrew-core/")
}

fn tags_from_direct_file_path(raw_path: &str) -> (Vec<&'static str>, bool) {
    let p = raw_path
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .replace('\\', "/");
    if p.is_empty() || p.contains('*') || p.contains('?') || p.contains('{') {
        return (Vec::new(), false);
    }
    let is_scratch = is_scratch_or_system_path(&p);
    let base = p.rsplit('/').next().unwrap_or(&p);
    let base_low = base.to_ascii_lowercase();
    let mut out: Vec<&'static str> = Vec::new();
    out.extend_from_slice(direct_basename_tags(&base_low));
    if p.to_ascii_lowercase().contains(".github/workflows/") {
        out.push("docker-devops");
    }
    if let Some((_, ext)) = base.rsplit_once('.') {
        let ext_low = ext.to_ascii_lowercase();
        if ext_low == "r" {
            if ext == "R" && base.chars().count() >= 4 {
                out.push("r-lang");
            }
        } else {
            out.extend_from_slice(direct_ext_tags(&ext_low));
        }
    }
    (out, is_scratch)
}

fn strip_inline_python_helpers(cmd_text: &str) -> String {
    let mut cleaned = INLINE_PY_ONELINER_STRIP_RE
        .replace_all(cmd_text, " ")
        .into_owned();
    if cleaned.contains("<<") && cleaned.to_ascii_lowercase().contains("python") {
        let mut kept_lines: Vec<String> = Vec::new();
        let mut delim: Option<String> = None;
        for ln in cleaned.lines() {
            if let Some(ref d) = delim {
                if ln.trim() == d {
                    delim = None;
                }
                continue;
            }
            if let Some(caps) = INLINE_PY_HEREDOC_RE.captures(ln) {
                if let Some(m) = caps.get(1) {
                    delim = Some(m.as_str().to_string());
                    let prefix = INLINE_PY_SPLIT_RE.splitn(ln, 2).next().unwrap_or("");
                    if !prefix.trim().is_empty() {
                        kept_lines.push(prefix.to_string());
                    }
                    continue;
                }
            }
            kept_lines.push(ln.to_string());
        }
        cleaned = kept_lines.join("\n");
    }
    let step2 = INLINE_PY_HELPER_RE.replace_all(&cleaned, " ");
    TMP_PY_RE.replace_all(&step2, " ").into_owned()
}

#[inline]
fn tech_family_bit(tag: &str) -> u32 {
    match tech_family(tag) {
        Some("py") => 1 << 0,
        Some("swift") => 1 << 1,
        Some("jvm") => 1 << 2,
        Some("dotnet") => 1 << 3,
        Some("web") => 1 << 4,
        Some("rust") => 1 << 5,
        Some("go") => 1 << 6,
        Some("cpp") => 1 << 7,
        Some("gamedev") => 1 << 8,
        Some("unity") => 1 << 9,
        Some("dart") => 1 << 10,
        Some("ruby") => 1 << 11,
        Some("php") => 1 << 12,
        Some("elixir") => 1 << 13,
        Some("zig") => 1 << 14,
        Some("lua") => 1 << 15,
        Some("fp") => 1 << 16,
        Some("sci") => 1 << 17,
        Some("web3") => 1 << 18,
        Some("nim") => 1 << 19,
        _ => 0,
    }
}

fn filter_non_polyglot_chunks(
    chunks: &[String],
    candidate_specs: &[&TechSpec],
    max_families: u32,
) -> (String, BlobHits) {
    let mut kept: Vec<String> = Vec::with_capacity(chunks.len());
    let mut combined_mask = 0u64;
    for ch in chunks {
        let s = sanitize_tech_blob(ch);
        let hits = BlobHits::scan(&s);
        let mut fam_bits = 0u32;
        for spec in candidate_specs {
            if hits.has(spec.idx) {
                fam_bits |= tech_family_bit(spec.tag);
                if fam_bits.count_ones() >= max_families {
                    break;
                }
            }
        }
        if fam_bits.count_ones() < max_families {
            combined_mask |= hits.mask;
            kept.push(s);
        }
    }
    (kept.join("\n"), BlobHits { mask: combined_mask })
}

fn collect_failed_tool_call_ids(messages: &[Value]) -> HashSet<String> {
    let mut failed: HashSet<String> = HashSet::new();
    for m in messages {
        let Some(obj) = m.as_object() else {
            continue;
        };
        if obj.get("role").and_then(|v| v.as_str()) != Some("tool") {
            continue;
        }
        let cid = obj
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if cid.is_empty() {
            continue;
        }
        if obj.get("is_error").and_then(|v| v.as_bool()) == Some(true) {
            failed.insert(cid.to_string());
            continue;
        }
        if let Some(c) = obj.get("content").and_then(|v| v.as_str()) {
            let head = slice_chars(c, 360);
            if !head.is_empty() && TOOL_FILE_ERROR_RE.is_match(head) {
                failed.insert(cid.to_string());
            }
        }
    }
    failed
}

fn normalize_evidence_path(raw_path: &str) -> String {
    let mut p = raw_path
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .replace('\\', "/");
    while let Some(rest) = p.strip_prefix("/workspace/project/") {
        p = rest.to_string();
    }
    while let Some(rest) = p.strip_prefix("./") {
        p = rest.to_string();
    }
    p
}

pub fn detect_tech_tags(
    messages: &[Value],
    project: &str,
    title: &str,
    cwd: &str,
    topic: &str,
) -> Vec<String> {
    const THRESHOLD: f64 = 3.0;
    let mut base_scores: HashMap<&'static str, f64> = HashMap::new();
    let mut read_only_tag_hits: HashMap<&'static str, HashSet<String>> = HashMap::new();
    let mut has_any_file_mutation = false;
    let mut saw_inline_py = false;
    let mut saw_inline_node = false;

    let mut strong_chunks: Vec<String> = Vec::new();
    let mut strong_chars = 0usize;
    let mut edit_chunks: Vec<String> = Vec::new();
    let mut edit_chars = 0usize;
    let mut user_chunks: Vec<String> = Vec::new();
    let mut user_chars = 0usize;
    let mut asst_chunks: Vec<String> = Vec::new();
    let mut asst_chars = 0usize;
    let mut weak_chunks: Vec<String> = Vec::new();
    let mut weak_chars = 0usize;
    let mut tool_out_chunks: Vec<String> = Vec::new();
    let mut tool_out_chars = 0usize;

    let meta_parts: Vec<&str> = [project, title, cwd, topic]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    if !meta_parts.is_empty() {
        let meta_raw = meta_parts.join("\n");
        let mc = clip_at_boundary(&meta_raw, 2000);
        strong_chars += mc.chars().count();
        strong_chunks.push(mc);
        let proj_low = format!("{project} {cwd}").to_ascii_lowercase();
        if !proj_low.contains("flutter")
            && !proj_low.contains("react-native")
            && !proj_low.contains("godot")
        {
            if PROJ_IOS_RE.is_match(&proj_low) {
                *base_scores.entry("swift").or_insert(0.0) += 3.0;
            }
            if PROJ_ANDROID_RE.is_match(&proj_low) {
                *base_scores.entry("android-kotlin").or_insert(0.0) += 3.0;
            }
        }
    }

    let failed_tool_ids = collect_failed_tool_call_ids(messages);
    let n_msgs = messages.len();
    let in_prose = |idx: usize| -> bool {
        idx < n_msgs.min(120) || (n_msgs > 120 && idx >= n_msgs.saturating_sub(30).max(120))
    };
    let in_tc = |idx: usize| -> bool {
        n_msgs <= 400 || idx < 280 || idx >= n_msgs.saturating_sub(120)
    };

    for (idx, m) in messages.iter().enumerate() {
        let Some(obj) = m.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" {
            continue;
        }

        if in_tc(idx) {
            if let Some(tcs) = obj.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let Some(tc_obj) = tc.as_object() else {
                        continue;
                    };
                    let cid = tc_obj
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let call_failed = !cid.is_empty() && failed_tool_ids.contains(cid);
                    let fn_obj = tc_obj.get("function").and_then(|v| v.as_object());
                    let tname_low = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if tname_low.starts_with("mcp__blender") && !call_failed {
                        *base_scores.entry("blender-3d").or_insert(0.0) += 4.0;
                    }

                    let raw_args = fn_obj.and_then(|f| f.get("arguments"));
                    let (args_obj, args_head): (Option<&serde_json::Map<String, Value>>, String) =
                        match raw_args {
                            Some(Value::Object(map)) => {
                                let ser =
                                    crate::privacy::to_py_json_string(map).unwrap_or_default();
                                (Some(map), slice_chars(&ser, 2000).to_string())
                            }
                            Some(Value::String(s)) => (None, slice_chars(s, 2000).to_string()),
                            _ => (None, String::new()),
                        };

                    if is_file_tool(&tname_low) {
                        if call_failed && is_read_only_file_tool(&tname_low) {
                            continue;
                        }
                        let mut paths: Vec<String> = Vec::new();
                        if let Some(amap) = args_obj {
                            for pk in PATH_ARG_KEYS {
                                if let Some(pv) = amap.get(*pk).and_then(|v| v.as_str()) {
                                    if !pv.is_empty() {
                                        paths.push(pv.to_string());
                                    }
                                }
                            }
                        } else if !args_head.is_empty() {
                            for pm in FAST_JSON_PATH_RE.captures_iter(slice_chars(&args_head, 900))
                            {
                                if let Some(g) = pm.get(1) {
                                    paths.push(g.as_str().to_string());
                                }
                            }
                        }
                        if matches!(tname_low.as_str(), "apply_patch" | "patch")
                            && !args_head.is_empty()
                        {
                            let unesc = args_head.replace("\\n", "\n");
                            for pm in APPLY_PATCH_FILE_RE.captures_iter(&unesc) {
                                if let Some(g) = pm.get(1) {
                                    paths.push(g.as_str().to_string());
                                }
                            }
                        }
                        let is_read_only = is_read_only_file_tool(&tname_low);
                        for p_str in &paths {
                            let (p_tags, is_scratch) = tags_from_direct_file_path(p_str);
                            if p_tags.is_empty() {
                                continue;
                            }
                            if is_scratch {
                                for t in p_tags {
                                    *base_scores.entry(t).or_insert(0.0) += 0.75;
                                }
                            } else if is_read_only {
                                let norm_p = normalize_evidence_path(p_str).to_ascii_lowercase();
                                for t in p_tags {
                                    read_only_tag_hits
                                        .entry(t)
                                        .or_default()
                                        .insert(norm_p.clone());
                                }
                            } else {
                                has_any_file_mutation = true;
                                for t in p_tags {
                                    *base_scores.entry(t).or_insert(0.0) += 4.0;
                                }
                            }
                        }
                        if !is_read_only && !args_head.is_empty() && edit_chars < 20_000 {
                            let unesc = args_head.replace("\\n", "\n").replace("\\\"", "\"");
                            let bc = clip_at_boundary(&unesc, 1600);
                            edit_chars += bc.chars().count();
                            edit_chunks.push(bc);
                        }
                    } else if is_search_tool(&tname_low) && !args_head.is_empty() && !call_failed {
                        for pm in FAST_JSON_PATH_RE.captures_iter(slice_chars(&args_head, 700)) {
                            if let Some(g) = pm.get(1) {
                                let (p_tags, is_scratch) = tags_from_direct_file_path(g.as_str());
                                for t in p_tags {
                                    *base_scores.entry(t).or_insert(0.0) +=
                                        if is_scratch { 0.5 } else { 1.75 };
                                }
                            }
                        }
                        if weak_chars < 12_000 {
                            let sc = clip_at_boundary(&args_head, 700);
                            weak_chars += sc.chars().count();
                            weak_chunks.push(sc);
                        }
                    } else if is_shell_tool(&tname_low) && !args_head.is_empty() {
                        let unesc = args_head.replace("\\n", "\n").replace("\\\"", "\"");
                        if unesc.contains("*** Begin Patch") {
                            for pf in APPLY_PATCH_FILE_RE.captures_iter(&unesc) {
                                if let Some(g) = pf.get(1) {
                                    let (p_tags, is_scratch) =
                                        tags_from_direct_file_path(g.as_str());
                                    if !p_tags.is_empty() && !is_scratch {
                                        has_any_file_mutation = true;
                                    }
                                    for t in p_tags {
                                        *base_scores.entry(t).or_insert(0.0) +=
                                            if is_scratch { 0.75 } else { 4.0 };
                                    }
                                }
                            }
                        }
                        for wf in SHELL_REDIRECT_WRITE_RE.captures_iter(&unesc) {
                            if let Some(g) = wf.get(1) {
                                let (p_tags, is_scratch) = tags_from_direct_file_path(g.as_str());
                                if !p_tags.is_empty() && !is_scratch {
                                    has_any_file_mutation = true;
                                }
                                for t in p_tags {
                                    *base_scores.entry(t).or_insert(0.0) +=
                                        if is_scratch { 0.75 } else { 4.0 };
                                }
                            }
                        }

                        let mut cc = clip_at_boundary(&unesc, 1800);
                        let mut cc_low = cc.to_ascii_lowercase();
                        if cc_low.contains("2>/dev/null") || cc_low.contains("2> /dev/null") {
                            cc = SILENCED_FILE_PROBE_RE.replace_all(&cc, " ").into_owned();
                            cc_low = cc.to_ascii_lowercase();
                        }
                        if (cc_low.contains("python") || cc_low.contains("/tmp/"))
                            && (INLINE_PY_HELPER_RE.is_match(&cc) || TMP_PY_RE.is_match(&cc))
                        {
                            saw_inline_py = true;
                            cc = strip_inline_python_helpers(&cc);
                            cc_low = cc.to_ascii_lowercase();
                        }
                        if cc_low.contains("node ") && INLINE_NODE_HELPER_RE.is_match(&cc) {
                            saw_inline_node = true;
                            cc = INLINE_NODE_HELPER_RE.replace_all(&cc, " ").into_owned();
                            cc_low = cc.to_ascii_lowercase();
                        }
                        if (cc_low.contains("ruby ") || cc_low.contains("php "))
                            && INLINE_OTHER_HELPER_RE.is_match(&cc)
                        {
                            cc = INLINE_OTHER_HELPER_RE.replace_all(&cc, " ").into_owned();
                        }

                        let is_search_glob = (cc.contains("-g ")
                            || cc.contains("--")
                            || cc.contains("-name "))
                            && SEARCH_SHELL_CMD_RE.is_match(&cc);
                        let is_active_build = !is_search_glob && is_active_build_exec(&cc);
                        if is_active_build && strong_chars < 32_000 {
                            strong_chars += cc.chars().count();
                            strong_chunks.push(cc);
                        } else if weak_chars < 14_000 {
                            weak_chars += cc.chars().count();
                            weak_chunks.push(cc);
                        }
                    } else if !args_head.is_empty() && weak_chars < 12_000 {
                        let mut oc = clip_at_boundary(&args_head, 900);
                        let oc_low = oc.to_ascii_lowercase();
                        if !tname_low.contains("search")
                            && !tname_low.contains("web")
                            && (oc_low.contains("not ")
                                || oc_low.contains("don't")
                                || oc_low.contains("never ")
                                || oc_low.contains("avoid "))
                        {
                            oc = NEG_SCOPE_INSTRUCTION_RE.replace_all(&oc, " ").into_owned();
                        }
                        weak_chars += oc.chars().count();
                        weak_chunks.push(oc);
                    }
                }
            }
        }

        if !in_prose(idx) {
            continue;
        }
        let Some(c_raw) = obj.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        if c_raw.is_empty() {
            continue;
        }

        if role == "user" && user_chars < 24_000 {
            let mut uc = clip_at_boundary(c_raw, 2800);
            let uc_low = uc.to_ascii_lowercase();
            if uc_low.contains("not ")
                || uc_low.contains("don't")
                || uc_low.contains("never ")
                || uc_low.contains("avoid ")
            {
                uc = NEG_SCOPE_INSTRUCTION_RE.replace_all(&uc, " ").into_owned();
            }
            if uc.contains("```") {
                for fm in CODE_FENCE_LANG_RE.captures_iter(&uc) {
                    if let Some(g) = fm.get(1) {
                        for &ft in fence_lang_tags(&g.as_str().to_ascii_lowercase()) {
                            *base_scores.entry(ft).or_insert(0.0) += 3.5;
                        }
                    }
                }
            }
            user_chars += uc.chars().count();
            user_chunks.push(uc);
        } else if role == "assistant" && asst_chars < 22_000 {
            let ac = clip_at_boundary(c_raw, 2200);
            if ac.contains("```") {
                for fm in CODE_FENCE_LANG_RE.captures_iter(&ac) {
                    if let Some(g) = fm.get(1) {
                        for &ft in fence_lang_tags(&g.as_str().to_ascii_lowercase()) {
                            *base_scores.entry(ft).or_insert(0.0) += 3.5;
                        }
                    }
                }
            }
            asst_chars += ac.chars().count();
            asst_chunks.push(ac);
        } else if role == "tool" && tool_out_chars < 28_000 {
            let tc_txt = clip_at_boundary(c_raw, 2000);
            tool_out_chars += tc_txt.chars().count();
            tool_out_chunks.push(tc_txt);
        }
    }

    for (t, fpaths) in &read_only_tag_hits {
        if has_any_file_mutation {
            *base_scores.entry(t).or_insert(0.0) += (1.75 * fpaths.len() as f64).min(3.5);
        } else if !fpaths.is_empty() {
            *base_scores.entry(t).or_insert(0.0) += 3.25;
        }
    }

    if saw_inline_py {
        *base_scores.entry("python").or_insert(0.0) += 1.0;
    }
    if saw_inline_node {
        *base_scores.entry("javascript").or_insert(0.0) += 1.0;
    }

    let strong_blob = sanitize_tech_blob(&strong_chunks.join("\n"));
    let edit_blob = sanitize_tech_blob(&edit_chunks.join("\n"));
    let user_blob = sanitize_tech_blob(&user_chunks.join("\n"));
    let mut asst_blob = sanitize_tech_blob(&asst_chunks.join("\n"));
    let weak_blob = sanitize_tech_blob(&weak_chunks.join("\n"));
    let mut tool_out_blob = sanitize_tech_blob(&tool_out_chunks.join("\n"));

    let mut strong_hits = BlobHits::scan(&strong_blob);
    let mut edit_hits = BlobHits::scan(&edit_blob);
    let mut user_hits = BlobHits::scan(&user_blob);
    let mut asst_hits = BlobHits::scan(&asst_blob);
    let mut weak_hits = BlobHits::scan(&weak_blob);
    let mut tool_out_hits = BlobHits::scan(&tool_out_blob);

    let union_mask = strong_hits.mask
        | edit_hits.mask
        | user_hits.mask
        | asst_hits.mask
        | weak_hits.mask
        | tool_out_hits.mask;

    let cand_specs: Vec<&TechSpec> = ALL_TECH_SPECS
        .iter()
        .filter(|spec| {
            base_scores.get(spec.tag).copied().unwrap_or(0.0) >= THRESHOLD
                || (union_mask & (1u64 << spec.idx)) != 0
        })
        .collect();

    let mut cand_fam_bits = 0u32;
    for sp in &cand_specs {
        cand_fam_bits |= tech_family_bit(sp.tag);
    }
    let cand_fam_count = cand_fam_bits.count_ones();
    let any_below_thresh = cand_specs
        .iter()
        .any(|sp| base_scores.get(sp.tag).copied().unwrap_or(0.0) < THRESHOLD);

    if cand_fam_count >= 3 && any_below_thresh {
        let (_, wh) = filter_non_polyglot_chunks(&weak_chunks, &cand_specs, 3);
        weak_hits = wh;
    }
    if cand_fam_count >= 5 && any_below_thresh {
        let (_, sh) = filter_non_polyglot_chunks(&strong_chunks, &cand_specs, 5);
        let (_, eh) = filter_non_polyglot_chunks(&edit_chunks, &cand_specs, 5);
        let (_, uh) = filter_non_polyglot_chunks(&user_chunks, &cand_specs, 5);
        let (ab, ah) = filter_non_polyglot_chunks(&asst_chunks, &cand_specs, 5);
        let (tb, th) = filter_non_polyglot_chunks(&tool_out_chunks, &cand_specs, 5);
        asst_blob = ab;
        tool_out_blob = tb;
        strong_hits = sh;
        edit_hits = eh;
        user_hits = uh;
        asst_hits = ah;
        tool_out_hits = th;
    }

    let mut scores = base_scores;
    for spec in &cand_specs {
        let cur = scores.get(spec.tag).copied().unwrap_or(0.0);
        if cur >= THRESHOLD {
            continue;
        }
        if strong_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 3.5;
            continue;
        }
        if user_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 2.5;
        }
        if edit_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 2.25;
        }
        if asst_hits.has(spec.idx) {
            let add = if has_at_least_two_matches(spec, &asst_blob) {
                3.0
            } else {
                1.5
            };
            *scores.entry(spec.tag).or_insert(0.0) += add;
        }
        if weak_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 1.0;
        }
        if scores.get(spec.tag).copied().unwrap_or(0.0) < THRESHOLD && tool_out_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 1.25;
        }
    }

    // Tool-output file listing promotion (>=2 distinct non-scratch project source files)
    if !tool_out_blob.is_empty() {
        let need_file_promo: HashSet<&'static str> = cand_specs
            .iter()
            .filter_map(|sp| {
                let s = scores.get(sp.tag).copied().unwrap_or(0.0);
                if s > 0.0 && s < THRESHOLD {
                    Some(sp.tag)
                } else {
                    None
                }
            })
            .collect();
        if !need_file_promo.is_empty() {
            let mut tool_files: HashMap<&'static str, HashSet<String>> = HashMap::new();
            let blob_bytes = tool_out_blob.as_bytes();
            for caps in FULL_DOT_EXT_RE.captures_iter(&tool_out_blob) {
                let (Some(m0), Some(g1)) = (caps.get(0), caps.get(1)) else {
                    continue;
                };
                if m0.end() < blob_bytes.len() && is_ext_trail_blocked(blob_bytes[m0.end()]) {
                    continue;
                }
                let raw_ext = g1.as_str();
                let ext_low = raw_ext.to_ascii_lowercase();
                if ext_low == "r" && raw_ext != "R" {
                    continue;
                }
                let mapped = direct_ext_tags(&ext_low);
                if mapped.is_empty() || !mapped.iter().any(|mt| need_file_promo.contains(mt)) {
                    continue;
                }
                let dot_pos = m0.start();
                let mut start_pos = dot_pos;
                let mut steps = 0usize;
                for (ch_idx, ch) in tool_out_blob[..dot_pos].char_indices().rev() {
                    if steps >= 100 {
                        break;
                    }
                    if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '/' | '-') {
                        start_pos = ch_idx;
                        steps += 1;
                    } else {
                        break;
                    }
                }
                let stem_path = &tool_out_blob[start_pos..dot_pos];
                let base_stem = stem_path.rsplit('/').next().unwrap_or(stem_path);
                if base_stem.chars().count() < 2
                    || !base_stem
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_alphanumeric())
                {
                    continue;
                }
                let full_tok = &tool_out_blob[start_pos..m0.end().min(tool_out_blob.len())];
                if is_scratch_or_system_path(full_tok) {
                    continue;
                }
                let full_low = full_tok.to_ascii_lowercase();
                for &mt in mapped {
                    if need_file_promo.contains(mt) {
                        tool_files.entry(mt).or_default().insert(full_low.clone());
                    }
                }
            }
            for (mt, fset) in tool_files {
                if fset.len() >= 2 {
                    let e = scores.entry(mt).or_insert(0.0);
                    if *e < THRESHOLD {
                        *e = THRESHOLD;
                    }
                }
            }
        }
    }

    let mut ordered_known: Vec<String> = Vec::new();
    let mut known_set: HashSet<&'static str> = HashSet::new();
    let mut dyn_tags: Vec<String> = Vec::new();

    for spec in ALL_TECH_SPECS.iter() {
        if scores.get(spec.tag).copied().unwrap_or(0.0) >= THRESHOLD {
            if !spec.is_dynamic {
                ordered_known.push(spec.tag.to_string());
                known_set.insert(spec.tag);
            } else if !known_set.contains(spec.tag) {
                dyn_tags.push(spec.tag.to_string());
            }
        }
    }
    dyn_tags.sort();
    ordered_known.extend(dyn_tags);
    ordered_known
}

static DIFF_HEADER_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^(?:diff --git a/\S+ b/|(?:\+\+\+|---) [ab]/)([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,12})\b")
        .expect("diff header path re")
});

static CODE_BLOCK_BODY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)```[^\n]*\n(.*?)```").expect("code block body re"));

static EXTERNAL_CODE_IDIOMS: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    vec![
        (
            "rust",
            Regex::new(r"(?m)(?:^\s*(?:pub\s+)?fn\s+[a-z_][a-z0-9_]*\s*(?:<[^>]*>)?\s*\(|^\s*use\s+std::|^\s*#\[derive\(|^\s*impl(?:<[^>]*>)?\s+[A-Z])")
                .expect("ext rust idiom re"),
        ),
        (
            "python",
            Regex::new(r#"(?m)(?:^\s*(?:async\s+)?def\s+[a-z_][a-z0-9_]*\s*\(|^\s*if\s+__name__\s*==\s*['"]__main__['"]|^\s*from\s+[a-z_][a-z0-9_.]*\s+import\s+)"#)
                .expect("ext py idiom re"),
        ),
        (
            "cpp-c",
            Regex::new(r#"(?m)(?:^\s*#include\s*<[a-zA-Z0-9_./]+>|\bstd::(?:vector|string|unique_ptr|shared_ptr|map|unordered_map|cout|endl)\b|\bint\s+main\s*\()"#)
                .expect("ext cpp idiom re"),
        ),
        (
            "go",
            Regex::new(r"(?m)(?:^\s*package\s+[a-z][a-z0-9_]*\s*$|^\s*func\s+(?:\([^)]+\)\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\(|\bfmt\.(?:Print|Printf|Println|Sprintf|Errorf)\b)")
                .expect("ext go idiom re"),
        ),
        (
            "sql-db",
            Regex::new(r"(?i)\b(?:CREATE\s+TABLE|INSERT\s+INTO|ALTER\s+TABLE|SELECT\s+.{1,80}\s+FROM\s+[a-z_])")
                .expect("ext sql idiom re"),
        ),
        (
            "typescript",
            Regex::new(r"(?m)(?:^\s*(?:export\s+)?interface\s+[A-Z][A-Za-z0-9_]*\s*\{|:\s*(?:string|number|boolean)\s*[;,)=])")
                .expect("ext ts idiom re"),
        ),
    ]
});

/// Tech-stack detector tuned for single-shot and non-tool-call external datasets
/// (e.g., SFT/DPO/GRPO corpora like `OpenFrontier-10K`).
///
/// Unlike `detect_tech_tags` (which weights file-editing tool calls heavily and clips
/// assistant prose early), this strips `<think>...</think>` blocks so visible code
/// solutions, fenced code blocks, unified diffs, and CUDA/Triton GPU kernels are
/// scanned in full without false positives on generic prose.
pub fn detect_tech_tags_external(messages: &[Value], domain: &str, title: &str) -> Vec<String> {
    let has_tool_calls = messages.iter().any(|m| {
        m.get("tool_calls")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty())
    });
    if has_tool_calls {
        return detect_tech_tags(messages, "", title, "", domain);
    }

    const THRESHOLD: f64 = 3.0;
    let mut scores: HashMap<&'static str, f64> = HashMap::new();
    let mut user_chunks: Vec<String> = Vec::new();
    let mut asst_chunks: Vec<String> = Vec::new();
    let mut code_blocks: Vec<String> = Vec::new();
    let mut user_chars = 0usize;
    let mut asst_chars = 0usize;

    let scan_fences_and_diffs = |text: &str, scores: &mut HashMap<&'static str, f64>, code_blocks: &mut Vec<String>| {
        if text.contains("```") {
            for fm in CODE_FENCE_LANG_RE.captures_iter(text) {
                if let Some(g) = fm.get(1) {
                    for &ft in fence_lang_tags(&g.as_str().to_ascii_lowercase()) {
                        *scores.entry(ft).or_insert(0.0) += 3.5;
                    }
                }
            }
            for bm in CODE_BLOCK_BODY_RE.captures_iter(text) {
                if let Some(g) = bm.get(1) {
                    let body = g.as_str();
                    if body.len() >= 20 && code_blocks.len() < 24 {
                        code_blocks.push(clip_at_boundary(body, 6000));
                    }
                }
            }
        }
        if text.contains("diff --git") || text.contains("+++ b/") || text.contains("--- a/") {
            let mut seen_diff_paths: HashSet<String> = HashSet::new();
            for dm in DIFF_HEADER_PATH_RE.captures_iter(text) {
                if let Some(g) = dm.get(1) {
                    let p = g.as_str();
                    if seen_diff_paths.insert(p.to_ascii_lowercase()) {
                        let (p_tags, is_scratch) = tags_from_direct_file_path(p);
                        for t in p_tags {
                            *scores.entry(t).or_insert(0.0) += if is_scratch { 0.75 } else { 3.5 };
                        }
                    }
                }
            }
        }
    };

    if !title.trim().is_empty() {
        user_chunks.push(clip_at_boundary(title, 600));
    }

    for m in messages {
        let Some(obj) = m.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" {
            continue;
        }
        let Some(c_raw) = obj.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        if c_raw.is_empty() {
            continue;
        }
        if role == "user" && user_chars < 24_000 {
            let mut uc = clip_at_boundary(c_raw, 12_000);
            scan_fences_and_diffs(&uc, &mut scores, &mut code_blocks);
            let uc_low = uc.to_ascii_lowercase();
            if uc_low.contains("not ")
                || uc_low.contains("don't")
                || uc_low.contains("never ")
                || uc_low.contains("avoid ")
            {
                uc = NEG_SCOPE_INSTRUCTION_RE.replace_all(&uc, " ").into_owned();
            }
            user_chars += uc.chars().count();
            user_chunks.push(uc);
        } else if role == "assistant" && asst_chars < 48_000 {
            // Strip `<think>...</think>` so long CoT never pushes the actual solution past the clip limit
            let (_, visible) = crate::curation::split_inline_think(c_raw);
            let ac = clip_at_boundary(&visible, 28_000);
            scan_fences_and_diffs(&ac, &mut scores, &mut code_blocks);
            asst_chars += ac.chars().count();
            asst_chunks.push(ac);
        }
    }

    // Evaluate strong language idioms strictly inside fenced code blocks (>= 2 distinct idiom hits)
    if !code_blocks.is_empty() {
        let code_blob = code_blocks.join("\n\n");
        for (tag, rx) in EXTERNAL_CODE_IDIOMS.iter() {
            if scores.get(*tag).copied().unwrap_or(0.0) < THRESHOLD
                && rx.find_iter(&code_blob).take(2).count() >= 2
            {
                *scores.entry(*tag).or_insert(0.0) += 3.0;
            }
        }
    }

    let user_blob = sanitize_tech_blob(&user_chunks.join("\n"));
    let mut asst_blob = sanitize_tech_blob(&asst_chunks.join("\n"));
    let mut user_hits = BlobHits::scan(&user_blob);
    let mut asst_hits = BlobHits::scan(&asst_blob);
    let union_mask = user_hits.mask | asst_hits.mask;

    let cand_specs: Vec<&TechSpec> = ALL_TECH_SPECS
        .iter()
        .filter(|spec| {
            scores.get(spec.tag).copied().unwrap_or(0.0) >= THRESHOLD
                || (union_mask & (1u64 << spec.idx)) != 0
        })
        .collect();

    let mut cand_fam_bits = 0u32;
    for sp in &cand_specs {
        cand_fam_bits |= tech_family_bit(sp.tag);
    }
    if cand_fam_bits.count_ones() >= 5 {
        let (_, uh) = filter_non_polyglot_chunks(&user_chunks, &cand_specs, 5);
        let (ab, ah) = filter_non_polyglot_chunks(&asst_chunks, &cand_specs, 5);
        user_hits = uh;
        asst_blob = ab;
        asst_hits = ah;
    }

    for spec in &cand_specs {
        if scores.get(spec.tag).copied().unwrap_or(0.0) >= THRESHOLD {
            continue;
        }
        if user_hits.has(spec.idx) {
            *scores.entry(spec.tag).or_insert(0.0) += 2.5;
        }
        if asst_hits.has(spec.idx) {
            let add = if has_at_least_two_matches(spec, &asst_blob) {
                3.0
            } else {
                1.5
            };
            *scores.entry(spec.tag).or_insert(0.0) += add;
        }
    }

    let mut ordered_known: Vec<String> = Vec::new();
    let mut known_set: HashSet<&'static str> = HashSet::new();
    let mut dyn_tags: Vec<String> = Vec::new();

    for spec in ALL_TECH_SPECS.iter() {
        if scores.get(spec.tag).copied().unwrap_or(0.0) >= THRESHOLD {
            if !spec.is_dynamic {
                ordered_known.push(spec.tag.to_string());
                known_set.insert(spec.tag);
            } else if !known_set.contains(spec.tag) {
                dyn_tags.push(spec.tag.to_string());
            }
        }
    }
    dyn_tags.sort();
    ordered_known.extend(dyn_tags);
    ordered_known
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_detect_rust_and_ignore_inline_py_helper() {
        let msgs = vec![
            json!({
                "role": "user",
                "content": "Fix Cargo.toml and src/lib.rs in our Rust project"
            }),
            json!({
                "role": "assistant",
                "content": "Editing src/lib.rs now.",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "function": {"name": "Edit", "arguments": "{\"file_path\": \"src/lib.rs\"}"}
                    },
                    {
                        "id": "tc2",
                        "function": {"name": "Bash", "arguments": "{\"command\": \"python3 -c 'import json; print(1)' && cargo test\"}"}
                    }
                ]
            }),
        ];
        let tags = detect_tech_tags(&msgs, "my-crate", "Fix rust lib", "/workspace/project", "");
        assert!(tags.contains(&"rust".to_string()));
        assert!(!tags.contains(&"python".to_string()));
    }

    #[test]
    fn test_gpu_kernels_and_external_single_shot_detection() {
        // 1. Triton GPU kernel inside a Python fence after a long <think> block
        let long_think = format!("<think>\n{}\n</think>\n", "Analyzing memory coalescing. ".repeat(200));
        let triton_msgs = vec![
            json!({"role": "user", "content": "Write a fused Triton kernel for elementwise SiLU in PyTorch."}),
            json!({
                "role": "assistant",
                "content": format!(
                    "{long_think}```python\nimport torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef silu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n    pid = tl.program_id(0)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    x = tl.load(x_ptr + offs, mask=offs < n_elements)\n    tl.store(out_ptr + offs, x * tl.sigmoid(x), mask=offs < n_elements)\n```"
                )
            }),
        ];
        let triton_tags = detect_tech_tags_external(&triton_msgs, "kernel", "");
        assert!(triton_tags.contains(&"shaders-gpu".to_string()), "got {triton_tags:?}");
        assert!(triton_tags.contains(&"python".to_string()));
        assert!(triton_tags.contains(&"pytorch".to_string()));

        // 2. CUDA C++ load_inline kernel
        let cuda_msgs = vec![
            json!({"role": "user", "content": "Optimize this PyTorch operator with CUDA."}),
            json!({
                "role": "assistant",
                "content": "```python\nimport torch\nfrom torch.utils.cpp_extension import load_inline\nsrc = r'''\n__global__ void fused_kernel(float* x) {\n    __shared__ float smem[256];\n    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n    __syncthreads();\n}\n'''\nmod = load_inline(name='k', cpp_sources='', cuda_sources=src)\n```"
            }),
        ];
        let cuda_tags = detect_tech_tags_external(&cuda_msgs, "kernel", "");
        assert!(cuda_tags.contains(&"shaders-gpu".to_string()), "got {cuda_tags:?}");

        // 3. Single-shot unified diff after long <think> block
        let diff_msgs = vec![
            json!({"role": "user", "content": "Fix block indentation in the Caddyfile formatter."}),
            json!({
                "role": "assistant",
                "content": format!(
                    "{long_think}```diff\ndiff --git a/caddyconfig/caddyfile/formatter.go b/caddyconfig/caddyfile/formatter.go\n--- a/caddyconfig/caddyfile/formatter.go\n+++ b/caddyconfig/caddyfile/formatter.go\n@@ -10,1 +10,2 @@\n+func formatBlock() {{}}\n```"
                )
            }),
        ];
        let diff_tags = detect_tech_tags_external(&diff_msgs, "terminal_code", "");
        assert!(diff_tags.contains(&"go".to_string()), "got {diff_tags:?}");

        // 4. Pure math prose with no code MUST NOT produce false-positive tech tags
        let prose_msgs = vec![
            json!({"role": "user", "content": "Compute the integral of f(x) = x over the Cantor set."}),
            json!({"role": "assistant", "content": "<think>The Cantor set has Lebesgue measure zero.</think>Therefore the integral is $1/2$."}),
        ];
        let prose_tags = detect_tech_tags_external(&prose_msgs, "ml_math", "");
        assert!(prose_tags.is_empty(), "expected empty tags on pure math prose, got {prose_tags:?}");
    }
}
