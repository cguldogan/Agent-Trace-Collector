"""Optional PyO3 Rust bridge loader & feature-flag controller (`off` | `shadow` | `on`).

Gracefully degrades to pure Python whenever `src/_atc_rust.so` is not compiled
or a module flag is set to `off` (the default for zero-risk rollout).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

log = logging.getLogger("agent-trace-rust-bridge")

try:
    from . import _atc_rust as _NATIVE_MOD  # type: ignore[attr-defined]
except Exception:
    _NATIVE_MOD = None

VALID_MODES = ("off", "shadow", "on")


def rust_available() -> bool:
    return _NATIVE_MOD is not None


def get_native_module() -> Any:
    return _NATIVE_MOD


def get_rust_mode(env_var: str) -> str:
    """Return `'off'`, `'shadow'`, or `'on'` for the given module env var
    (falling back to `ATC_RUST_MODE`, default `'off'`)."""
    if _NATIVE_MOD is None:
        return "off"
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        raw = os.environ.get("ATC_RUST_MODE", "off")
    mode = raw.strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return "on"
    if mode == "shadow":
        return "shadow"
    return "off"


def rust_status() -> dict[str, Any]:
    ver: Optional[str] = None
    if _NATIVE_MOD is not None:
        try:
            ver = str(_NATIVE_MOD.rust_core_version())
        except Exception:
            ver = "unknown"
    return {
        "available": _NATIVE_MOD is not None,
        "version": ver,
        "modes": {
            "privacy": get_rust_mode("ATC_RUST_PRIVACY"),
            "tech_tags": get_rust_mode("ATC_RUST_TECH_TAGS"),
            "pricing": get_rust_mode("ATC_RUST_PRICING"),
            "media": get_rust_mode("ATC_RUST_MEDIA"),
            "parsers": get_rust_mode("ATC_RUST_PARSERS"),
            "curation": get_rust_mode("ATC_RUST_CURATION"),
        },
    }
