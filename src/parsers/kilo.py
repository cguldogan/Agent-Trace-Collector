"""Kilo Code (`~/.local/share/kilo/kilo.db`) SQLite parser.

Kilo Code is an OpenCode fork with the same session/message/part schema (column order differs, which is
irrelevant because rows are read by name). The CLI and its v7+ VS Code / JetBrains extensions keep
everything in `kilo.db` under `$XDG_DATA_HOME/kilo`, i.e. `~/.local/share/kilo` on macOS and Linux and
`%USERPROFILE%\\.local\\share\\kilo` on Windows.

Sessions get their own `kilo:<ses_id>` namespace so they never collide with `opencode:<ses_id>` rows.
The OpenCode reader's SQLite authorizer keeps Kilo's `credential` (plaintext provider keys) and
`kilo_board*` tables unreadable.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from . import NormalizedSession
from .opencode import get_opencode_signature, parse_opencode_db

KILO_DB = "kilo.db"
AGENT = "kilo"


def get_kilo_signature(root_dir: str) -> Optional[Tuple[str, int, int]]:
    return get_opencode_signature(root_dir, db_filename=KILO_DB)


def parse_kilo_db(root_dir: str) -> List[NormalizedSession]:
    return parse_opencode_db(root_dir, db_filename=KILO_DB, agent=AGENT)
