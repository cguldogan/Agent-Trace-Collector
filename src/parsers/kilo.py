"""Kilo Code (`~/.local/share/kilo/kilo.db`) SQLite parser.

Kilo Code is an OpenCode fork with the same schema, so this reuses the OpenCode reader and
stores sessions under their own `kilo:<ses_id>` namespace.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

from . import NormalizedSession, run_rust_parser_mode
from .opencode import _parse_opencode_db_py, get_opencode_signature

KILO_DB = "kilo.db"
AGENT = "kilo"


def get_kilo_signature(root_dir: str) -> Optional[Tuple[str, int, int]]:
    return get_opencode_signature(root_dir, db_filename=KILO_DB)


def parse_kilo_db(
    root_dir: str,
    *,
    known_sessions: Optional[Dict[str, Tuple[Optional[str], int]]] = None,
) -> List[NormalizedSession]:
    ks_json = (
        json.dumps({k: [v[0], int(v[1])] for k, v in known_sessions.items()})
        if known_sessions
        else None
    )
    return run_rust_parser_mode(
        AGENT,
        os.path.join(root_dir, KILO_DB),
        "parse_kilo_db_json",
        (root_dir,),
        {"known_sessions_json": ks_json},
        lambda: _parse_opencode_db_py(
            root_dir,
            db_filename=KILO_DB,
            agent=AGENT,
            known_sessions=known_sessions,
        ),
    )
