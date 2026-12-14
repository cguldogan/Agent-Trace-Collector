"""Kilo Code (`~/.local/share/kilo/kilo.db`) SQLite parser.

Kilo Code is an OpenCode fork with the same schema, so this reuses the OpenCode reader and
stores sessions under their own `kilo:<ses_id>` namespace.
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
