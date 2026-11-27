"""Compatibility re-export of the shared denylist helpers.

The canonical implementation lives in ``continuum/data/denylist.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import (  # noqa: F401
    DENY_DIR,
    REPO_ROOT,
    cves_in,
    holdout_hashes,
    load_cve_denylist,
    load_text_hash_file,
    load_text_hashes,
    make_filter,
    norm_text,
    text_hash,
)
