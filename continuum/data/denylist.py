"""Shared contamination-denylist loaders.

Policy lives in ``data/raw/denylist/README.md``. Every training loader must call
``make_filter`` and drop matching rows.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DENY_DIR = REPO_ROOT / "data" / "raw" / "denylist"

_CVE_PAT = re.compile(r"CVE-\d{4}-\d{4,7}")


def load_cve_denylist() -> set[str]:
    path = DENY_DIR / "cve_denylist.txt"
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def load_text_hashes() -> set[str]:
    path = DENY_DIR / "eval_text_hashes.txt"
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def load_text_hash_file(path: str | Path) -> set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def text_hash(t: str) -> str:
    return hashlib.sha1(norm_text(t).encode("utf-8")).hexdigest()


def cves_in(text: str) -> set[str]:
    return set(_CVE_PAT.findall(text))


def holdout_hashes(holdout_path: str | Path) -> set[str]:
    """Hash every text in a held-out JSONL so it can be excluded from training."""
    import json

    path = Path(holdout_path)
    if not path.exists():
        return set()
    hashes: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get("text", "")
            except json.JSONDecodeError:
                continue
            if text:
                hashes.add(text_hash(text))
    return hashes


def make_filter(
    cve_deny: set[str] | None = None,
    hash_deny: set[str] | None = None,
):
    """Returns fn(text) -> True if the doc must be DROPPED from training."""
    cve_deny = load_cve_denylist() if cve_deny is None else cve_deny
    hash_deny = load_text_hashes() if hash_deny is None else hash_deny

    def denied(text: str) -> bool:
        if cve_deny and (cves_in(text) & cve_deny):
            return True
        if hash_deny and text_hash(text) in hash_deny:
            return True
        return False

    return denied
