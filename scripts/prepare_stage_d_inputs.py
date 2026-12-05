#!/usr/bin/env python3
"""Sample Stage B pairs into a source-balanced Stage D input file."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

INSTRUCTIONS = {
    "codesearchnet_docstrings": (
        "Given a code description or docstring, retrieve the matching function."
    ),
    "codesearchnet_extra": (
        "Given a code description or docstring, retrieve the matching function."
    ),
    "stack_v3_docstrings": (
        "Given a code description or comment, retrieve the matching code."
    ),
    "the_stack_commit_pairs": (
        "Given a commit message, retrieve the code changed by the commit."
    ),
    "stackoverflow_qa": (
        "Given a technical question, retrieve the relevant answer."
    ),
    "stackoverflow_full": (
        "Given a technical question, retrieve the relevant answer."
    ),
    "stackoverflow_full_extra": (
        "Given a technical question, retrieve the relevant answer."
    ),
    "stackexchange_all": (
        "Given a technical question, retrieve the relevant answer."
    ),
    "cve_patch_pairs": (
        "Given a vulnerability or security query, retrieve the relevant advisory "
        "or exploit."
    ),
    "security_docs_pairs": (
        "Given a security query, retrieve the relevant security documentation."
    ),
    "finewiki_title_body": (
        "Given a title, retrieve the matching encyclopedia passage."
    ),
    "fineweb_title_body": (
        "Given a title, retrieve the matching web passage."
    ),
}
DEFAULT_INSTRUCTION = "Given a query, retrieve the relevant passage."
MAX_SCAN_PER_FILE = 0


def reservoir_sample(path: Path, k: int, rng: random.Random) -> list[str]:
    reservoir: list[str] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if MAX_SCAN_PER_FILE and i >= MAX_SCAN_PER_FILE:
                break
            if len(reservoir) < k:
                reservoir.append(line)
            else:
                j = rng.randint(0, i)
                if j < k:
                    reservoir[j] = line
    return reservoir


def split_for(key: str) -> str:
    bucket = hashlib.blake2b(key.encode(), digest_size=1).digest()[0] % 100
    if bucket == 0:
        return "val"
    if bucket == 1:
        return "test"
    return "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-dir", default="data/stage_b")
    parser.add_argument("--out", default="data/stage_d/inputs.jsonl")
    parser.add_argument("--target", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-query", type=int, default=10)
    parser.add_argument("--min-doc", type=int, default=50)
    parser.add_argument("--max-scan-per-file", type=int, default=0)
    args = parser.parse_args()

    global MAX_SCAN_PER_FILE
    MAX_SCAN_PER_FILE = args.max_scan_per_file
    files = sorted(Path(args.pairs_dir).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {args.pairs_dir}")

    rng = random.Random(args.seed)
    denied = make_filter()
    base, extra = divmod(args.target, len(files))
    seen: set[bytes] = set()
    sources: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for index, path in enumerate(files):
            k = base + (1 if index < extra else 0)
            print(f"sampling {path.name}: k={k:,}", flush=True)
            for line in reservoir_sample(path, k, rng):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                query = str(row.get("query") or "").strip()
                doc = str(row.get("doc") or "").strip()
                if len(query) < args.min_query or len(doc) < args.min_doc:
                    continue
                if denied(query) or denied(doc):
                    continue
                digest = hashlib.blake2b(
                    (query[:500] + "\x00" + doc[:500]).encode(),
                    digest_size=16,
                ).digest()
                if digest in seen:
                    continue
                seen.add(digest)

                row_id = f"d{written:08d}"
                source = str(row.get("source") or path.stem)
                instruction = (
                    INSTRUCTIONS.get(path.stem)
                    or INSTRUCTIONS.get(source)
                    or DEFAULT_INSTRUCTION
                )
                out.write(
                    json.dumps(
                        {
                            "id": row_id,
                            "query": query,
                            "positive": doc,
                            "source": source,
                            "instruction": instruction,
                            "split": split_for(row_id),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
                sources[source] += 1
                splits[split_for(row_id)] += 1

    manifest = {
        "rows": written,
        "target": args.target,
        "seed": args.seed,
        "pairs_dir": str(Path(args.pairs_dir).resolve()),
        "sources": dict(sources),
        "splits": dict(splits),
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
