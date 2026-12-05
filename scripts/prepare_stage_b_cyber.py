#!/usr/bin/env python3
"""Build title/body contrastive pairs from staged secdata raw docs.

Reads the Stage A secdata chunks and emits {"query": title, "doc": body}.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

YAML_NAME = re.compile(r"^\s*name:\s*[\"']?(.+?)[\"']?\s*$", re.M)
HEADING = re.compile(r"^\s*#{1,3}\s+(.+?)\s*$", re.M)


def title_of(text: str) -> str:
    match = YAML_NAME.search(text)
    if match:
        return match.group(1).strip()
    match = HEADING.search(text)
    if match:
        return match.group(1).strip()
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:200]
    return ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--glob", default="data/raw/cache/secdata-raw-git/sources_manifest.json/raw_docs_chunk_*.jsonl")
    p.add_argument("--out", default="data/stage_b/security_docs_pairs.jsonl")
    p.add_argument("--max-pairs", type=int, default=4_000_000)
    args = p.parse_args()

    denied = make_filter()
    files = sorted(glob.glob(args.glob))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in files:
            for line in open(path, encoding="utf-8"):
                if written >= args.max_pairs:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(row.get("text") or "").strip()
                if len(text) < 100:
                    continue
                query = title_of(text)
                if len(query) < 10 or len(query) > 300:
                    continue
                doc = text.replace(query, "").strip()
                if len(doc) < 50:
                    continue
                if denied(query) or denied(doc):
                    continue
                key = (query[:500], doc[:500])
                if key in seen:
                    continue
                seen.add(key)
                out.write(
                    json.dumps(
                        {
                            "query": query,
                            "doc": doc[:20_000],
                            "source": "security_docs",
                            "origin": row.get("source") or "",
                            "repo": row.get("repo") or "",
                            "file": row.get("file") or "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
            print(f"{Path(path).name}: total={written:,}", flush=True)
    print(f"wrote {written:,} pairs -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
