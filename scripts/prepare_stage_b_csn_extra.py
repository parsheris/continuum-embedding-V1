#!/usr/bin/env python3
"""Build extra code/docstring pairs from the original CodeSearchNet corpus."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

REPO = "code-search-net/code_search_net"
LANGS = ["python", "java", "javascript", "go", "php", "ruby"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/stage_b/codesearchnet_extra.jsonl")
    p.add_argument("--max-pairs", type=int, default=3_000_000)
    args = p.parse_args()

    from datasets import load_dataset

    denied = make_filter()
    seen: set[tuple[str, str]] = set()
    written = 0
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as out:
        for lang in LANGS:
            if written >= args.max_pairs:
                break
            print(f"  csn_extra {lang}", flush=True)
            ds = load_dataset(REPO, lang, split="train", streaming=True)
            n = 0
            for row in ds:
                if written >= args.max_pairs:
                    break
                query = str(row.get("func_documentation_string") or "").strip()
                doc = str(row.get("func_code_string") or "").strip()
                if len(query) < 20 or len(doc) < 50:
                    continue
                doc = doc.replace(query, "").strip()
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
                            "query": query[:3000],
                            "doc": doc[:20_000],
                            "source": "codesearchnet_extra",
                            "lang": lang,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
                n += 1
            print(f"    wrote {n:,} (total {written:,})", flush=True)
    print(f"wrote {written:,} pairs -> {out_path}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
