#!/usr/bin/env python3
"""Filter and stage secdata-raw for Stage A.

Examples:
  python scripts/prepare_secdata.py --max-docs 5000
  python scripts/prepare_secdata.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.secdata import stage_secdata


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--chunk-dir",
        default="data/raw/cache/secdata-raw-git/sources_manifest.json",
    )
    p.add_argument("--out-root", default="data/raw/tokenizer")
    p.add_argument("--max-github-chars", type=int, default=5_000_000_000)
    p.add_argument("--github-sample-rate", type=float, default=0.65)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--max-chars", type=int, default=20_000)
    p.add_argument("--holdout-path", default="data/raw/tokenizer/holdout.jsonl")
    p.add_argument("--manifest", default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--log-every", type=int, default=100_000)
    args = p.parse_args()

    manifest = stage_secdata(
        args.chunk_dir,
        args.out_root,
        max_github_chars=args.max_github_chars,
        github_sample_rate=args.github_sample_rate,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        holdout_path=args.holdout_path,
        manifest_path=args.manifest,
        max_docs=args.max_docs,
        log_every=args.log_every,
    )
    print(json.dumps(manifest["categories"], indent=2))


if __name__ == "__main__":
    main()
