#!/usr/bin/env python3
"""Tokenize Stage A corpora into packed-ready shards.

Usage:
  python scripts/prepare_stage_a.py --max-tokens 20_000_000   # smoke
  python scripts/prepare_stage_a.py                            # full target
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from continuum.data.prepare import DEFAULT_MIXTURE, prepare_holdout, prepare_shards


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--raw-dir", default="data/raw/tokenizer")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    p.add_argument("--holdout-path", default="data/raw/tokenizer/holdout.jsonl")
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--skip-holdout", action="store_true")
    args = p.parse_args()

    mixture = DEFAULT_MIXTURE
    out_dir = args.out_dir or "data/stage_a"
    cfg_path = Path(args.config)
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text())
        mixture = cfg.get("mlm", {}).get("mixture", mixture)
        out_dir = args.out_dir or cfg.get("mlm", {}).get("stage_a_dir", out_dir)

    prepare_shards(
        args.raw_dir,
        out_dir,
        mixture=mixture,
        tokenizer_path=args.tokenizer,
        holdout_path=None if args.skip_holdout else args.holdout_path,
        shard_tokens=args.shard_tokens,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        max_docs=args.max_docs,
        dedup=not args.no_dedup,
    )
    if not args.skip_holdout:
        prepare_holdout(
            args.holdout_path,
            Path(out_dir) / "holdout",
            tokenizer_path=args.tokenizer,
            shard_tokens=min(args.shard_tokens, 50_000_000),
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
