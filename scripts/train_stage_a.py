#!/usr/bin/env python3
"""Stage A MLM training entrypoint.

Smoke run:
  python scripts/train_stage_a.py --stage-a-dir /tmp/stage_a_smoke \
    --output-dir /tmp/stage_a_ckpt --batch-size 2 --grad-accum 1 \
    --seq-lens 512 --total-tokens 1000000 --max-steps 2 --no-compile --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.training.stage_a import train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-config", default="configs/model.yaml")
    p.add_argument("--data-config", default="configs/data.yaml")
    p.add_argument("--stage-a-dir", default="data/stage_a")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--resume", nargs="?", const="auto", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-lens", type=int, nargs="+", default=None)
    p.add_argument("--total-tokens", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--precision", choices=["bf16", "fp32"], default=None)
    p.add_argument("--attn", choices=["auto", "sdpa", "flex"], default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--compile", dest="compile", action="store_true")
    group.add_argument("--no-compile", dest="compile", action="store_false")
    p.set_defaults(compile=None)
    args = p.parse_args()

    summary = train(
        model_config_path=args.model_config,
        data_config_path=args.data_config,
        stage_a_dir=args.stage_a_dir,
        output_dir=args.output_dir,
        resume=args.resume,
        device=args.device,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_lens=args.seq_lens,
        total_tokens=args.total_tokens,
        max_steps=args.max_steps,
        use_compile=args.compile,
        precision=args.precision,
        seed=args.seed,
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_every=args.log_every,
        attn_impl=args.attn,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
