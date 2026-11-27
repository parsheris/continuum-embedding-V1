#!/usr/bin/env python3
"""Measure training throughput and memory for continuum-embedding-V1.

This is a forward+backward(+AdamW) benchmark for the Stage A MLM objective on
packed sequences (attention_mask=None), so local layers use FlexAttention when
available. Run on the DGX Spark with:

    python scripts/benchmark_model.py --compile --seq-lens 512 1024 2048 4096
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch import nn
from torch.amp import autocast

from continuum import ContinuumEmbedding, load_model_config
from continuum.model.attention import prewarm_attention_masks


class MLMWrapper(nn.Module):
    def __init__(self, model: ContinuumEmbedding):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.forward_mlm(input_ids)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/model.yaml")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--attn", choices=["auto", "sdpa", "flex"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--no-optimizer", action="store_true")
    p.add_argument("--out", default="data/benchmark_model.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable", file=sys.stderr)
        return 1
    device = torch.device(args.device)

    cfg = load_model_config(args.config)
    cfg.local_attn_impl = args.attn
    torch.manual_seed(42)
    model = ContinuumEmbedding(cfg).to(device)
    model.train()
    n_params = model.num_parameters()
    print(f"model={cfg.name} params={n_params/1e6:.2f}M device={device} dtype={args.precision}")
    print(f"local_attn_impl={cfg.local_attn_impl} compile={args.compile}")

    if args.attn in {"auto", "flex"}:
        prewarm_attention_masks(args.seq_lens, cfg.local_window_size, device)

    module: nn.Module = model
    if args.compile:
        module = torch.compile(MLMWrapper(model), mode=args.compile_mode)
    else:
        module = MLMWrapper(model)

    optimizer = None
    if not args.no_optimizer:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))

    use_bf16 = args.precision == "bf16"
    results = {}
    for seq_len in args.seq_lens:
        input_ids = torch.randint(0, cfg.vocab_size, (args.batch_size, seq_len), device=device)

        def step() -> torch.Tensor:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = module(input_ids)
                loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), input_ids.view(-1))
            loss.backward()
            if optimizer is not None:
                optimizer.step()
            return loss.detach()

        for _ in range(args.warmup):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        tokens = args.batch_size * seq_len * args.steps
        tok_per_s = tokens / elapsed
        peak_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
        )
        results[str(seq_len)] = {
            "batch_size": args.batch_size,
            "steps": args.steps,
            "seconds": elapsed,
            "tokens_per_second": tok_per_s,
            "peak_memory_gb": peak_gb,
        }
        print(
            f"seq_len={seq_len:5d} bs={args.batch_size:3d} "
            f"{tok_per_s/1e3:8.1f}k tok/s peak={peak_gb:5.2f}GB"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": str(args.config),
        "params": n_params,
        "precision": args.precision,
        "attn": args.attn,
        "compile": args.compile,
        "results": results,
    }, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
