#!/usr/bin/env python3
"""Stage B weak-contrastive training with in-batch InfoNCE.

Smoke:
  python scripts/train_stage_b.py --limit-pairs 2000 --batch-size 8 \
    --grad-accum 1 --max-steps 2 --no-compile --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from continuum.config import load_model_config
from continuum.model import ContinuumEmbedding
from continuum.tokenizer import EOS_ID, PAD_ID, load_tokenizer
from continuum.training.losses import infonce_loss


class PairDataset(Dataset):
    def __init__(self, paths: list[Path], limit: int | None = None):
        self.rows: list[tuple[str, str, str]] = []
        for path in paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    query = str(row.get("query") or "")
                    doc = str(row.get("doc") or "")
                    if len(query) < 10 or len(doc) < 10:
                        continue
                    self.rows.append((query, doc, str(row.get("source") or "unknown")))
                    if limit is not None and len(self.rows) >= limit:
                        break
            if limit is not None and len(self.rows) >= limit:
                break
        if not self.rows:
            raise ValueError(f"no pairs found in {paths}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[str, str, str]:
        return self.rows[idx]


class JsonlPairIterable(IterableDataset):
    """Stream JSONL pairs with an approximate shuffle buffer."""

    def __init__(
        self,
        paths: list[Path],
        *,
        buffer_size: int = 100_000,
        seed: int = 42,
        limit: int | None = None,
    ):
        self.paths = paths
        self.buffer_size = max(1, buffer_size)
        self.seed = seed
        self.limit = limit

    def __iter__(self):
        rng = random.Random(self.seed)
        handles = [open(path, encoding="utf-8") for path in self.paths]
        buffer: list[tuple[str, str, str]] = []
        emitted = 0
        try:
            active = list(range(len(handles)))
            while active:
                next_active = []
                for i in active:
                    line = handles[i].readline()
                    if not line:
                        handles[i].close()
                        continue
                    next_active.append(i)
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    query = str(row.get("query") or "")
                    doc = str(row.get("doc") or "")
                    if len(query) < 10 or len(doc) < 10:
                        continue
                    buffer.append(
                        (query, doc, str(row.get("source") or "unknown"))
                    )
                    while len(buffer) >= self.buffer_size:
                        idx = rng.randrange(len(buffer))
                        yield buffer[idx]
                        buffer[idx] = buffer[-1]
                        buffer.pop()
                        emitted += 1
                        if self.limit is not None and emitted >= self.limit:
                            return
                active = next_active
            rng.shuffle(buffer)
            for item in buffer:
                if self.limit is not None and emitted >= self.limit:
                    return
                yield item
                emitted += 1
        finally:
            for handle in handles:
                if not handle.closed:
                    handle.close()


def make_collate(tokenizer, max_query_length: int, max_doc_length: int):
    def encode(texts: list[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
        input_ids = torch.full(
            (len(texts), max_length), PAD_ID, dtype=torch.long
        )
        attention_mask = torch.zeros((len(texts), max_length), dtype=torch.long)
        for i, enc in enumerate(encodings):
            ids = enc.ids[: max(1, max_length - 1)] + [EOS_ID]
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :len(ids)] = 1
        return input_ids, attention_mask

    def collate(batch: list[tuple[str, str, str]]):
        queries = [row[0] for row in batch]
        docs = [row[1] for row in batch]
        q_ids, q_mask = encode(queries, max_query_length)
        d_ids, d_mask = encode(docs, max_doc_length)
        return q_ids, q_mask, d_ids, d_mask

    return collate


def lr_at(step: int, total_steps: int, peak: float, min_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": 0.01})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-8)


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer, step: int, epoch: int) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/stage_a/final.pt")
    p.add_argument("--resume", default=None)
    p.add_argument("--model-config", default="configs/model.yaml")
    p.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    p.add_argument("--pairs-dir", default="data/stage_b")
    p.add_argument("--output-dir", default="checkpoints/stage_b")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--max-query-length", type=int, default=256)
    p.add_argument("--max-doc-length", type=int, default=512)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", dest="compile", action="store_true")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.set_defaults(compile=False)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pair_paths = sorted(Path(args.pairs_dir).glob("*.jsonl"))
    if not pair_paths:
        raise FileNotFoundError(f"no Stage B JSONL pairs under {args.pairs_dir}")
    tokenizer = load_tokenizer(args.tokenizer)
    collate = make_collate(tokenizer, args.max_query_length, args.max_doc_length)
    if args.streaming:
        dataset = JsonlPairIterable(
            pair_paths,
            buffer_size=args.buffer_size,
            seed=args.seed,
            limit=args.limit_pairs,
        )
        dataset_len = args.limit_pairs
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=0,
            collate_fn=collate,
        )
    else:
        dataset = PairDataset(pair_paths, limit=args.limit_pairs)
        dataset_len = len(dataset)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            collate_fn=collate,
        )

    cfg = load_model_config(args.model_config)
    model = ContinuumEmbedding(cfg)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = state.get("model", state)
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device).train()
    optimizer = build_optimizer(model, args.lr)

    start_step = 0
    start_epoch = 0
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(
            {k.removeprefix("_orig_mod."): v for k, v in resume_state["model"].items()}
        )
        optimizer.load_state_dict(resume_state["optimizer"])
        start_step = int(resume_state.get("step", 0))
        start_epoch = int(resume_state.get("epoch", 0))
        print(f"resumed {args.resume}: step={start_step} epoch={start_epoch}")

    train_model = torch.compile(model, dynamic=False) if args.compile else model
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    if args.steps_per_epoch is not None:
        steps_per_epoch = args.steps_per_epoch
    elif dataset_len:
        steps_per_epoch = max(
            1, dataset_len // (args.batch_size * args.grad_accum)
        )
    else:
        steps_per_epoch = 0
    total_steps = args.max_steps or (steps_per_epoch * args.epochs)
    if total_steps <= 0:
        raise ValueError(
            "streaming mode requires --max-steps or --steps-per-epoch"
        )
    pairs_desc = f"{dataset_len:,}" if dataset_len else "streaming"
    print(
        f"Stage B: pairs={pairs_desc} sources={len(pair_paths)} "
        f"batch={args.batch_size}x{args.grad_accum} steps={total_steps:,} "
        f"device={device} compile={args.compile} streaming={args.streaming}"
    )

    step = start_step
    t0 = time.time()
    last_log = t0
    last_loss = float("nan")
    stop = False
    for epoch in range(start_epoch, args.epochs):
        for micro, batch in enumerate(loader, start=1):
            lr = lr_at(step, total_steps, args.lr, args.min_lr, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            q_ids, q_mask, d_ids, d_mask = (t.to(device) for t in batch)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                q_emb = train_model(q_ids, q_mask)
                d_emb = train_model(d_ids, d_mask)
                loss = infonce_loss(q_emb, d_emb, temperature=args.temperature)
            (loss / args.grad_accum).backward()
            last_loss = float(loss.detach())

            if micro % args.grad_accum != 0:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if args.log_every > 0 and step % args.log_every == 0:
                now = time.time()
                elapsed = max(now - last_log, 1e-9)
                pairs_per_s = args.batch_size * args.grad_accum * args.log_every / elapsed
                print(
                    f"step {step:6d} | loss {last_loss:.4f} | lr {lr:.2e} | "
                    f"{pairs_per_s:.0f} pairs/s"
                )
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "type": "train",
                                "step": step,
                                "epoch": epoch,
                                "loss": last_loss,
                                "lr": lr,
                                "pairs_per_second": pairs_per_s,
                                "elapsed_sec": round(now - t0, 2),
                            }
                        )
                        + "\n"
                    )
                last_log = now

            if args.save_every > 0 and step % args.save_every == 0:
                save_checkpoint(out_dir / "latest.pt", model, optimizer, step, epoch)
                save_checkpoint(out_dir / f"step_{step:07d}.pt", model, optimizer, step, epoch)
                print(f"  saved step {step}")
            if args.max_steps is not None and step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    save_checkpoint(out_dir / "latest.pt", model, optimizer, step, epoch)
    save_checkpoint(out_dir / "final.pt", model, optimizer, step, epoch)
    print(f"done: step={step} loss={last_loss:.4f} -> {out_dir/'final.pt'}")


if __name__ == "__main__":
    main()
