#!/usr/bin/env python3
"""Embed Stage D text with Qwen3-Embedding and write float16 shards."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def iter_rows(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def batches(rows, batch_size: int):
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--shard-size", type=int, default=100_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--is-query", action="store_true")
    parser.add_argument("--instruction-field", default="instruction")
    parser.add_argument("--default-instruction", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        padding_side="left",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=DTYPES[args.dtype],
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    dimension = int(getattr(model.config, "hidden_size", 0)) or None

    def text_for(row) -> str:
        text = str(row[args.field])
        if not args.is_query:
            return text
        instruction = (
            args.default_instruction
            or str(row.get(args.instruction_field) or "").strip()
            or "Given a query, retrieve the relevant passage."
        )
        return f"Instruct: {instruction}\nQuery: {text}"

    shard_embs: list[np.ndarray] = []
    shard_ids: list[str] = []
    shard_index = 0
    total = 0
    started = time.time()

    def flush_shard() -> None:
        nonlocal shard_index, shard_embs, shard_ids
        if not shard_embs:
            return
        arr = np.concatenate(shard_embs, axis=0).astype(np.float16)
        np.save(out_dir / f"{args.field}_{shard_index:05d}.npy", arr)
        with open(
            out_dir / f"{args.field}_ids_{shard_index:05d}.jsonl",
            "w",
            encoding="utf-8",
        ) as f:
            for row_id in shard_ids:
                f.write(json.dumps({"id": row_id}, ensure_ascii=False) + "\n")
        print(
            f"wrote shard {shard_index:05d}: rows={arr.shape[0]:,} "
            f"dim={arr.shape[1]}",
            flush=True,
        )
        shard_embs = []
        shard_ids = []
        shard_index += 1

    rows = iter_rows(args.input)
    if args.limit is not None:
        rows = (row for i, row in enumerate(rows) if i < args.limit)

    for batch in batches(rows, args.batch_size):
        texts = [text_for(row) for row in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state
            emb = hidden[:, -1]
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        shard_embs.append(emb.cpu().numpy().astype(np.float16))
        shard_ids.extend(str(row.get("id", total + i)) for i, row in enumerate(batch))
        total += len(batch)
        if sum(x.shape[0] for x in shard_embs) >= args.shard_size:
            flush_shard()
        if total % (args.batch_size * 20) == 0:
            rate = total / max(time.time() - started, 1e-9)
            print(f"embedded {total:,} texts ({rate:.1f}/s)", flush=True)

    flush_shard()
    manifest = {
        "model": args.model,
        "revision": args.revision,
        "field": args.field,
        "rows": total,
        "dim": dimension,
        "dtype": "float16",
        "max_length": args.max_length,
        "is_query": args.is_query,
        "shards": shard_index,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
