#!/usr/bin/env python3
"""Tokenizer compression benchmark on the held-out set (docs never seen in training).

Compares continuum v1/v2/v3 against external tokenizers on bytes/token
(higher = better compression). Sources: data/raw/tokenizer/holdout.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def load_holdout(path: Path, cap_per_source: int = 300) -> dict[str, list[str]]:
    by_src: dict[str, list[str]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            src = d["source"]
            if len(by_src[src]) < cap_per_source:
                by_src[src].append(d["text"])
            # early exit when all known sources capped
            if all(len(v) >= cap_per_source for v in by_src.values()) and len(by_src) >= 5:
                # can't know total sources upfront; just keep reading a bit
                pass
    return dict(by_src)


def bench_encode(encode_fn, docs: list[str]) -> tuple[int, int, float]:
    """Return (n_tokens, n_bytes, seconds). encode_fn: str -> list[str] tokens."""
    ntok = 0
    nbytes = 0
    t0 = time.time()
    for text in docs:
        nbytes += len(text.encode("utf-8"))
        ntok += len(encode_fn(text))
    return ntok, nbytes, time.time() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", default="data/raw/tokenizer/holdout.jsonl")
    p.add_argument("--cap-per-source", type=int, default=300)
    p.add_argument("--out", default="data/tokenizer/benchmark_results.json")
    p.add_argument("--external", action="store_true", help="also run external tokenizers")
    args = p.parse_args()

    holdout = load_holdout(Path(args.holdout), args.cap_per_source)
    total_docs = sum(len(v) for v in holdout.values())
    print(f"Held-out docs: {total_docs:,} across sources {sorted(holdout)}")
    for src, docs in sorted(holdout.items()):
        nchars = sum(len(d) for d in docs)
        nbytes = sum(len(d.encode()) for d in docs)
        print(f"  {src:16s}: {len(docs):4d} docs | {nbytes/1e6:6.2f} MB")

    results: dict[str, dict] = {}

    # ---- local tokenizers (huggingface tokenizers lib, no transformers) ----
    from tokenizers import Tokenizer
    local_specs = [
        ("continuum-v1", "data/tokenizer/archive_v1/continuum_tokenizer.v1.json"),
        ("continuum-v2", "data/tokenizer/archive_v2/tokenizer.json"),
        ("continuum-v3", "data/tokenizer/tokenizer.json"),
    ]
    for name, path in local_specs:
        t = Tokenizer.from_file(path)
        enc = lambda s: t.encode(s, add_special_tokens=False).tokens
        per_src = {}
        tot_tok = tot_bytes = 0
        for src, docs in sorted(holdout.items()):
            ntok, nbytes, dt = bench_encode(enc, docs)
            per_src[src] = dict(tokens=ntok, bytes=nbytes, bytes_per_token=nbytes/ntok,
                                tok_per_byte=ntok/nbytes, docs=len(docs), sec=dt)
            tot_tok += ntok
            tot_bytes += nbytes
            print(f"  {name:14s} {src:16s}: {nbytes/ntok:6.3f} bytes/tok "
                  f"({ntok/nbytes:.4f} tok/b) | {dt:.1f}s")
        results[name] = dict(
            vocab=t.get_vocab_size(), tokens=tot_tok, bytes=tot_bytes,
            bytes_per_token=tot_bytes/tot_tok, tok_per_byte=tot_tok/tot_bytes,
            per_source=per_src,
        )
        print(f"  {name:14s} {'OVERALL':16s}: {tot_bytes/tot_tok:6.3f} bytes/tok "
              f"({tot_tok/tot_bytes:.4f} tok/b)")

    # ---- external tokenizers (transformers AutoTokenizer) ----
    if args.external:
        from transformers import AutoTokenizer
        external_specs = [
            ("ModernBERT-base", "answerdotai/ModernBERT-base"),
            ("StarCoder2-15b", "bigcode/starcoder2-15b"),
            ("Qwen2.5-Coder-7B", "Qwen/Qwen2.5-Coder-7B-Instruct"),
            ("CodeLlama-7B", "codellama/CodeLlama-7b-hf"),
        ]
        for name, repo in external_specs:
            try:
                print(f"\n  loading {name} ({repo}) ...")
                t = AutoTokenizer.from_pretrained(repo)
                V = t.vocab_size if hasattr(t, "vocab_size") else len(t.get_vocab())
                enc = lambda s: t.encode(s, add_special_tokens=False)
                per_src = {}
                tot_tok = tot_bytes = 0
                for src, docs in sorted(holdout.items()):
                    ntok, nbytes, dt = bench_encode(enc, docs)
                    per_src[src] = dict(tokens=ntok, bytes=nbytes, bytes_per_token=nbytes/ntok,
                                        tok_per_byte=ntok/nbytes, docs=len(docs), sec=dt)
                    tot_tok += ntok
                    tot_bytes += nbytes
                    print(f"  {name:14s} {src:16s}: {nbytes/ntok:6.3f} bytes/tok "
                          f"({ntok/nbytes:.4f} tok/b) | {dt:.1f}s")
                results[name] = dict(
                    vocab=V, repo=repo, tokens=tot_tok, bytes=tot_bytes,
                    bytes_per_token=tot_bytes/tot_tok, tok_per_byte=tot_tok/tot_bytes,
                    per_source=per_src,
                )
                print(f"  {name:14s} {'OVERALL':16s}: {tot_bytes/tot_tok:6.3f} bytes/tok "
                      f"({tot_tok/tot_bytes:.4f} tok/b) vocab={V}")
            except Exception as ex:
                print(f"  [ERROR] {name}: {ex}")

    # ---- summary table ----
    print("\n" + "=" * 78)
    print(f"{'tokenizer':20s} {'vocab':>7s} {'bytes/tok':>10s} {'tok/byte':>9s} "
          f"{'vs v3':>8s}")
    print("-" * 78)
    v3bpt = results.get("continuum-v3", {}).get("bytes_per_token", 1.0)
    ranked = sorted(results.items(), key=lambda kv: -kv[1]["bytes_per_token"])
    for name, r in ranked:
        delta = (r["bytes_per_token"] / v3bpt - 1) * 100
        print(f"{name:20s} {r['vocab']:>7,} {r['bytes_per_token']:>10.3f} "
              f"{r['tok_per_byte']:>9.4f} {delta:>+7.1f}%")
    print("=" * 78)
    print("(higher bytes/tok = better compression; 'vs v3' = relative to continuum-v3)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
