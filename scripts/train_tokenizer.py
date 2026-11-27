#!/usr/bin/env python3
"""Train the continuum-embedding-V1 BPE tokenizer (v3).

v3 changes vs v2:
  - 12 special tokens (incl. typed markers: <|query|> <|doc|> <|code|> <|cve|> <|patch|>)
  - ZERO forced atomic tokens (v2's 34 atomics measured +10.3% tokens on raw code
    and left 2,727 dead rows; pure BPE matches StarCoder2/ModernBERT/Qwen/CodeLlama)
  - reads JSONL (raw whitespace) for code/systems + flattened .txt for prose
  - deterministic held-out carve-out (md5 mod) -> holdout.jsonl for honest eval
  - single output: data/tokenizer/tokenizer.json (AutoTokenizer-compatible)

Usage:
    python scripts/train_tokenizer.py --config configs/tokenizer.yaml \
        --corpus-dir data/raw/tokenizer --out data/tokenizer/tokenizer.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


def load_files(corpus_dir: Path, pattern: str, max_files: int) -> list[str]:
    files = sorted(glob.glob(str(corpus_dir / pattern)))
    return files[:max_files]


def make_line_iter(paths: list[tuple[str, float]], batch_size: int = 1000):
    """Yield text docs from .jsonl (raw whitespace) or .txt (one doc per line)."""
    batch: list[str] = []
    for fp, rate in paths:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                if fp.endswith(".jsonl"):
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            text = json.loads(line).get("text", "")
                        except json.JSONDecodeError:
                            continue
                        if text and keep_by_rate(text, rate):
                            batch.append(text)
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
                else:
                    for line in f:
                        line = line.strip()
                        if line and keep_by_rate(line, rate):
                            batch.append(line)
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
        except OSError:
            continue
    if batch:
        yield batch


def keep_by_rate(text: str, rate: float) -> bool:
    """Deterministic line/doc sampling for per-source sample_rate."""
    if rate >= 1.0:
        return True
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) < int(rate * 1000)


def make_holdout_aware_iter(paths: list[tuple[str, float]], holdout_cfg: dict,
                            corpus_dir: Path, batch_size: int = 1000):
    """Yield training docs, carving ~1/mod held-out docs into holdout.jsonl.

    Deterministic: md5(text) % modulus == 0 -> held out (never enters BPE training).
    """
    modulus = int(holdout_cfg.get("modulus", 1000))
    holdout_path = corpus_dir / holdout_cfg.get("path", "holdout.jsonl")
    n_train = n_held = 0
    hf = open(holdout_path, "w", encoding="utf-8")
    try:
        batch: list[str] = []
        for fp, rate in paths:
            source_tag = Path(fp).parent.name
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    if fp.endswith(".jsonl"):
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                text = json.loads(line).get("text", "")
                            except json.JSONDecodeError:
                                continue
                            if not text:
                                continue
                            h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
                            if h % modulus == 0:
                                hf.write(json.dumps({"source": source_tag, "text": text},
                                                    ensure_ascii=False) + "\n")
                                n_held += 1
                                continue
                            if not keep_by_rate(text, rate):
                                continue
                            n_train += 1
                            batch.append(text)
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
                    else:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            h = int(hashlib.md5(line.encode("utf-8")).hexdigest()[:8], 16)
                            if h % modulus == 0:
                                hf.write(json.dumps({"source": source_tag, "text": line},
                                                    ensure_ascii=False) + "\n")
                                n_held += 1
                                continue
                            if not keep_by_rate(line, rate):
                                continue
                            n_train += 1
                            batch.append(line)
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
            except OSError:
                continue
        if batch:
            yield batch
    finally:
        hf.close()
        print(f"Held out {n_held:,} docs ({n_held/(n_train+n_held)*100:.2f}%) -> {holdout_path}")
        print(f"Training on {n_train:,} docs")


def train(config_path: str, corpus_dir: str, out_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    corpus_root = Path(corpus_dir)
    max_files = cfg.get("max_corpus_files", 50_000)

    all_files: list[tuple[str, float]] = []   # (path, sample_rate)
    for source_name, source_cfg in cfg["corpus"].items():
        rate = float(source_cfg.get("sample_rate", 1.0))
        for pattern in source_cfg["sources"]:
            found = load_files(corpus_root, pattern, max_files)
            print(f"  [{source_name}] {pattern}: {len(found)} files"
                  + (f" (sample_rate={rate})" if rate < 1.0 else ""))
            all_files.extend((fp, rate) for fp in found)

    if not all_files:
        raise SystemExit(f"No corpus files found under {corpus_dir}. See DATASETS.md.")

    special = cfg["special_tokens"]
    vocab_size = cfg["vocab_size"]

    print(f"Training BPE on {len(all_files)} files | specials={len(special)} "
          f"| target vocab={vocab_size} (pure BPE, no atomics)")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=cfg.get("min_frequency", 2),
        special_tokens=special,
        show_progress=True,
        limit_alphabet=256,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    holdout_cfg = cfg.get("holdout", {})
    holdout_enabled = bool(holdout_cfg.get("enabled", False))

    def batch_iter(batch_size=1000):
        if holdout_enabled:
            yield from make_holdout_aware_iter(all_files, holdout_cfg, corpus_root, batch_size)
        else:
            yield from make_line_iter(all_files, batch_size)

    n_docs_est = len(all_files) * 1000
    tokenizer.train_from_iterator(batch_iter(), trainer=trainer, length=n_docs_est)

    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )

    final_vocab = tokenizer.get_vocab_size()
    if final_vocab != vocab_size:
        print(f"NOTE: final vocab {final_vocab} != target {vocab_size} "
              f"(delta {final_vocab - vocab_size:+d}) — typical when min_frequency=2 "
              f"stops short; model.yaml should use the actual figure.")
    print(f"Final vocab: {final_vocab}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    print(f"Saved tokenizer -> {out}")

    # --- companion files for transformers.AutoTokenizer (specials only) ---
    stm = {k.lower() + "_token": v for k, v in [
        ("pad", "[PAD]"), ("unk", "[UNK]"), ("cls", "[CLS]"),
        ("sep", "[SEP]"), ("mask", "[MASK]"), ("bos", "[BOS]"), ("eos", "[EOS]"),
    ]}
    (out.parent / "special_tokens_map.json").write_text(json.dumps(stm, indent=2))

    special_ids = {tok: tokenizer.token_to_id(tok) for tok in special}
    added_decoder = {}
    for tok in special:
        added_decoder[str(tokenizer.token_to_id(tok))] = {
            "content": tok, "lstrip": False, "rstrip": False,
            "single_word": False, "special": True,
        }
    tcfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 4096,
        "tokenizer_file": out.name,
        "model_type": "continuum",
        "vocab_size": final_vocab,
        "special_tokens_map_file": "special_tokens_map.json",
        "added_tokens_decoder": added_decoder,
    }
    (out.parent / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2))
    print(f"Special IDs: {special_ids}")
    print(f"Wrote {out.parent / 'tokenizer_config.json'} + special_tokens_map.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tokenizer.yaml")
    p.add_argument("--corpus-dir", default="data/raw/tokenizer")
    p.add_argument("--out", default="data/tokenizer/tokenizer.json")
    args = p.parse_args()
    train(args.config, args.corpus_dir, args.out)
