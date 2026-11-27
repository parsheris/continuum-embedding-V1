#!/usr/bin/env python3
"""Lock-criteria benchmark: continuum-v3 vs external tokenizers on NEVER-TRAINED corpora.

External sets (data/raw/benchmark_external/):
  code    — CodeSearchNet 6 langs (also the corpus family behind CoIR benchmarks)
  cyber   — newer NVD window (ID-excluded vs corpus) + mobile/ICS ATT&CK + security blogs
  systems — man pages + kernel .rst + RFCs >9196 (absent from training)

Lock rule (peer review):
  v3 at/above ModernBERT within 1-2% on external code+cyber,
  clearly ahead on systems, beats CodeLlama everywhere.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

EXT = Path("data/raw/benchmark_external")
SETS = {
    "code": EXT / "code" / "external_code.jsonl",
    "cyber": EXT / "cyber" / "external_cyber.jsonl",
    "systems": EXT / "systems" / "external_systems.jsonl",
}


def load_docs(path: Path, cap: int = 500) -> list[str]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line)["text"])
            if len(docs) >= cap:
                break
    return docs


def bench(encode_fn, docs: list[str]) -> dict:
    ntok = nbytes = 0
    t0 = time.time()
    for d in docs:
        nbytes += len(d.encode("utf-8"))
        ntok += len(encode_fn(d))
    return dict(tokens=ntok, bytes=nbytes, bytes_per_token=nbytes / max(ntok, 1),
                tok_per_byte=ntok / max(nbytes, 1), docs=len(docs), sec=time.time() - t0)


def main() -> None:
    data = {k: load_docs(p) for k, p in SETS.items()}
    for k, v in data.items():
        mb = sum(len(d.encode()) for d in v) / 1e6
        print(f"  {k:8s}: {len(v):4d} docs | {mb:5.2f} MB")

    results: dict[str, dict] = {}

    from tokenizers import Tokenizer
    for name, path in [
        ("continuum-v3", "data/tokenizer/tokenizer.json"),
        ("continuum-v1", "data/tokenizer/archive_v1/continuum_tokenizer.v1.json"),
    ]:
        t = Tokenizer.from_file(path)
        enc = lambda s: t.encode(s, add_special_tokens=False).tokens
        results[name] = {k: bench(enc, v) for k, v in data.items()}
        results[name]["vocab"] = t.get_vocab_size()
        ovr_t = sum(results[name][k]["tokens"] for k in SETS)
        ovr_b = sum(results[name][k]["bytes"] for k in SETS)
        results[name]["overall"] = dict(tokens=ovr_t, bytes=ovr_b,
                                        bytes_per_token=ovr_b / ovr_t, tok_per_byte=ovr_t / ovr_b)
        print(f"  {name}: " + " | ".join(
            f"{k}={results[name][k]['bytes_per_token']:.3f}" for k in list(SETS) + ["overall"]))

    from transformers import AutoTokenizer
    for name, repo in [
        ("ModernBERT-base", "answerdotai/ModernBERT-base"),
        ("StarCoder2-15b", "bigcode/starcoder2-15b"),
        ("Qwen2.5-Coder-7B", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        ("CodeLlama-7B", "codellama/CodeLlama-7b-hf"),
    ]:
        try:
            t = AutoTokenizer.from_pretrained(repo)
            enc = lambda s: t.encode(s, add_special_tokens=False)
            results[name] = {k: bench(enc, v) for k, v in data.items()}
            results[name]["vocab"] = getattr(t, "vocab_size", None) or len(t.get_vocab())
            ovr_t = sum(results[name][k]["tokens"] for k in SETS)
            ovr_b = sum(results[name][k]["bytes"] for k in SETS)
            results[name]["overall"] = dict(tokens=ovr_t, bytes=ovr_b,
                                            bytes_per_token=ovr_b / ovr_t,
                                            tok_per_byte=ovr_t / ovr_b)
            print(f"  {name}: " + " | ".join(
                f"{k}={results[name][k]['bytes_per_token']:.3f}" for k in list(SETS) + ["overall"]))
        except Exception as ex:
            print(f"  [ERROR] {name}: {ex}")

    # ---- table ----
    order = ["continuum-v3", "ModernBERT-base", "StarCoder2-15b", "Qwen2.5-Coder-7B",
             "CodeLlama-7B", "continuum-v1"]
    print("\n" + "=" * 86)
    print(f"{'tokenizer':18s} {'vocab':>7s} {'EXTERNAL code':>13s} {'cyber':>8s} {'systems':>8s} {'overall':>8s}")
    print("-" * 86)
    for n in order:
        if n not in results: continue
        r = results[n]
        print(f"{n:18s} {r['vocab']:>7,} {r['code']['bytes_per_token']:>13.3f} "
              f"{r['cyber']['bytes_per_token']:>8.3f} {r['systems']['bytes_per_token']:>8.3f} "
              f"{r['overall']['bytes_per_token']:>8.3f}")
    print("=" * 86)

    # ---- lock criteria ----
    def bpt(name, s): return results[name][s]["bytes_per_token"]
    v3, mb, cl = "continuum-v3", "ModernBERT-base", "CodeLlama-7B"
    checks = []
    for s in ["code", "cyber"]:
        ratio = bpt(v3, s) / bpt(mb, s)
        checks.append((f"v3 >= ModernBERT-1.5% on external {s}",
                       ratio >= 0.985, f"ratio={ratio:.3f} ({bpt(v3,s):.3f} vs {bpt(mb,s):.3f})"))
    ratio_sys = bpt(v3, "systems") / bpt(mb, "systems")
    checks.append(("v3 clearly ahead of ModernBERT on systems",
                   ratio_sys > 1.02, f"ratio={ratio_sys:.3f} ({bpt(v3,'systems'):.3f} vs {bpt(mb,'systems'):.3f})"))
    for s in ["code", "cyber", "systems"]:
        ok = bpt(v3, s) > bpt(cl, s)
        checks.append((f"v3 beats CodeLlama on {s}", ok,
                       f"{bpt(v3,s):.3f} vs {bpt(cl,s):.3f}"))
    print("\nLOCK CRITERIA:")
    all_ok = True
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label} — {detail}")
        all_ok &= ok
    print(f"\nVERDICT: {'LOCK v3' if all_ok else 'DOES NOT LOCK — needs retrain / review'}")

    out = Path("data/tokenizer/benchmark_external_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
