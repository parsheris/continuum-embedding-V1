#!/usr/bin/env python3
"""Validate the continuum tokenizer (v3 gate).

Checks: specials IDs, typed markers, exact round-trip incl. whitespace,
0-UNK on raw corpus + held-out samples, AutoTokenizer load, model config
consistency, compression metrics. Exit non-zero on any failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from tokenizers import Tokenizer
    tok_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/tokenizer/tokenizer.json")
    t = Tokenizer.from_file(str(tok_path))
    enc = lambda s: t.encode(s, add_special_tokens=False)

    actual_vocab = t.get_vocab_size()

    print("=== 1. vocab & specials ===")
    check("vocab > 32000 (pure BPE target 32768)", actual_vocab > 32000,
          f"actual={actual_vocab}")
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[BOS]", "[EOS]",
                "<|query|>", "<|doc|>", "<|code|>", "<|cve|>", "<|patch|>"]
    ids = [t.token_to_id(s) for s in specials]
    check("specials IDs 0..11", ids == list(range(12)), str(ids))

    print("=== 2. typed markers (must be atomic — they are specials) ===")
    for m in ["<|query|>", "<|doc|>", "<|code|>", "<|cve|>", "<|patch|>"]:
        e = enc(f"{m} text")
        check(f"{m} atomic", e.tokens[0] == m, str(e.tokens[:3]))

    print("=== 3. NO forced carving (pure BPE — punctuation stays mergeable) ===")
    # In v2 atomics, these split; in v3 pure BPE, learned merges must survive.
    probes = ["p->q", "a::b", "x);", "url://path", "/** doc */", "a.b.c", "f(a,b)"]
    for s in probes:
        toks = enc(s).tokens
        print(f"       {s!r} -> {toks}")
    # critical: ');' and '://' are learned merges in v1/v2 base vocab — must fire
    r = enc("x);").tokens
    check("');' can merge (not forced-split by atomics)",
          ");" in r or len(r) <= 2, str(r))
    r = enc("http://x").tokens
    check(":// can merge", "://" in r or len(r) <= 5, str(r))

    print("=== 4. whitespace handled naturally (no atomics needed) ===")
    for text, desc in [("\n", "newline"), ("\t", "tab"),
                       ("    ", "4-space indent"), ("\n\n    ", "blank+indent")]:
        e = enc(text)
        print(f"       {desc} {text!r} -> {len(e.ids)} tok {e.tokens}")
        check(f"{desc} -> >=1 token, no UNK", "[UNK]" not in e.tokens and len(e.ids) >= 1)

    print("=== 5. round-trip (exact, incl. whitespace) ===")
    rt_cases = [
        "def f(x):\n    return x + 1\n",
        "class A:\n\tdef __init__(self):\n\t\tself.x = []\n",
        "if (a != b && c >= d) {\n    p->q = \"ok\";\n}\n",
        "CVE-2021-44228: Log4j JNDI RCE",
        "机器学习模型的嵌入向量",
        "Нейросеть для поиска по коду",
        "The quick brown fox jumps over the lazy dog",
        "x = [1, 2, 3]\nfor i in x:\n    print(i)\n\n",
        "fn main() {\n    let mut v: Vec<i32> = Vec::new();\n    // push\n    v.push(1);\n}\n",
    ]
    for s in rt_cases:
        e = enc(s)
        back = t.decode(e.ids)
        check(f"round-trip {s[:28]!r}...", back == s, f"{len(e.ids)} tok")

    print("=== 6. UNK on raw corpus samples ===")
    root = Path("data/raw/tokenizer")
    total_unk = 0
    for src, pattern, is_jsonl in [
        ("code", "code/*.jsonl", True), ("cyber", "cyber/*.txt", False),
        ("multilingual", "multilingual/*.txt", False),
        ("english", "english/*.txt", False),
        ("systems", "systems/*.jsonl", True),
    ]:
        import glob as g
        files = g.glob(str(root / pattern))
        if not files:
            print(f"       (skip {src}: no files)")
            continue
        unk = n = 0
        with open(files[0], encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= 100:
                    break
                text = json.loads(line)["text"][:3000] if is_jsonl else line[:3000]
                e = enc(text)
                unk += e.tokens.count("[UNK]")
                n += len(e.ids)
        total_unk += unk
        check(f"{src}: 0 UNK in 100-doc sample ({n} tokens)", unk == 0, f"unk={unk}")
    check("TOTAL UNK == 0", total_unk == 0)

    print("=== 7. held-out set integrity ===")
    holdout_path = root / "holdout.jsonl"
    if holdout_path.exists():
        h_unk = h_n = h_docs = 0
        by_source: dict[str, int] = {}
        with open(holdout_path, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                by_source[d["source"]] = by_source.get(d["source"], 0) + 1
                e = enc(d["text"][:4000])
                h_unk += e.tokens.count("[UNK]")
                h_n += len(e.ids)
                h_docs += 1
                if h_docs >= 2000:
                    break
        check(f"holdout.jsonl: 0 UNK in {h_docs} docs ({h_n} tokens)", h_unk == 0,
              f"unk={h_unk}")
        print(f"       holdout sources (first 2k): {by_source}")
    else:
        print("       (no holdout.jsonl — expected before first v3 train)")

    print("=== 8. transformers AutoTokenizer ===")
    try:
        from transformers import AutoTokenizer
        d = tok_path.parent
        at = AutoTokenizer.from_pretrained(str(d))
        e = at("def f(x): return x**2", "<|cve|> CVE-1", truncation=True, max_length=64)
        check("AutoTokenizer loads + pair encode", len(e["input_ids"]) > 5,
              f"{at.__class__.__name__} vocab={at.vocab_size}")
    except Exception as ex:
        check("AutoTokenizer loads + pair encode", False, str(ex)[:120])

    print("=== 9. model config consistency ===")
    try:
        import yaml as _y
        with open("configs/model.yaml") as fh:
            mcfg = _y.safe_load(fh)
        mv = mcfg.get("vocab_size")
        check(f"model.yaml vocab_size ({mv}) == actual ({actual_vocab})", mv == actual_vocab)
    except Exception as ex:
        print(f"       (skip model.yaml check: {ex})")

    print("=== 10. compression metrics (sample) ===")
    for src, pattern, is_jsonl in [("code", "code/*.jsonl", True),
                                   ("mixed-english", "english/*.txt", False)]:
        import glob as g
        files = g.glob(str(root / pattern))
        if not files:
            continue
        tt = cc = 0
        with open(files[0], encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= 200:
                    break
                text = json.loads(line)["text"][:20000] if is_jsonl else line[:20000]
                tt += len(enc(text).ids)
                cc += len(text)
        print(f"       {src}: {tt/cc:.3f} tok/char ({tt:,} tok / {cc:,} chars)")

    print()
    if FAILURES:
        print(f"VALIDATION FAILED: {len(FAILURES)} checks: {FAILURES}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
