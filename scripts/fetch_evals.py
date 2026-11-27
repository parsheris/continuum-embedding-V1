#!/usr/bin/env python3
"""Fetch eval benchmark sets + build contamination denylists (Step 1 of data plan).

Outputs:
  data/raw/evals/coir/<task>/queries.jsonl      {"id", "text"}
  data/raw/evals/coir/<task>/corpus.jsonl       {"id", "text"}
  data/raw/evals/coir/<task>/qrels_test.jsonl   {"query_id", "corpus_id", "score"}
  data/raw/evals/coir/<task>/qrels_train.jsonl  (Stage C training qrels, when present)
  data/raw/evals/cybersec/{queries,corpus,qrels}.jsonl
  data/raw/denylist/cve_denylist.txt            CVE IDs banned from ALL training pulls
  data/raw/denylist/eval_text_hashes.txt        sha1(normalized text) of cyber eval docs
  data/raw/denylist/README.md                   rules of use

Contamination policy (see denylist/README.md):
  - CoIR tasks: train with *train* splits only (qrels_train.jsonl); eval on test.
  - CodeSearchNet for Stage B: train split only, never test/valid.
  - cybersec-retrieval-benchmark corpus/queries: hashed into the denylist so
    secdata-raw and other cyber pulls skip them. Exception: attack_retrieval
    (ATT&CK) and cwe_retrieval (CWE) corpora are in-domain training material
    by design — those tasks are reported as "seen-corpus", not held-out.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS = REPO_ROOT / "data" / "raw" / "evals"
DENY = REPO_ROOT / "data" / "raw" / "denylist"

# (task_name, hub_dataset, mode)
# mode "named":  <ds>-queries-corpus (splits queries/corpus) + <ds>-qrels + base <ds> train qrels
# mode "csn":     base ds with configs {lang}-corpus / {lang}-queries / {lang}-qrels
NAMED_TASKS = [
    "apps",
    "codefeedback-mt",
    "codefeedback-st",
    "codetrans-contest",
    "codetrans-dl",
    "cosqa",
    "synthetic-text2sql",
    "stackoverflow-qa",
]
CSN_TASKS = [
    ("codesearchnet", "CoIR-Retrieval/CodeSearchNet"),
    ("codesearchnet-ccr", "CoIR-Retrieval/CodeSearchNet-ccr"),
]
CSN_LANGS = ["go", "java", "javascript", "php", "python", "ruby"]
CYBERSEC = "alirezaaminzadeh/cybersec-retrieval-benchmark"

ID_COLS = ["_id", "id", "query_id", "query-id", "corpus_id", "corpus-id", "doc_id"]
TEXT_COLS = ["text", "contents", "content", "passage", "document"]


def _pick(cols: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"    wrote {len(rows):,} rows -> {path.relative_to(REPO_ROOT)}")


def save_texts_split(ds, out_dir: Path, name: str) -> list[dict]:
    """Dump a queries/corpus split to jsonl; return rows for hashing."""
    cols = ds.column_names
    id_col = _pick(cols, ID_COLS)
    text_col = _pick(cols, TEXT_COLS)
    if not text_col:
        raise ValueError(f"{name}: no text column in {cols}")
    rows = []
    for i, r in enumerate(ds):
        rid = str(r[id_col]) if id_col else str(i)
        text = r[text_col]
        if not isinstance(text, str) or not text.strip():
            continue
        rows.append({"id": rid, "text": text})
    write_jsonl(out_dir / f"{name}.jsonl", rows)
    return rows


def save_qrels(ds, out_dir: Path, name: str) -> None:
    cols = ds.column_names
    q_col = _pick(cols, ["query_id", "query-id", "qid"])
    c_col = _pick(cols, ["corpus_id", "corpus-id", "doc_id", "doc-id", "pid"])
    if not q_col or not c_col:
        raise ValueError(f"{name}: qrels cols unexpected: {cols}")
    rows = [
        {"query_id": str(r[q_col]), "corpus_id": str(r[c_col]), "score": int(r["score"])}
        for r in ds
    ]
    write_jsonl(out_dir / f"{name}.jsonl", rows)


def fetch_named(task: str) -> tuple[list[dict], list[dict]]:
    """Returns (eval_query_rows, eval_corpus_rows) for denylist hashing."""
    from datasets import load_dataset

    out = EVALS / "coir" / task
    print(f"== CoIR task: {task} ==")
    try:
        qc = load_dataset(f"CoIR-Retrieval/{task}-queries-corpus")
    except Exception as ex:
        print(f"    SKIP queries-corpus: {type(ex).__name__}: {str(ex)[:140]}")
        return [], []
    q_rows = save_texts_split(qc["queries"], out, "queries")
    c_rows = save_texts_split(qc["corpus"], out, "corpus")

    try:
        qr = load_dataset(f"CoIR-Retrieval/{task}-qrels")
        for split in ("test", "valid"):
            if split in qr:
                save_qrels(qr[split], out, "qrels_test")
                break
        else:
            save_qrels(qr[list(qr.keys())[0]], out, "qrels_test")
    except Exception as ex:
        print(f"    SKIP eval qrels: {type(ex).__name__}: {str(ex)[:140]}")

    try:
        base = load_dataset(f"CoIR-Retrieval/{task}")
        if "train" in base:
            save_qrels(base["train"], out, "qrels_train")
    except Exception as ex:
        print(f"    SKIP train qrels: {type(ex).__name__}: {str(ex)[:140]}")
    return q_rows, c_rows


def fetch_csn(label: str, repo: str) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    print(f"== CoIR task: {label} ({repo}) ==")
    q_all: list[dict] = []
    c_all: list[dict] = []
    for lang in CSN_LANGS:
        out = EVALS / "coir" / f"{label}-{lang}"
        try:
            corpus = load_dataset(repo, f"{lang}-corpus")
            queries = load_dataset(repo, f"{lang}-queries")
            qrels = load_dataset(repo, f"{lang}-qrels")
        except Exception as ex:
            print(f"    SKIP {lang}: {type(ex).__name__}: {str(ex)[:140]}")
            continue
        c_all += save_texts_split(corpus["corpus"], out, "corpus")
        q_all += save_texts_split(queries["queries"], out, "queries")
        for split in ("test", "valid"):
            if split in qrels:
                save_qrels(qrels[split], out, "qrels_test")
                break
        if "train" in qrels:
            save_qrels(qrels["train"], out, "qrels_train")
    return q_all, c_all


def fetch_cybersec() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    print(f"== cybersec-retrieval-benchmark ==")
    out = EVALS / "cybersec"
    queries = load_dataset(CYBERSEC, "queries", split="train")
    corpus = load_dataset(CYBERSEC, "corpus", split="train")
    qrels = load_dataset(CYBERSEC, "qrels", split="train")

    q_rows = [
        {"id": r["query_id"], "task": r["task"], "text": r["query"]} for r in queries
    ]
    c_rows = [
        {"id": r["doc_id"], "task": r["task"], "text": r["text"]} for r in corpus
    ]
    r_rows = [
        {"query_id": r["query_id"], "doc_id": r["doc_id"],
         "relevance": int(r["relevance"]), "task": r["task"]}
        for r in qrels
    ]
    write_jsonl(out / "queries.jsonl", q_rows)
    write_jsonl(out / "corpus.jsonl", c_rows)
    write_jsonl(out / "qrels.jsonl", r_rows)
    return q_rows, c_rows


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def text_hash(t: str) -> str:
    return hashlib.sha1(norm_text(t).encode("utf-8")).hexdigest()


def build_denylists(cyber_q: list[dict], cyber_c: list[dict]) -> None:
    DENY.mkdir(parents=True, exist_ok=True)

    # --- CVE denylist: external lock CVEs + cyber eval CVEs ---
    cves: set[str] = set()
    pat = re.compile(r"CVE-\d{4}-\d{4,7}")
    ext = REPO_ROOT / "data" / "raw" / "benchmark_external" / "cyber" / "external_cyber.jsonl"
    if ext.exists():
        with open(ext, encoding="utf-8") as f:
            for line in f:
                cves.update(pat.findall(json.loads(line)["text"]))
    print(f"  external_cyber lock CVEs: {len(cves)}")
    for r in cyber_q + cyber_c:
        cves.update(pat.findall(r["text"]))
    print(f"  + cybersec eval CVEs -> total {len(cves)}")
    with open(DENY / "cve_denylist.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(cves)) + "\n")

    # --- text hashes: cyber eval corpus + queries (all tasks) ---
    # attack_retrieval (ATT&CK) and cwe_retrieval (CWE) texts are intentionally
    # IN training (core cyber knowledge) -> excluded from the hash denylist.
    SKIP_HASH_TASKS = {"attack_retrieval", "cwe_retrieval"}
    hashes: set[str] = set()
    for r in cyber_q + cyber_c:
        if r.get("task") in SKIP_HASH_TASKS:
            continue
        hashes.add(text_hash(r["text"]))
    with open(DENY / "eval_text_hashes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(hashes)) + "\n")
    print(f"  eval text hashes: {len(hashes)} (excluding ATT&CK/CWE in-domain tasks)")

    readme = """# Contamination denylists

Files:
- `cve_denylist.txt` — CVE IDs that must NEVER appear in Stage A/B/C training data.
  Sources: tokenizer external-lock benchmark (410 CVEs) + cybersec-retrieval-benchmark
  cve_similarity corpus/queries. Apply in every cyber fetch (NVD, CVEfixes, secdata-raw).
- `eval_text_hashes.txt` — sha1(lowercase, whitespace-collapsed) of eval corpus/queries
  from cybersec-retrieval-benchmark, EXCLUDING attack_retrieval (ATT&CK) and
  cwe_retrieval (CWE): those corpora are core training material by design and those
  two tasks are reported as *seen-corpus* metrics, not held-out.

Rules:
1. CoIR: train only on `qrels_train.jsonl`; score on `qrels_test.jsonl`.
   codefeedback-mt/st, cosqa etc. train splits are Stage C material.
2. CodeSearchNet for Stage B: `train` split ONLY (CoIR CSN eval = CSN test split).
3. Cyber pulls (secdata-raw, NVD, CVEfixes): drop rows whose CVE id is in
   cve_denylist.txt OR whose normalized text hash is in eval_text_hashes.txt.
4. Never train on data/raw/evals/** — it is eval-only.
"""
    (DENY / "README.md").write_text(readme)
    print(f"  wrote {DENY.relative_to(REPO_ROOT)}/README.md")


def main() -> int:
    from datasets import disable_progress_bar
    disable_progress_bar()

    all_q: list[dict] = []
    all_c: list[dict] = []

    for task in NAMED_TASKS:
        try:
            q, c = fetch_named(task)
            all_q += q
            all_c += c
        except Exception as ex:
            print(f"  [FAIL] {task}: {type(ex).__name__}: {str(ex)[:160]}")

    for label, repo in CSN_TASKS:
        try:
            q, c = fetch_csn(label, repo)
            all_q += q
            all_c += c
        except Exception as ex:
            print(f"  [FAIL] {label}: {type(ex).__name__}: {str(ex)[:160]}")

    try:
        q, c = fetch_cybersec()
        cyber_q, cyber_c = q, c
    except Exception as ex:
        print(f"  [FAIL] cybersec: {type(ex).__name__}: {str(ex)[:160]}")
        cyber_q, cyber_c = [], []

    print("\n== denylists ==")
    build_denylists(cyber_q, cyber_c)
    print("\nEVAL FETCH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
