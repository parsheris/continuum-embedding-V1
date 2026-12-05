#!/usr/bin/env python3
"""Evaluate a Stage A checkpoint on cyber and CoIR retrieval sets.

Examples:
  python scripts/eval_retrieval.py --checkpoint checkpoints/stage_a/final.pt
  python scripts/eval_retrieval.py --checkpoint checkpoints/stage_a/final.pt \
      --coir-tasks cosqa codetrans-dl apps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from continuum.config import load_model_config
from continuum.eval import evaluate_ranking
from continuum.model import ContinuumEmbedding
from continuum.tokenizer import EOS_ID, load_tokenizer


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_model(checkpoint: str | Path, model_config: str | Path, device: torch.device):
    cfg = load_model_config(model_config)
    model = ContinuumEmbedding(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = state.get("model", state)
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, cfg


def encode_texts(
    model: ContinuumEmbedding,
    tokenizer,
    texts: list[str],
    *,
    device: torch.device,
    batch_size: int,
    max_length: int,
    matryoshka_dim: int | None,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        seqs = []
        for enc in encodings:
            ids = enc.ids[: max(1, max_length - 1)] + [EOS_ID]
            seqs.append(ids)
        width = max(len(ids) for ids in seqs)
        input_ids = torch.zeros((len(seqs), width), dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, ids in enumerate(seqs):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :len(ids)] = 1
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    emb = model(input_ids, attention_mask, matryoshka_dim=matryoshka_dim)
            else:
                emb = model(input_ids, attention_mask, matryoshka_dim=matryoshka_dim)
        chunks.append(emb.float().cpu())
    if not chunks:
        return torch.empty(0)
    return torch.cat(chunks, dim=0)


def qrels_by_query(rows: list[dict], doc_key: str) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        qid = str(row.get("query_id") or row.get("qid") or "")
        did = str(row.get(doc_key) or row.get("doc_id") or row.get("corpus_id") or "")
        grade = row.get("relevance", row.get("score", 1.0))
        if qid and did:
            qrels[qid][did] = float(grade)
    return qrels


def evaluate_split(
    model: ContinuumEmbedding,
    tokenizer,
    name: str,
    queries: list[dict],
    corpus: list[dict],
    qrels: dict[str, dict[str, float]],
    *,
    device: torch.device,
    batch_size: int,
    max_length: int,
    matryoshka_dim: int | None,
    max_queries: int | None,
    top_k: int = 10,
) -> dict:
    corpus_ids = [str(row.get("id") or row.get("doc_id") or row.get("corpus_id")) for row in corpus]
    corpus_index = {doc_id: i for i, doc_id in enumerate(corpus_ids)}
    query_rows = []
    for row in queries:
        qid = str(row.get("id") or row.get("query_id") or row.get("qid"))
        if qid not in qrels:
            continue
        if not any(doc_id in corpus_index for doc_id in qrels[qid]):
            continue
        query_rows.append((qid, row.get("text") or row.get("query") or ""))
        if max_queries is not None and len(query_rows) >= max_queries:
            break
    if not query_rows:
        print(f"  {name}: no usable queries")
        return {"dataset": name, "num_queries": 0}

    t0 = time.time()
    corpus_texts = [row.get("text") or "" for row in corpus]
    corpus_emb = encode_texts(
        model, tokenizer, corpus_texts,
        device=device, batch_size=batch_size, max_length=max_length,
        matryoshka_dim=matryoshka_dim,
    ).to(device)
    query_texts = [text for _, text in query_rows]
    query_emb = encode_texts(
        model, tokenizer, query_texts,
        device=device, batch_size=batch_size, max_length=max_length,
        matryoshka_dim=matryoshka_dim,
    ).to(device)

    totals = {"ndcg_at_10": 0.0, "mrr_at_10": 0.0, "recall_at_10": 0.0}
    counted = 0
    for start in range(0, len(query_rows), batch_size):
        q_batch = query_emb[start:start + batch_size]
        sims = q_batch @ corpus_emb.T
        top = sims.topk(min(top_k, sims.shape[1]), dim=1).indices.cpu().tolist()
        for row_idx, top_indices in enumerate(top):
            qid = query_rows[start + row_idx][0]
            rel = qrels[qid]
            result = evaluate_ranking(
                top_indices,
                {corpus_index[d]: g for d, g in rel.items() if d in corpus_index},
                [g for d, g in rel.items() if d in corpus_index],
                dataset=name,
            )
            totals["ndcg_at_10"] += result.ndcg_at_10
            totals["mrr_at_10"] += result.mrr_at_10
            totals["recall_at_10"] += result.recall_at_10
            counted += 1
    if counted == 0:
        return {"dataset": name, "num_queries": 0}
    out = {
        "dataset": name,
        "num_queries": counted,
        "num_corpus": len(corpus),
        "ndcg_at_10": totals["ndcg_at_10"] / counted,
        "mrr_at_10": totals["mrr_at_10"] / counted,
        "recall_at_10": totals["recall_at_10"] / counted,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"  {name:24s} nDCG@10={out['ndcg_at_10']:.4f} "
        f"MRR@10={out['mrr_at_10']:.4f} R@10={out['recall_at_10']:.4f} "
        f"({counted:,} q, {len(corpus):,} docs, {out['elapsed_sec']:.1f}s)"
    )
    return out


def cyber_splits(directory: str | Path) -> dict[str, tuple[list[dict], list[dict], dict]]:
    directory = Path(directory)
    queries = load_jsonl(directory / "queries.jsonl")
    corpus = load_jsonl(directory / "corpus.jsonl")
    qrels = qrels_by_query(load_jsonl(directory / "qrels.jsonl"), "doc_id")
    query_task = {str(q.get("id") or q.get("query_id")): q.get("task") for q in queries}
    corpus_task = {str(d.get("id") or d.get("doc_id")): d.get("task") for d in corpus}
    splits: dict[str, tuple[list[dict], list[dict], dict]] = {}
    for task in sorted(set(query_task.values()) | set(corpus_task.values())):
        if task is None:
            continue
        task_queries = [q for q in queries if q.get("task") == task]
        task_corpus = [d for d in corpus if d.get("task") == task]
        task_qrels = {
            qid: rel for qid, rel in qrels.items()
            if query_task.get(qid) == task
        }
        if task_queries and task_corpus and task_qrels:
            splits[str(task)] = (task_queries, task_corpus, task_qrels)
    return splits


def coir_split(directory: str | Path) -> tuple[list[dict], list[dict], dict] | None:
    directory = Path(directory)
    qrels_path = directory / "qrels_test.jsonl"
    if not qrels_path.exists():
        qrels_path = directory / "qrels.jsonl"
    if not qrels_path.exists():
        return None
    queries = load_jsonl(directory / "queries.jsonl")
    corpus = load_jsonl(directory / "corpus.jsonl")
    qrels = qrels_by_query(load_jsonl(qrels_path), "corpus_id")
    return queries, corpus, qrels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/stage_a/final.pt")
    p.add_argument("--model-config", default="configs/model.yaml")
    p.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--matryoshka-dim", type=int, default=None)
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--cyber-dir", default="data/raw/evals/cybersec")
    p.add_argument("--coir-root", default="data/raw/evals/coir")
    p.add_argument(
        "--coir-tasks",
        nargs="*",
        default=["cosqa", "codetrans-dl", "codetrans-contest", "stackoverflow-qa", "apps"],
    )
    p.add_argument("--output", default="eval_results/stage_a_final.json")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(args.tokenizer)
    model, _cfg = load_model(args.checkpoint, args.model_config, device)
    print(f"checkpoint={args.checkpoint} device={device} max_length={args.max_length}")

    results = []
    if Path(args.cyber_dir).exists():
        print("cyber:")
        for name, (queries, corpus, qrels) in cyber_splits(args.cyber_dir).items():
            results.append(
                evaluate_split(
                    model, tokenizer, name, queries, corpus, qrels,
                    device=device, batch_size=args.batch_size,
                    max_length=args.max_length, matryoshka_dim=args.matryoshka_dim,
                    max_queries=args.max_queries,
                )
            )
    for task in args.coir_tasks:
        split = coir_split(Path(args.coir_root) / task)
        if split is None:
            print(f"  skip CoIR {task}: missing files")
            continue
        queries, corpus, qrels = split
        results.append(
            evaluate_split(
                model, tokenizer, f"coir/{task}", queries, corpus, qrels,
                device=device, batch_size=args.batch_size,
                max_length=args.max_length, matryoshka_dim=args.matryoshka_dim,
                max_queries=args.max_queries,
            )
        )

    usable = [r for r in results if r.get("num_queries", 0) > 0]
    summary = {
        "checkpoint": args.checkpoint,
        "max_length": args.max_length,
        "matryoshka_dim": args.matryoshka_dim,
        "results": usable,
        "mean": {
            key: sum(r[key] for r in usable) / len(usable)
            for key in ("ndcg_at_10", "mrr_at_10", "recall_at_10")
        } if usable else {},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nmean: {summary['mean']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
