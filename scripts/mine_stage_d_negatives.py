#!/usr/bin/env python3
"""Mine hard negatives for Stage D from teacher embeddings."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

SPLITS = ("train", "val", "test")


def load_shards(directory: str, prefix: str) -> np.ndarray:
    files = sorted(glob.glob(str(Path(directory) / f"{prefix}_*.npy")))
    if not files:
        raise SystemExit(f"no {prefix}_*.npy shards in {directory}")
    arrays = [np.load(path) for path in files]
    return np.concatenate(arrays, axis=0)


def split_for(key: str) -> str:
    bucket = hashlib.blake2b(key.encode(), digest_size=1).digest()[0] % 100
    if bucket == 0:
        return "val"
    if bucket == 1:
        return "test"
    return "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--query-dir", required=True)
    parser.add_argument("--doc-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--negatives", type=int, default=7)
    parser.add_argument("--candidate-pool", type=int, default=20)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--batch-queries", type=int, default=4096)
    parser.add_argument("--batch-docs", type=int, default=65536)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--save-concat", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU", flush=True)
        device = torch.device("cpu")
    matmul_dtype = (
        torch.float32 if device.type == "cpu" else torch.bfloat16
    )

    rows = [json.loads(line) for line in open(args.inputs, encoding="utf-8")]
    q = load_shards(args.query_dir, "query")
    d = load_shards(args.doc_dir, "positive")
    if len(q) != len(d) or len(q) != len(rows):
        raise SystemExit(
            f"row mismatch: inputs={len(rows)} queries={len(q)} docs={len(d)}"
        )
    n = len(rows) if args.max_queries is None else min(args.max_queries, len(rows))
    if len(q) < n:
        raise SystemExit("teacher shards contain fewer rows than requested")

    def doc_key(text: str) -> str:
        return hashlib.sha1(text.encode()).hexdigest()

    doc_keys = [doc_key(row["positive"]) for row in rows]
    pos_scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, args.batch_queries):
        end = min(start + args.batch_queries, n)
        qc = torch.from_numpy(q[start:end]).to(device=device, dtype=torch.float32)
        dc = torch.from_numpy(d[start:end]).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            pos_scores[start:end] = (qc * dc).sum(dim=1).cpu().numpy()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    q_t = torch.from_numpy(q)
    d_t = torch.from_numpy(d)
    k = min(args.k, len(rows))
    written = 0
    split_counts = {split: 0 for split in SPLITS}
    started = time.time()

    with open(out_path, "w", encoding="utf-8") as out:
        for qs in range(0, n, args.batch_queries):
            qe = min(qs + args.batch_queries, n)
            qc = q_t[qs:qe].to(device=device, dtype=matmul_dtype)
            best_scores = torch.full(
                (qe - qs, k), -torch.inf, device=device, dtype=torch.float32
            )
            best_ids = torch.full(
                (qe - qs, k), -1, device=device, dtype=torch.long
            )
            q_index = torch.arange(qs, qe, device=device)

            for ds in range(0, len(rows), args.batch_docs):
                de = min(ds + args.batch_docs, len(rows))
                dc = d_t[ds:de].to(device=device, dtype=matmul_dtype)
                with torch.inference_mode():
                    scores = (qc @ dc.T).float()
                    self_mask = (
                        (q_index[:, None] >= ds) & (q_index[:, None] < de)
                    ).expand(-1, de - ds)
                    if self_mask.any():
                        scores = scores.masked_fill(self_mask, -torch.inf)
                doc_ids = torch.arange(ds, de, device=device).expand(qe - qs, -1)
                cat_scores = torch.cat([best_scores, scores], dim=1)
                cat_ids = torch.cat([best_ids, doc_ids], dim=1)
                best_scores, top = torch.topk(cat_scores, k, dim=1)
                best_ids = cat_ids.gather(1, top)
                del scores, cat_scores, cat_ids, doc_ids, dc

            scores_np = best_scores.cpu().numpy()
            ids_np = best_ids.cpu().numpy()

            for offset, i in enumerate(range(qs, qe)):
                row = rows[i]
                threshold = float(pos_scores[i]) - args.margin
                candidates = []
                seen = {doc_keys[i]}
                for score, j in zip(scores_np[offset], ids_np[offset]):
                    j = int(j)
                    if j < 0 or j == i:
                        continue
                    if float(score) > threshold:
                        continue
                    key = doc_keys[j]
                    if key in seen:
                        continue
                    if row["query"] in rows[j]["positive"]:
                        continue
                    seen.add(key)
                    candidates.append((float(score), j))
                    if len(candidates) >= max(args.candidate_pool, args.negatives):
                        break

                rng.shuffle(candidates)
                hard = candidates[: args.negatives]
                if len(hard) < args.negatives:
                    for _ in range(10_000):
                        j = rng.randrange(len(rows))
                        if j == i or doc_keys[j] in seen:
                            continue
                        if row["query"] in rows[j]["positive"]:
                            continue
                        neg_score = float(
                            q[i].astype(np.float32) @ d[j].astype(np.float32)
                        )
                        if neg_score > threshold:
                            continue
                        seen.add(doc_keys[j])
                        hard.append((neg_score, j))
                        if len(hard) >= args.negatives:
                            break

                record = {
                    "id": row["id"],
                    "query": row["query"],
                    "positive": row["positive"],
                    "positive_id": i,
                    "source": row.get("source", ""),
                    "instruction": row.get("instruction", ""),
                    "split": row.get("split") or split_for(row["id"]),
                    "negatives": [rows[j]["positive"] for _, j in hard],
                    "negative_ids": [j for _, j in hard],
                    "teacher_positive_score": float(pos_scores[i]),
                    "teacher_negative_scores": [score for score, _ in hard],
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                split_counts[record["split"]] = split_counts.get(record["split"], 0) + 1
                written += 1

            print(
                f"mined {written:,}/{n:,} "
                f"({written/max(time.time()-started,1e-9):.1f}/s)",
                flush=True,
            )

    if args.save_concat:
        np.save(out_path.parent / "teacher_queries.npy", q[:n])
        np.save(out_path.parent / "teacher_docs.npy", d[:n])
        print("saved teacher_queries.npy and teacher_docs.npy", flush=True)

    manifest = {
        "rows": written,
        "negatives_per_query": args.negatives,
        "k": k,
        "seed": args.seed,
        "inputs": str(Path(args.inputs).resolve()),
        "query_dir": str(Path(args.query_dir).resolve()),
        "doc_dir": str(Path(args.doc_dir).resolve()),
        "splits": split_counts,
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
