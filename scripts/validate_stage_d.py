#!/usr/bin/env python3
"""Validate Stage D inputs, mined negatives, and teacher embedding shards."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--mined", required=True)
    parser.add_argument("--query-dir", default=None)
    parser.add_argument("--doc-dir", default=None)
    parser.add_argument("--expect-negatives", type=int, default=7)
    parser.add_argument("--max-score-violations", type=int, default=10_000)
    parser.add_argument("--write-sha256", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    input_rows = 0
    mined_rows = 0
    sources: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    score_violations = 0
    max_pos_id = -1
    max_neg_id = -1

    with open(args.inputs, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            input_rows += 1
            if not row.get("query") or not row.get("positive"):
                errors.append(f"input row {input_rows} missing query/positive")

    with open(args.mined, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            mined_rows += 1
            sources[row.get("source", "")] += 1
            splits[row.get("split", "")] += 1
            query = row.get("query", "")
            positive = row.get("positive", "")
            negatives = row.get("negatives") or []
            scores = row.get("teacher_negative_scores") or []
            pos_id = row.get("positive_id")
            neg_ids = row.get("negative_ids") or []

            if not query or not positive:
                errors.append(f"row {mined_rows}: missing query/positive")
            if not isinstance(pos_id, int):
                errors.append(f"row {mined_rows}: positive_id is not an integer")
            else:
                max_pos_id = max(max_pos_id, pos_id)
            if len(neg_ids) != len(negatives):
                errors.append(f"row {mined_rows}: id/negative length mismatch")
            if isinstance(pos_id, int) and pos_id in neg_ids:
                errors.append(f"row {mined_rows}: positive_id is in negative_ids")
            if len(set(neg_ids)) != len(neg_ids):
                errors.append(f"row {mined_rows}: duplicate negative_ids")
            if any(not isinstance(j, int) or j < 0 for j in neg_ids):
                errors.append(f"row {mined_rows}: invalid negative_ids")
            else:
                max_neg_id = max(max_neg_id, max(neg_ids, default=-1))
            if len(negatives) != args.expect_negatives:
                errors.append(
                    f"row {mined_rows}: {len(negatives)} negatives, "
                    f"expected {args.expect_negatives}"
                )
            if len(scores) != len(negatives):
                errors.append(f"row {mined_rows}: score/negative length mismatch")
            if positive in negatives:
                errors.append(f"row {mined_rows}: positive is in negatives")
            if any(query and query in negative for negative in negatives):
                errors.append(f"row {mined_rows}: query is in a negative")
            if len(set(negatives)) != len(negatives):
                errors.append(f"row {mined_rows}: duplicate negatives")
            pos_score = row.get("teacher_positive_score")
            if pos_score is not None and scores:
                if max(scores) > pos_score:
                    score_violations += 1

    if input_rows != mined_rows:
        errors.append(f"input rows {input_rows} != mined rows {mined_rows}")
    if max_pos_id >= mined_rows:
        errors.append(f"positive_id {max_pos_id} out of range for {mined_rows} rows")
    if max_neg_id >= mined_rows:
        errors.append(f"negative_id {max_neg_id} out of range for {mined_rows} rows")
    if score_violations > args.max_score_violations:
        errors.append(
            f"{score_violations} rows have a negative score above positive"
        )
    elif score_violations:
        warnings.append(
            f"{score_violations} rows have a negative score above positive"
        )

    shard_rows = {}
    for label, directory, prefix in (
        ("queries", args.query_dir, "query"),
        ("docs", args.doc_dir, "positive"),
    ):
        if not directory:
            continue
        manifest_path = Path(directory) / "manifest.json"
        if not manifest_path.exists():
            errors.append(f"missing {manifest_path}")
            continue
        manifest = json.loads(manifest_path.read_text())
        shard_rows[label] = manifest.get("rows")
        if manifest.get("rows") != mined_rows:
            errors.append(
                f"{label} manifest rows {manifest.get('rows')} != mined {mined_rows}"
            )
        dim = manifest.get("dim")
        if dim is None:
            errors.append(f"{label} manifest has no dim")
            continue
        files = sorted(glob.glob(str(Path(directory) / f"{prefix}_*.npy")))
        total = 0
        for path in files:
            arr = np.load(path, mmap_mode="r")
            total += arr.shape[0]
            if arr.shape[1] != dim:
                errors.append(f"{path}: dim {arr.shape[1]} != {dim}")
            if not np.isfinite(arr[: min(8, arr.shape[0])]).all():
                errors.append(f"{path}: non-finite values")
            norm = np.linalg.norm(
                arr[: min(8, arr.shape[0])].astype(np.float32), axis=1
            )
            if not np.allclose(norm, 1.0, atol=2e-2):
                errors.append(f"{path}: embeddings are not normalized")
        if total != mined_rows:
            errors.append(f"{label} shards rows {total} != mined {mined_rows}")

    print(
        json.dumps(
            {
                "input_rows": input_rows,
                "mined_rows": mined_rows,
                "sources": dict(sources),
                "splits": dict(splits),
                "score_violations": score_violations,
                "teacher_shard_rows": shard_rows,
                "warnings": warnings,
                "errors": errors,
            },
            indent=2,
        )
    )

    if args.write_sha256:
        paths = [Path(args.inputs), Path(args.mined)]
        for directory, prefix in ((args.query_dir, "query"), (args.doc_dir, "positive")):
            if directory:
                paths += [
                    Path(p)
                    for p in glob.glob(str(Path(directory) / f"{prefix}_*.npy"))
                ]
        sums = {str(path): sha256(path) for path in paths if path.exists()}
        (Path(args.mined).parent / "SHA256SUMS.json").write_text(
            json.dumps(sums, indent=2) + "\n"
        )

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
