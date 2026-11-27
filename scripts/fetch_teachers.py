#!/usr/bin/env python3
"""Download Stage D teacher embedding models into data/models/.

Usage: python scripts/fetch_teachers.py [--only 8b|0.6b]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "data" / "models"

TEACHERS = {
    "8b": "Qwen/Qwen3-Embedding-8B",
    "0.6b": "Qwen/Qwen3-Embedding-0.6B",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="", choices=["", "8b", "0.6b"])
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    todo = {args.only: TEACHERS[args.only]} if args.only else TEACHERS
    for key, repo in todo.items():
        dest = OUT / repo.split("/")[-1]
        print(f"[{key}] {repo} -> {dest}", flush=True)
        path = snapshot_download(repo_id=repo, local_dir=str(dest))
        print(f"[{key}] done: {path}", flush=True)
    print("ALL TEACHERS DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
