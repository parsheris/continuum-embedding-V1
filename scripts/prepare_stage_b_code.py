#!/usr/bin/env python3
"""Extract code/docstring pairs from HuggingFaceCode/stack-v3-train.

Python uses ast; other languages use doc-comment heuristics. Output rows:
{"query": docstring/comment, "doc": code, "source": "stack_v3_docstrings"}
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

REPO = "HuggingFaceCode/stack-v3-train"
PYTHON_LANGS = {"Python"}
BLOCK_COMMENT_LANGS = {
    "JavaScript",
    "TypeScript",
    "TSX",
    "Java",
    "C",
    "C++",
    "C#",
    "PHP",
    "Kotlin",
    "Swift",
    "Scala",
    "Dart",
}
LINE_COMMENT_LANGS = {"Go", "Rust", "Ruby"}
FUNC_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:func|fn|def|class|function)\b"
)
BOILERPLATE = (
    "copyright",
    "all rights reserved",
    "spdx-license",
    "licensed under",
    "license",
    "permission is hereby granted",
)


def _clean_comment(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        line = line.lstrip("/*").lstrip("*").strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def _useful(query: str) -> bool:
    low = query.lower()
    if any(token in low for token in BOILERPLATE):
        return False
    if len(query) < 30 or len(query) > 3000:
        return False
    return len(query.split()) >= 5


def extract_python(content: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(content)
    except (SyntaxError, ValueError, MemoryError):
        return
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        doc = ast.get_docstring(node, clean=True)
        if not doc or not _useful(doc):
            continue
        segment = ast.get_source_segment(content, node)
        if not segment or len(segment) < 80:
            continue
        yield doc[:3000], segment[:20_000]


def extract_block_comments(content: str):
    pos = 0
    while True:
        start = content.find("/**", pos)
        if start < 0:
            return
        end = content.find("*/", start + 3)
        if end < 0:
            return
        pos = end + 2
        query = _clean_comment(content[start + 3 : end])
        if not _useful(query):
            continue
        snippet = content[pos : pos + 12_000]
        snippet = "\n".join(snippet.splitlines()[:100]).strip()
        if len(snippet) < 80:
            continue
        yield query[:3000], snippet[:20_000]


def extract_line_comments(content: str):
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if not (stripped.startswith("//") or stripped.startswith("#")):
            i += 1
            continue
        j = i
        comments = []
        while j < len(lines):
            cur = lines[j].lstrip()
            if cur.startswith("//") or cur.startswith("#"):
                comments.append(cur)
                j += 1
            else:
                break
        if len(comments) >= 2 and j < len(lines) and FUNC_RE.match(lines[j]):
            query = _clean_comment("\n".join(comments))
            if _useful(query):
                doc = "\n".join(lines[j : j + 100]).strip()[:20_000]
                if len(doc) >= 80:
                    yield query[:3000], doc
        i = max(j, i + 1)


def extract(content: str, language: str):
    if language in PYTHON_LANGS:
        yield from extract_python(content)
    elif language in BLOCK_COMMENT_LANGS:
        yield from extract_block_comments(content)
    elif language in LINE_COMMENT_LANGS:
        yield from extract_line_comments(content)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/stage_b/stack_v3_docstrings.jsonl")
    p.add_argument("--max-pairs", type=int, default=2_000_000)
    p.add_argument("--max-file-bytes", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset

    denied = make_filter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    written = 0
    repos = 0
    files = 0
    ds = load_dataset(REPO, split="train", streaming=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for row in ds:
            if written >= args.max_pairs:
                break
            repos += 1
            for f in row.get("files") or []:
                if written >= args.max_pairs:
                    break
                if f.get("is_vendor"):
                    continue
                language = str(f.get("language") or "")
                if language not in PYTHON_LANGS | BLOCK_COMMENT_LANGS | LINE_COMMENT_LANGS:
                    continue
                if (f.get("size_bytes") or 0) > args.max_file_bytes:
                    continue
                content = str(f.get("content") or "")
                if len(content) < 100 or len(content) > args.max_file_bytes:
                    continue
                files += 1
                for query, doc in extract(content, language):
                    if written >= args.max_pairs:
                        break
                    if denied(query) or denied(doc):
                        continue
                    key = (query[:500], doc[:500])
                    if key in seen:
                        continue
                    seen.add(key)
                    out.write(
                        json.dumps(
                            {
                                "query": query,
                                "doc": doc,
                                "source": "stack_v3_docstrings",
                                "lang": language,
                                "path": f.get("file_path") or "",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1
            if repos % 500 == 0:
                print(
                    f"  repos={repos:,} files={files:,} pairs={written:,}",
                    flush=True,
                )
    print(f"wrote {written:,} pairs -> {out_path}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
