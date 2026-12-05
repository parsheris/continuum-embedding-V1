#!/usr/bin/env python3
"""Build additional Stage B pairs from CommitPackFT and FineWiki.

Outputs JSONL rows with query/doc/source and metadata. These complement
scripts/prepare_stage_b.py (CodeSearchNet, StackExchange, CVE).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

COMMITPACK_REPO = "bigcode/commitpackft"
COMMITPACK_LANGS = [
    "python",
    "javascript",
    "typescript",
    "java",
    "go",
    "rust",
    "c",
    "c++",
    "php",
    "ruby",
    "c#",
    "shell",
    "sql",
]
FINE_WIKI_REPO = "HuggingFaceFW/finewiki"
FINE_WIKI_LANGS = [
    "en",
    "de",
    "fr",
    "es",
    "ru",
    "ja",
    "zh",
    "pt",
    "it",
    "ar",
    "fa",
    "ko",
    "pl",
    "nl",
    "tr",
    "vi",
    "id",
    "uk",
    "he",
    "hi",
]


def _pick(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return ""


def build_commitpackft(
    out_path: Path, max_pairs: int | None, langs: list[str]
) -> int:
    from huggingface_hub import get_token, hf_hub_url

    denied = make_filter()
    headers = {"User-Agent": "continuum-stage-b/1.0"}
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    written = 0
    seen: set[tuple[str, str]] = set()
    with open(out_path, "w", encoding="utf-8") as out:
        for lang in langs:
            if max_pairs is not None and written >= max_pairs:
                break
            print(f"  commitpackft {lang}")
            url = hf_hub_url(
                COMMITPACK_REPO, filename=f"data/{lang}/data.jsonl", repo_type="dataset"
            )
            lang_written = 0
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for raw in resp:
                        if max_pairs is not None and written >= max_pairs:
                            break
                        try:
                            row = json.loads(raw)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        query = _pick(row, ["subject", "message"]).strip()
                        if not query:
                            continue
                        query = query.splitlines()[0].strip()
                        doc = _pick(row, ["new_contents", "old_contents"]).strip()
                        if len(query) < 10 or len(doc) < 100:
                            continue
                        if denied(query) or denied(doc):
                            continue
                        doc = doc[:20_000]
                        key = (query[:500], doc[:500])
                        if key in seen:
                            continue
                        seen.add(key)
                        out.write(
                            json.dumps(
                                {
                                    "query": query,
                                    "doc": doc,
                                    "source": "the_stack_commit_pairs",
                                    "lang": row.get("lang") or lang,
                                    "commit": row.get("commit") or "",
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        written += 1
                        lang_written += 1
            except Exception as exc:
                print(f"    SKIP {lang}: {type(exc).__name__}: {str(exc)[:160]}")
                continue
            print(f"    wrote {lang_written:,} pairs (total {written:,})")
    return written


def build_finewiki(
    out_path: Path,
    max_pairs: int | None,
    langs: list[str],
    per_lang: int,
) -> int:
    from datasets import load_dataset

    denied = make_filter()
    written = 0
    seen: set[tuple[str, str]] = set()
    with open(out_path, "w", encoding="utf-8") as out:
        for lang in langs:
            if max_pairs is not None and written >= max_pairs:
                break
            print(f"  finewiki {lang}")
            try:
                ds = load_dataset(
                    FINE_WIKI_REPO, lang, split="train", streaming=True
                )
            except Exception as exc:
                print(f"    SKIP {lang}: {type(exc).__name__}: {str(exc)[:160]}")
                continue
            lang_written = 0
            for row in ds:
                if max_pairs is not None and written >= max_pairs:
                    break
                if lang_written >= per_lang:
                    break
                query = str(row.get("title") or "").strip()
                doc = str(row.get("text") or "").strip()
                if len(query) < 3 or len(doc) < 200:
                    continue
                if denied(query) or denied(doc):
                    continue
                doc = doc[:20_000]
                key = (query[:500], doc[:500])
                if key in seen:
                    continue
                seen.add(key)
                out.write(
                    json.dumps(
                        {
                            "query": query,
                            "doc": doc,
                            "source": "finewiki_title_body",
                            "lang": lang,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
                lang_written += 1
            print(f"    wrote {lang_written:,} pairs (total {written:,})")
            del ds
    return written


def build_fineweb(out_path: Path, max_pairs: int | None) -> int:
    from datasets import load_dataset

    denied = make_filter()
    written = 0
    seen: set[tuple[str, str]] = set()
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True
    )
    with open(out_path, "w", encoding="utf-8") as out:
        for row in ds:
            if max_pairs is not None and written >= max_pairs:
                break
            text = str(row.get("text") or "").strip()
            if len(text) < 300:
                continue
            if "\n" in text:
                title, body = text.split("\n", 1)
            else:
                title, body = "", text
            title, body = title.strip(), body.strip()
            if len(title) < 5 or len(title) > 200 or len(body) < 200:
                continue
            if denied(title) or denied(body):
                continue
            body = body[:20_000]
            key = (title[:500], body[:500])
            if key in seen:
                continue
            seen.add(key)
            out.write(
                json.dumps(
                    {
                        "query": title,
                        "doc": body,
                        "source": "fineweb_title_body",
                        "url": row.get("url") or "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
            if written % 100_000 == 0:
                print(f"    fineweb {written:,}")
    return written


def build_stackexchange_all(out_path: Path, max_pairs: int | None) -> int:
    from huggingface_hub import get_token, hf_hub_url, list_repo_files

    repo = "flax-sentence-embeddings/stackexchange_title_body_jsonl"
    skip = {
        "stackoverflow.com-Posts.jsonl.gz",
        "security.stackexchange.com.jsonl.gz",
        "serverfault.com.jsonl.gz",
        "unix.stackexchange.com.jsonl.gz",
        "superuser.com.jsonl.gz",
        "askubuntu.com.jsonl.gz",
        "crypto.stackexchange.com.jsonl.gz",
    }
    files = [
        f
        for f in list_repo_files(repo, repo_type="dataset")
        if f.endswith(".jsonl.gz") and f not in skip
    ]
    denied = make_filter()
    headers = {"User-Agent": "continuum-stage-b/1.0"}
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    written = 0
    seen: set[tuple[str, str]] = set()
    with open(out_path, "w", encoding="utf-8") as out:
        for filename in sorted(files):
            if max_pairs is not None and written >= max_pairs:
                break
            site = filename.removesuffix(".jsonl.gz")
            print(f"  stackexchange {site}")
            url = hf_hub_url(repo, filename=filename, repo_type="dataset")
            site_written = 0
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    with gzip.GzipFile(fileobj=resp) as gz:
                        for raw in gz:
                            if max_pairs is not None and written >= max_pairs:
                                break
                            try:
                                row = json.loads(raw)
                            except (json.JSONDecodeError, UnicodeDecodeError):
                                continue
                            parts = row.get("texts") or row.get("text")
                            if not isinstance(parts, list) or len(parts) < 2:
                                continue
                            title, body = str(parts[0]).strip(), str(parts[1]).strip()
                            if len(title) < 10 or len(body) < 100:
                                continue
                            if denied(title) or denied(body):
                                continue
                            body = body[:20_000]
                            key = (title[:500], body[:500])
                            if key in seen:
                                continue
                            seen.add(key)
                            out.write(
                                json.dumps(
                                    {
                                        "query": title,
                                        "doc": body,
                                        "source": "stackexchange_qa",
                                        "site": site,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            written += 1
                            site_written += 1
            except Exception as exc:
                print(f"    SKIP {site}: {type(exc).__name__}: {str(exc)[:160]}")
                continue
            print(f"    wrote {site_written:,} pairs (total {written:,})")
    return written


def build_stackoverflow(
    out_path: Path, max_pairs: int | None, skip_pairs: int = 0
) -> int:
    from huggingface_hub import hf_hub_download

    denied = make_filter()
    path = hf_hub_download(
        "flax-sentence-embeddings/stackexchange_title_body_jsonl",
        "stackoverflow.com-Posts.jsonl.gz",
        repo_type="dataset",
    )
    written = 0
    skipped = 0
    seen: set[tuple[str, str]] = set()
    with gzip.open(path, "rt", encoding="utf-8") as f, open(
        out_path, "w", encoding="utf-8"
    ) as out:
        for raw in f:
            if max_pairs is not None and written >= max_pairs:
                break
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            parts = row.get("texts") or row.get("text")
            if not isinstance(parts, list) or len(parts) < 2:
                continue
            title, body = str(parts[0]).strip(), str(parts[1]).strip()
            if len(title) < 10 or len(body) < 100:
                continue
            if denied(title) or denied(body):
                continue
            body = body[:20_000]
            key = (title[:500], body[:500])
            if key in seen:
                continue
            seen.add(key)
            if skipped < skip_pairs:
                skipped += 1
                continue
            out.write(
                json.dumps(
                    {
                        "query": title,
                        "doc": body,
                        "source": "stackoverflow_qa",
                        "site": "stackoverflow.com",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
            if written % 100_000 == 0:
                print(f"    stackoverflow {written:,}")
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="data/stage_b")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["commitpackft", "finewiki"],
        choices=["commitpackft", "finewiki", "stackoverflow", "stackexchange_all", "fineweb"],
    )
    p.add_argument("--max-pairs-per-source", type=int, default=None)
    p.add_argument("--skip-pairs", type=int, default=0)
    p.add_argument("--commitpack-langs", nargs="+", default=COMMITPACK_LANGS)
    p.add_argument("--finewiki-langs", nargs="+", default=FINE_WIKI_LANGS)
    p.add_argument("--finewiki-per-lang", type=int, default=300_000)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    if "commitpackft" in args.sources:
        path = out_dir / "the_stack_commit_pairs.jsonl"
        n = build_commitpackft(
            path, args.max_pairs_per_source, args.commitpack_langs
        )
        print(f"the_stack_commit_pairs: {n:,} -> {path}")
        total += n
    if "finewiki" in args.sources:
        path = out_dir / "finewiki_title_body.jsonl"
        n = build_finewiki(
            path,
            args.max_pairs_per_source,
            args.finewiki_langs,
            args.finewiki_per_lang,
        )
        print(f"finewiki_title_body: {n:,} -> {path}")
        total += n
    if "fineweb" in args.sources:
        path = out_dir / "fineweb_title_body.jsonl"
        n = build_fineweb(path, args.max_pairs_per_source)
        print(f"fineweb_title_body: {n:,} -> {path}")
        total += n
    if "stackexchange_all" in args.sources:
        path = out_dir / "stackexchange_all.jsonl"
        n = build_stackexchange_all(path, args.max_pairs_per_source)
        print(f"stackexchange_all: {n:,} -> {path}")
        total += n
    if "stackoverflow" in args.sources:
        path = out_dir / "stackoverflow_full.jsonl"
        n = build_stackoverflow(
            path, args.max_pairs_per_source, args.skip_pairs
        )
        print(f"stackoverflow_full: {n:,} -> {path}")
        total += n
    print(f"wrote {total:,} extra pairs -> {out_dir}")


if __name__ == "__main__":
    main()
