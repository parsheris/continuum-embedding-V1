#!/usr/bin/env python3
"""Build Stage B contrastive pairs from available HF datasets.

Current sources:
  - codesearchnet_docstrings: CoIR CodeSearchNet train qrels
  - stackoverflow_qa: flax-sentence-embeddings StackExchange title/body

Outputs JSONL rows: {"query": ..., "doc": ..., "source": ..., ...}
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from continuum.data.denylist import make_filter

CSN_REPO = "CoIR-Retrieval/CodeSearchNet"
CSN_LANGS = ["python", "go", "java", "javascript", "php", "ruby"]
SE_REPO = "flax-sentence-embeddings/stackexchange_title_body_jsonl"
SE_SITES = [
    "security.stackexchange.com",
    "serverfault.com",
    "unix.stackexchange.com",
    "superuser.com",
    "askubuntu.com",
    "crypto.stackexchange.com",
]
SECDATA_GLOB = (
    "data/raw/cache/secdata-raw-git/sources_manifest.json/raw_docs_chunk_*.jsonl"
)
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)
CVE_SOURCES = {
    "exploitdb",
    "github_advisory",
    "metasploit",
    "sigma_rule",
    "yara_rule",
    "github_deep",
    "atomic_red_team",
    "nuclei",
}


def _pick(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return ""


def build_codesearchnet(out_path: Path, max_pairs: int | None) -> int:
    from datasets import load_dataset

    written = 0
    seen: set[tuple[str, str]] = set()
    with open(out_path, "w", encoding="utf-8") as out:
        for lang in CSN_LANGS:
            if max_pairs is not None and written >= max_pairs:
                break
            print(f"  codesearchnet {lang}")
            try:
                corpus = load_dataset(CSN_REPO, f"{lang}-corpus", split="corpus")
                queries = load_dataset(CSN_REPO, f"{lang}-queries", split="queries")
                qrels = load_dataset(CSN_REPO, f"{lang}-qrels", split="train")
            except Exception as exc:
                print(f"    SKIP {lang}: {type(exc).__name__}: {str(exc)[:160]}")
                continue
            corpus_map = {_pick(r, ["_id", "id"]): _pick(r, ["text"]) for r in corpus}
            query_map = {_pick(r, ["_id", "id"]): _pick(r, ["text"]) for r in queries}
            lang_written = 0
            for row in qrels:
                if max_pairs is not None and written >= max_pairs:
                    break
                qid = _pick(row, ["query-id", "query_id", "qid"])
                did = _pick(row, ["corpus-id", "corpus_id", "doc_id"])
                code = query_map.get(qid, "")
                docstring = corpus_map.get(did, "").strip()
                if len(code) < 20 or len(docstring) < 20:
                    continue
                if docstring in code:
                    code = code.replace(docstring, "", 1)
                code = re.sub(
                    r'(?s)^(\s*(?:async\s+)?(?:def|class)\b[^\n]*\n\s*)'
                    r'(?:[rubfRUBF]*)(?:""".*?"""|\'\'\'.*?\'\'\')',
                    r"\1",
                    code,
                    count=1,
                )
                query, doc = docstring, code.strip()
                if len(query) < 20 or len(doc) < 20:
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
                            "source": "codesearchnet_docstrings",
                            "lang": lang,
                            "score": float(row.get("score", 1)),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
                lang_written += 1
            print(f"    wrote {lang_written:,} pairs (total {written:,})")
    return written


def build_stackexchange(
    out_path: Path, max_pairs: int | None, sites: list[str]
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
        for site in sites:
            if max_pairs is not None and written >= max_pairs:
                break
            print(f"  stackexchange {site}")
            filename = f"{site}.jsonl.gz"
            url = hf_hub_url(SE_REPO, filename=filename, repo_type="dataset")
            site_written = 0
            req = urllib.request.Request(url, headers=headers)
            try:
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
                            key = (title[:500], body[:500])
                            if key in seen:
                                continue
                            seen.add(key)
                            out.write(
                                json.dumps(
                                    {
                                        "query": title,
                                        "doc": body,
                                        "source": "stackoverflow_qa",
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


def build_cve_pairs(
    out_path: Path, max_pairs: int | None, secdata_glob: str = SECDATA_GLOB
) -> int:
    nvd: dict[str, str] = {}
    others: dict[str, list[tuple[str, str]]] = {}
    paths = sorted(glob.glob(secdata_glob))
    if not paths:
        raise FileNotFoundError(secdata_glob)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(row.get("text") or "")
                if len(text) < 80:
                    continue
                ids = {m.upper() for m in CVE_RE.findall(text)}
                if not ids:
                    continue
                source = str(row.get("source") or "unknown")
                if source == "nvd":
                    for cve in ids:
                        nvd.setdefault(cve, text)
                elif source in CVE_SOURCES:
                    for cve in ids:
                        bucket = others.setdefault(cve, [])
                        if len(bucket) >= 20:
                            continue
                        if any(t == text for _, t in bucket):
                            continue
                        bucket.append((source, text))
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for cve in sorted(nvd):
            if max_pairs is not None and written >= max_pairs:
                break
            query = nvd[cve]
            for source, doc in others.get(cve, []):
                if max_pairs is not None and written >= max_pairs:
                    break
                out.write(
                    json.dumps(
                        {
                            "query": query,
                            "doc": doc,
                            "source": "cve_patch_pairs",
                            "cve": cve,
                            "doc_source": source,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    print(f"  cve_patch_pairs: {len(nvd):,} CVEs, wrote {written:,} pairs")
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="data/stage_b")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["codesearchnet", "stackexchange"],
        choices=["codesearchnet", "stackexchange", "cve"],
    )
    p.add_argument("--max-pairs-per-source", type=int, default=None)
    p.add_argument("--se-sites", nargs="+", default=SE_SITES)
    p.add_argument("--secdata-glob", default=SECDATA_GLOB)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    if "codesearchnet" in args.sources:
        path = out_dir / "codesearchnet_docstrings.jsonl"
        n = build_codesearchnet(path, args.max_pairs_per_source)
        print(f"codesearchnet_docstrings: {n:,} -> {path}")
        total += n
    if "stackexchange" in args.sources:
        path = out_dir / "stackoverflow_qa.jsonl"
        n = build_stackexchange(path, args.max_pairs_per_source, args.se_sites)
        print(f"stackoverflow_qa: {n:,} -> {path}")
        total += n
    if "cve" in args.sources:
        path = out_dir / "cve_patch_pairs.jsonl"
        n = build_cve_pairs(path, args.max_pairs_per_source, args.secdata_glob)
        print(f"cve_patch_pairs: {n:,} -> {path}")
        total += n
    print(f"wrote {total:,} pairs -> {out_dir}")


if __name__ == "__main__":
    main()
