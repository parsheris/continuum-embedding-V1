#!/usr/bin/env python3
"""Fetch + sample corpora for tokenizer training & Stage A MLM.

Outputs plain-text files under data/raw/tokenizer/{code,cyber,multilingual,english,systems}/
One document per line (tokenizer training format).

Usage:
    python scripts/fetch_corpora.py --stage tokenizer          # ~8B token sample mix
    python scripts/fetch_corpora.py --stage mlm --override     # larger Stage A dump
    python scripts/fetch_corpora.py --only code,cyber          # subset of sources

Requires: HF token for gated sets (stack-v3 if gated, RedSage-CFW).
Ungated sets: FineWeb-Edu, OpenWebMath, Primus-FineWeb, FineWiki, NVD, MITRE.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

try:
    from denylist_util import load_cve_denylist, load_text_hashes, make_filter, text_hash
except ImportError:  # running as module from repo root
    from scripts.denylist_util import load_cve_denylist, load_text_hashes, make_filter, text_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "data" / "raw" / "tokenizer"

# ---------------------------------------------------------------------------
# Sampling budgets (approx tokens; 1 token ~ 4 chars English, ~3 code, ~2 CJK)
# For tokenizer training we sample *characters* and let BPE see the raw text.
# Budgets below are doc-count targets tuned to approximate the token shares.
#
# Stage A (MLM) expansion 2026-11: code raised 1.2M -> 4M docs and five new
# sources added (secdata, dclm, pes2o, fineweb2, stackexchange) to close the
# ~6B-token gap to configs/data.yaml total_tokens=8B. Tokenizer stays frozen
# at v3.1 — extra data feeds Stage A only, never a tokenizer retrain.
# ---------------------------------------------------------------------------

TOKENIZER_BUDGET = {
    # share, max_docs  (docs sized ~500-2000 tokens each on average)
    "code": (0.35, 4_000_000),
    "cyber": (0.20, 400_000),
    "multilingual": (0.25, 700_000),
    "english": (0.15, 350_000),
    "systems": (0.05, 80_000),
    # Stage A expansion sources (their own outputs; shares are indicative)
    "secdata": (0.18, 3_800_000),   # deardaniel/secdata-raw minus denylist
    "dclm": (0.10, 1_500_000),      # mlfoundations/dclm-baseline-1.0 shards
    "pes2o": (0.05, 800_000),       # allenai/peS2o v3 (scientific)
    "fineweb2": (0.10, 700_000),    # HuggingFaceFW/fineweb-2 top-19 langs
    "stackexchange": (0.05, 500_000),  # flax SE title+body (tech sites)
}

# Languages for FineWiki multilingual sampling (top by text volume, skip bot-heavy wikis)
FINEWIKI_LANGS = [
    "en", "de", "fr", "es", "ru", "it", "ja", "zh", "pl", "uk",
    "pt", "ar", "tr", "fa", "vi", "ko", "nl", "cs", "el", "hu",
]

# Stack v3 languages to sample for code
STACK_V3_LANGS = [
    "Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "C", "C++",
    "Ruby", "PHP", "C#", "Shell", "HTML", "CSS", "SQL", "Swift", "Kotlin",
]


def write_lines(path: Path, lines, remaining: int) -> int:
    """Append up to `remaining` lines. Returns count actually written."""
    if remaining <= 0:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            line = line.strip().replace("\n", " ").replace("\r", " ")
            if len(line) < 20:
                continue
            f.write(line + "\n")
            n += 1
            if n >= remaining:
                break
    return n


def write_jsonl(path: Path, docs, remaining: int) -> int:
    """Append up to `remaining` docs as JSONL, PRESERVING whitespace/newlines/tabs.

    Only normalization: \\r\\n / \\r -> \\n (line-ending hygiene).
    One {"text": ...} object per line; embedded newlines are JSON-escaped.
    """
    if remaining <= 0:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for doc in docs:
            doc = doc.replace("\r\n", "\n").replace("\r", "\n")
            if len(doc) < 20:
                continue
            f.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
            n += 1
            if n >= remaining:
                break
    return n


def count_existing(path: Path) -> int:
    """Count lines already written (for resume)."""
    if not path.exists():
        return 0
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


# ---------------------------------------------------------------------------
# CODE — The Stack v3 (HuggingFaceCode/stack-v3-train), stream per language
# ---------------------------------------------------------------------------

def fetch_code(limit: int) -> None:
    """Stack v3-train: repo-grouped rows; files[] with content+language.

    Writes JSONL (one {"text": ...} per line) preserving raw whitespace —
    newlines/tabs/indentation are critical for atomic whitespace tokens.
    """
    out = OUT_ROOT / "code" / "stack_v3.jsonl"
    target_langs = {l.lower() for l in STACK_V3_LANGS}
    already = count_existing(out)
    if already >= limit:
        print(f"  [code] already have {already:,} >= {limit:,}, skipping")
        return
    remaining_total = limit - already
    per_lang_target = max(1, remaining_total // len(target_langs))
    counts: dict[str, int] = {l: 0 for l in target_langs}
    total = already
    print(f"  [code] resuming: {already:,} existing, target +{remaining_total:,} ({per_lang_target}/lang)")
    try:
        ds = load_dataset("HuggingFaceCode/stack-v3-train", split="train", streaming=True)
    except Exception as e:
        print(f"    SKIP stack-v3: {e}")
        return
    for row in tqdm(ds, desc="    stack-v3 repos", mininterval=30):
        files = row.get("files") or []
        buf: list[tuple[str, str]] = []  # (lang, content)
        for f in files:
            lang = (f.get("language") or "").lower()
            if lang not in target_langs:
                continue
            if counts[lang] >= per_lang_target:
                continue
            content = f.get("content") or ""
            if len(content) < 40:
                continue
            buf.append((lang, content[:8000]))
        if buf:
            n = write_jsonl(out, [c for _, c in buf], max(0, limit - total))
            # attribute up to n written docs to their langs (write_jsonl may drop shorts)
            for (lang, _), written in zip(buf, [1] * n):
                counts[lang] += written
            total += n
        if all(counts[l] >= per_lang_target for l in target_langs):
            break
    print(f"  [code] total now {total:,} docs -> {out}")
    for l, c in sorted(counts.items(), key=lambda x: -x[1])[:8]:
        print(f"    +{l}: {c:,}")


# ---------------------------------------------------------------------------
# CYBER — Primus-FineWeb (trendmicro-ailab) + RedSage-CFW + NVD + MITRE
# ---------------------------------------------------------------------------

def fetch_cyber(limit: int) -> None:
    out = OUT_ROOT / "cyber" / "cyber_corpus.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [cyber] already have {already:,} >= {limit:,}, skipping")
        return
    total = already

    # Explicit sub-budgets over the REMAINING budget so streaming sources
    # can't starve the structured ones (NVD / MITRE) on a fresh or resumed run.
    remaining = max(0, limit - already)
    primus_limit = int(remaining * 0.45)
    redsage_limit = int(remaining * 0.35)
    nvd_limit = int(remaining * 0.15)
    mitre_limit = max(0, remaining - primus_limit - redsage_limit - nvd_limit)

    # Primus-FineWeb (ungated mirror) — field is "content"
    print(f"  [cyber] Primus-FineWeb (budget {primus_limit:,} of remaining {remaining:,})")
    try:
        ds = load_dataset("trendmicro-ailab/Primus-FineWeb", split="train", streaming=True)
        buf = []
        primus_n = 0
        for row in tqdm(ds, desc="    primus", mininterval=30):
            text = row.get("content", "")
            if len(text) < 50:
                continue
            buf.append(text[:6000])
            if len(buf) >= 500:
                primus_n += write_lines(out, buf, primus_limit - primus_n)
                buf = []
                if primus_n >= primus_limit:
                    break
        primus_n += write_lines(out, buf, primus_limit - primus_n)
        total += primus_n
    except Exception as e:
        print(f"    SKIP primus: {e}")

    # RedSage-CFW (gated; 5 chunks)
    print(f"  [cyber] RedSage-CFW (budget {redsage_limit:,})")
    redsage_n = 0
    for chunk in range(1, 6):
        remaining = redsage_limit - redsage_n
        if remaining <= 0:
            break
        try:
            ds = load_dataset("RISys-Lab/RedSage-CFW", name=f"chunk_{chunk}", split="train", streaming=True)
            buf = []
            chunk_n = 0
            for row in tqdm(ds, desc=f"    redsage c{chunk}", mininterval=30):
                text = row.get("text", "")
                if len(text) < 50:
                    continue
                buf.append(text[:6000])
                if len(buf) >= 500:
                    chunk_n += write_lines(out, buf, remaining - chunk_n)
                    buf = []
                    if chunk_n >= remaining:
                        break
            chunk_n += write_lines(out, buf, remaining - chunk_n)
            redsage_n += chunk_n
            total += chunk_n
        except Exception as e:
            print(f"    SKIP redsage chunk_{chunk}: {e}")

    # NVD CVE descriptions (structured, free API)
    nvd_budget = nvd_limit
    if nvd_budget > 0:
        print("  [cyber] NVD CVE feed")
        try:
            import time as _time
            import urllib.request
            cve_lines: list[str] = []
            seen: set[str] = set()
            start_index = 0
            # The date-filtered endpoint 404s now; page the full feed instead.
            while len(cve_lines) < nvd_budget:
                url = (
                    "https://services.nvd.nist.gov/rest/json/cves/2.0"
                    f"?resultsPerPage=2000&startIndex={start_index}"
                )
                req = urllib.request.Request(url, headers={"User-Agent": "continuum-embedding/1.0"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read())
                except Exception as e:
                    print(f"    NVD startIndex={start_index} failed: {e}")
                    break
                vulns = data.get("vulnerabilities", [])
                if not vulns:
                    break
                for vuln in vulns:
                    cve = vuln.get("cve", {})
                    cve_id = cve.get("id", "")
                    if not cve_id or cve_id in seen:
                        continue
                    seen.add(cve_id)
                    descs = cve.get("descriptions", [])
                    desc = next((d["value"] for d in descs if d.get("lang") == "en"), "")
                    if desc:
                        cve_lines.append(f"{cve_id}: {desc}")
                    if len(cve_lines) >= nvd_budget:
                        break
                total_results = data.get("totalResults", 0)
                start_index += len(vulns)
                print(f"    NVD: {len(cve_lines):,}/{nvd_budget:,} docs (scanned {start_index:,}/{total_results:,})")
                if start_index >= total_results:
                    break
                _time.sleep(0.6)  # stay under the public rate limit
            total += write_lines(out, cve_lines, nvd_budget)
        except Exception as e:
            print(f"    SKIP nvd: {e}")

    # MITRE ATT&CK STIX (technique names + descriptions)
    print("  [cyber] MITRE ATT&CK")
    try:
        import urllib.request
        url = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
        with urllib.request.urlopen(url, timeout=120) as resp:
            attack = json.loads(resp.read())
        attack_lines = []
        for obj in attack.get("objects", []):
            if obj.get("type") == "attack-pattern":
                name = obj.get("name", "")
                desc = obj.get("description", "")
                if name and desc:
                    attack_lines.append(f"{name}: {desc}")
        total += write_lines(out, attack_lines, max(0, limit - total))
        print(f"    ATT&CK: +{len(attack_lines)}")
    except Exception as e:
        print(f"    SKIP mitre: {e}")

    print(f"  [cyber] wrote {total} docs -> {out}")


# ---------------------------------------------------------------------------
# MULTILINGUAL — FineWiki top langs (stream)
# ---------------------------------------------------------------------------

def fetch_multilingual(limit: int) -> None:
    out = OUT_ROOT / "multilingual" / "finewiki.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [multilingual] already have {already:,} >= {limit:,}, skipping")
        return
    per_lang = max(1, limit // len(FINEWIKI_LANGS))
    total = already
    for lang in FINEWIKI_LANGS:
        print(f"  [multilingual] finewiki {lang} -> {per_lang}")
        try:
            # FineWiki configs are bare lang codes: "en", "de", ...
            ds = load_dataset("HuggingFaceFW/finewiki", name=lang, split="train", streaming=True)
        except Exception as e:
            print(f"    SKIP {lang}: {e}")
            continue
        lang_n = 0
        buf = []
        for row in tqdm(ds, desc=f"    {lang}", mininterval=30):
            text = row.get("text", "")
            if len(text) < 100:
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                lang_n += write_lines(out, buf, per_lang - lang_n)
                buf = []
                if lang_n >= per_lang:
                    break
        lang_n += write_lines(out, buf, per_lang - lang_n)
        total += lang_n
        if total >= limit:
            break
    print(f"  [multilingual] wrote {total:,} docs -> {out}")


# ---------------------------------------------------------------------------
# ENGLISH — FineWeb-Edu sample-10BT + OpenWebMath
# ---------------------------------------------------------------------------

def fetch_english(limit: int) -> None:
    out = OUT_ROOT / "english" / "english_corpus.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [english] already have {already:,} >= {limit:,}, skipping")
        return
    total = already

    # FineWeb-Edu sample-10BT (ungated)
    print("  [english] FineWeb-Edu sample-10BT")
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        buf = []
        edu_limit = int(limit * 0.6)
        edu_n = 0
        for row in tqdm(ds, desc="    fineweb-edu", mininterval=30):
            text = row.get("text", "")
            if len(text) < 100:
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                edu_n += write_lines(out, buf, edu_limit - edu_n)
                buf = []
                if edu_n >= edu_limit:
                    break
        edu_n += write_lines(out, buf, edu_limit - edu_n)
        total += edu_n
    except Exception as e:
        print(f"    SKIP fineweb-edu: {e}")

    # OpenWebMath (reasoning/math)
    print("  [english] OpenWebMath")
    try:
        ds = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
        buf = []
        math_limit = int(limit * 0.4)
        math_n = 0
        for row in tqdm(ds, desc="    open-web-math", mininterval=30):
            text = row.get("text", "")
            if len(text) < 100:
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                math_n += write_lines(out, buf, math_limit - math_n)
                buf = []
                if math_n >= math_limit:
                    break
        math_n += write_lines(out, buf, math_limit - math_n)
        total += math_n
    except Exception as e:
        print(f"    SKIP open-web-math: {e}")

    print(f"  [english] wrote {total:,} docs -> {out}")


# ---------------------------------------------------------------------------
# SYSTEMS — RFCs + NIST SP 800 + curated docs (small, high-value)
# ---------------------------------------------------------------------------

SYSTEMS_RFC_RANGE = range(1, 9001)  # sampled below
NIST_SP800_IDS = [
    "SP800-53", "SP800-61", "SP800-171", "SP800-207", "SP800-63B",
    "SP800-115", "SP800-137", "SP800-37", "SP800-34", "SP800-125",
]


def fetch_systems(limit: int) -> None:
    out = OUT_ROOT / "systems" / "systems_docs.jsonl"
    already = count_existing(out)
    if already >= limit:
        print(f"  [systems] already have {already:,} >= {limit:,}, skipping")
        return
    total = already
    docs: list[str] = []

    # IETF RFC text (plain, free) — RAW whitespace preserved
    print("  [systems] IETF RFCs (sample, raw)")
    import urllib.request
    rng = random.Random(42)
    # Cap RFCs at 70% of budget so NIST + curated docs always get their share.
    rfc_budget = int(limit * 0.70)
    sampled_rfc = rng.sample(range(1, 9200), min(2500, max(100, limit // 25)))
    rfc_n = 0
    for num in tqdm(sampled_rfc, desc="    rfc", mininterval=30):
        if rfc_n >= rfc_budget:
            break
        url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "continuum-embedding-tokenizer/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            # strip email-ish headers: take body after first blank line block; keep newlines
            body = text.split("\n\n", 2)[-1] if "\n\n" in text else text
            if len(body) > 200:
                docs.append(body[:8000])
                rfc_n += 1
        except Exception:
            continue
    print(f"    rfc: {rfc_n} docs (budget {rfc_budget:,})")

    # NIST SP 800 abstracts via NIST CSRC publications
    print("  [systems] NIST SP 800")
    for sp in NIST_SP800_IDS:
        url = f"https://csrc.nist.gov/pubs/sp/800/{sp.split('-')[1]}/final"
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            import re
            m = re.search(r'<div[^>]*class="[^"]*abstract[^"]*"[^>]*>(.*?)</div>', html, re.S | re.I)
            if m:
                abs_text = re.sub(r"<[^>]+>", " ", m.group(1))
                clean = " ".join(abs_text.split())
                if len(clean) > 100:
                    docs.append(f"NIST {sp}: {clean}")
        except Exception:
            continue

    # Kubernetes / Terraform / Linux kernel docs via GitHub raw — RAW markdown (newlines kept)
    print("  [systems] curated tech docs (raw)")
    CURATED_URLS = [
        ("Kubernetes overview", "https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/overview/_index.md"),
        ("Terraform introduction", "https://developer.hashicorp.com/terraform/intro"),
        ("Linux kernel syscalls intro", "https://raw.githubusercontent.com/torvalds/linux/master/Documentation/process/howto.rst"),
        ("Docker overview", "https://raw.githubusercontent.com/moby/moby/master/docs/reference/index.md"),
    ]
    for name, url in CURATED_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "continuum-embedding-tokenizer/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            if len(text) > 200:
                docs.append(f"{name}\n\n{text[:6000]}")
        except Exception:
            continue

    total += write_jsonl(out, docs, max(0, limit - total))
    print(f"  [systems] wrote {total:,} docs -> {out}")


# ---------------------------------------------------------------------------
# Stage A expansion (2026-11): secdata-raw, DCLM, peS2o, FineWeb2, StackExchange
# All apply the contamination denylist (data/raw/denylist/, built by fetch_evals).
# ---------------------------------------------------------------------------

def fetch_secdata(limit: int) -> None:
    """deardaniel/secdata-raw — 4M security docs (NVD full, ExploitDB, GHSA,
    RH/MSRC, security SE Q&A, kernel sec commits, YARA/Sigma, ATT&CK/CWE/CAPEC,
    security GitHub markdown). Raw whitespace preserved (JSONL)."""
    out = OUT_ROOT / "cyber" / "secdata_raw.jsonl"
    already = count_existing(out)
    if already >= limit:
        print(f"  [secdata] already have {already:,} >= {limit:,}, skipping")
        return
    denied = make_filter()
    n_cves = len(load_cve_denylist())
    n_hashes = len(load_text_hashes())
    print(f"  [secdata] denylist: {n_cves} CVEs, {n_hashes} text hashes")

    # Hub /resolve 404s on this repo (directory literally named
    # "sources_manifest.json"), so clone via git-lfs instead (8.9GB, 9 chunks).
    clone_dir = REPO_ROOT / "data" / "raw" / "cache" / "secdata-raw-git"
    chunk_dir = clone_dir / "sources_manifest.json"
    if not chunk_dir.is_dir():
        print("  [secdata] cloning deardaniel/secdata-raw via git-lfs (~8.9GB)...")
        clone_dir.parent.mkdir(parents=True, exist_ok=True)
        import subprocess
        subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://huggingface.co/datasets/deardaniel/secdata-raw",
             str(clone_dir)],
            check=True,
        )
    chunk_paths = sorted(chunk_dir.glob("raw_docs_chunk_*.jsonl"))
    if not chunk_paths:
        raise RuntimeError(f"no chunks found under {chunk_dir}")
    print(f"  [secdata] {len(chunk_paths)} local chunks")

    total = already
    drop = 0
    for ci, path in enumerate(chunk_paths):
        if total >= limit:
            break
        buf: list[str] = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = doc.get("text") or ""
                if len(text) < 50:
                    continue
                if denied(text):
                    drop += 1
                    continue
                buf.append(text)
                if len(buf) >= 500:
                    total += write_jsonl(out, buf, max(0, limit - total))
                    buf = []
                    if total >= limit:
                        break
        if buf:
            total += write_jsonl(out, buf, max(0, limit - total))
        print(f"    chunk {ci + 1}/{len(chunk_paths)} {path.name}: total {total:,} (denied {drop:,})")
    print(f"  [secdata] wrote {total:,} docs (dropped {drop:,} denied) -> {out}")


def _iter_zst_json(path: str):
    import zstandard
    with open(path, "rb") as fh:
        with zstandard.ZstdDecompressor().stream_reader(fh) as reader:
            buf = b""
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for ln in lines:
                    yield ln
            if buf:
                yield buf


def fetch_dclm(limit: int) -> None:
    """mlfoundations/dclm-baseline-1.0 — quality-filtered CommonCrawl (7.2TB
    repo: stream only the first ~40 shards, ~10GB, for ~1.5M docs)."""
    out = OUT_ROOT / "english" / "dclm.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [dclm] already have {already:,} >= {limit:,}, skipping")
        return
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    shards = sorted(
        f.rfilename for f in api.dataset_info("mlfoundations/dclm-baseline-1.0").siblings
        if f.rfilename.endswith(".zst")
    )
    # 1.5M docs budget / ~50k docs per 258MB shard ~= 30 shards; take 45 with margin
    shards = shards[:45]
    print(f"  [dclm] streaming {len(shards)} shards (~{(len(shards)*258)//1000}GB)")
    denied = make_filter()
    total = already
    drop = 0
    for si, shard in enumerate(shards):
        if total >= limit:
            break
        try:
            path = hf_hub_download("mlfoundations/dclm-baseline-1.0", shard,
                                   repo_type="dataset")
        except Exception as e:
            print(f"    SKIP shard {si}: {type(e).__name__}: {str(e)[:120]}")
            continue
        buf: list[str] = []
        for raw in _iter_zst_json(path):
            if total >= limit:
                break
            try:
                doc = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            text = doc.get("text") or ""
            if len(text) < 100:
                continue
            if denied(text):
                drop += 1
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                total += write_lines(out, buf, max(0, limit - total))
                buf = []
        if buf:
            total += write_lines(out, buf, max(0, limit - total))
        print(f"    shard {si + 1}/{len(shards)}: {total:,} docs (denied {drop:,})")
    print(f"  [dclm] wrote {total:,} docs -> {out}")


def fetch_pes2o(limit: int) -> None:
    """allenai/peS2o v3 — open-access papers (scientific/technical reasoning).
    ~0.64GB per zst shard; take the first ~12 for ~800k docs."""
    out = OUT_ROOT / "english" / "pes2o.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [pes2o] already have {already:,} >= {limit:,}, skipping")
        return
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    shards = sorted(
        f.rfilename for f in api.dataset_info("allenai/peS2o").siblings
        if "/v3/train" in f.rfilename
    )[:12]
    print(f"  [pes2o] streaming {len(shards)} v3 shards")
    denied = make_filter()
    total = already
    drop = 0
    for si, shard in enumerate(shards):
        if total >= limit:
            break
        try:
            path = hf_hub_download("allenai/peS2o", shard, repo_type="dataset")
        except Exception as e:
            print(f"    SKIP shard {si}: {type(e).__name__}: {str(e)[:120]}")
            continue
        buf: list[str] = []
        for raw in _iter_zst_json(path):
            if total >= limit:
                break
            try:
                doc = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            text = doc.get("text") or ""
            if len(text) < 100:
                continue
            if denied(text):
                drop += 1
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                total += write_lines(out, buf, max(0, limit - total))
                buf = []
        if buf:
            total += write_lines(out, buf, max(0, limit - total))
        print(f"    shard {si + 1}/{len(shards)}: {total:,} docs (denied {drop:,})")
    print(f"  [pes2o] wrote {total:,} docs -> {out}")


# FineWeb2 configs for the tokenizer.yaml multilingual set (en lives in FineWeb)
FINEWEB2_CONFIGS = [
    "deu_Latn", "fra_Latn", "spa_Latn", "rus_Cyrl", "ita_Latn", "jpn_Jpan",
    "cmn_Hani", "pol_Latn", "ukr_Cyrl", "por_Latn", "arb_Arab", "tur_Latn",
    "fas_Arab", "vie_Latn", "kor_Hang", "nld_Latn", "ces_Latn", "ell_Grek",
    "hun_Latn",
]


def fetch_fineweb2(limit: int) -> None:
    """HuggingFaceFW/fineweb-2 — top-19 non-English langs (GlotLID configs)."""
    out = OUT_ROOT / "multilingual" / "fineweb2.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [fineweb2] already have {already:,} >= {limit:,}, skipping")
        return
    per_cfg = max(1, limit // len(FINEWEB2_CONFIGS))
    denied = make_filter()
    total = already
    drop = 0
    for cfg in FINEWEB2_CONFIGS:
        if total >= limit:
            break
        print(f"  [fineweb2] {cfg} (budget {per_cfg:,})")
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-2", name=cfg, split="train", streaming=True)
        except Exception as e:
            print(f"    SKIP {cfg}: {e}")
            continue
        cfg_n = 0
        buf: list[str] = []
        for row in tqdm(ds, desc=f"    {cfg}", mininterval=30):
            text = row.get("text", "")
            if len(text) < 100:
                continue
            if denied(text):
                drop += 1
                continue
            buf.append(text[:4000])
            if len(buf) >= 500:
                cfg_n += write_lines(out, buf, per_cfg - cfg_n)
                buf = []
                if cfg_n >= per_cfg:
                    break
        cfg_n += write_lines(out, buf, per_cfg - cfg_n)
        total += cfg_n
    print(f"  [fineweb2] wrote {total:,} docs (denied {drop:,}) -> {out}")


# Tech-heavy SE sites (full archive filenames); stackoverflow streams and
# stops at its sub-budget (archive is 7.8GB).
SE_SITES = [
    ("stackoverflow.com-Posts.jsonl.gz", 250_000),
    ("superuser.com.jsonl.gz", 50_000),
    ("serverfault.com.jsonl.gz", 50_000),
    ("askubuntu.com.jsonl.gz", 50_000),
    ("unix.stackexchange.com.jsonl.gz", 50_000),
    ("security.stackexchange.com.jsonl.gz", 50_000),
]


def fetch_stackexchange(limit: int) -> None:
    """flax-sentence-embeddings/stackexchange_title_body_jsonl — {"text":
    [title, body], "tags": [...]}. Streams each site's .jsonl.gz from the hub
    without storing the full archive (stackoverflow is 7.8GB)."""
    out = OUT_ROOT / "english" / "stackexchange.txt"
    already = count_existing(out)
    if already >= limit:
        print(f"  [stackexchange] already have {already:,} >= {limit:,}, skipping")
        return
    import gzip as _gzip
    import urllib.request
    from huggingface_hub import hf_hub_url
    denied = make_filter()
    total = already
    drop = 0
    for fname, sub_budget in SE_SITES:
        if total >= limit:
            break
        url = hf_hub_url("flax-sentence-embeddings/stackexchange_title_body_jsonl",
                         filename=fname, repo_type="dataset")
        site = fname.removesuffix(".jsonl.gz")
        print(f"  [stackexchange] {site} (sub-budget {sub_budget:,})")
        site_n = 0
        buf: list[str] = []
        try:
            from huggingface_hub import get_token
            headers = {"User-Agent": "continuum-fetch/1.0"}
            tok = get_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                with _gzip.GzipFile(fileobj=resp) as gz:
                    for raw in gz:
                        if site_n >= sub_budget or total >= limit:
                            break
                        try:
                            doc = json.loads(raw)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        parts = doc.get("text")
                        if not isinstance(parts, list) or len(parts) < 2:
                            continue
                        text = f"{parts[0]}\n\n{parts[1]}"
                        if len(text) < 50:
                            continue
                        if denied(text):
                            drop += 1
                            continue
                        buf.append(text[:4000])
                        if len(buf) >= 500:
                            written = write_lines(out, buf, min(500, sub_budget - site_n, limit - total))
                            site_n += written
                            total += written
                            buf = []
        except Exception as e:
            print(f"    SKIP {site}: {type(e).__name__}: {str(e)[:120]}")
            continue
        if buf and site_n < sub_budget and total < limit:
            written = write_lines(out, buf, min(len(buf), sub_budget - site_n, limit - total))
            site_n += written
            total += written
        print(f"    {site}: +{site_n:,} (total {total:,}, denied {drop:,})")
    print(f"  [stackexchange] wrote {total:,} docs -> {out}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

FETCHERS = {
    "code": fetch_code,
    "cyber": fetch_cyber,
    "multilingual": fetch_multilingual,
    "english": fetch_english,
    "systems": fetch_systems,
    # Stage A expansion
    "secdata": fetch_secdata,
    "dclm": fetch_dclm,
    "pes2o": fetch_pes2o,
    "fineweb2": fetch_fineweb2,
    "stackexchange": fetch_stackexchange,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="",
                   help="comma-separated subset: code,cyber,multilingual,english,systems,"
                        "secdata,dclm,pes2o,fineweb2,stackexchange")
    p.add_argument("--limit-scale", type=float, default=1.0, help="multiply doc budgets (e.g. 0.1 for smoke)")
    args = p.parse_args()

    sources = [s.strip() for s in args.only.split(",") if s.strip()] or list(FETCHERS.keys())

    print(f"Fetching corpora -> {OUT_ROOT}")
    print(f"Sources: {sources} | scale: {args.limit_scale}x")
    for name in sources:
        if name not in FETCHERS:
            print(f"Unknown source: {name}")
            continue
        share, max_docs = TOKENIZER_BUDGET[name]
        limit = int(max_docs * args.limit_scale)
        print(f"\n=== {name} (budget {limit:,} docs, target share {share:.0%}) ===")
        FETCHERS[name](limit)

    print("\nDone. Verify sizes:")
    for d in sorted(OUT_ROOT.iterdir()):
        if d.is_dir():
            files = list(d.glob("*.txt")) + list(d.glob("*.jsonl"))
            sz = sum(f.stat().st_size for f in files) / 1e9
            nlines = sum(sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) for f in files)
            print(f"  {d.name:15s} {sz:6.2f} GB  {nlines:>10,} docs")


if __name__ == "__main__":
    main()
