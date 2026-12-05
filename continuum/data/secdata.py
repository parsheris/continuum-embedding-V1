"""Stage and filter the secdata-raw corpus for Stage A.

Structured security sources are written under ``cyber/`` so they join the
existing cyber mixture. GitHub security documentation and code are split into
``security_docs/`` and ``security_code/`` so the mixture can balance them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from continuum.data.denylist import (
    holdout_hashes,
    load_cve_denylist,
    load_text_hashes,
    make_filter,
)

CODE_EXTENSIONS = {
    ".asm", ".bash", ".bat", ".c", ".cc", ".cfg", ".cmd", ".conf", ".cpp",
    ".cs", ".css", ".cxx", ".dockerfile", ".fs", ".go", ".gql", ".graphql",
    ".h", ".hcl", ".hh", ".hpp", ".htm", ".html", ".ini", ".java", ".jl",
    ".js", ".json", ".jsx", ".kt", ".kts", ".less", ".lua", ".m", ".mm",
    ".php", ".pl", ".pm", ".proto", ".ps1", ".py", ".pyi", ".r", ".rb",
    ".rs", ".s", ".S", ".sass", ".scala", ".scss", ".sh", ".sql", ".svelte",
    ".sv", ".swift", ".tf", ".tfvars", ".toml", ".ts", ".tsx", ".v",
    ".vhd", ".vhdl", ".vue", ".xml", ".yaml", ".yml", ".zsh",
}

CODE_FILENAMES = {
    "cmakelists.txt", "dockerfile", "gemfile", "jenkinsfile", "makefile",
    "procfile", "rakefile", "vagrantfile",
}

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.S,
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_GITHUB_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)
_GENERIC_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|passwd|pwd)\b"
    r"(\s*[:=]\s*)(['\"]?)([A-Za-z0-9_\-]{16,})\3"
)


def scrub_secrets(text: str) -> str:
    text = _PRIVATE_KEY_RE.sub("[REDACTED PRIVATE KEY]", text)
    text = _AWS_KEY_RE.sub("[REDACTED AWS KEY]", text)
    text = _GITHUB_TOKEN_RE.sub("[REDACTED GITHUB TOKEN]", text)
    text = _JWT_RE.sub("[REDACTED JWT]", text)

    def replace_generic(match: re.Match[str]) -> str:
        quote = match.group(3)
        return f"{match.group(1)}{match.group(2)}{quote}[REDACTED]{quote}"

    return _GENERIC_SECRET_RE.sub(replace_generic, text)


def classify_github(file_name: str) -> str:
    name = Path(file_name).name.lower()
    suffix = Path(name).suffix.lower()
    if suffix in CODE_EXTENSIONS or name in CODE_FILENAMES:
        return "security_code"
    return "security_docs"


def is_repetitive(text: str, *, min_lines: int = 20, min_ratio: float = 0.2) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < min_lines:
        return False
    return len(set(lines)) / len(lines) < min_ratio


def is_boilerplate(text: str) -> bool:
    lower = text.lower()
    return len(text) < 600 and "copyright" in lower and "license" in lower


def github_sample_ok(
    repo: str,
    file_name: str,
    text: str,
    rate: float,
) -> bool:
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    key = f"{repo}\0{file_name}".encode("utf-8") if (repo or file_name) else text.encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return value % 10_000 < int(rate * 10_000)


def iter_secdata_docs(chunk_dir: str | Path):
    for path in sorted(Path(chunk_dir).glob("raw_docs_chunk_*.jsonl")):
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(doc, dict):
                    yield doc


def stage_secdata(
    chunk_dir: str | Path,
    out_root: str | Path = "data/raw/tokenizer",
    *,
    max_github_chars: int = 5_000_000_000,
    github_sample_rate: float = 0.65,
    min_chars: int = 200,
    max_chars: int = 20_000,
    holdout_path: str | Path | None = "data/raw/tokenizer/holdout.jsonl",
    manifest_path: str | Path | None = None,
    max_docs: int | None = None,
    log_every: int = 100_000,
) -> dict:
    if not 0.0 <= github_sample_rate <= 1.0:
        raise ValueError("github_sample_rate must be in [0, 1]")
    if max_github_chars < 0:
        raise ValueError("max_github_chars must be non-negative")

    chunk_dir = Path(chunk_dir)
    chunk_paths = sorted(chunk_dir.glob("raw_docs_chunk_*.jsonl"))
    if not chunk_paths:
        raise FileNotFoundError(f"no raw_docs_chunk_*.jsonl under {chunk_dir}")

    out_root = Path(out_root)
    outputs = {
        "cyber": out_root / "cyber" / "secdata_structured.jsonl",
        "security_docs": out_root / "security_docs" / "secdata_github_docs.jsonl",
        "security_code": out_root / "security_code" / "secdata_github_code.jsonl",
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    hash_deny = load_text_hashes()
    if holdout_path is not None:
        hash_deny |= holdout_hashes(holdout_path)
    denied = make_filter(load_cve_denylist(), hash_deny)

    temps = {name: path.with_name(path.name + ".tmp") for name, path in outputs.items()}
    handles = {name: open(path, "w", encoding="utf-8") for name, path in temps.items()}
    source_stats: dict[str, Counter] = defaultdict(Counter)
    category_stats: dict[str, Counter] = defaultdict(Counter)
    seen_hashes: set[bytes] = set()
    seen_github_files: set[tuple[str, str]] = set()

    processed = 0
    written = 0
    written_chars = 0
    github_chars = 0
    t0 = time.time()

    try:
        for doc in iter_secdata_docs(chunk_dir):
            if max_docs is not None and processed >= max_docs:
                break
            processed += 1
            source = str(doc.get("source") or "unknown")
            stats = source_stats[source]
            stats["seen"] += 1

            text = doc.get("text") or ""
            if not isinstance(text, str):
                stats["dropped_invalid"] += 1
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            text = scrub_secrets(text)
            if "\x00" in text or len(text) < min_chars:
                stats["dropped_short"] += 1
                continue
            if len(text) > max_chars:
                text = text[:max_chars]
            if is_repetitive(text):
                stats["dropped_repetitive"] += 1
                continue
            if is_boilerplate(text):
                stats["dropped_boilerplate"] += 1
                continue
            if denied(text):
                stats["dropped_denied"] += 1
                continue

            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            if digest in seen_hashes:
                stats["deduped"] += 1
                continue
            seen_hashes.add(digest)

            if source == "github_deep":
                repo = str(doc.get("repo") or "")
                file_name = str(doc.get("file") or "")
                if repo or file_name:
                    key = (repo, file_name)
                    if key in seen_github_files:
                        stats["deduped"] += 1
                        continue
                    seen_github_files.add(key)
                if not github_sample_ok(repo, file_name, text, github_sample_rate):
                    stats["sampled_out"] += 1
                    continue
                category = classify_github(file_name)
                if github_chars + len(text) > max_github_chars:
                    stats["dropped_cap"] += 1
                    continue
                github_chars += len(text)
            else:
                category = "cyber"

            handles[category].write(
                json.dumps({"text": text}, ensure_ascii=False) + "\n"
            )
            stats["written"] += 1
            stats["written_chars"] += len(text)
            category_stats[category]["docs"] += 1
            category_stats[category]["chars"] += len(text)
            written += 1
            written_chars += len(text)

            if log_every > 0 and processed % log_every == 0:
                elapsed = max(time.time() - t0, 1e-9)
                print(
                    f"  {processed:,} docs | written {written:,} | "
                    f"github {github_chars/1e9:.2f}B chars | "
                    f"{processed/elapsed:.0f} docs/s"
                )
    finally:
        for handle in handles.values():
            handle.close()

    for name, temp in temps.items():
        target = outputs[name]
        if category_stats[name]["docs"] > 0:
            temp.replace(target)
        else:
            temp.unlink(missing_ok=True)
            target.unlink(missing_ok=True)

    manifest = {
        "version": 1,
        "kind": "secdata_staging",
        "chunk_dir": str(chunk_dir),
        "chunks": [path.name for path in chunk_paths],
        "github_sample_rate": github_sample_rate,
        "max_github_chars": max_github_chars,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "processed_docs": processed,
        "written_docs": written,
        "written_chars": written_chars,
        "github_written_chars": github_chars,
        "outputs": {name: str(path) for name, path in outputs.items()},
        "categories": {name: dict(counts) for name, counts in category_stats.items()},
        "sources": {name: dict(counts) for name, counts in source_stats.items()},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    manifest_path = Path(manifest_path or out_root / "secdata_staging_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {written:,} docs / {written_chars/1e9:.3f}B chars "
        f"(github {github_chars/1e9:.3f}B chars) -> {manifest_path}"
    )
    return manifest
