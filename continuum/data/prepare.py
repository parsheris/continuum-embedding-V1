"""Pre-tokenize Stage A corpora into packed-ready uint16 shards."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from continuum.data.denylist import (
    holdout_hashes,
    load_cve_denylist,
    load_text_hashes,
    make_filter,
)
from continuum.tokenizer import EOS_ID, encode_batch, load_tokenizer

SOURCE_GLOBS = {
    "code": ["code/*.jsonl"],
    "cyber": ["cyber/*.txt", "cyber/*.jsonl"],
    "security_docs": ["security_docs/*.jsonl"],
    "security_code": ["security_code/*.jsonl"],
    "multilingual_web": ["multilingual/*.txt"],
    "english_reasoning": ["english/*.txt"],
    "systems_docs": ["systems/*.jsonl"],
}

DEFAULT_MIXTURE = {
    "code": 0.278,
    "cyber": 0.117,
    "security_docs": 0.062,
    "security_code": 0.315,
    "multilingual_web": 0.148,
    "english_reasoning": 0.079,
    "systems_docs": 0.001,
}


def resolve_sources(
    raw_dir: str | Path, mixture: dict[str, float] | None = None
) -> dict[str, tuple[list[Path], float]]:
    raw_dir = Path(raw_dir)
    mixture = mixture or DEFAULT_MIXTURE
    sources: dict[str, tuple[list[Path], float]] = {}
    for name, patterns in SOURCE_GLOBS.items():
        files: list[Path] = []
        for pattern in patterns:
            files.extend(sorted(raw_dir.glob(pattern)))
        files = [p for p in files if p.is_file()]
        share = float(mixture.get(name, 0.0))
        if files and share > 0:
            sources[name] = (files, share)
        elif share > 0:
            print(f"  [warn] source {name!r} has no files under {raw_dir}")
    total = sum(share for _, share in sources.values())
    if total <= 0:
        raise ValueError(f"no Stage A sources found under {raw_dir}")
    return {name: (files, share / total) for name, (files, share) in sources.items()}


def iter_file_docs(path: Path):
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                if text and text.strip():
                    yield text
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                text = line.rstrip("\n")
                if text.strip():
                    yield text


def iter_source(paths: list[Path]):
    for path in paths:
        yield from iter_file_docs(path)


def interleaved_docs(
    sources: dict[str, tuple[list[Path], float]],
):
    """Yield (source, text, estimated_tokens) balancing token shares across sources."""
    names = list(sources)
    order = {name: i for i, name in enumerate(names)}
    shares = {name: sources[name][1] for name in names}
    streams = {name: iter_source(sources[name][0]) for name in names}
    emitted = {name: 0.0 for name in names}
    active = set(names)

    while active:
        name = min(active, key=lambda n: (emitted[n] / shares[n], order[n]))
        try:
            text = next(streams[name])
        except StopIteration:
            active.remove(name)
            continue
        est = max(1, len(text.encode("utf-8")) // 3)
        emitted[name] += est
        yield name, text, est


class ShardWriter:
    def __init__(self, out_dir: str | Path, shard_tokens: int, source_names: list[str]):
        if shard_tokens <= 0:
            raise ValueError("shard_tokens must be positive")
        if len(source_names) > 255:
            raise ValueError("too many sources for uint8 source ids")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = int(shard_tokens)
        self.source_names = source_names
        self.shards: list[dict] = []
        self.total_docs = 0
        self.total_tokens = 0
        self.source_counts: Counter = Counter()
        self._open()

    def _open(self) -> None:
        self.shard_idx = len(self.shards)
        self.dir = self.out_dir / f"shard_{self.shard_idx:05d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "tokens.bin", "wb")
        self._lengths: list[int] = []
        self._sources: list[int] = []
        self._tokens = 0
        self._docs = 0
        self._counts: Counter = Counter()

    def add(self, tokens: list[int], source_id: int) -> None:
        arr = np.asarray(tokens, dtype=np.uint16)
        if arr.size == 0:
            return
        arr.tofile(self._f)
        self._lengths.append(int(arr.size))
        self._sources.append(int(source_id))
        self._tokens += int(arr.size) + 1  # EOS
        self._docs += 1
        self._counts[self.source_names[source_id]] += 1
        self.total_docs += 1
        self.total_tokens += int(arr.size) + 1
        self.source_counts[self.source_names[source_id]] += 1
        if self._tokens >= self.shard_tokens:
            self._finalize(open_next=True)

    def _finalize(self, open_next: bool) -> None:
        if self._docs == 0:
            if open_next:
                self._open()
            return
        self._f.close()
        np.save(self.dir / "doc_lengths.npy", np.asarray(self._lengths, dtype=np.int32))
        np.save(self.dir / "source_ids.npy", np.asarray(self._sources, dtype=np.uint8))
        meta = {
            "index": self.shard_idx,
            "path": self.dir.name,
            "tokens": self._tokens,
            "docs": self._docs,
            "source_counts": dict(self._counts),
        }
        with open(self.dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        self.shards.append(meta)
        if open_next:
            self._open()

    def close(self) -> None:
        if self._docs == 0:
            self._f.close()
            (self.dir / "tokens.bin").unlink(missing_ok=True)
            try:
                self.dir.rmdir()
            except OSError:
                pass
            return
        self._finalize(open_next=False)


def _flush(
    texts: list[str],
    source_ids: list[int],
    writer: ShardWriter,
    tokenizer,
) -> int:
    encoded = encode_batch(tokenizer, texts)
    written = 0
    for ids, source_id in zip(encoded, source_ids):
        if not ids:
            continue
        writer.add(ids, source_id)
        written += len(ids) + 1
    return written


def prepare_shards(
    raw_dir: str | Path,
    out_dir: str | Path,
    *,
    mixture: dict[str, float] | None = None,
    tokenizer_path: str | Path = "data/tokenizer/tokenizer.json",
    holdout_path: str | Path | None = "data/raw/tokenizer/holdout.jsonl",
    shard_tokens: int = 100_000_000,
    batch_size: int = 512,
    max_tokens: int | None = None,
    max_docs: int | None = None,
    dedup: bool = True,
    log_every: int = 20_000,
) -> dict:
    tokenizer = load_tokenizer(tokenizer_path)
    sources = resolve_sources(raw_dir, mixture)
    source_names = list(sources)
    order = {name: i for i, name in enumerate(source_names)}
    print("Stage A sources:")
    for name, (files, share) in sources.items():
        print(f"  {name:18s} share={share:.3f} files={len(files)}")

    cve_deny = load_cve_denylist()
    hash_deny = load_text_hashes()
    if holdout_path is not None:
        hash_deny |= holdout_hashes(holdout_path)
    denied = make_filter(cve_deny, hash_deny)

    out_dir = Path(out_dir)
    writer = ShardWriter(out_dir, shard_tokens, source_names)
    seen: set[bytes] = set()
    texts: list[str] = []
    src_buf: list[int] = []
    processed = dropped = deduped = 0
    t0 = time.time()

    try:
        for name, text, _est in interleaved_docs(sources):
            if max_docs is not None and processed >= max_docs:
                break
            if denied(text):
                dropped += 1
                continue
            if dedup:
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                if digest in seen:
                    deduped += 1
                    continue
                seen.add(digest)
            texts.append(text)
            src_buf.append(order[name])
            processed += 1
            if len(texts) >= batch_size:
                _flush(texts, src_buf, writer, tokenizer)
                texts.clear()
                src_buf.clear()
                if max_tokens is not None and writer.total_tokens >= max_tokens:
                    break
                if processed % log_every < batch_size:
                    elapsed = max(time.time() - t0, 1e-9)
                    print(
                        f"  {processed:,} docs | {writer.total_tokens/1e6:.1f}M tok | "
                        f"{writer.total_tokens/elapsed/1e3:.1f}k tok/s | "
                        f"dropped={dropped:,} dup={deduped:,}"
                    )
        if texts and (max_tokens is None or writer.total_tokens < max_tokens):
            _flush(texts, src_buf, writer, tokenizer)
    finally:
        writer.close()
    if writer.total_docs == 0:
        raise ValueError("no documents survived filtering; nothing written")

    manifest = {
        "version": 1,
        "kind": "stage_a_mlm",
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": _sha256(Path(tokenizer_path)),
        "eos_id": EOS_ID,
        "shard_tokens": shard_tokens,
        "sources": source_names,
        "source_counts": dict(writer.source_counts),
        "total_docs": writer.total_docs,
        "total_tokens": writer.total_tokens,
        "raw_docs_seen": processed,
        "dropped_docs": dropped,
        "deduped_docs": deduped,
        "elapsed_sec": round(time.time() - t0, 2),
        "shards": writer.shards,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"wrote {writer.total_docs:,} docs / {writer.total_tokens/1e9:.3f}B tokens "
        f"in {len(writer.shards)} shards -> {out_dir/'manifest.json'}"
    )
    return manifest


def prepare_holdout(
    holdout_path: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_path: str | Path = "data/tokenizer/tokenizer.json",
    shard_tokens: int = 50_000_000,
    batch_size: int = 512,
) -> dict:
    tokenizer = load_tokenizer(tokenizer_path)
    paths = [Path(holdout_path)]
    sources = {"holdout": (paths, 1.0)}
    writer = ShardWriter(out_dir, shard_tokens, ["holdout"])
    texts: list[str] = []
    try:
        for _name, text, _est in interleaved_docs(sources):
            texts.append(text)
            if len(texts) >= batch_size:
                _flush(texts, [0] * len(texts), writer, tokenizer)
                texts.clear()
        if texts:
            _flush(texts, [0] * len(texts), writer, tokenizer)
    finally:
        writer.close()
    if writer.total_docs == 0:
        raise ValueError(f"holdout file produced no documents: {holdout_path}")
    manifest = {
        "version": 1,
        "kind": "stage_a_holdout",
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": _sha256(Path(tokenizer_path)),
        "eos_id": EOS_ID,
        "sources": ["holdout"],
        "source_counts": {"holdout": writer.total_docs},
        "total_docs": writer.total_docs,
        "total_tokens": writer.total_tokens,
        "shards": writer.shards,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote holdout: {writer.total_docs:,} docs / {writer.total_tokens/1e6:.1f}M tokens")
    return manifest


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
