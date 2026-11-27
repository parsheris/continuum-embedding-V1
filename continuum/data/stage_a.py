"""Stage A data: packed fixed-length sequences from pre-tokenized shards.

Shard format (written by ``scripts/prepare_stage_a.py``):

    shard_00000/
      tokens.bin       uint16 token ids, documents back-to-back (no EOS stored)
      doc_lengths.npy  int32 length per document
      source_ids.npy   uint8 source index per document
      meta.json        counts + source names

Packing appends one EOS per document, resets RoPE positions per document, and
assigns a fresh document id at every packed-sequence boundary so attention can
be masked to the document.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from continuum.tokenizer import EOS_ID


@dataclass(frozen=True)
class Shard:
    path: Path
    tokens: int
    docs: int

    @property
    def tokens_path(self) -> Path:
        return self.path / "tokens.bin"

    @property
    def lengths_path(self) -> Path:
        return self.path / "doc_lengths.npy"


def source_token_counts(manifest_path: str | Path) -> dict[str, int]:
    """Total tokens (including EOS) contributed by each source in a manifest."""
    meta, shards = load_manifest(manifest_path)
    names = list(meta.get("sources", []))
    counts = {name: 0 for name in names}
    if not names:
        return counts
    for shard in shards:
        lengths = np.load(shard.lengths_path).astype(np.int64) + 1  # EOS
        source_ids = np.load(shard.path / "source_ids.npy")
        shard_counts = np.bincount(source_ids, weights=lengths, minlength=len(names))
        for i, name in enumerate(names):
            counts[name] += int(shard_counts[i])
    return counts


def load_manifest(path: str | Path) -> tuple[dict, list[Shard]]:
    manifest_path = Path(path)
    with open(manifest_path, encoding="utf-8") as f:
        meta = json.load(f)
    base = manifest_path.parent
    shards = [
        Shard(base / s["path"], int(s["tokens"]), int(s["docs"]))
        for s in meta["shards"]
    ]
    if not shards:
        raise ValueError(f"manifest has no shards: {manifest_path}")
    return meta, shards


class _ShardReader:
    def __init__(self, shard: Shard):
        self.tokens = np.memmap(shard.tokens_path, dtype=np.uint16, mode="r")
        self.lengths = np.load(shard.lengths_path)
        self.starts = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(self.lengths, dtype=np.int64))
        )

    def __len__(self) -> int:
        return len(self.lengths)

    def doc(self, idx: int, skip: int = 0) -> np.ndarray:
        start = int(self.starts[idx])
        end = int(self.starts[idx + 1])
        arr = np.empty(end - start + 1, dtype=np.int64)
        arr[:-1] = self.tokens[start:end]
        arr[-1] = EOS_ID
        return arr[skip:] if skip else arr


def _inclusive_starts(shard: Shard) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.load(shard.lengths_path).astype(np.int64)
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
    return lengths, starts


class PackedDataset(IterableDataset):
    """Yield full ``seq_len`` packs with input_ids/document_ids/position_ids."""

    def __init__(
        self,
        manifest_path: str | Path,
        seq_len: int,
        start_token: int = 0,
        loop: bool = True,
    ):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.manifest_path = Path(manifest_path)
        self.meta, self.shards = load_manifest(self.manifest_path)
        self.seq_len = seq_len
        self.start_token = int(start_token)
        self.loop = loop
        self.total_tokens = sum(s.tokens for s in self.shards)
        if self.total_tokens <= 0:
            raise ValueError("empty dataset manifest")
        self._empty = (not loop) and self.start_token >= self.total_tokens

    def _locate(self, start_token: int) -> tuple[int, int, int]:
        rem = start_token % self.total_tokens if self.loop else start_token
        for shard_idx, shard in enumerate(self.shards):
            if rem >= shard.tokens:
                rem -= shard.tokens
                continue
            lengths, _starts = _inclusive_starts(shard)
            inclusive = lengths + 1  # EOS per document
            cum = np.cumsum(inclusive)
            doc_idx = int(np.searchsorted(cum, rem, side="right"))
            prev = int(cum[doc_idx - 1]) if doc_idx > 0 else 0
            return shard_idx, doc_idx, int(rem - prev)
        raise RuntimeError("failed to locate start token")

    def _iter_docs(self, start_shard: int, start_doc: int, skip: int):
        n = len(self.shards)
        if self.loop:
            order = list(range(start_shard, n)) + list(range(0, start_shard))
        else:
            order = list(range(start_shard, n))
        first_pass = True
        while True:
            for shard_idx in order:
                reader = _ShardReader(self.shards[shard_idx])
                first_doc = start_doc if (first_pass and shard_idx == start_shard) else 0
                for doc_idx in range(first_doc, len(reader)):
                    doc_skip = (
                        skip
                        if (first_pass and shard_idx == start_shard and doc_idx == start_doc)
                        else 0
                    )
                    arr = reader.doc(doc_idx, doc_skip)
                    if arr.size:
                        yield arr
            if not self.loop:
                return
            first_pass = False
            order = list(range(n))

    def __iter__(self):
        if self._empty:
            return
        shard_idx, doc_idx, skip = self._locate(self.start_token)
        seq_len = self.seq_len
        ids = np.empty(seq_len, dtype=np.int64)
        docs = np.empty(seq_len, dtype=np.int64)
        pos = np.empty(seq_len, dtype=np.int64)
        fill = 0
        next_doc_id = 0

        for cur in self._iter_docs(shard_idx, doc_idx, skip):
            seg_id = next_doc_id
            next_doc_id += 1
            offset = 0
            pos_base = 0
            while offset < cur.size:
                take = min(cur.size - offset, seq_len - fill)
                ids[fill:fill + take] = cur[offset:offset + take]
                docs[fill:fill + take] = seg_id
                pos[fill:fill + take] = np.arange(
                    offset - pos_base, offset - pos_base + take, dtype=np.int64
                )
                fill += take
                offset += take
                if fill == seq_len:
                    yield {
                        "input_ids": torch.from_numpy(ids.copy()),
                        "document_ids": torch.from_numpy(docs.copy()),
                        "position_ids": torch.from_numpy(pos.copy()),
                    }
                    fill = 0
                    if offset < cur.size:
                        seg_id = next_doc_id
                        next_doc_id += 1
                        pos_base = offset


def make_dataloader(
    manifest_path: str | Path,
    seq_len: int,
    batch_size: int,
    *,
    start_token: int = 0,
    loop: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    # IterableDataset workers would each start at the beginning; keep one process.
    dataset = PackedDataset(manifest_path, seq_len, start_token=start_token, loop=loop)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        drop_last=drop_last,
        pin_memory=False,
    )
