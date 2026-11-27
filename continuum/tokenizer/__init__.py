"""Frozen tokenizer constants and loader (continuum-tokenizer-v3.1)."""

from __future__ import annotations

from pathlib import Path

PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
MASK_ID = 4
BOS_ID = 5
EOS_ID = 6
QUERY_ID = 7
DOC_ID = 8
CODE_ID = 9
CVE_ID = 10
PATCH_ID = 11

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "[BOS]",
    "[EOS]",
    "<|query|>",
    "<|doc|>",
    "<|code|>",
    "<|cve|>",
    "<|patch|>",
]
SPECIAL_TOKEN_IDS = frozenset(range(len(SPECIAL_TOKENS)))
NUM_SPECIAL_TOKENS = len(SPECIAL_TOKENS)

DEFAULT_TOKENIZER_PATH = Path("data/tokenizer/tokenizer.json")
EXPECTED_VOCAB_SIZE = 32_768


def load_tokenizer(path: str | Path = DEFAULT_TOKENIZER_PATH):
    """Load the frozen Rust tokenizer directly (fast batch encoding)."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"expected vocab {EXPECTED_VOCAB_SIZE}, got {tokenizer.get_vocab_size()} "
            f"from {path}"
        )
    return tokenizer


def encode_batch(tokenizer, texts: list[str]) -> list[list[int]]:
    """Encode raw text without CLS/SEP post-processing (packing adds EOS)."""
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    return [enc.ids for enc in encodings]
