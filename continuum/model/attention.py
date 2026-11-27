"""Multi-head attention with alternating global / sliding-window local layers."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from continuum.model.rope import RotaryEmbedding, apply_rope

try:  # PyTorch >= 2.5
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _HAS_FLEX = True
except Exception:  # pragma: no cover - older torch builds
    create_block_mask = None
    flex_attention = None
    _HAS_FLEX = False


_LOCAL_MASK_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_BLOCK_MASK_CACHE: dict[tuple[int, int, str], object] = {}
_MASK_CACHE_LIMIT = 16


def _normalize_device(device: torch.device) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _cache_key(T: int, window: int, device: torch.device) -> tuple[int, int, int]:
    device = _normalize_device(device)
    return (T, window, -1 if device.index is None else device.index)


def _cached_local_mask(T: int, window: int, device: torch.device) -> torch.Tensor:
    """Boolean (T, T) window mask, True = attention allowed. Cached per shape/device."""
    device = _normalize_device(device)
    key = _cache_key(T, window, device)
    mask = _LOCAL_MASK_CACHE.get(key)
    if mask is None:
        idx = torch.arange(T, device=device)
        mask = (idx[:, None] - idx[None, :]).abs() < window
        if len(_LOCAL_MASK_CACHE) >= _MASK_CACHE_LIMIT:
            _LOCAL_MASK_CACHE.clear()
        _LOCAL_MASK_CACHE[key] = mask
    return mask


def _cached_block_mask(T: int, window: int, device: torch.device):
    """FlexAttention BlockMask for a bidirectional sliding window, cached per shape."""
    device = _normalize_device(device)
    key = (T, window, str(device))
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is None:
        def mask_mod(_b, _h, q_idx, kv_idx):
            return (q_idx - kv_idx).abs() < window

        block_mask = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device
        )
        if len(_BLOCK_MASK_CACHE) >= _MASK_CACHE_LIMIT:
            _BLOCK_MASK_CACHE.clear()
        _BLOCK_MASK_CACHE[key] = block_mask
    return block_mask


def prewarm_attention_masks(seq_lens, window: int, device: torch.device) -> None:
    """Create FlexAttention block masks ahead of torch.compile.

    ``create_block_mask`` is a Python-side call; doing it before compilation (or
    for every sequence length in the curriculum) keeps it out of the graph.
    """
    if not _HAS_FLEX:
        return
    for T in seq_lens:
        _cached_block_mask(int(T), int(window), device)


def _doc_score_mod(document_ids: torch.Tensor):
    """Mask attention logits across packed-document boundaries."""

    # -65504 is the most-negative finite fp16 value, so it is representable in
    # fp16/bf16/fp32. torch.finfo(fp32).min is not representable in bf16 and
    # breaks Inductor constant folding under bf16 autocast.
    mask_value = -65504.0

    def score_mod(score, batch_idx, _head_idx, q_idx, kv_idx):
        same_doc = document_ids[batch_idx, q_idx] == document_ids[batch_idx, kv_idx]
        return torch.where(same_doc, score, score.new_tensor(mask_value))

    return score_mod


class ContinuumAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        rope: RotaryEmbedding,
        is_global: bool = True,
        window_size: int = 128,
        dropout: float = 0.0,
        use_bias: bool = False,
        attn_impl: str = "auto",
    ):
        super().__init__()
        if attn_impl not in {"auto", "flex", "sdpa"}:
            raise ValueError(f"attn_impl must be auto/flex/sdpa, got {attn_impl!r}")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rope = rope
        self.is_global = is_global
        self.window_size = window_size
        self.dropout = dropout
        self.attn_impl = attn_impl

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=use_bias)

    def _can_use_flex(
        self,
        attention_mask: torch.Tensor | None,
        document_ids: torch.Tensor | None,
    ) -> bool:
        """FlexAttention path is only used for padding-free CUDA batches.

        Local layers always benefit from its window kernel. Global layers use it
        when packed-document ids are present (cross-doc masking via score_mod).
        """
        if not _HAS_FLEX or self.attn_impl == "sdpa":
            return False
        if self.q_proj.weight.device.type != "cuda":
            return False  # FlexAttention has no backward implementation on CPU
        if attention_mask is not None:
            return False
        if self.training and self.dropout > 0.0:
            return False  # flex_attention has no dropout argument
        if self.is_global:
            return document_ids is not None
        return True

    def _sdpa_mask(
        self,
        T: int,
        attention_mask: torch.Tensor | None,
        device: torch.device,
        document_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Build a broadcastable boolean mask (True = attend) for SDPA."""
        pad = attention_mask.bool()[:, None, None, :] if attention_mask is not None else None

        allowed = None
        if document_ids is not None:
            # (B, T, T) -> (B, 1, T, T)
            allowed = (document_ids[:, :, None] == document_ids[:, None, :])[:, None]

        if not self.is_global and T > self.window_size:
            local = _cached_local_mask(T, self.window_size, device)[None, None]
            allowed = local if allowed is None else (allowed & local)

        if pad is not None:
            allowed = pad if allowed is None else (allowed & pad)
        return allowed

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,  # (B, T) True = real token
        position_ids: torch.Tensor | None = None,    # (B, T), per-document positions
        document_ids: torch.Tensor | None = None,    # (B, T), packed document ids
    ) -> torch.Tensor:
        B, T, _ = hidden.shape
        q = self.q_proj(hidden).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T, hidden.device, hidden.dtype, position_ids)
        q, k = apply_rope(q, k, cos, sin)

        if self._can_use_flex(attention_mask, document_ids):
            block_mask = None if self.is_global else _cached_block_mask(
                T, self.window_size, hidden.device
            )
            score_mod = _doc_score_mod(document_ids) if document_ids is not None else None
            out = flex_attention(
                q, k, v,
                block_mask=block_mask,
                score_mod=score_mod,
                scale=1.0 / math.sqrt(self.head_dim),
            )
        else:
            attn_mask = self._sdpa_mask(T, attention_mask, hidden.device, document_ids)
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)
