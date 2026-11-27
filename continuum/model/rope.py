"""Rotary positional embeddings (RoPE) with per-layer theta support."""

from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin caches up to max_pos.

    Sequences longer than the cache are handled with an on-the-fly computation
    instead of mutating module buffers, which keeps ``torch.compile`` and
    multi-device use safe.
    """

    def __init__(self, head_dim: int, theta: float = 16000.0, max_pos: int = 4096):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.max_pos = max_pos
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_pos)

    def _compute(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def _build_cache(self, seq_len: int) -> None:
        cos, sin = self._compute(seq_len, self.inv_freq.device)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
        self.max_pos = seq_len

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.max_pos:
            cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
            sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        else:
            cos, sin = self._compute(seq_len, device)
            cos, sin = cos.to(dtype=dtype), sin.to(dtype=dtype)
        if position_ids is not None:
            # (B, T) -> (B, T, D); packed documents use per-document positions.
            cos = cos[position_ids]
            sin = sin[position_ids]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q,k: (B, H, T, D); cos/sin: (T, D) or (B, T, D)."""
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    else:
        raise ValueError(f"cos/sin must be 2D or 3D, got {cos.dim()}D")
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed
