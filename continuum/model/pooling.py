"""Pooling, L2 normalization, Matryoshka truncation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """hidden: (B, T, H); attention_mask: (B, T) with 1/True for real tokens. Returns (B, H)."""
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)


def matryoshka_truncate(embeddings: torch.Tensor, dim: int) -> torch.Tensor:
    """Truncate embedding to first `dim` components (Matryoshka prefix)."""
    return embeddings[..., :dim]
