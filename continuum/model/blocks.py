"""Transformer blocks: GeGLU FFN + pre-LN + alternating attention."""

from __future__ import annotations

import torch
from torch import nn

from continuum.model.attention import ContinuumAttention
from continuum.model.rope import RotaryEmbedding


class GeGLU(nn.Module):
    """Gated GLU activation: (xW1 ⊙ gelu(xW2)) W3. No bias."""

    def __init__(self, hidden_size: int, intermediate_size: int, use_bias: bool = False):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=use_bias)   # gate path? Actually standard GeGLU: up * gelu(gate)
        self.w2 = nn.Linear(hidden_size, intermediate_size, bias=use_bias)
        self.w3 = nn.Linear(intermediate_size, hidden_size, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(nn.functional.gelu(self.w2(x)) * self.w1(x))


class EncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        rope: RotaryEmbedding,
        is_global: bool,
        window_size: int,
        norm_eps: float,
        dropout: float,
        use_bias: bool,
        attn_impl: str = "auto",
    ):
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.attn = ContinuumAttention(
            hidden_size, num_heads, rope,
            is_global=is_global, window_size=window_size,
            dropout=dropout, use_bias=use_bias, attn_impl=attn_impl,
        )
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.ffn = GeGLU(hidden_size, intermediate_size, use_bias=use_bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = hidden + self.dropout(
            self.attn(self.attn_norm(hidden), attention_mask, position_ids, document_ids)
        )
        hidden = hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))
        return hidden
