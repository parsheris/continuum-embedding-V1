"""Full bidirectional encoder + MLM head + embedding projection."""

from __future__ import annotations

import torch
from torch import nn

from continuum.config import ModelConfig
from continuum.model.blocks import EncoderBlock
from continuum.model.rope import RotaryEmbedding


class ContinuumEncoder(nn.Module):
    """Bidirectional transformer encoder (no causal mask, ModernBERT-style)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.embed_dropout = nn.Dropout(config.dropout)

        # one RoPE module per layer (different thetas for global vs local)
        self.rotary_global = RotaryEmbedding(
            config.head_dim, theta=config.rope_theta_global, max_pos=config.max_position_embeddings
        )
        self.rotary_local = RotaryEmbedding(
            config.head_dim, theta=config.rope_theta, max_pos=config.max_position_embeddings
        )

        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            rope = self.rotary_global if config.layer_is_global(i) else self.rotary_local
            self.layers.append(
                EncoderBlock(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    num_heads=config.num_attention_heads,
                    rope=rope,
                    is_global=config.layer_is_global(i),
                    window_size=config.local_window_size,
                    norm_eps=config.norm_eps,
                    dropout=config.dropout,
                    use_bias=config.use_bias,
                    attn_impl=config.local_attn_impl,
                )
            )

        self.final_norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)

        # MLM head (tied to embeddings by default)
        self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=True)
        if config.tie_word_embeddings:
            self.mlm_head.weight = self.embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns (B, T, hidden) — pre-pooling hidden states."""
        hidden = self.embed_dropout(self.embed_norm(self.embeddings(input_ids)))
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, position_ids, document_ids)
        return self.final_norm(hidden)
