"""ContinuumEmbedding: full model with encoder + pooling + MRL projection."""

from __future__ import annotations

import torch
from torch import nn

from continuum.config import ModelConfig, load_model_config
from continuum.model.encoder import ContinuumEncoder
from continuum.model.pooling import l2_normalize, matryoshka_truncate, mean_pool


class ContinuumEmbedding(nn.Module):
    """50M bidirectional encoder for code / cyber / systems retrieval.

    forward(input_ids, attention_mask) -> (B, embedding_dim) L2-normalized embeddings.
    Set config.gor_lambda > 0 to enable GOR during training.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = ContinuumEncoder(config)

        # Learned projection head: hidden -> embedding_dim. Always materialized so
        # GOR regularization has a matrix to act on even when dims are equal.
        # Initialized to identity when square, so this is a no-op at step 0.
        self.proj = nn.Linear(config.hidden_size, config.embedding_dim, bias=False)

        # attention pooling weights (optional, for pooling="weighted-mean")
        if config.pooling == "weighted-mean":
            self.attn_pool_weights = nn.Linear(config.hidden_size, 1, bias=False)
        elif config.pooling == "cls":
            pass  # use position 0 directly

        self.apply(self._init_weights)
        if config.embedding_dim == config.hidden_size:
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(config.hidden_size))

    def _init_weights(self, module: nn.Module) -> None:
        """BERT-style init: N(0, initializer_range) weights, zero biases."""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @classmethod
    def from_yaml(cls, path: str) -> "ContinuumEmbedding":
        return cls(load_model_config(path))

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(B, T) -> (B, hidden) pooled."""
        hidden = self.encoder(input_ids, attention_mask, position_ids, document_ids)
        if self.config.pooling == "cls":
            pooled = hidden[:, 0]
        elif self.config.pooling == "weighted-mean":
            weights = torch.softmax(self.attn_pool_weights(hidden).squeeze(-1), dim=-1)
            pooled = (hidden * weights.unsqueeze(-1)).sum(dim=1)
        else:  # mean
            pooled = mean_pool(hidden, attention_mask)
        return pooled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        matryoshka_dim: int | None = None,
    ) -> torch.Tensor:
        """Returns (B, embedding_dim) or (B, matryoshka_dim) L2-normalized embeddings."""
        pooled = self.encode_hidden(input_ids, attention_mask, position_ids, document_ids)
        embeds = self.proj(pooled)
        if matryoshka_dim is not None:
            embeds = matryoshka_truncate(embeds, matryoshka_dim)
        if self.config.normalize:
            embeds = l2_normalize(embeds)
        return embeds

    def forward_mlm(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns (B, T, vocab) logits for MLM training (stage A)."""
        hidden = self.encoder(input_ids, attention_mask, position_ids, document_ids)
        return self.encoder.mlm_head(hidden)

    def gor_regularization(self) -> torch.Tensor:
        """Generalized Orthogonal Regularization on embedding projection weights.
        Encourages uniform embedding distribution -> better binary quantization.
        Returns scalar penalty; add config.gor_lambda * this to loss.
        """
        W = self.proj.weight  # (embedding_dim, hidden_size)
        Wn = nn.functional.normalize(W, dim=1)
        G = Wn @ Wn.T  # (out, out)
        off_diag = G - torch.diag(torch.diag(G))
        return (off_diag ** 2).sum() / W.shape[0]
