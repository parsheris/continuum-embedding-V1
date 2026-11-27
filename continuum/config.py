"""Model configuration for continuum-embedding-V1."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "continuum-embedding-V1"
    type: str = "modernbert-style-bidirectional-encoder"

    # core dims
    vocab_size: int = 32768
    hidden_size: int = 512
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    intermediate_size: int = 1152
    max_position_embeddings: int = 4096

    # attention
    attention_type: str = "alternating"  # "alternating" | "global" | "local"
    local_window_size: int = 128
    global_every_n_layers: int = 3
    # local layers: "auto" = FlexAttention when padding-free, SDPA otherwise.
    # "flex" forces FlexAttention (padding-free only); "sdpa" always uses SDPA.
    local_attn_impl: str = "auto"

    # positional
    rope_theta: float = 16000.0
    rope_theta_global: float = 160000.0

    # norms / activations
    use_bias: bool = False
    norm_type: str = "layernorm"
    norm_eps: float = 1e-5
    hidden_act: str = "geglu"
    dropout: float = 0.0
    initializer_range: float = 0.02

    # embedding output
    pooling: str = "mean"
    embedding_dim: int = 512
    normalize: bool = True
    matryoshka_dims: list[int] = field(default_factory=lambda: [512, 256, 128, 64, 32])

    # MLM
    mlm_mask_prob: float = 0.30
    tie_word_embeddings: bool = True

    # quantization friendliness
    gor_lambda: float = 0.0

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.embedding_dim > self.hidden_size:
            raise ValueError("embedding_dim cannot exceed hidden_size")
        if self.max_position_embeddings % 8 != 0:
            raise ValueError("max_position_embeddings should be a multiple of 8")
        if self.local_attn_impl not in {"auto", "flex", "sdpa"}:
            raise ValueError(
                f"local_attn_impl must be one of auto/flex/sdpa, got {self.local_attn_impl!r}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def layer_is_global(self, layer_idx: int) -> bool:
        """Alternating pattern: global on layers 0, 3, 6, 9 (every Nth, 0-indexed)."""
        if self.attention_type == "global":
            return True
        if self.attention_type == "local":
            return False
        return layer_idx % self.global_every_n_layers == 0

    def rope_theta_for_layer(self, layer_idx: int) -> float:
        return self.rope_theta_global if self.layer_is_global(layer_idx) else self.rope_theta

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def load_model_config(path: str | Path) -> ModelConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ModelConfig.from_dict(raw)
