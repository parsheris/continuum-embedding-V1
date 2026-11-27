from __future__ import annotations

import torch

from continuum.config import ModelConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tiny_config(**overrides) -> ModelConfig:
    kwargs = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        local_window_size=16,
        global_every_n_layers=3,
        rope_theta=10_000.0,
        rope_theta_global=100_000.0,
        embedding_dim=64,
        matryoshka_dims=[64, 32, 16, 8],
        dropout=0.0,
        use_bias=False,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def expected_parameters(cfg: ModelConfig) -> int:
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    layers = cfg.num_hidden_layers
    # attention q/k/v/o + GeGLU w1/w2/w3 + 2 LayerNorms per layer
    body = layers * (4 * h * h + 3 * h * inter + 4 * h)
    # embeddings, embed-norm, final-norm, tied MLM bias, output projection
    return cfg.vocab_size * h + body + 4 * h + cfg.vocab_size + h * cfg.embedding_dim
