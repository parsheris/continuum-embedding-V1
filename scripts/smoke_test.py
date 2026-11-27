#!/usr/bin/env python3
"""Smoke test: build model, run forward pass, verify Matryoshka pooling + GOR.

Run: python scripts/smoke_test.py
Works on CPU or CUDA (DGX Spark GB10 auto-detected).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from continuum import ContinuumEmbedding, load_model_config


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    config = load_model_config("configs/model.yaml")
    model = ContinuumEmbedding(config).to(device)
    model.eval()

    n_params = model.num_parameters()
    print(f"Parameters: {n_params / 1e6:.2f}M")

    B, T = 4, 64
    input_ids = torch.randint(0, config.vocab_size, (B, T), device=device)
    attention_mask = torch.ones(B, T, dtype=torch.long, device=device)
    # mask out last 8 tokens of sequence 0 to test padding
    attention_mask[0, -8:] = 0

    with torch.no_grad():
        embeds = model(input_ids, attention_mask)

    print(f"Embedding shape: {embeds.shape}  (expect ({B}, {config.embedding_dim}))")
    assert embeds.shape == (B, config.embedding_dim)
    norms = embeds.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), "L2 norm should be 1"
    print("L2 norms OK:", [f"{n:.4f}" for n in norms.tolist()])

    # Matryoshka dims
    for d in config.matryoshka_dims:
        with torch.no_grad():
            e = model(input_ids, attention_mask, matryoshka_dim=d)
        assert e.shape == (B, d), f"Matryoshka dim {d}: got {e.shape}"
        n = e.norm(dim=-1)
        assert torch.allclose(n, torch.ones_like(n), atol=1e-4)
        print(f"  Matryoshka d={d}: OK, norm={n.mean():.4f}")

    # MLM head
    with torch.no_grad():
        mlm_logits = model.forward_mlm(input_ids, attention_mask)
    print(f"MLM logits: {mlm_logits.shape}  (expect ({B}, {T}, {config.vocab_size}))")
    assert mlm_logits.shape == (B, T, config.vocab_size)

    # GOR regularization (scalar, differentiable)
    model.train()
    gor = model.gor_regularization()
    print(f"GOR regularization: {gor.item():.6f}")
    assert gor.ndim == 0

    # Quick backward pass to verify autograd (fresh forward, grads on)
    embeds_train = model(input_ids, attention_mask)
    loss = embeds_train.sum() + gor
    loss.backward()
    print("Backward pass OK")

    print("\nSMOKE TEST PASSED")
    print(f"  Model: {config.name}")
    print(f"  Params: {n_params / 1e6:.2f}M | hidden={config.hidden_size} layers={config.num_hidden_layers}")
    print(f"  Vocab: {config.vocab_size} | context: {config.max_position_embeddings}")
    print(f"  Pooling: {config.pooling} | MRL dims: {config.matryoshka_dims}")


if __name__ == "__main__":
    main()
