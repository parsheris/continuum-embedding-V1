"""Training losses: InfoNCE, CoSENT, cosine-distill, KL-contrastive-distill, MRL wrapper."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def infonce_loss(
    query_emb: torch.Tensor,   # (B, D) L2-normalized
    doc_emb: torch.Tensor,     # (B, D) L2-normalized
    temperature: float = 0.02,
) -> torch.Tensor:
    """Standard symmetric InfoNCE with in-batch negatives. Diagonal = positive."""
    logits = (query_emb @ doc_emb.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_q = F.cross_entropy(logits, labels)
    loss_d = F.cross_entropy(logits.T, labels)
    return (loss_q + loss_d) / 2


def coSent_loss(
    query_emb: torch.Tensor,
    doc_emb: torch.Tensor,
    scores: torch.Tensor,
    scale: float = 20.0,
) -> torch.Tensor:
    """CoSENT pairwise ranking loss (Kamel et al.).

    L = log(1 + sum_{i,j: score_i > score_j} exp(scale * (sim_j - sim_i)))

    Unlike MSE-on-cosine, this optimizes the *ranking* induced by gold scores,
    which is what STS/retrieval evaluation actually measures.
    """
    sims = (query_emb * doc_emb).sum(dim=-1)  # (B,)
    label_diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # (B, B) i - j
    sim_diff = sims.unsqueeze(1) - sims.unsqueeze(0)        # (B, B) i - j
    pair_mask = label_diff > 0
    if not pair_mask.any():
        return sims.new_zeros(())
    pair_logits = (-sim_diff * scale)[pair_mask]
    zero = pair_logits.new_zeros(1)
    return torch.logsumexp(torch.cat((zero, pair_logits), dim=0), dim=0)


def cosine_distill_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    """MSE between student and teacher embeddings (after projecting student to teacher dim if needed).
    Assumes both already L2-normalized; works best when student_dim == teacher_dim or use adapter.
    Here: cosine distance = 1 - cos_sim, mean over batch.
    """
    cos = F.cosine_similarity(student_emb, teacher_emb, dim=-1)
    return (1.0 - cos).mean()


def kl_contrastive_distill_loss(
    student_sims: torch.Tensor,  # (B, B) student pairwise cosine sims
    teacher_sims: torch.Tensor,  # (B, B) teacher pairwise cosine sims
    temperature: float = 0.05,
) -> torch.Tensor:
    """KL(teacher_dist || student_dist) over row-normalized similarity distributions.
    Teacher provides fine-grained soft labels; student matches the distribution.
    """
    t_logprob = F.log_softmax(teacher_sims / temperature, dim=-1)
    s_logprob = F.log_softmax(student_sims / temperature, dim=-1)
    return F.kl_div(s_logprob, t_logprob.exp(), reduction="batchmean")


def _truncate_mrl(x: torch.Tensor, dim: int, normalize: bool) -> torch.Tensor:
    y = x[..., :dim]
    return F.normalize(y, p=2, dim=-1, eps=1e-12) if normalize else y


def matryoshka_wrap_loss(
    base_loss_fn,
    embeddings: torch.Tensor,
    dims: list[int],
    weights: list[float] | None = None,
    normalize: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Apply a base loss at multiple Matryoshka prefix dims and combine.

    Truncated vectors are re-normalized (``normalize=True``) before the base
    loss, because cosine/InfoNCE assumes unit-norm inputs; truncating a unit
    vector without re-normalizing biases every similarity.
    """
    if weights is None:
        weights = [1.0 / len(dims)] * len(dims)
    if len(weights) != len(dims):
        raise ValueError(f"weights ({len(weights)}) must match dims ({len(dims)})")

    last_dim = embeddings.shape[-1]
    total = embeddings.new_zeros(())
    for w, dim in zip(weights, dims):
        if dim <= 0 or dim > last_dim:
            raise ValueError(f"invalid Matryoshka dim {dim} for width {last_dim}")
        e = _truncate_mrl(embeddings, dim, normalize)
        truncated_kwargs = {}
        for k, v in kwargs.items():
            if torch.is_tensor(v) and v.shape[-1] == last_dim:
                truncated_kwargs[k] = _truncate_mrl(v, dim, normalize)
            else:
                truncated_kwargs[k] = v
        total = total + w * base_loss_fn(e, **truncated_kwargs)
    return total
