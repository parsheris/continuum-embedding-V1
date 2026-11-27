"""BERT-style MLM masking (80/10/10) for Stage A."""

from __future__ import annotations

import torch

from continuum.tokenizer import MASK_ID, NUM_SPECIAL_TOKENS

IGNORE_INDEX = -100


def mask_tokens(
    input_ids: torch.Tensor,
    mask_prob: float = 0.30,
    *,
    mask_token_id: int = MASK_ID,
    num_special_tokens: int = NUM_SPECIAL_TOKENS,
    vocab_size: int = 32_768,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply 80/10/10 masking and return ``(masked_ids, labels, selected)``.

    Special tokens (IDs 0..11) are never selected. ``labels`` is ``-100`` where
    the position is not a prediction target, ready for ``cross_entropy``.
    """
    if not 0.0 < mask_prob < 1.0:
        raise ValueError(f"mask_prob must be in (0, 1), got {mask_prob}")
    if input_ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError(f"input_ids must be integer, got {input_ids.dtype}")

    device = input_ids.device
    shape = input_ids.shape
    rand = torch.rand(shape, device=device, generator=generator)
    can_mask = input_ids >= num_special_tokens
    selected = (rand < mask_prob) & can_mask

    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[selected] = input_ids[selected]

    masked = input_ids.clone()
    choice = torch.rand(shape, device=device, generator=generator)
    replace_with_mask = selected & (choice < 0.8)
    replace_with_random = selected & (choice >= 0.8) & (choice < 0.9)

    masked[replace_with_mask] = mask_token_id
    if replace_with_random.any():
        random_tokens = torch.randint(
            num_special_tokens, vocab_size, shape, device=device, generator=generator
        )
        masked[replace_with_random] = random_tokens[replace_with_random]

    return masked, labels, selected
