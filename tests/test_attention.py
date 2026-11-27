from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from continuum.model.attention import ContinuumAttention, _HAS_FLEX
from continuum.model.rope import RotaryEmbedding
from tests.helpers import DEVICE

HEAD_DIM = 16
HIDDEN = 64
HEADS = 4
WINDOW = 8


def make_attention(impl: str, is_global: bool) -> ContinuumAttention:
    rope = RotaryEmbedding(HEAD_DIM, theta=10_000.0, max_pos=128).to(DEVICE)
    return ContinuumAttention(
        hidden_size=HIDDEN,
        num_heads=HEADS,
        rope=rope,
        is_global=is_global,
        window_size=WINDOW,
        dropout=0.0,
        attn_impl=impl,
    ).to(DEVICE)


def reference_sdpa(attn: ContinuumAttention, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    B, T, _ = x.shape
    q = attn.q_proj(x).view(B, T, HEADS, HEAD_DIM).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, HEADS, HEAD_DIM).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, HEADS, HEAD_DIM).transpose(1, 2)
    cos, sin = attn.rope(T, x.device, x.dtype)
    from continuum.model.rope import apply_rope

    q, k = apply_rope(q, k, cos, sin)
    allowed = torch.ones(T, T, dtype=torch.bool, device=x.device)
    if not attn.is_global:
        idx = torch.arange(T, device=x.device)
        allowed = (idx[:, None] - idx[None, :]).abs() < attn.window_size
    if mask is not None:
        allowed = allowed[None, None] & mask.bool()[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    return attn.out_proj(out.transpose(1, 2).contiguous().view(B, T, -1))


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    @unittest.skipUnless(
        _HAS_FLEX and torch.cuda.is_available(), "FlexAttention requires CUDA"
    )
    def test_flex_matches_sdpa_local_no_padding(self):
        x = torch.randn(2, 40, HIDDEN, device=DEVICE)
        sdpa = make_attention("sdpa", is_global=False).eval()
        flex = make_attention("flex", is_global=False).eval()
        flex.load_state_dict(sdpa.state_dict())
        with torch.no_grad():
            y_sdpa = sdpa(x)
            y_flex = flex(x)
        self.assertTrue(torch.allclose(y_sdpa, y_flex, atol=1e-4, rtol=1e-4))

    def test_padding_keys_masked_global_and_local(self):
        for is_global in (True, False):
            attn = make_attention("sdpa", is_global=is_global).eval()
            x = torch.randn(1, 30, HIDDEN, device=DEVICE)
            mask = torch.ones(1, 30, dtype=torch.long, device=DEVICE)
            mask[0, 20:] = 0
            x2 = x.clone()
            x2[0, 20:] = torch.randn(10, HIDDEN, device=DEVICE)
            with torch.no_grad():
                y1 = attn(x, mask)
                y2 = attn(x2, mask)
            real = mask[0].bool()
            self.assertTrue(torch.allclose(y1[0, real], y2[0, real], atol=1e-5, rtol=1e-4))

    def test_padding_falls_back_to_sdpa(self):
        if not _HAS_FLEX:
            self.skipTest("torch FlexAttention unavailable")
        x = torch.randn(2, 20, HIDDEN, device=DEVICE)
        mask = torch.ones(2, 20, dtype=torch.long, device=DEVICE)
        mask[0, 15:] = 0
        sdpa = make_attention("sdpa", is_global=False).eval()
        flex = make_attention("flex", is_global=False).eval()
        flex.load_state_dict(sdpa.state_dict())
        self.assertFalse(flex._can_use_flex(mask, None))
        with torch.no_grad():
            self.assertTrue(torch.allclose(sdpa(x, mask), flex(x, mask), atol=1e-6))

    def test_matches_reference_mask(self):
        for is_global in (True, False):
            attn = make_attention("sdpa", is_global=is_global).eval()
            x = torch.randn(2, 24, HIDDEN, device=DEVICE)
            mask = torch.ones(2, 24, dtype=torch.long, device=DEVICE)
            mask[0, 18:] = 0
            with torch.no_grad():
                got = attn(x, mask)
                want = reference_sdpa(attn, x, mask)
            self.assertTrue(torch.allclose(got, want, atol=1e-5))

    @unittest.skipUnless(
        _HAS_FLEX and torch.cuda.is_available(), "FlexAttention requires CUDA"
    )
    def test_flex_backward(self):
        attn = make_attention("flex", is_global=False).train()
        x = torch.randn(2, 32, HIDDEN, device=DEVICE, requires_grad=True)
        y = attn(x)
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
