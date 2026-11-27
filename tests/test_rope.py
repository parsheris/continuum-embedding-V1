from __future__ import annotations

import unittest

import torch

from continuum.model.rope import RotaryEmbedding, apply_rope
from tests.helpers import DEVICE


class RopeTest(unittest.TestCase):
    def test_cache_shapes_and_unit_circle(self):
        rope = RotaryEmbedding(16, theta=10_000.0, max_pos=64).to(DEVICE)
        cos, sin = rope(32, DEVICE, torch.float32)
        self.assertEqual(cos.shape, (32, 16))
        self.assertEqual(sin.shape, (32, 16))
        self.assertTrue(torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-5))

    def test_deterministic(self):
        rope = RotaryEmbedding(16, theta=10_000.0, max_pos=64).to(DEVICE)
        c1, s1 = rope(32, DEVICE, torch.float32)
        c2, s2 = rope(32, DEVICE, torch.float32)
        self.assertTrue(torch.equal(c1, c2))
        self.assertTrue(torch.equal(s1, s2))

    def test_long_sequence_does_not_mutate_cache(self):
        rope = RotaryEmbedding(16, theta=10_000.0, max_pos=64).to(DEVICE)
        cos, sin = rope(80, DEVICE, torch.float32)
        self.assertEqual(cos.shape, (80, 16))
        self.assertEqual(sin.shape, (80, 16))
        self.assertEqual(rope.max_pos, 64)
        self.assertEqual(rope.cos_cached.shape[0], 64)
        self.assertTrue(torch.isfinite(cos).all())

    def test_apply_rope_preserves_norm(self):
        rope = RotaryEmbedding(16, theta=10_000.0, max_pos=64).to(DEVICE)
        q = torch.randn(2, 4, 32, 16, device=DEVICE)
        k = torch.randn(2, 4, 32, 16, device=DEVICE)
        cos, sin = rope(32, DEVICE, torch.float32)
        q2, k2 = apply_rope(q, k, cos, sin)
        self.assertEqual(q2.shape, q.shape)
        self.assertTrue(torch.allclose(q2.norm(dim=-1), q.norm(dim=-1), atol=1e-4))
        self.assertTrue(torch.allclose(k2.norm(dim=-1), k.norm(dim=-1), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
