from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from continuum.training.losses import (
    coSent_loss,
    cosine_distill_loss,
    infonce_loss,
    kl_contrastive_distill_loss,
    matryoshka_wrap_loss,
)


class LossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_infonce_prefers_matching_pairs(self):
        q = F.normalize(torch.randn(8, 16), dim=-1)
        d = F.normalize(torch.randn(8, 16), dim=-1)
        match = infonce_loss(q, q, temperature=0.05)
        random = infonce_loss(q, d, temperature=0.05)
        self.assertLess(match.item(), math.log(8))
        self.assertLess(match.item(), random.item())

    def test_infonce_symmetry(self):
        q = F.normalize(torch.randn(6, 16), dim=-1)
        d = F.normalize(torch.randn(6, 16), dim=-1)
        self.assertTrue(torch.allclose(infonce_loss(q, d), infonce_loss(d, q), atol=1e-6))

    def _pairs_with_sims(self, sims: list[float]):
        q = torch.tensor([[1.0, 0.0]] * len(sims))
        d = torch.tensor([[s, math.sqrt(max(1.0 - s * s, 0.0))] for s in sims])
        return q, d

    def test_cosent_rewards_correct_ordering(self):
        scores = torch.tensor([3.0, 2.0, 1.0])
        q_good, d_good = self._pairs_with_sims([0.9, 0.5, 0.1])
        q_bad, d_bad = self._pairs_with_sims([0.1, 0.5, 0.9])
        good = coSent_loss(q_good, d_good, scores)
        bad = coSent_loss(q_bad, d_bad, scores)
        self.assertLess(good.item(), bad.item() - 0.1)

    def test_cosent_no_pairs(self):
        q, d = self._pairs_with_sims([0.5, 0.5])
        loss = coSent_loss(q, d, torch.tensor([2.0, 2.0]))
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_matryoshka_renormalizes_each_prefix(self):
        emb = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        seen_norms: list[float] = []
        seen_dims: list[int] = []

        def base(e, other):
            self.assertEqual(e.shape[-1], other.shape[-1])
            seen_dims.append(e.shape[-1])
            seen_norms.append(e.norm(dim=-1).max().item())
            return (e * other).sum(dim=-1).mean()

        loss = matryoshka_wrap_loss(base, emb, [32, 16, 8], other=emb)
        self.assertEqual(seen_dims, [32, 16, 8])
        self.assertTrue(all(abs(n - 1.0) < 1e-5 for n in seen_norms))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(emb.grad)
        self.assertTrue(torch.isfinite(emb.grad).all())

    def test_matryoshka_rejects_bad_args(self):
        emb = F.normalize(torch.randn(2, 16), dim=-1)
        with self.assertRaises(ValueError):
            matryoshka_wrap_loss(lambda e: e.mean(), emb, [32])
        with self.assertRaises(ValueError):
            matryoshka_wrap_loss(lambda e: e.mean(), emb, [16, 8], weights=[1.0])

    def test_cosine_distill(self):
        a = F.normalize(torch.randn(4, 8), dim=-1)
        self.assertAlmostEqual(cosine_distill_loss(a, a).item(), 0.0, places=6)
        x = torch.tensor([[1.0, 0.0]])
        y = torch.tensor([[0.0, 1.0]])
        self.assertAlmostEqual(cosine_distill_loss(x, y).item(), 1.0, places=6)

    def test_kl_distill_zero_for_identical(self):
        sims = torch.randn(6, 6)
        loss = kl_contrastive_distill_loss(sims, sims)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
