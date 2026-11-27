from __future__ import annotations

import math
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from continuum import ContinuumEmbedding, load_model_config
from tests.helpers import DEVICE, expected_parameters, tiny_config

ROOT = Path(__file__).resolve().parents[1]


class ModelTest(unittest.TestCase):
    def _model(self, cfg=None):
        cfg = cfg or tiny_config()
        torch.manual_seed(0)
        model = ContinuumEmbedding(cfg).to(DEVICE)
        model.eval()
        return cfg, model

    def test_parameter_count_real_config(self):
        cfg = load_model_config(ROOT / "configs" / "model.yaml")
        model = ContinuumEmbedding(cfg)
        n = model.num_parameters()
        expected = expected_parameters(cfg)
        self.assertEqual(n, expected)
        self.assertGreater(n, 50_000_000)
        self.assertLess(n, 51_500_000)

    def test_parameter_count_tiny_config(self):
        cfg, model = self._model()
        self.assertEqual(model.num_parameters(), expected_parameters(cfg))

    def test_forward_shapes_and_norms(self):
        cfg, model = self._model()
        B, T = 3, 32
        ids = torch.randint(0, cfg.vocab_size, (B, T), device=DEVICE)
        mask = torch.ones(B, T, dtype=torch.long, device=DEVICE)
        mask[0, -5:] = 0
        with torch.no_grad():
            emb = model(ids, mask)
            self.assertEqual(emb.shape, (B, cfg.embedding_dim))
            self.assertTrue(torch.isfinite(emb).all())
            self.assertTrue(torch.allclose(emb.norm(dim=-1), torch.ones(B, device=DEVICE), atol=1e-5))
            for d in cfg.matryoshka_dims:
                e = model(ids, mask, matryoshka_dim=d)
                self.assertEqual(e.shape, (B, d))
                self.assertTrue(torch.allclose(e.norm(dim=-1), torch.ones(B, device=DEVICE), atol=1e-5))

    def test_padding_does_not_change_embedding(self):
        cfg, model = self._model()
        B, T = 2, 32
        torch.manual_seed(1)
        ids = torch.randint(0, cfg.vocab_size, (B, T), device=DEVICE)
        mask = torch.ones(B, T, dtype=torch.long, device=DEVICE)
        mask[0, 20:] = 0
        ids2 = ids.clone()
        ids2[0, 20:] = torch.randint(0, cfg.vocab_size, (T - 20,), device=DEVICE)
        with torch.no_grad():
            e1 = model(ids, mask)
            e2 = model(ids2, mask)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-6, rtol=1e-5))

    def test_mlm_logits_finite_with_padding(self):
        cfg, model = self._model()
        ids = torch.randint(0, cfg.vocab_size, (2, 16), device=DEVICE)
        mask = torch.ones(2, 16, dtype=torch.long, device=DEVICE)
        mask[1, 10:] = 0
        with torch.no_grad():
            logits = model.forward_mlm(ids, mask)
        self.assertEqual(logits.shape, (2, 16, cfg.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())

    def test_initialization_keeps_mlm_loss_near_uniform(self):
        cfg, model = self._model()
        ids = torch.randint(12, cfg.vocab_size, (2, 16), device=DEVICE)
        with torch.no_grad():
            logits = model.forward_mlm(ids)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), ids.view(-1))
        self.assertLess(model.encoder.embeddings.weight.std().item(), 0.05)
        self.assertLess(abs(loss.item() - math.log(cfg.vocab_size)), 2.0)

    def test_gor_zero_at_identity_then_positive(self):
        _, model = self._model()
        gor0 = model.gor_regularization()
        self.assertEqual(gor0.item(), 0.0)

        with torch.no_grad():
            model.proj.weight.add_(torch.randn_like(model.proj.weight) * 0.1)
        model.zero_grad(set_to_none=True)
        gor1 = model.gor_regularization()
        self.assertGreater(gor1.item(), 0.0)
        gor1.backward()
        self.assertIsNotNone(model.proj.weight.grad)
        self.assertTrue(torch.isfinite(model.proj.weight.grad).all())

    def test_long_sequence_beyond_rope_cache(self):
        cfg = tiny_config(max_position_embeddings=64, local_window_size=16)
        _, model = self._model(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, 80), device=DEVICE)
        with torch.no_grad():
            emb = model(ids)
        self.assertEqual(emb.shape, (1, cfg.embedding_dim))
        self.assertTrue(torch.isfinite(emb).all())
        self.assertEqual(model.encoder.rotary_global.max_pos, 64)

    def test_backward_through_flex_and_sdpa(self):
        for impl in ("sdpa", "flex"):
            cfg = tiny_config(local_attn_impl=impl, num_hidden_layers=3)
            _, model = self._model(cfg)
            model.train()
            ids = torch.randint(0, cfg.vocab_size, (2, 20), device=DEVICE)
            emb = model(ids)
            loss = emb.square().mean()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
