from __future__ import annotations

import unittest
from pathlib import Path

from continuum.config import ModelConfig, load_model_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    def test_repo_model_config(self):
        cfg = load_model_config(ROOT / "configs" / "model.yaml")
        self.assertEqual(cfg.vocab_size, 32_768)
        self.assertEqual(cfg.hidden_size, 512)
        self.assertEqual(cfg.num_hidden_layers, 12)
        self.assertEqual(cfg.head_dim, 64)
        self.assertEqual(cfg.max_position_embeddings, 4096)
        self.assertIn(cfg.local_attn_impl, {"auto", "flex", "sdpa"})

    def test_global_layer_pattern(self):
        cfg = ModelConfig()
        got = [cfg.layer_is_global(i) for i in range(12)]
        want = [True, False, False] * 4
        self.assertEqual(got, want)

    def test_rope_theta_per_layer(self):
        cfg = ModelConfig()
        self.assertEqual(cfg.rope_theta_for_layer(0), cfg.rope_theta_global)
        self.assertEqual(cfg.rope_theta_for_layer(1), cfg.rope_theta)

    def test_invalid_attn_impl(self):
        with self.assertRaises(ValueError):
            ModelConfig(local_attn_impl="flash")

    def test_invalid_head_divisibility(self):
        with self.assertRaises(ValueError):
            ModelConfig(hidden_size=513, num_attention_heads=8)

    def test_from_dict_ignores_unknown(self):
        cfg = ModelConfig.from_dict({"hidden_size": 768, "not_a_field": 1})
        self.assertEqual(cfg.hidden_size, 768)


if __name__ == "__main__":
    unittest.main()
