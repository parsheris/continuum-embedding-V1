from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from continuum.data.mlm import mask_tokens
from continuum.data.prepare import prepare_holdout, prepare_shards
from continuum.data.stage_a import PackedDataset, source_token_counts
from continuum.tokenizer import EOS_ID, MASK_ID
from continuum.training.stage_a import train
from tests.helpers import DEVICE, tiny_config

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data" / "tokenizer" / "tokenizer.json"


def write_manifest(root: Path, doc_tokens: list[list[int]]) -> Path:
    shard = root / "shard_00000"
    shard.mkdir(parents=True)
    flat = np.concatenate([np.asarray(d, dtype=np.uint16) for d in doc_tokens])
    flat.tofile(shard / "tokens.bin")
    lengths = np.asarray([len(d) for d in doc_tokens], dtype=np.int32)
    np.save(shard / "doc_lengths.npy", lengths)
    np.save(shard / "source_ids.npy", np.zeros(len(doc_tokens), dtype=np.uint8))
    meta = {
        "path": "shard_00000",
        "tokens": int(lengths.sum()) + len(lengths),
        "docs": len(doc_tokens),
        "source_counts": {"test": len(doc_tokens)},
    }
    manifest = {
        "version": 1,
        "kind": "stage_a_mlm",
        "eos_id": EOS_ID,
        "sources": ["test"],
        "shards": [meta],
        "total_docs": len(doc_tokens),
        "total_tokens": meta["tokens"],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


class MaskingTest(unittest.TestCase):
    def test_special_tokens_are_never_masked(self):
        gen = torch.Generator().manual_seed(0)
        ids = torch.cat([torch.arange(12), torch.arange(100, 300)])
        ids = ids.repeat(3).reshape(3, -1)
        masked, labels, selected = mask_tokens(ids, 0.5, generator=gen)
        specials = ids < 12
        self.assertFalse(selected[specials].any())
        self.assertTrue((labels[specials] == -100).all())
        self.assertTrue(torch.equal(masked[specials], ids[specials]))

    def test_labels_match_selected_originals(self):
        gen = torch.Generator().manual_seed(1)
        ids = torch.randint(12, 1000, (4, 32))
        masked, labels, selected = mask_tokens(ids, 0.4, generator=gen)
        self.assertTrue(torch.equal(labels[selected], ids[selected]))
        self.assertTrue((labels[~selected] == -100).all())
        allowed = (masked == MASK_ID) | (masked == ids) | (masked >= 12)
        self.assertTrue(allowed.all())

    def test_reproducible_with_generator(self):
        ids = torch.randint(12, 1000, (2, 16))
        a = mask_tokens(ids, 0.3, generator=torch.Generator().manual_seed(7))
        b = mask_tokens(ids, 0.3, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            mask_tokens(torch.ones(2, 2, dtype=torch.long), 0.0)


class PackingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.docs = [[10, 11, 12], [20, 21], [30, 31, 32, 33]]
        self.manifest = write_manifest(self.root, self.docs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pack_positions_docs_and_eos(self):
        it = iter(PackedDataset(self.manifest, seq_len=4))
        s0 = next(it)
        self.assertEqual(s0["input_ids"].tolist(), [10, 11, 12, EOS_ID])
        self.assertEqual(s0["document_ids"].tolist(), [0, 0, 0, 0])
        self.assertEqual(s0["position_ids"].tolist(), [0, 1, 2, 3])

        s1 = next(it)
        self.assertEqual(s1["input_ids"].tolist(), [20, 21, EOS_ID, 30])
        self.assertEqual(s1["document_ids"].tolist(), [1, 1, 1, 2])
        self.assertEqual(s1["position_ids"].tolist(), [0, 1, 2, 0])

        s2 = next(it)
        self.assertEqual(s2["input_ids"].tolist(), [31, 32, 33, EOS_ID])
        self.assertEqual(s2["position_ids"].tolist(), [0, 1, 2, 3])

    def test_start_token_is_sample_boundary(self):
        s1 = next(iter(PackedDataset(self.manifest, seq_len=4, start_token=4)))
        self.assertEqual(s1["input_ids"].tolist(), [20, 21, EOS_ID, 30])
        s2 = next(iter(PackedDataset(self.manifest, seq_len=4, start_token=8)))
        self.assertEqual(s2["input_ids"].tolist(), [31, 32, 33, EOS_ID])

    def test_loop_repeats_stream(self):
        it = iter(PackedDataset(self.manifest, seq_len=4, loop=True))
        first = [next(it) for _ in range(3)]
        second = [next(it) for _ in range(3)]
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a["input_ids"], b["input_ids"]))
            self.assertTrue(torch.equal(a["position_ids"], b["position_ids"]))

    def test_loop_false_terminates(self):
        ds = PackedDataset(self.manifest, seq_len=4, loop=False)
        count = 0
        for _ in ds:
            count += 1
            self.assertLess(count, 10)
        self.assertEqual(count, 3)


class PrepareTest(unittest.TestCase):
    def test_prepare_shards_and_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            (raw / "code").mkdir(parents=True)
            (raw / "systems").mkdir()
            code_docs = [
                {"text": "def add(a, b):\n    return a + b\n"},
                {"text": "def mul(a, b):\n    return a * b\n"},
                {"text": "def add(a, b):\n    return a + b\n"},  # duplicate
            ]
            sys_docs = [
                {"text": "systemd service unit restart policy\n"},
                {"text": "linux page cache dirty writeback tuning\n"},
            ]
            for name, docs in (("code/a.jsonl", code_docs), ("systems/b.jsonl", sys_docs)):
                with open(raw / name, "w", encoding="utf-8") as f:
                    for doc in docs:
                        f.write(json.dumps(doc) + "\n")

            out = root / "stage_a"
            manifest = prepare_shards(
                raw,
                out,
                mixture={"code": 0.5, "systems_docs": 0.5},
                tokenizer_path=TOKENIZER,
                holdout_path=None,
                shard_tokens=64,
                batch_size=2,
                max_docs=10,
                dedup=True,
            )
            self.assertEqual(manifest["total_docs"], 4)
            self.assertEqual(manifest["deduped_docs"], 1)
            self.assertEqual(manifest["source_counts"], {"code": 2, "systems_docs": 2})
            self.assertGreater(manifest["total_tokens"], 0)
            counts = source_token_counts(out / "manifest.json")
            self.assertEqual(sum(counts.values()), manifest["total_tokens"])
            self.assertGreater(counts["code"], 0)
            self.assertGreater(counts["systems_docs"], 0)
            self.assertTrue((out / "manifest.json").exists())
            ds = PackedDataset(out / "manifest.json", seq_len=16, loop=False)
            samples = list(ds)
            self.assertGreaterEqual(len(samples), 1)
            self.assertEqual(samples[0]["input_ids"].numel(), 16)

            holdout = root / "holdout.jsonl"
            with open(holdout, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "held out document one"}) + "\n")
                f.write(json.dumps({"text": "held out document two"}) + "\n")
            hm = prepare_holdout(
                holdout,
                out / "holdout",
                tokenizer_path=TOKENIZER,
                shard_tokens=64,
                batch_size=1,
            )
            self.assertEqual(hm["total_docs"], 2)
            self.assertTrue((out / "holdout" / "manifest.json").exists())


class DocumentMaskTest(unittest.TestCase):
    def test_documents_are_attention_isolated(self):
        cfg = tiny_config(num_hidden_layers=2, local_window_size=8, local_attn_impl="sdpa")
        torch.manual_seed(0)
        model = __import__("continuum").ContinuumEmbedding(cfg).to(DEVICE).eval()
        B, T = 1, 16
        ids = torch.randint(12, cfg.vocab_size, (B, T), device=DEVICE)
        docs = torch.zeros(B, T, dtype=torch.long, device=DEVICE)
        docs[:, 8:] = 1
        pos = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0).to(DEVICE)
        ids2 = ids.clone()
        ids2[:, 8:] = torch.randint(12, cfg.vocab_size, (B, 8), device=DEVICE)
        with torch.no_grad():
            h1 = model.encoder(ids, position_ids=pos, document_ids=docs)
            h2 = model.encoder(ids2, position_ids=pos, document_ids=docs)
            h3 = model.encoder(ids, position_ids=pos)
            h4 = model.encoder(ids2, position_ids=pos)
        self.assertTrue(torch.allclose(h1[:, :8], h2[:, :8], atol=1e-5, rtol=1e-4))
        self.assertFalse(torch.allclose(h3[:, :8], h4[:, :8], atol=1e-5, rtol=1e-4))


class TrainingSmokeTest(unittest.TestCase):
    def test_one_step_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            (raw / "code").mkdir(parents=True)
            with open(raw / "code" / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(6):
                    text = f"def function_{i}(x):\n    return x * {i + 1}\n" * 6
                    f.write(json.dumps({"text": text}) + "\n")
            stage_a = root / "stage_a"
            prepare_shards(
                raw,
                stage_a,
                mixture={"code": 1.0},
                tokenizer_path=TOKENIZER,
                holdout_path=None,
                shard_tokens=512,
                batch_size=2,
                max_tokens=4000,
                dedup=True,
            )
            cfg = tiny_config(
                vocab_size=32768,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=64,
                local_window_size=8,
                embedding_dim=32,
                matryoshka_dims=[32],
                local_attn_impl="sdpa",
            )
            ckpt = root / "ckpt"
            kwargs = dict(
                model_config=cfg,
                data_config_path=None,
                stage_a_dir=stage_a,
                output_dir=ckpt,
                batch_size=2,
                grad_accum=1,
                seq_lens=[32],
                total_tokens=1000,
                use_compile=False,
                precision="fp32",
                device="cpu",
                eval_every=0,
                save_every=0,
                log_every=1,
            )
            s1 = train(max_steps=1, **kwargs)
            self.assertEqual(s1["step"], 1)
            self.assertGreater(s1["tokens_seen"], 0)
            self.assertTrue((ckpt / "final.pt").exists())
            self.assertTrue((ckpt / "metrics.jsonl").exists())

            s2 = train(max_steps=2, resume="auto", **kwargs)
            self.assertEqual(s2["step"], 2)
            self.assertGreater(s2["tokens_seen"], s1["tokens_seen"])


if __name__ == "__main__":
    unittest.main()
