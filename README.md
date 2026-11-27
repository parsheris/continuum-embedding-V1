# continuum-embedding-V1

A ~50M parameter open-weight multilingual embedding model specialized for **code search, cybersecurity retrieval, and systems analysis**. Built to run on a single NVIDIA DGX Spark (GB10).

## Architecture

- ModernBERT-style bidirectional encoder: 12 layers × 512 hidden, GeGLU FFN, alternating global/local sliding-window attention
- Custom byte-level BPE tokenizer (~32k vocab) trained on code + cyber + multilingual web
- 4096-token context (RoPE with per-layer θ scaling)
- Matryoshka embeddings: usable at {512, 256, 128, 64, 32} dims
- GOR regularization for near-lossless binary quantization

## Training pipeline (4 stages)

| Stage | Objective | Scale |
|---|---|---|
| A — MLM | Masked language modeling on domain mix | ~8B tokens (multi-epoch) |
| B — Weak contrastive | In-batch InfoNCE on mined pairs | ~25M pairs |
| C — Supervised FT | Multi-task + instructions + MRL | ~2–6M pairs |
| D — Distillation | Qwen3-Embedding-8B teacher + hard negatives + GOR | same data as C + mining |

## Quickstart

```bash
# install
pip install -r requirements.txt

# smoke test (CPU or CUDA)
python scripts/smoke_test.py

# unit tests
python -m unittest discover -s tests -v

# training throughput / memory (bf16 + torch.compile)
python scripts/benchmark_model.py --compile --seq-lens 512 1024 2048 4096 --batch-size 32

# train tokenizer (after preparing corpus — see DATASETS.md)
python scripts/train_tokenizer.py --config configs/tokenizer.yaml \
  --corpus-dir data/raw/tokenizer --out data/tokenizer/continuum_tokenizer.json

# Stage A: tokenize -> uint16 shards; then MLM training
python scripts/prepare_stage_a.py --max-tokens 2_000_000 --skip-holdout  # smoke
python scripts/prepare_stage_a.py                                      # full
python scripts/train_stage_a.py --compile --device cuda
python scripts/train_stage_a.py --compile --device cuda --resume auto
```

## Layout

```
configs/          model, tokenizer, data-mixture YAMLs
continuum/
  config.py       ModelConfig dataclass
  model/          encoder, attention, RoPE, pooling, ContinuumEmbedding
  tokenizer/      frozen v3.1 constants + fast batch encoder
  data/           denylist, MLM masking, packed Stage A shard reader
  training/       losses (InfoNCE, CoSENT, distill, MRL) + Stage A loop
  eval/           CoIR-style metrics + continuum-cyber-eval schema
scripts/          prepare_stage_a.py, train_stage_a.py, benchmark_model.py
data/             raw/, processed/, tokenizer/, checkpoints/, cache/
DATASETS.md       full download checklist + gated-access links
```

## Hardware target

NVIDIA DGX Spark: GB10, 128GB unified LPDDR5X (273 GB/s), BF16 training, CUDA 13. The model is designed to fit comfortably and train end-to-end in ~2 weeks.

## Status

- [x] Scaffold: architecture, configs, losses, eval schema, smoke test
- [x] Architecture hardening: FlexAttention local+global doc masking, GOR projection, MRL/CoSENT fixes, 47 unit tests
- [x] Throughput benchmark: ~60k tok/s (MLM+AdamW, bf16, compiled) on GB10
- [x] Tokenizer trained on real corpus (v3.1 frozen)
- [x] Stage A pipeline: denylisted tokenization, packed doc-boundary masks, resume/eval loop
- [ ] Stage A MLM pretraining
- [ ] Stage B contrastive
- [ ] Stage C supervised FT
- [ ] Stage D distillation
- [ ] continuum-cyber-eval v1
- [ ] HF release
