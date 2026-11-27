# AGENTS.md

## Environment (DGX Spark GB10)

- Host: aarch64, 20 cores, 119 GiB unified memory, CUDA 13.2 driver.
- System `python3` has **no torch**. Use the project CUDA env:

  ```bash
  /home/parsheris2405/hf_env/bin/python --version
  # torch 2.14.1+cu130, transformers 5.20.2, tokenizers 0.23.3, datasets 5.1.0
  ```

  Or `source /home/parsheris2405/hf_env/bin/activate`.

## Commands

```bash
# model smoke test (CPU/CUDA)
python scripts/smoke_test.py

# unit tests (47 tests, CPU/CUDA)
python -m unittest discover -s tests -v

# Stage A: tokenize corpora -> uint16 shards (smoke / full)
python scripts/prepare_stage_a.py --max-tokens 2_000_000 --skip-holdout
python scripts/prepare_stage_a.py

# Stage A: MLM training (resume with --resume auto)
python scripts/train_stage_a.py --compile --device cuda
python scripts/train_stage_a.py --compile --device cuda --resume auto

# tokenizer validation against frozen v3.1
python scripts/validate_tokenizer.py

# training throughput / memory (packed sequences -> FlexAttention)
python scripts/benchmark_model.py --compile --seq-lens 512 1024 2048 4096 \
  --batch-size 32 --warmup 1 --steps 2
```

Measured on this GB10 (MLM + AdamW, bf16, compiled): ~60k tok/s across
512-4096 context. Long-context attention dominates memory: 32x4096 peaked at
~80 GB, while 8x4096 peaked at ~20 GB with similar throughput. Stage A caps
micro-batches at `max_batch_tokens` (default 32768).

## Conventions

- Model defaults live in `continuum/config.py`; training values in `configs/*.yaml`.
- `local_attn_impl: auto` uses FlexAttention for local layers on **padding-free**
  batches (`attention_mask=None`, e.g. packed Stage A) and SDPA for padded
  batches (evaluation/contrastive). Global layers also use FlexAttention when
  packed `document_ids` are supplied, with a document-boundary `score_mod`.
  Prewarm masks with `continuum.model.attention.prewarm_attention_masks()`
  before `torch.compile`.
- The tokenizer is frozen (`data/tokenizer/FROZEN.json`, sha256 `dd1f335d…39a70`).
  Do not retrain or edit it.
- Never train on `data/raw/evals/**`; apply `data/raw/denylist/` in every loader.
- Tests should run on both CPU and CUDA; keep tiny configs for fast iteration.
