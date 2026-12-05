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

# unit tests (50 tests, CPU/CUDA)
python -m unittest discover -s tests -v

# Stage A: stage/filter secdata -> security_docs/security_code + cyber
python scripts/prepare_secdata.py --max-docs 5000          # smoke
python scripts/prepare_secdata.py --github-sample-rate 1.0

# Stage A: tokenize corpora -> uint16 shards (smoke / full)
python scripts/prepare_stage_a.py --max-tokens 2_000_000 --skip-holdout
python scripts/prepare_stage_a.py

# Stage A: MLM training (16B, data/stage_a_v2; resume with --resume auto)
python scripts/train_stage_a.py --compile --device cuda
python scripts/train_stage_a.py --compile --device cuda --resume auto

# Stage B: build pairs -> InfoNCE training (data/stage_b is ignored)
python scripts/prepare_stage_b.py --sources codesearchnet stackexchange cve
python scripts/prepare_stage_b_extra.py --sources commitpackft finewiki stackoverflow stackexchange_all fineweb
python scripts/prepare_stage_b_code.py --max-pairs 5000000
python scripts/prepare_stage_b_csn_extra.py --max-pairs 3000000
python scripts/prepare_stage_b_cyber.py --max-pairs 4000000
python scripts/train_stage_b.py --compile --device cuda --streaming --epochs 2 --steps-per-epoch 14530

# Stage D: teacher dataset (run on second DGX Spark; see STAGE_D_TEACHER.md)
python scripts/prepare_stage_d_inputs.py --target 2000000
python scripts/embed_teacher.py --input data/stage_d/inputs.jsonl --out-dir data/stage_d/teacher_queries --field query --is-query --batch-size 32
python scripts/embed_teacher.py --input data/stage_d/inputs.jsonl --out-dir data/stage_d/teacher_docs --field positive --batch-size 32
python scripts/mine_stage_d_negatives.py --inputs data/stage_d/inputs.jsonl --query-dir data/stage_d/teacher_queries --doc-dir data/stage_d/teacher_docs --out data/stage_d/stage_d_train.jsonl --save-concat
python scripts/validate_stage_d.py --inputs data/stage_d/inputs.jsonl --mined data/stage_d/stage_d_train.jsonl --query-dir data/stage_d/teacher_queries --doc-dir data/stage_d/teacher_docs --write-sha256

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
- Stage B pairs must satisfy `query not in doc`; `--streaming` round-robins
  across `data/stage_b/*.jsonl` with a shuffle buffer.
- The tokenizer is frozen (`data/tokenizer/FROZEN.json`, sha256 `dd1f335d…39a70`).
  Do not retrain or edit it.
- Never train on `data/raw/evals/**`; apply `data/raw/denylist/` in every loader.
- Tests should run on both CPU and CUDA; keep tiny configs for fast iteration.
