# Stage D teacher dataset on a second DGX Spark

This runbook generates the Stage D distillation dataset with
**Qwen/Qwen3-Embedding-8B** on a second DGX Spark GB10 while Stage B trains on
the first machine.

The output is:

- `data/stage_d/inputs.jsonl` — 2M source-balanced query/positive rows
- `data/stage_d/teacher_queries/` — teacher query embeddings, sharded
- `data/stage_d/teacher_docs/` — teacher positive embeddings, sharded
- `data/stage_d/stage_d_train.jsonl` — queries with 7 hard negatives each
- `data/stage_d/teacher_queries.npy` — optional concatenated query embeddings
- `data/stage_d/teacher_docs.npy` — optional concatenated positive embeddings
- `data/stage_d/stage_d_train.manifest.json`
- `data/stage_d/SHA256SUMS.json`

At 2M rows and 4096 dimensions, each concatenated embedding array is about
**16.4 GB** in float16. Both together are about **32.8 GB**.

## 0. Copy the new scripts to the second machine

The scripts are not committed yet, so copy them explicitly.

From the training machine:

```bash
rsync -avP \
  scripts/prepare_stage_d_inputs.py \
  scripts/embed_teacher.py \
  scripts/mine_stage_d_negatives.py \
  scripts/validate_stage_d.py \
  STAGE_D_TEACHER.md \
  other-dgx:~/continuum-embedding-V1/
```

If the second machine does not have the repo:

```bash
rsync -avP \
  --exclude data \
  --exclude checkpoints \
  --exclude logs \
  --exclude .git \
  ./ other-dgx:~/continuum-embedding-V1/
```

## 1. Build the 2M-row input sample on the training machine

This is CPU/disk work. It can run while Stage B trains, but `nice` it so training
keeps priority:

```bash
mkdir -p data/stage_d
nice -n 10 /home/parsheris2405/hf_env/bin/python \
  scripts/prepare_stage_d_inputs.py \
  --pairs-dir data/stage_b \
  --out data/stage_d/inputs.jsonl \
  --target 2000000 \
  --seed 42
```

The sampler takes an equal reservoir from each Stage B source file, so small
code/cyber sources are not drowned out by the web/Q&A files.

### Prebuilt sample

If you do not want to rebuild it, download the 1,966,193-row sample from the
GitHub release:

```bash
mkdir -p data/stage_d
cd data/stage_d
base=https://github.com/parsheris/continuum-embedding-V1/releases/download/stage-d-inputs-v1
curl -L -O "$base/inputs.jsonl.zst"
curl -L -O "$base/inputs.manifest.json"
curl -L -O "$base/SHA256SUMS.txt"
sha256sum -c SHA256SUMS.txt
zstd -d inputs.jsonl.zst
cd -
```

Expected output:

```text
data/stage_d/inputs.jsonl
data/stage_d/inputs.manifest.json
```

For much faster embedding, sort by length once and use
`data/stage_d/inputs_sorted.jsonl` in place of `inputs.jsonl` below:

```bash
python scripts/sort_stage_d_inputs.py \
  --input data/stage_d/inputs.jsonl \
  --out data/stage_d/inputs_sorted.jsonl
```

Sorting cuts padding substantially because batches no longer mix short queries
with 1,024-token documents.

Each row looks like:

```json
{
  "id": "d00000000",
  "query": "...",
  "positive": "...",
  "source": "codesearchnet_docstrings",
  "instruction": "Given a code description or docstring, retrieve the matching function.",
  "split": "train"
}
```

Check:

```bash
wc -l data/stage_d/inputs.jsonl
head -1 data/stage_d/inputs.jsonl
```

## 2. Transfer the input sample

```bash
rsync -avP \
  data/stage_d/inputs.jsonl \
  data/stage_d/inputs.manifest.json \
  other-dgx:~/continuum-embedding-V1/data/stage_d/
```

The sample is much smaller than the full 63 GB Stage B corpus.

## 3. Set up the second DGX Spark

Use the existing project environment if it exists:

```bash
source /home/parsheris2405/hf_env/bin/activate
python --version
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

If that path does not exist, create an environment:

```bash
python -m venv ~/hf_env
source ~/hf_env/bin/activate
pip install --upgrade pip
pip install torch transformers datasets huggingface_hub numpy pyarrow tqdm
```

The miner uses PyTorch, not FAISS, so `faiss` is not required.

Set a few safe defaults:

```bash
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 4. Download the teacher

```bash
mkdir -p data/models
huggingface-cli download Qwen/Qwen3-Embedding-8B \
  --local-dir data/models/Qwen3-Embedding-8B
```

Verify it loads:

```bash
python - <<'PY'
from transformers import AutoModel, AutoTokenizer
path = "data/models/Qwen3-Embedding-8B"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModel.from_pretrained(path, torch_dtype="bfloat16")
print("hidden_size", model.config.hidden_size)
print("vocab", len(tok))
PY
```

Expected hidden size for the 8B teacher: **4096**.

Smoke-test the embedder on 32 rows before launching the full job:

```bash
python scripts/embed_teacher.py \
  --input data/stage_d/inputs.jsonl \
  --out-dir /tmp/teacher_smoke \
  --field query \
  --is-query \
  --model data/models/Qwen3-Embedding-8B \
  --batch-size 8 \
  --max-length 1024 \
  --device cuda \
  --limit 32
```

Check that `/tmp/teacher_smoke/manifest.json` says `dim: 4096` and that the
`.npy` shard contains 32 normalized rows.

## 5. Embed queries and positives

Run these sequentially on the single GB10 GPU. Do not run them concurrently.

### 5.1 Query embeddings

```bash
mkdir -p logs
nohup python scripts/embed_teacher.py \
  --input data/stage_d/inputs.jsonl \
  --out-dir data/stage_d/teacher_queries \
  --field query \
  --is-query \
  --model data/models/Qwen3-Embedding-8B \
  --batch-size 32 \
  --max-length 1024 \
  --shard-size 100000 \
  --device cuda \
  > logs/teacher_queries.log 2>&1 &
```

Monitor:

```bash
tail -f logs/teacher_queries.log
```

### 5.2 Positive-document embeddings

```bash
nohup python scripts/embed_teacher.py \
  --input data/stage_d/inputs.jsonl \
  --out-dir data/stage_d/teacher_docs \
  --field positive \
  --model data/models/Qwen3-Embedding-8B \
  --batch-size 32 \
  --max-length 1024 \
  --shard-size 100000 \
  --device cuda \
  > logs/teacher_docs.log 2>&1 &
```

Query formatting uses:

```text
Instruct: <instruction from the row>
Query: <query>
```

Positive documents use no instruction. Query and positive embeddings must use the
same teacher model and the same `max_length`.

If the GPU runs out of memory:

- lower `--batch-size` to `16` or `8`
- keep `--max-length 1024`
- do not change the teacher model between the two passes

## 6. Mine 7 hard negatives per query

```bash
nohup python scripts/mine_stage_d_negatives.py \
  --inputs data/stage_d/inputs.jsonl \
  --query-dir data/stage_d/teacher_queries \
  --doc-dir data/stage_d/teacher_docs \
  --out data/stage_d/stage_d_train.jsonl \
  --k 64 \
  --negatives 7 \
  --candidate-pool 20 \
  --margin 0.0 \
  --batch-queries 4096 \
  --batch-docs 65536 \
  --device cuda \
  --save-concat \
  > logs/stage_d_mine.log 2>&1 &
```

Monitor:

```bash
tail -f logs/stage_d_mine.log
```

What it does:

1. Loads all teacher query and positive embeddings.
2. For each query, searches the full positive pool in GPU chunks.
3. Excludes the query's own positive and exact duplicate documents.
4. Keeps up to 20 hard candidates with teacher score at or below the positive.
5. Fills any missing slots from random non-positive documents whose teacher
   score is also at or below the positive.
6. Writes `stage_d_train.jsonl` with `negative_ids` pointing into the teacher
   document embedding array.
7. With `--save-concat`, writes `teacher_queries.npy` and `teacher_docs.npy`.

## 7. Validate

```bash
python scripts/validate_stage_d.py \
  --inputs data/stage_d/inputs.jsonl \
  --mined data/stage_d/stage_d_train.jsonl \
  --query-dir data/stage_d/teacher_queries \
  --doc-dir data/stage_d/teacher_docs \
  --expect-negatives 7 \
  --write-sha256
```

It checks:

- input and mined row counts match
- exactly 7 negatives per query
- positive is not in negatives
- query is not inside any negative
- negatives are unique
- teacher embedding shard counts, dimensions, finite values, and L2 norms
- writes `SHA256SUMS.json`

A small number of rows with `teacher_negative_score > teacher_positive_score` is
allowed and reported. If it is large, inspect the scores before training.

## 8. Transfer the result back

If the training machine will use the concatenated arrays:

```bash
rsync -avP \
  data/stage_d/stage_d_train.jsonl \
  data/stage_d/stage_d_train.manifest.json \
  data/stage_d/teacher_queries.npy \
  data/stage_d/teacher_docs.npy \
  data/stage_d/SHA256SUMS.json \
  training-dgx:~/continuum-embedding-V1/data/stage_d/
```

If the network is slow, transfer the shard directories instead:

```bash
rsync -avP data/stage_d/teacher_queries data/stage_d/teacher_docs \
  training-dgx:~/continuum-embedding-V1/data/stage_d/
```

Verify on the training machine:

```bash
python - <<'PY'
import json, numpy as np
q = np.load("data/stage_d/teacher_queries.npy", mmap_mode="r")
d = np.load("data/stage_d/teacher_docs.npy", mmap_mode="r")
print(q.shape, q.dtype)
print(d.shape, d.dtype)
print("rows", q.shape[0], d.shape[0])
PY
```

## 9. How Stage D uses the files

Expected Stage D paths:

```text
data/stage_d/stage_d_train.jsonl
data/stage_d/teacher_queries.npy
data/stage_d/teacher_docs.npy
```

Each mined row provides:

- `query`
- `positive`
- `negatives` (7 strings)
- `positive_id` (row index into `teacher_docs.npy`)
- `negative_ids` (7 row indices into `teacher_docs.npy`)
- `instruction`
- `source`
- `split`
- teacher scores

Stage D config should use:

```yaml
teacher: Qwen/Qwen3-Embedding-8B
teacher_dim: 4096
hard_negatives_per_query: 7
batch_size: 1024
max_seq_len: 1024
```

If you switch to a different teacher:

| Model | Dim |
|---|---:|
| Qwen3-Embedding-8B | 4096 |
| Qwen3-Embedding-4B | 2560 |
| Qwen3-Embedding-0.6B | 1024 |

Update `teacher_dim` and the Stage D student projection if you change models.

## Expected timing on the second DGX Spark

For 2M queries + 2M positives = 4M teacher embeddings:

- 8B bf16, batch 32, max length 1024: roughly **6–15 hours** total
- mining 2M×2M top-64 in GPU chunks: roughly **1–3 hours**
- validation and packaging: under 1 hour

So the whole teacher dataset should be ready in roughly **8–18 hours**, leaving
the first DGX Spark to finish Stage B.

## Rules

- Use only Stage B **train** pairs. Do not use `data/raw/evals/**`.
- Keep the teacher model, revision, `max_length`, instruction templates, and
  embedding dtype identical across queries and docs.
- Do not mix 8B, 4B, and 0.6B embeddings in one cache.
- Keep `query not in positive` and `query not in negative`.
- Transfer and verify `SHA256SUMS.json` before starting Stage D.
