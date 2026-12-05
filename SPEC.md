# continuum-embedding-V1 — Full Specification

Last updated: 2026-11-29

## 1. Project Summary

`continuum-embedding-V1` is a ~50M-parameter open-weight multilingual embedding
model specialized for:

- code search and code retrieval
- cybersecurity retrieval
- systems analysis

The target deployment is a single NVIDIA DGX Spark GB10. The model is trained in
four stages: masked-language-model pretraining (Stage A), weak contrastive
learning (Stage B), supervised multi-task fine-tuning (Stage C), and distillation
with hard negatives (Stage D).

Current status: Stage A MLM completed the locked 16B-token target over the
2.922B-token `data/stage_a_v2` corpus. Stage B data and the InfoNCE loop are in
place; **29.76M pairs (29.01M unique) are staged** and the best Stage B soup
reaches mean nDCG@10 0.5145 on the cyber + CoIR suite.

## 2. Hardware and Software Environment

| Item | Value |
|---|---|
| Host | NVIDIA DGX Spark GB10 |
| CPU | aarch64, 20 cores |
| Memory | 119 GiB unified memory |
| GPU | NVIDIA GB10, compute capability 12.1 |
| CUDA driver | 13.2 |
| Project Python | `/home/parsheris2405/hf_env/bin/python` |
| Python | 3.12.3 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.20.2 |
| Tokenizers | 0.23.3 |
| Datasets | 5.1.0 |

System `python3` does not have PyTorch. Use the project environment or activate
`/home/parsheris2405/hf_env/bin/activate`.

Training uses bf16 autocast, `torch.compile`, and FlexAttention/SDPA where
applicable.

## 3. Model Architecture

| Property | Value |
|---|---|
| Architecture | ModernBERT-style bidirectional encoder |
| Total parameters | 50,915,328 (50.92M) |
| Vocabulary | 32,768 |
| Hidden size | 512 |
| Layers | 12 |
| Attention heads | 8 |
| Head dimension | 64 |
| FFN intermediate size | 1,152 |
| FFN type | GeGLU with three linear projections (`w1`, `w2`, `w3`) |
| Max context | 4,096 tokens |
| Attention pattern | Alternating global / local |
| Global layers | 0, 3, 6, 9 (every third layer, 0-indexed) |
| Local layers | 1, 2, 4, 5, 7, 8, 10, 11 |
| Local window | 128 tokens |
| RoPE theta, local | 16,000 |
| RoPE theta, global | 160,000 |
| Normalization | Pre-LN LayerNorm, epsilon 1e-5 |
| Bias | Disabled in attention and FFN |
| Dropout | 0.0 |
| Activation | GELU inside GeGLU |
| Initialization | BERT-style normal, std 0.02 |
| Pooling | Mean pooling over real tokens |
| Embedding dimension | 512 |
| Projection | Learned 512x512, initialized to identity |
| Output normalization | L2 |
| Matryoshka dimensions | 512, 256, 128, 64, 32 |
| MLM head | Tied to token embeddings, with bias |
| GOR weight | 0.0 in Stage A, 0.1 in Stage D |

### Parameter Breakdown

| Component | Parameters |
|---|---:|
| Token embeddings | 16,777,216 |
| Embedding LayerNorm | 1,024 |
| 12 encoder blocks | 33,841,152 |
| Final LayerNorm | 1,024 |
| MLM head bias | 32,768 |
| Embedding projection | 262,144 |
| **Total** | **50,915,328** |

Each encoder block contains 2,820,096 parameters:

- Q/K/V/output projections: 1,048,576
- GeGLU FFN: 1,769,472
- Attention and FFN LayerNorms: 2,048

The MLM head weight is tied to the embedding matrix and is not double-counted.

### Attention and Masking

- The encoder is bidirectional; there is no causal mask.
- Local layers use a 128-token sliding window.
- Global layers attend over the full sequence.
- Local layers use FlexAttention for padding-free CUDA batches and SDPA
  otherwise.
- Global layers use FlexAttention when packed `document_ids` are provided; a
  document-boundary `score_mod` prevents cross-document attention.
- Stage A packs documents without padding. One EOS token is appended per
  document.
- RoPE positions reset at each document boundary.
- A fresh document ID is assigned at every packed-sequence boundary.
- FlexAttention block masks are prewarmed before `torch.compile`.

FlexAttention is not used on CPU because it has no CPU backward implementation.

### MLM Objective

- Mask probability: 30%.
- Masking follows BERT 80/10/10:
  - 80% replaced with `[MASK]`
  - 10% replaced with a random non-special token
  - 10% left unchanged
- Special tokens 0–11 are never selected as prediction targets.
- Loss is cross-entropy with `ignore_index=-100`.

## 4. Tokenizer

The tokenizer is frozen and must not be retrained or edited.

| Property | Value |
|---|---|
| Tag | `continuum-tokenizer-v3.1` |
| Type | Pure byte-level BPE |
| Vocabulary | 32,768 |
| Composition | 12 specials + 256 byte tokens + 32,500 merges |
| SHA-256 | `dd1f335d16467bedb3cdcf0bfa49813dfcaad6dd128c47f22780fb6d05239a70` |
| Max length | 4,096 |
| Tokenizer training docs | 2,166,632 |
| Holdout docs | 2,817 |

Special token IDs:

| ID | Token |
|---:|---|
| 0 | `[PAD]` |
| 1 | `[UNK]` |
| 2 | `[CLS]` |
| 3 | `[SEP]` |
| 4 | `[MASK]` |
| 5 | `[BOS]` |
| 6 | `[EOS]` |
| 7 | `<|query|>` |
| 8 | `<|doc|>` |
| 9 | `<|code|>` |
| 10 | `<|cve|>` |
| 11 | `<|patch|>` |

Holdout carving rule: `md5(text) % 1000 == 0`, excluded from BPE training.

Tokenizer lock benchmark, bytes/token, higher is better:

| Tokenizer | Code | Cyber | Systems | Overall |
|---|---:|---:|---:|---:|
| continuum-v3.1 | 3.712 | 3.526 | 3.860 | 3.838 |
| ModernBERT-base | 3.522 | 3.467 | 3.656 | 3.642 |
| StarCoder2-15B | 3.786 | 3.457 | 3.622 | 3.619 |
| CodeLlama-7B | 3.301 | 3.038 | 3.181 | 3.178 |

Tokenizer external contamination check against 410 benchmark CVE IDs: 0 hits.

## 5. Training Stages

| Stage | Objective | Scale | Status |
|---|---|---|---|
| A | Masked language modeling | 16B tokens over 2.922B unique tokens | Complete: final loss 0.9631, eval 0.6328 |
| B | Weak contrastive, in-batch InfoNCE | 25M pairs | Data builder + streaming loop implemented; 29.01M unique pairs staged; soup mean nDCG@10 0.5145 |
| C | Supervised multi-task fine-tuning | 2 epochs; Infonce + CoSENT | Config and losses present; training loop pending |
| D | Distillation + hard negatives | Teacher Qwen3-Embedding-8B | Losses/config present; teacher dataset scripts + runbook added; training loop pending |

### Stage A Hyperparameters

| Parameter | Value |
|---|---|
| Total tokens | 16B |
| Sequence lengths | 512, 1024, 2048, 4096 |
| Token fractions | 50%, 30%, 15%, 5% |
| Mask probability | 30% |
| Max micro-batch size | 32 sequences |
| Max micro-batch tokens | 32,768 |
| Micro-batch by length | 32x512, 32x1024, 16x2048, 8x4096 |
| Gradient accumulation | 4 |
| Effective tokens/step | 65,536 at 512; 131,072 at 1024/2048/4096 |
| Optimizer | AdamW |
| Peak learning rate | 3e-4 |
| Minimum LR ratio | 0.1 |
| Betas | 0.9, 0.95 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Warmup | 100M tokens |
| Precision | bf16 |
| Compilation | `torch.compile` |
| Dropout | 0.0 |
| Eval interval | Every 1,000 steps |
| Checkpoint interval | Every 2,000 steps |
| Checkpoints kept | 3 |
| Eval sequence length | 1,024 |
| Eval batch size | 16 |
| Eval batches | 20 |

Stage A writes checkpoints to `checkpoints/stage_a` and metrics to
`metrics.jsonl`. Resume supports `--resume auto` and restores model, optimizer,
token counters, sequence-length counters, and RNG state.

### Stage B: Weak Contrastive

| Parameter | Value |
|---|---|
| Target pairs | 25,000,000 |
| Max sequence length | 512 |
| Effective batch size | 2,048 |
| Loss | Symmetric in-batch InfoNCE |
| Temperature | 0.02 |

Staged sources (29,757,926 rows; 29,006,589 unique on query+doc prefix):

- CodeSearchNet docstrings: 897,901
- CodeSearchNet extra functions: 1,780,096
- Stack v3 code/docstrings (Python AST + Javadoc/JSDoc/Go/Rust comments): 2,373,931
- Stack Exchange QA (security/serverfault/unix/superuser/askubuntu/crypto): 1,304,347
- Stack Exchange all other sites: 3,997,940
- Stack Overflow full: 4,999,371
- Stack Overflow extra shard (skip 5M): 2,999,629
- CVE/patch pairs (NVD + advisories/exploits/rules): 388,881
- Security docs title/body (secdata): 1,273,223
- The Stack commit-message/diff pairs: 284,688
- FineWiki title/body (20 languages): 4,462,533
- FineWeb-Edu title/body: 4,995,386

The in-memory loader is not used for this scale; `--streaming` reads JSONL with
a shuffled buffer and round-robins across source files. All pairs are cleaned so
`query` is not a substring of `doc`. Stage B improved the retrieval baseline
from mean nDCG@10 0.1802 to **0.5145** (MRR 0.1487 -> 0.4755; R@10 0.2843 ->
0.6407) using a weight soup of the 200-step pilot and 600-step CVE run. The
pilot alone scored 0.5090; the 600-step run scored 0.5049 but had the best CVE
similarity (0.4842).

### Stage C: Supervised Multi-Task

| Parameter | Value |
|---|---|
| Epochs | 2 |
| Max sequence length | 1,024 |
| Batch size | 512 |
| Loss | InfoNCE + CoSENT on STS shards |
| Instructions | Yes |
| Matryoshka | Yes |

Planned sources:

- Code: CoIR train, CodeSearchNet, CosQA, XcodeEval
- General: MS MARCO, MNLI, STS-B, ParaNLI
- Multilingual: MIRACL EN, MIRACL multilingual subset, XQuAD
- Cyber: cyber synthetic v1, NVD CVE retrieval

### Stage D: Distillation and Hard Negatives

| Parameter | Value |
|---|---|
| Teacher | `Qwen/Qwen3-Embedding-8B` |
| Teacher dimension | 4,096 |
| Loss weights | Cosine embedding 1.0, KL contrastive 1.0, hard InfoNCE 1.0 |
| Hard negatives per query | 7 |
| Hard-negative miner | Teacher model |
| GOR lambda | 0.1 |
| Matryoshka | Yes |
| Batch size | 1,024 |
| Max sequence length | 1,024 |
| Teacher cache dtype | float16 |
| Teacher cache batch size | 256 |

## 6. Throughput and Memory

Measured on the GB10 with Stage A MLM, AdamW, bf16, and compiled training:

| Workload | Throughput | Peak memory |
|---|---:|---:|
| 32x512 | ~60k tok/s | ~20.5 GB |
| 32x1024 | ~60k tok/s | ~20.5 GB |
| 8x4096 | ~55k tok/s | ~20.5 GB |
| 32x4096 | Not used | ~80 GB |

Estimated training time:

| Budget | Estimated time |
|---|---:|
| 8B tokens | 37–40 hours |
| 16B tokens | 75–80 hours |
| 20B tokens | 95–100 hours |

The micro-batch token cap controls long-context memory. A fixed 32-sequence batch
at 4,096 tokens peaks near 80 GB and is not used.

## 7. Current Stage A Dataset

Prepared shards for the 16B run are in `data/stage_a_v2`; the older
`data/stage_a` shards remain as a fallback.

| Property | Value |
|---|---:|
| Documents | 4,270,637 |
| Tokens | 2,922,326,020 |
| Shards | 30 |
| Disk size | 5.5 GB |
| Shard size | 100M tokens nominal |
| Dropped by denylist | 3,308 |
| Deduplicated | 144,014 |

Actual tokenized mixture:

| Source | Documents | Tokens | Share |
|---|---:|---:|---:|
| Security code | 951,806 | 922,103,618 | 31.55% |
| Code | 1,198,266 | 812,203,319 | 27.79% |
| Multilingual web | 698,179 | 432,427,505 | 14.80% |
| Cyber | 792,513 | 340,731,287 | 11.66% |
| English reasoning | 351,783 | 230,369,523 | 7.88% |
| Security docs | 275,643 | 180,241,533 | 6.17% |
| Systems docs | 2,447 | 4,249,235 | 0.15% |
| **Total** | **4,270,637** | **2,922,326,020** | **100%** |

Holdout shard:

| Property | Value |
|---|---:|
| Documents | 2,817 |
| Tokens | 1,844,944 |
| Shards | 1 |

The 16B budget is approximately 5.5 epochs over the 2.922B unique tokens in
`data/stage_a_v2`. The earlier 1.631B-token `data/stage_a` shards remain as a
fallback.

## 8. Dataset Inventory

### Stage A Raw Corpora

| Category | Sources | Raw size | Tokenized docs | Tokenized tokens |
|---|---|---:|---:|---:|
| Code | Stack v3-train, 17 languages | 2.7 GB | 1,198,266 | 812,203,319 |
| Cyber | Primus-FineWeb, RedSage-CFW chunks 1–5, NVD, MITRE ATT&CK, cyber extras, GHSA, structured secdata | 1.7 GB | 792,513 | 340,731,287 |
| Security docs | Filtered `github_deep` documentation | 527 MB | 275,643 | 180,241,533 |
| Security code | Filtered `github_deep` code and configs | 2.7 GB | 951,806 | 922,103,618 |
| Multilingual | FineWiki 20 languages, FineWeb2 | 1.3 GB | 698,179 | 432,427,505 |
| English | FineWeb-Edu sample-10BT, OpenWebMath, DCLM, PES2O | 902 MB | 351,783 | 230,369,523 |
| Systems | 2,447 RFCs, NIST SP 800 abstracts, Kubernetes/Terraform/Linux docs | 19 MB | 2,447 | 4,249,235 |
| Holdout | Deterministic carve-out | 6.6 MB | 2,817 | 1,844,944 |

Raw Stage A text total is approximately 9.7 GB.

Source details:

- Code: `HuggingFaceCode/stack-v3-train`; Python, JavaScript, TypeScript, Go,
  Rust, Java, C, C++, Ruby, PHP, C#, Shell, HTML, CSS, SQL, Swift, Kotlin.
- Cyber: `trendmicro-ailab/Primus-FineWeb`, `RISys-Lab/RedSage-CFW`, NVD CVE API,
  MITRE ATT&CK STIX, CAPEC, CWE, GHSA advisories, structured secdata sources, and
  the 760-doc secdata-raw seed.
- Security docs/code: filtered and deduplicated `github_deep`, split by file type.
- Multilingual: `HuggingFaceFW/finewiki` and `HuggingFaceFW/fineweb-2`.
- English: `HuggingFaceFW/fineweb-edu` sample-10BT, OpenWebMath, DCLM, PES2O.
- Systems: RFCs, NIST SP 800 abstracts, Kubernetes, Terraform, and Linux docs.

### Full `secdata` Corpus

The additional corpus is cached at
`data/raw/cache/secdata-raw-git/sources_manifest.json/`.

| Property | Value |
|---|---:|
| Documents | 4,051,139 |
| Characters | 7,619,908,896 |
| Estimated tokens | ~2.58B |
| JSONL chunks | 9 |
| Raw JSONL size | 8.3 GB |
| Cache size | 17 GB |
| License | CC BY-SA 4.0 |
| Deduplication | None applied in raw release |

Top sources:

| Source | Documents | Characters | Estimated tokens |
|---|---:|---:|---:|
| `github_deep` | 3,469,231 | 7,013,433,759 | 2.372B |
| `nvd` | 320,557 | 186,820,886 | 0.063B |
| `stackexchange_dump` | 51,256 | 106,360,970 | 0.036B |
| `exploitdb` | 47,021 | 115,461,554 | 0.039B |
| `redhat_advisory` | 43,063 | 8,594,713 | 0.003B |
| `kernel_commit` | 38,771 | 96,610,376 | 0.033B |
| Remaining sources | ~80,000 | ~91M | ~0.04B |

`github_deep` is 85.6% of documents and 92.0% of characters. It contains
markdown, YAML, code, security tooling docs, and vulnerability templates.

License notes:

- Dataset-level license: CC BY-SA 4.0.
- Stack Exchange dumps are CC BY-SA 4.0 and drive the share-alike requirement.
- ExploitDB is GPL-2.0.
- NVD, CWE, CAPEC, MITRE ATT&CK are public domain or Apache-2.0.
- GHSA is CC0.
- Individual GitHub repositories retain their own licenses.

### Implemented Filtered `secdata` Expansion

The raw corpus was filtered and staged with `scripts/prepare_secdata.py`.

| Property | Value |
|---|---:|
| Raw documents processed | 4,051,139 |
| Raw characters processed | 7,619,908,896 |
| Staged documents | 1,755,031 |
| Staged characters | 3,798,599,066 |
| `github_deep` staged | 1,227,511 docs / 3,208,228,072 chars |
| Structured staged | 527,520 docs / 590,370,994 chars |
| `github_deep` exact duplicates | 2,201,211 |
| Short/boilerplate/repetitive drops | 16,128 / 11,353 / 3,426 |
| Denylist drops | 9,602 |
| `github_deep` cap | 5B chars (not reached) |

The staged data was added to Stage A as:

- `security_code`: 922,103,618 tokens (31.55%).
- `security_docs`: 180,241,533 tokens (6.17%).
- Structured secdata joined `cyber`, bringing it to 340,731,287 tokens (11.66%).

The resulting `data/stage_a_v2` corpus has 2,922,326,020 unique tokens. The 16B
training budget is therefore approximately 5.5 epochs. The older `data/stage_a`
shards remain untouched as a fallback.

### Evaluation and Contamination Data

| Dataset | Size | Use |
|---|---:|---|
| Cyber retrieval eval | 9,054 corpus docs, 1,350 queries/qrels | Evaluation only |
| CoIR | 20 tasks | Evaluation only |
| External benchmark | 2,773 docs across code/cyber/systems | Evaluation only |
| CVE denylist | 50 KB | Exclude from training |
| Eval text hashes | 342 KB | Exclude from training |
| Stage A holdout | 2,817 docs | Exclude from training |

Policy:

- Never train on `data/raw/evals/**`.
- Never train on `data/raw/benchmark_external/**`.
- Apply `data/raw/denylist/` in every loader.
- Exclude the Stage A holdout text hashes.

## 9. Repository Commands

```bash
# Environment
source /home/parsheris2405/hf_env/bin/activate

# Smoke test
python scripts/smoke_test.py

# Unit tests
python -m unittest discover -s tests -v

# Stage A secdata staging
python scripts/prepare_secdata.py --max-docs 5000
python scripts/prepare_secdata.py --github-sample-rate 1.0

# Stage A data preparation
python scripts/prepare_stage_a.py --max-tokens 2_000_000 --skip-holdout
python scripts/prepare_stage_a.py

# Stage A training (16B, data/stage_a_v2 from config)
python scripts/train_stage_a.py --compile --device cuda
python scripts/train_stage_a.py --compile --device cuda --resume auto

# Tokenizer validation
python scripts/validate_tokenizer.py

# Throughput and memory benchmark
python scripts/benchmark_model.py --compile --seq-lens 512 1024 2048 4096 \
  --batch-size 32 --warmup 1 --steps 2
```

## 10. Current Status and Open Work

Completed:

- Model architecture and configuration.
- Frozen tokenizer v3.1 and validation.
- Stage A shard preparation, packed dataset, document-boundary attention,
  MLM masking, training loop, eval, checkpointing, and resume.
- Unit tests and compiled CUDA smoke validation.
- Full 1.631B-token Stage A v1 corpus prep.
- `secdata` staging/filtering and 2.922B-token `data/stage_a_v2` build.
- `security_docs`/`security_code` sources, 16B config, and GitHub push.
- 16B Stage A training completed (191,061 steps; final loss 0.9631; eval 0.6328).
- Stage A retrieval baseline evaluated on cyber + CoIR.
- Stage B pair builder and InfoNCE training loop implemented, including streaming JSONL loading.
- Stage B data expanded to 29.76M rows (29.01M unique); 25M target exceeded.
- Stage B evaluated: soup mean nDCG@10 0.5145 vs 0.1802 for Stage A.
- Stage B checkpoints: 200-step pilot, 400/600-step CVE run, and soup final.
- Full 29.01M-pair Stage B run started: 2 epochs, 29,060 streaming steps.
- Stage D teacher pipeline added: 2M-row sampler, Qwen3-Embedding sharded
  embedder, PyTorch hard-negative miner, validator, and `STAGE_D_TEACHER.md`.

Pending:

- Evaluate the full 29.01M-pair Stage B run and update the soup.
- Implement Stage C/D training loops.
- Build `continuum-cyber-eval` v1.
- Train Stages B, C, and D.
- Add HF model card and release.
