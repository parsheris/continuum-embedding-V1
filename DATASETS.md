# continuum-embedding-V1 — dataset download checklist
# Mark each as requested/downloaded. Gated sets need HF account approval.

## Tokenizer corpus (data/raw/tokenizer/) — ✅ COMPLETE (v2 re-fetch 2026-10-20)
- [x] Stack v3-train — 1,200,000 docs / 2.9 GB **JSONL, RAW whitespace** (99% newlines, 224k tabs, 60% indented), 17 langs
- [x] PRIMUS-FineWeb (trendmicro-ailab/Primus-FineWeb) — field=`content`; cyber slice
- [x] RedSage-CFW (RISys-Lab/RedSage-CFW) — chunks 1-5, field=`text`
- [x] NVD CVE 2.0 API — 9,600 CVE descriptions (paginated full feed; date-filter endpoint 404s)
- [x] MITRE ATT&CK STIX (mitre/cti enterprise-attack) — 867 technique+description lines
- [x] FineWiki (HuggingFaceFW/finewiki) — 20 lang codes, 700,000 docs / 1.3 GB (flattened prose)
- [x] FineWeb-Edu sample-10BT — 350,000 docs incl. open-web-math / 897 MB (flattened prose)
- [x] Systems docs — 2,450 docs **JSONL RAW** (2,447 RFCs + NIST SP 800 abstracts + k8s/terraform/linux)
- [x] v3.1 cyber extras — cyber_extra_v31.jsonl 5,070 docs **JSONL RAW** (3,687 NVD + 580 CAPEC + 803 CWE;
      NVD bulk API flaky from this host, windows capped at 120d / 500 per page)
- [x] GHSA advisories — ghsa_v31.jsonl 4,000 docs **JSONL RAW** (api.github.com/advisories, reviewed type)

### Tokenizer v3 — ✅ TRAINED + VALIDATED 2026-10-20 → data/tokenizer/tokenizer.json
- **Pure byte-level BPE, vocab EXACTLY 32,768** (12 specials + 32,756 merges; no forced atomic tokens)
- **12 specials (IDs 0–11):** [PAD] [UNK] [CLS] [SEP] [MASK] [BOS] [EOS] <|query|> <|doc|> <|code|> <|cve|> <|patch|>
  (typed markers kept — multi-char specials never carve natural text, zero compression cost)
- **34 atomics REMOVED** after measurement: on 182MB raw code v2's atomics cost +10.3% tokens
  (2.82 vs 3.11 bytes/tok vs v1) and left 2,727 dead rows (8.3%) — longest-match extraction
  blocked learned merges inside punct/whitespace runs (");" "://" "/**" newline+indent).
  27/34 atomics were redundant anyway (BPE had already learned -> :: && ... etc with same IDs).
- Held-out carve-out: deterministic md5(text)%1000==0 → **2,771 docs (0.10%) → data/raw/tokenizer/holdout.jsonl**
  (code 1,244 / cyber 426 / multilingual 330 / english 372 / systems 3 in first 2k; never enters BPE training)
- Validation: ALL PASS (specials 0-11, marker atomicity, ');' and ':// merges survive, \n\n+indent = 1 token
  'ĊĊĠĠĠĠ', exact round-trip incl. whitespace/CJK/Cyrillic, 0 UNK on all 5 sources + held-out,
  AutoTokenizer load, model.yaml consistency)
- Dead rows on 182MB raw code: v3 **1,616 (4.9%)** vs v1 1,690 (5.2%) vs v2 2,727 (8.3%)
- Compression on same 182MB: v3 **3.318 bytes/tok** vs v1 3.107 (−6.4%) vs v2 2.818 (−15.1%)
- model.yaml + continuum/config.py vocab_size set to **32768**

### Tokenizer v3.1 — ✅ FROZEN 2026-10-20 (LOCK: 6/6 external criteria PASS)
- **Tag:** `continuum-tokenizer-v3.1` · **sha256:** `dd1f335d16467bedb3cdcf0bfa49813dfcaad6dd128c47f22780fb6d05239a70` (data/tokenizer/tokenizer.json)
- Recipe vs v3: multilingual sample_rate **0.30 in tokenizer training only** (peer-review slot-allocation
  finding: free ~4-5k merge slots for code/cyber/Latin; corpus files unchanged — full multilingual data
  stays available for Stage B/C) + **9,070 extra cyber docs / ~6.5MB** (580 CAPEC attack patterns,
  803 CWE weaknesses, 3,687 fresh NVD CVEs outside benchmark windows, 4,000 GHSA advisories).
  Contamination check vs 410 benchmark CVE ids: **0 hits**. NVD bulk API unusable from this
  connection (mid-transfer drops) — CAPEC/CWE/OSV-scale single files + GitHub API only.
- Trained 2,166,632 docs (multilingual trimmed from 2,647,346), holdout re-carved 2,817 docs
  (same md5 rule → original holdout preserved), vocab exactly 32,768, validation ALL PASS.
- **External lock benchmark (500 unseen docs/set, never trained, scripts/benchmark_lock.py):**

| tokenizer | vocab | code | cyber | systems | overall |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-7B | 151,643 | 4.143 | 3.754 | 3.698 | 3.714 |
| **continuum-v3.1** | **32,768** | **3.712** | **3.526** | **3.860** | **3.838** |
| ModernBERT-base | 50,280 | 3.522 | 3.467 | 3.656 | 3.642 |
| StarCoder2-15b | 49,152 | 3.786 | 3.457 | 3.622 | 3.619 |
| continuum-v1 | 32,768 | 3.436 | 3.343 | 3.540 | 3.527 |
| CodeLlama-7B | 32,016 | 3.301 | 3.038 | 3.181 | 3.178 |

- **Lock verdict: 6/6 PASS** — code +5.4% vs ModernBERT, cyber **+1.7%** (v3 was −3.5% → FAIL;
  trim+extras flipped it), systems +5.6%, CodeLlama beaten everywhere. v3.1 also beat its own v3
  external numbers on all three sets (code 3.712→, cyber 3.345→3.526, systems 3.782→3.860).
- Trade-off accepted: in-distribution multilingual compression 3.19→3.07 bytes/tok (−3.7%),
  overall local 3.882→3.851 (−0.8%) — cost of reclaiming slots for code/cyber. 0 UNK, byte-fallback,
  multilingual scope retained for Stage B/C.

### Held-out benchmark (1,203+ unseen docs, 300/source, bytes/token higher=better)

| tokenizer | vocab | overall | code | vs v3 |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-7B | 151,643 | 4.189 | 4.013 | +7.9% (4.7× vocab) |
| continuum-v3 | 32,768 | 3.882 | 3.466 | — |
| **continuum-v3.1 (frozen)** | **32,768** | **3.851** | **3.511** | −0.8% |
| continuum-v1 | 32,768 | 3.815 | 3.237 | −1.7% |
| ModernBERT-base | 50,280 | 3.750 | 3.213 | −3.4% |
| continuum-v2 (archived) | 32,740 | 3.639 | 2.887 | −6.3% |
| StarCoder2-15b | 49,152 | 3.592 | 3.477 | −7.5% |
| CodeLlama-7B | 32,016 | 3.470 | 2.987 | −10.6% |

- **v3 beats ModernBERT (50k) and StarCoder2 (49k) overall with 66% of their vocab**; ties StarCoder2 on
  raw code (3.466 vs 3.477, within 0.3%) — domain-matched corpus (code+cyber+multi+systems) pays off.
- Only Qwen2.5-Coder (152k) compresses better — expected at 4.7× vocab size; v3 is more efficient
  per embedding parameter (3.882/32,768 vs 4.189/151,643 bytes/tok per vocab slot).
- Script: scripts/benchmark_tokenizers.py; raw results: data/tokenizer/benchmark_results.json

### Archives
- v1: data/tokenizer/archive_v1/ + loose data/tokenizer/continuum_tokenizer.json (user-required copy)
- v2: data/tokenizer/archive_v2/ (tokenizer.json + companion configs, 32,740 w/ atomics)
- v3: data/tokenizer/archive_v3/ (pre-trim baseline, 2,647,346 docs, external cyber FAIL −3.5%)
- **Active: v3.1 (FROZEN)** — data/tokenizer/tokenizer.json, sha256 dd1f335d…39a70

## Stage A MLM (same as tokenizer, larger sample) — reuse data/raw/tokenizer dumps + expand

## Stage B weakly-supervised contrastive
- [ ] CodeSearchNet (code_search_net) — docstring↔code pairs, 6 langs
- [ ] The Stack commit messages↔diffs (mined from repos)
- [ ] StackExchange dump (StackExchange data dump on archive.org) — QA pairs
- [ ] NVD CVE JSON feed (nvd.nist.gov) — CVE↔affected-product/patch pairs
- [ ] MITRE ATT&CK STIX bundle (github.com/mitre/cti) — technique↔procedure pairs

## Stage C supervised
- [ ] CoIR train splits (CoIR-Retrieval on HF) — code retrieval
- [ ] CosQA, XcodeEval — code QA retrieval
- [ ] MS MARCO (microsoft/ms_marco) — general retrieval subset
- [ ] MNLI, STS-B (GLUE) — NLI / STS
- [ ] MIRACL (castorini/miracl) — multilingual retrieval (EN + ~10 langs subset)
- [ ] XQuAD (facebook/xquad) — cross-lingual QA
- [ ] NVD CVE retrieval set (built from NVD + synthetic queries)

## Stage D distillation
- [ ] Qwen/Qwen3-Embedding-8B — teacher, direct download (~16GB bf16); run offline for embedding cache
- [ ] Hard-negative mining corpus: The Stack + FineWeb2 sample (reuse Stage A dumps)

## Gated / approval-needed (start requests NOW)
1. bigcode/the-stack-v2  → https://huggingface.co/datasets/bigcode/the-stack-v2
2. WhitzardAgent/CyberSecurity-100B → institutional email required
3. (Optional) StarCoderData if not covered by Stack v2

## Build your own
- [ ] continuum-cyber-eval: ~2-5k queries (CVE→patch, ATT&CK procedure, log→root-cause, pentest→tool)
      Schema: continuum/eval/__init__.py::CYBER_EVAL_SCHEMA
