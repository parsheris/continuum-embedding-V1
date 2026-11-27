"""Evaluation harness: CoIR runner + continuum-cyber-eval schema + metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RetrievalEvalResult:
    dataset: str
    ndcg_at_10: float = 0.0
    mrr_at_10: float = 0.0
    recall_at_10: float = 0.0
    num_queries: int = 0
    extra: dict = field(default_factory=dict)


def dcg_at_k(relevances: list[float], k: int = 10) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(relevances[:k]))


def ndcg_at_k(retrieved_rels: list[float], all_rels: list[float], k: int = 10) -> float:
    ideal = sorted(all_rels, reverse=True)[:k]
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(retrieved_rels, k) / idcg


def mrr_at_k(retrieved_rels: list[float], k: int = 10) -> float:
    for i, r in enumerate(retrieved_rels[:k]):
        if r > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_ranking(
    retrieved_ids: list[int],
    relevance: dict[int, float],  # doc_id -> relevance grade
    all_doc_rels: list[float],
    dataset: str = "unknown",
) -> RetrievalEvalResult:
    retrieved_rels = [relevance.get(d, 0.0) for d in retrieved_ids]
    return RetrievalEvalResult(
        dataset=dataset,
        ndcg_at_10=ndcg_at_k(retrieved_rels, all_doc_rels, k=10),
        mrr_at_10=mrr_at_k(retrieved_rels, k=10),
        recall_at_10=float(any(r > 0 for r in retrieved_rels[:10])),
        num_queries=1,
    )


# ---- continuum-cyber-eval schema ------------------------------------------
# JSONL, one query per line:
# {
#   "query_id": "cy-0001",
#   "query": "How do I detect EternalBlue exploitation in network traffic?",
#   "query_lang": "en",
#   "domain": "network_in intrusion",   # vulnerability | malware | network | cloud | forensics | policy
#   "gold_docs": ["attck-t1190", "cve-2017-0144", "blog-eternalblue-detection"],
#   "relevance": {"attck-t1190": 2, "cve-2017-0144": 1, "blog-eternalblue-detection": 2}
# }
# Corpus JSONL: {"doc_id": "...", "text": "...", "doc_type": "attack_technique|cve|blog|config|log", "lang": "en"}

CYBER_EVAL_SCHEMA = {
    "query": ["query_id", "query", "domain", "gold_docs", "relevance"],
    "doc": ["doc_id", "text", "doc_type", "lang"],
}


def run_cyber_eval(
    model,
    tokenizer,
    queries: list[dict],
    corpus: list[dict],
    device: str = "cpu",
    top_k: int = 10,
) -> list[RetrievalEvalResult]:
    """Placeholder: encode queries + corpus with model, rank by cosine, score nDCG@10.
    Full implementation after tokenizer + checkpoint exist.
    """
    raise NotImplementedError(
        "Wire ContinuumEmbedding.encode() + tokenizer here once a checkpoint exists. "
        "See smoke_test.py for encode pattern."
    )
