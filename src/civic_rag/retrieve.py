"""Hybrid retrieval. Run BM25 and dense in parallel, fuse with Reciprocal Rank
Fusion (RRF). RRF is the cheap-and-honest thing to do when you don't have
training data to calibrate score scales between rankers.

RRF score per item: sum over rankers of 1 / (k + rank), where rank starts at 1.
"""

from __future__ import annotations

from civic_rag.embed import Embedder
from civic_rag.models import Hit
from civic_rag.store import Store

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Combine multiple ranked lists into one. Inputs are (id, raw_score) pairs
    already sorted high-first; raw_score is ignored, only rank matters."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def retrieve(
    query: str,
    store: Store,
    embedder: Embedder,
    k: int = 8,
    candidates: int = 40,
) -> list[Hit]:
    """Pull `candidates` from BM25 and dense, fuse, return top `k` as Hits."""
    bm25 = store.search_bm25(query, candidates)
    qvec = embedder.encode([query])[0]
    dense = store.search_vec(qvec, candidates)

    fused = reciprocal_rank_fusion([bm25, dense])
    hits: list[Hit] = []
    for cid, score in fused[:k]:
        found = store.get_chunk(cid)
        if found is None:
            continue
        ch, doc = found
        hits.append(Hit(chunk=ch, document=doc, score=score))
    return hits
