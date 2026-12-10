"""Combine ranked lists with Reciprocal Rank Fusion: score = sum over lists of 1 / (c + rank)."""
import numpy as np

from text_search.retrieval.utils import make_results, top_k


def rrf(ranked_lists, c=60):
    fused = {}
    for items in ranked_lists:
        for rank, item in enumerate(items, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (c + rank)
    return fused


def fuse(ranked_lists, c=60):
    """-> (items best first, {item: fused score})."""
    fused = rrf(ranked_lists, c)
    return sorted(fused, key=fused.get, reverse=True), fused


def hybrid_search(text_engine, semantic_engine, query, k=10, depth=100, c=60):
    """BM25 top `depth` + embeddings top `depth`, fused with RRF -> results table."""
    bm25_rows = top_k(text_engine.score(query), depth)
    sem_rows = top_k(semantic_engine.score(query), depth)
    ranking, fused = fuse([bm25_rows, sem_rows], c=c)
    best = ranking[:k]
    rows = np.array(best, dtype=int)
    return make_results(text_engine.passages, text_engine.movies, rows, np.array([fused[r] for r in best]))
