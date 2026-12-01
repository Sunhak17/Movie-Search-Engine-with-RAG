import json

import numpy as np

from text_search.build_index import ROOT
from text_search.search import make_results, top_k

MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
VECTORS_PATH = ROOT / 'indexes' / 'passage_vectors.npy'
IDS_PATH = ROOT / 'indexes' / 'passage_ids.json'


class SemanticSearch:
    def __init__(self, vectors, passage_ids, passages, movies, model_name=MODEL_NAME):
        from sentence_transformers import SentenceTransformer
        if passage_ids != passages['passage_id'].tolist():
            raise ValueError('passage_vectors.npy and passages.csv are out of sync - re-encode the passages.')
        self.vectors = vectors
        self.passages = passages
        self.movies = movies
        self.model = SentenceTransformer(model_name)

    @classmethod
    def load(cls, passages, movies):
        vectors = np.load(VECTORS_PATH)
        passage_ids = json.loads(IDS_PATH.read_text(encoding='utf-8'))
        return cls(vectors, passage_ids, passages, movies)

    def score(self, query):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.vectors @ q

    def search(self, query, k=10):
        scores = self.score(query)
        rows = top_k(scores, k)
        return make_results(self.passages, self.movies, rows, scores[rows])


def rrf(ranked_lists, c=60):
    fused = {}
    for rows in ranked_lists:
        for rank, row in enumerate(rows, start=1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (c + rank)
    return fused


def hybrid_search(text_engine, semantic_engine, query, k=10, depth=100, c=60):
    bm25_rows = top_k(text_engine.score(query), depth)
    sem_rows = top_k(semantic_engine.score(query), depth)
    fused = rrf([bm25_rows, sem_rows], c=c)
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    rows = np.array(best, dtype=int)
    return make_results(text_engine.passages, text_engine.movies, rows, np.array([fused[r] for r in best]))
