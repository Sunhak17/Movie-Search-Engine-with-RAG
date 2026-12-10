"""Semantic search: MiniLM query vector against the passage vectors (cosine = dot product)."""
from rag.embeddings.text_embedding import MODEL_NAME, TextEmbedder
from rag.vectorstore.vector_db import VectorStore
from text_search.retrieval.utils import make_results, top_k


class SemanticSearch:
    def __init__(self, store, passages, movies, model_name=MODEL_NAME):
        if store.ids != passages['passage_id'].tolist():
            raise ValueError('passage_vectors.npy and passages.csv are out of sync - re-encode the passages.')
        self.store = store
        self.vectors = store.vectors
        self.passages = passages
        self.movies = movies
        self.embedder = TextEmbedder(model_name)
        self.model = self.embedder.model

    @classmethod
    def load(cls, passages, movies):
        return cls(VectorStore.load(), passages, movies)

    def score(self, query):
        return self.store.scores(self.embedder.encode_one(query))

    def search(self, query, k=10):
        scores = self.score(query)
        rows = top_k(scores, k)
        return make_results(self.passages, self.movies, rows, scores[rows])
