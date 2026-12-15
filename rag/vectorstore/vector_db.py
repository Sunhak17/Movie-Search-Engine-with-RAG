"""In-memory vector store: exact search by dot product (~200 MB, a few ms per query)."""
import numpy as np
import pandas as pd

from rag.vectorstore.index_manager import load_vectors

class VectorStore:
    def __init__(self, vectors, ids):
        if len(vectors) != len(ids):
            raise ValueError(f'{len(vectors)} vectors but {len(ids)} ids')
        self.vectors = vectors
        self.ids = ids

    @classmethod
    def load(cls, *paths):
        return cls(*load_vectors(*paths))

    def scores(self, query_vector):
        return self.vectors @ query_vector

    def search(self, query_vector, k=10):
        scores = self.scores(query_vector)
        rows = np.argsort(-scores)[:k]
        return pd.DataFrame({'rank': range(1, len(rows) + 1),
                             'id': [self.ids[r] for r in rows],
                             'score': scores[rows].round(4)})
