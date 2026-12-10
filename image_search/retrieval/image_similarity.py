import numpy as np


def cosine_top_k(vectors, query_vector, k):
    """Normalized vectors -> (rows of the k most similar, their cosine scores), best first."""
    scores = vectors @ query_vector
    rows = np.argsort(-scores)[:k]
    return rows, scores[rows]
