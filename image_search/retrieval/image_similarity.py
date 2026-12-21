import numpy as np

def cosine_top_k(vectors, query_vector, k):
    scores = vectors @ query_vector
    rows = np.argsort(-scores)[:k]
    return rows, scores[rows]
