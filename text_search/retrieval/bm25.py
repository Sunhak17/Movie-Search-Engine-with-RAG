"""Okapi BM25 over the inverted index."""
import math

import numpy as np


def bm25_scores(postings, doc_len, avgdl, tokens, k1=1.5, b=0.75):
    """BM25 score of every passage for the query tokens (doc_len as float32)."""
    scores = np.zeros(len(doc_len), dtype=np.float32)
    n_docs = len(doc_len)
    for word in set(tokens):
        if word not in postings:
            continue
        rows, counts = postings[word]
        df = len(rows)
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
        tf = counts.astype(np.float32)
        norm = k1 * (1 - b + b * doc_len[rows] / avgdl)
        scores[rows] += idf * tf * (k1 + 1) / (tf + norm)
    return scores
