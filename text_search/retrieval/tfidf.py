import math
from collections import Counter

import numpy as np

def doc_norms(postings, n_docs):
    sq = np.zeros(n_docs, dtype=np.float64)
    for rows, counts in postings.values():
        w = (1 + np.log(counts)) * math.log(n_docs / len(rows))
        sq[rows] += w ** 2
    return np.sqrt(sq)

def tfidf_scores(postings, n_docs, norms, tokens):
    scores = np.zeros(n_docs, dtype=np.float64)
    q_norm_sq = 0.0
    for word, qtf in Counter(tokens).items():
        if word not in postings:
            continue
        rows, counts = postings[word]
        idf = math.log(n_docs / len(rows))
        q_w = (1 + math.log(qtf)) * idf
        q_norm_sq += q_w ** 2
        scores[rows] += q_w * (1 + np.log(counts)) * idf
    if q_norm_sq == 0:
        return scores
    return scores / (norms * math.sqrt(q_norm_sq) + 1e-12)
