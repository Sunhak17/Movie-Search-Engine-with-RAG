import math

def dcg(hits, k=10):
    return sum(h / math.log2(i + 2) for i, h in enumerate(hits[:k]))

def ndcg_at_k(hits, n_relevant, k=10):
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg(hits, k) / ideal if ideal else 0.0
