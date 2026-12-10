import math


def dcg(hits, k=10):
    """Gain 1 per relevant result, discounted by log2(rank + 1)."""
    return sum(h / math.log2(i + 2) for i, h in enumerate(hits[:k]))


def ndcg_at_k(hits, n_relevant, k=10):
    """DCG / best possible DCG (all relevant results first)."""
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg(hits, k) / ideal if ideal else 0.0
