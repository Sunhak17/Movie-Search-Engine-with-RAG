def recall_at_k(hits, n_relevant, k=10):
    return sum(hits[:k]) / n_relevant if n_relevant else 0.0
