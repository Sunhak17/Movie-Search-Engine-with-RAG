def recall_at_k(hits, n_relevant, k=10):
    """Share of the known relevant movies found in the top k (n_relevant from the judged pool)."""
    return sum(hits[:k]) / n_relevant if n_relevant else 0.0
