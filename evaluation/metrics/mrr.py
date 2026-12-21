def reciprocal_rank(hits, k=10):
    for i, h in enumerate(hits[:k]):
        if h:
            return 1 / (i + 1)
    return 0.0

def mean_reciprocal_rank(hit_lists, k=10):
    return sum(reciprocal_rank(h, k) for h in hit_lists) / len(hit_lists) if hit_lists else 0.0
