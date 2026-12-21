def precision_at_k(hits, k=10):
    return sum(hits[:k]) / k

def average_precision(hits, n_relevant, k=10):
    r = min(n_relevant, k)
    precisions = [sum(hits[:i + 1]) / (i + 1) for i, h in enumerate(hits[:k]) if h]
    return sum(precisions) / r if r else 0.0

def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
