import numpy as np
import pandas as pd


def top_k(scores, k):
    """Rows of the k best positive scores, best first."""
    k = min(k, int((scores > 0).sum()))
    if k == 0:
        return np.array([], dtype=int)
    rows = np.argpartition(-scores, k - 1)[:k]
    return rows[np.argsort(-scores[rows])]


def make_results(passages, movies, rows, scores):
    """Passage rows -> results table: rank, title, year, score, passage_id, movie_id, text."""
    out = passages.iloc[rows][['passage_id', 'movie_id', 'text']].reset_index(drop=True)
    info = movies.loc[out['movie_id'], ['title', 'year']].reset_index(drop=True)
    out = pd.concat([info, out], axis=1)
    out.insert(0, 'rank', range(1, len(out) + 1))
    out.insert(3, 'score', np.round(scores, 4))
    return out
