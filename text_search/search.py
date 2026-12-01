import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from text_search.build_index import ROOT, load_index
from text_search.preprocess import preprocess

ALIASES_PATH = Path(__file__).with_name('aliases.json')


def contains_phrase(text, phrase):
    return re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text) is not None


def top_k(scores, k):
    k = min(k, int((scores > 0).sum()))
    if k == 0:
        return np.array([], dtype=int)
    rows = np.argpartition(-scores, k - 1)[:k]
    return rows[np.argsort(-scores[rows])]


def make_results(passages, movies, rows, scores):
    out = passages.iloc[rows][['passage_id', 'movie_id', 'text']].reset_index(drop=True)
    info = movies.loc[out['movie_id'], ['title', 'year']].reset_index(drop=True)
    out = pd.concat([info, out], axis=1)
    out.insert(0, 'rank', range(1, len(out) + 1))
    out.insert(3, 'score', np.round(scores, 4))
    return out


class TextSearch:
    def __init__(self, index, passages, movies, aliases=None,
                 k1=1.5, b=0.75, title_boost=0.5, cast_boost=0.3):
        if index['passage_ids'] != passages['passage_id'].tolist():
            raise ValueError('Index and passages.csv are out of sync - rebuild the index.')
        self.postings = index['postings']
        self.doc_len = index['doc_len'].astype(np.float32)
        self.N = len(self.doc_len)
        self.avgdl = float(self.doc_len.mean())
        self.k1, self.b = k1, b
        self.title_boost, self.cast_boost = title_boost, cast_boost
        self.aliases = aliases or {}
        self._doc_norm = None

        self.passages = passages.reset_index(drop=True)
        self.movies = movies.set_index('movie_id')
        self.movie_pos = self.movies.index.get_indexer(self.passages['movie_id'])
        self.title_words = [set(preprocess(t)) for t in self.movies['title']]
        self.cast_words = [set(preprocess(c)) if isinstance(c, str) else set() for c in self.movies['cast']]

    @classmethod
    def load(cls, **kwargs):
        index = load_index()
        passages = pd.read_csv(ROOT / 'data' / 'processed' / 'passages.csv')
        movies = pd.read_csv(ROOT / 'data' / 'processed' / 'movies.csv', usecols=['movie_id', 'title', 'year', 'cast'])
        aliases = json.loads(ALIASES_PATH.read_text(encoding='utf-8'))
        return cls(index, passages, movies, aliases, **kwargs)

    def expand_query(self, query):
        q = query.lower()
        extra = []
        for name, others in self.aliases.items():
            group = [name] + others
            if any(contains_phrase(q, g) for g in group):
                extra += [g for g in group if not contains_phrase(q, g) and g not in extra]
        return f"{query} {' '.join(extra)}" if extra else query

    def _tfidf_doc_norms(self):
        if self._doc_norm is None:
            sq = np.zeros(self.N, dtype=np.float64)
            for rows, counts in self.postings.values():
                w = (1 + np.log(counts)) * math.log(self.N / len(rows))
                sq[rows] += w ** 2
            self._doc_norm = np.sqrt(sq)
        return self._doc_norm

    def tfidf_scores(self, tokens):
        doc_norm = self._tfidf_doc_norms()
        scores = np.zeros(self.N, dtype=np.float64)
        q_norm_sq = 0.0
        for word, qtf in Counter(tokens).items():
            if word not in self.postings:
                continue
            rows, counts = self.postings[word]
            idf = math.log(self.N / len(rows))
            q_w = (1 + math.log(qtf)) * idf
            q_norm_sq += q_w ** 2
            scores[rows] += q_w * (1 + np.log(counts)) * idf
        if q_norm_sq == 0:
            return scores
        return scores / (doc_norm * math.sqrt(q_norm_sq) + 1e-12)

    def bm25_scores(self, tokens):
        scores = np.zeros(self.N, dtype=np.float32)
        for word in set(tokens):
            if word not in self.postings:
                continue
            rows, counts = self.postings[word]
            df = len(rows)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            tf = counts.astype(np.float32)
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[rows] / self.avgdl)
            scores[rows] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def field_boost(self, scores, tokens):
        query = set(tokens)
        cand = np.flatnonzero(scores)
        if not query or len(cand) == 0:
            return scores
        movies, inverse = np.unique(self.movie_pos[cand], return_inverse=True)
        title = np.array([len(query & self.title_words[m]) for m in movies]) / len(query)
        cast = np.array([len(query & self.cast_words[m]) for m in movies]) / len(query)
        boosted = scores.copy()
        boosted[cand] *= (1 + self.title_boost * title + self.cast_boost * cast)[inverse]
        return boosted

    def score(self, query, method='bm25', boost=True, expand=True):
        tokens = preprocess(self.expand_query(query) if expand else query)
        scores = self.bm25_scores(tokens) if method == 'bm25' else self.tfidf_scores(tokens)
        return self.field_boost(scores, tokens) if boost else scores

    def search(self, query, k=10, method='bm25', boost=True, expand=True):
        scores = self.score(query, method, boost, expand)
        rows = top_k(scores, k)
        return make_results(self.passages, self.movies, rows, scores[rows])
