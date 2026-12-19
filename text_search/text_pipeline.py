"""Text search pipeline: aliases -> preprocessing -> TF-IDF, BM25 or Boolean -> title/cast field boost -> results."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config.data_hub import MOVIES_CSV, PASSAGES_CSV
from text_search.indexing import load_index
from text_search.preprocessing import preprocess
from text_search.retrieval.bm25 import bm25_scores
from text_search.retrieval.boolean import boolean_search
from text_search.retrieval.tfidf import doc_norms, tfidf_scores
from text_search.retrieval.utils import make_results, top_k

ALIASES_PATH = Path(__file__).with_name('aliases.json')

def contains_phrase(text, phrase):
    return re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text) is not None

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
        passages = pd.read_csv(PASSAGES_CSV)
        movies = pd.read_csv(MOVIES_CSV, usecols=['movie_id', 'title', 'year', 'cast'])
        aliases = json.loads(ALIASES_PATH.read_text(encoding='utf-8'))
        return cls(index, passages, movies, aliases, **kwargs)

    def expand_query(self, query):
        """Add the other names of a character/actor in the query (aliases.json)."""
        q = query.lower()
        extra = []
        for name, others in self.aliases.items():
            group = [name] + others
            if any(contains_phrase(q, g) for g in group):
                extra += [g for g in group if not contains_phrase(q, g) and g not in extra]
        return f"{query} {' '.join(extra)}" if extra else query

    def tfidf_scores(self, tokens):
        if self._doc_norm is None:
            self._doc_norm = doc_norms(self.postings, self.N)
        return tfidf_scores(self.postings, self.N, self._doc_norm, tokens)

    def bm25_scores(self, tokens):
        return bm25_scores(self.postings, self.doc_len, self.avgdl, tokens, self.k1, self.b)

    def boolean_scores(self, query):
        """Passages matching the Boolean query, ranked by BM25 (0 for the rest)."""
        rows, terms = boolean_search(query, self.postings, self.N, preprocess)  # ValueError on bad syntax
        scores = np.zeros(self.N, dtype=np.float32)
        if len(rows):
            # + tiny value so matches with BM25 = 0 (e.g. "NOT titanic") are still kept
            scores[rows] = self.bm25_scores(terms)[rows] + 1e-6
        return scores

    def field_boost(self, scores, tokens):
        """Multiply a passage's score when the query words are in its movie's title or cast."""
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
        if method == 'boolean':  # exact match of what was typed: no aliases, no boost
            return self.boolean_scores(query)
        tokens = preprocess(self.expand_query(query) if expand else query)
        scores = self.bm25_scores(tokens) if method == 'bm25' else self.tfidf_scores(tokens)
        return self.field_boost(scores, tokens) if boost else scores

    def search(self, query, k=10, method='bm25', boost=True, expand=True):
        scores = self.score(query, method, boost, expand)
        rows = top_k(scores, k)
        return make_results(self.passages, self.movies, rows, scores[rows])
