import numpy as np
import pandas as pd

from text_search.build_index import ROOT
from text_search.search import TextSearch, top_k
from text_search.semantic import SemanticSearch, rrf

RERANKER_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
MOVIES_JSONL = ROOT / 'data' / 'processed' / 'movies.jsonl'
METHODS = ['tfidf', 'bm25', 'bm25_aliases', 'embeddings', 'hybrid', 'hybrid_rerank']


class SearchEngine:
    def __init__(self, depth=100, rerank_top=50):
        from sentence_transformers import CrossEncoder
        self.text = TextSearch.load()
        self.semantic = SemanticSearch.load(self.text.passages, self.text.movies)
        self.reranker = CrossEncoder(RERANKER_NAME)
        self.depth = depth
        self.rerank_top = rerank_top
        self._clip = None
        passages = self.text.passages
        self.first_passage = dict(zip(passages['movie_id'][::-1], passages.index[::-1]))
        movies = self.text.movies
        self.movie_key = movies['title'].str.lower().str.strip() + '|' + movies['year'].astype(str)
        self.image_url = {}
        if MOVIES_JSONL.exists():
            m = pd.read_json(MOVIES_JSONL, lines=True)
            self.image_url = dict(zip(m['movie_id'], m['image_url']))

    @property
    def clip(self):
        if self._clip is None:
            from image_search.clip_search import ClipSearch
            self._clip = ClipSearch()
            self._clip.load_index()
        return self._clip

    def hybrid_rows(self, query):
        bm25 = top_k(self.text.score(query), self.depth)
        emb = top_k(self.semantic.score(query), self.depth)
        fused = rrf([bm25, emb])
        return sorted(fused, key=fused.get, reverse=True)

    def rerank(self, query, rows):
        rows = list(rows)[:self.rerank_top]
        if not rows:
            return [], np.array([])
        texts = self.text.passages['text'].iloc[rows].tolist()
        scores = np.asarray(self.reranker.predict([(query, t) for t in texts]))
        order = np.argsort(-scores)
        return [rows[i] for i in order], scores[order]

    def dedupe(self, movie_ids):
        seen, out = set(), []
        for m in movie_ids:
            key = self.movie_key.at[m]
            if key not in seen:
                seen.add(key)
                out.append(m)
        return out

    def group_by_movie(self, rows, scores):
        best = {}
        movie_ids = self.text.passages['movie_id']
        for row, score in zip(rows, scores):
            movie = movie_ids.iat[row]
            if movie not in best:
                best[movie] = (row, float(score))
        keep = self.dedupe(best)
        return {m: best[m] for m in keep}

    def text_results(self, query):
        rows, scores = self.rerank(query, self.hybrid_rows(query))
        return self.group_by_movie(rows, scores)

    def search_posters_by_text(self, query, k=10):
        res = self.clip.search_by_text(query, k=k * 2)
        scores = dict(zip(res['movie_id'], res['score'].astype(float)))
        rows = [{
            'movie_id': m,
            'title': self.text.movies.at[m, 'title'],
            'year': int(self.text.movies.at[m, 'year']),
            'score': round(scores[m], 4),
            'matched_by': 'poster',
            'passage_id': self.text.passages['passage_id'].iat[self.first_passage[m]] if m in self.first_passage else None,
            'text': self.text.passages['text'].iat[self.first_passage[m]] if m in self.first_passage else None,
            'image_url': self.image_url.get(m),
        } for m in self.dedupe(scores)[:k]]
        out = pd.DataFrame(rows)
        out.insert(0, 'rank', range(1, len(out) + 1))
        return out

    def photo_results(self, image, k=50):
        res = self.clip.search_by_photo(image, k=k)
        scores = dict(zip(res['movie_id'], res['score'].astype(float)))
        return {m: scores[m] for m in self.dedupe(scores)}

    def search(self, query, image=None, k=10):
        text = self.text_results(query) if query and query.strip() else {}
        photo = self.photo_results(image) if image is not None else {}

        if text and photo:
            fused = rrf([list(text), list(photo)])
            ranking = sorted(fused, key=fused.get, reverse=True)
            score = fused
        elif photo:
            ranking, score = list(photo), photo
        else:
            ranking, score = list(text), {m: s for m, (_, s) in text.items()}

        rows = []
        for movie_id in self.dedupe(ranking)[:k]:
            passage_row = text[movie_id][0] if movie_id in text else self.first_passage.get(movie_id)
            rows.append({
                'movie_id': movie_id,
                'title': self.text.movies.at[movie_id, 'title'],
                'year': int(self.text.movies.at[movie_id, 'year']),
                'score': round(float(score[movie_id]), 4),
                'matched_by': '+'.join(s for s, d in (('text', text), ('photo', photo)) if movie_id in d),
                'passage_id': self.text.passages['passage_id'].iat[passage_row] if passage_row is not None else None,
                'text': self.text.passages['text'].iat[passage_row] if passage_row is not None else None,
                'image_url': self.image_url.get(movie_id),
            })
        out = pd.DataFrame(rows)
        out.insert(0, 'rank', range(1, len(out) + 1))
        return out

    def _movies(self, rows, k):
        movie_ids = self.text.passages['movie_id']
        return self.dedupe(dict.fromkeys(movie_ids.iat[r] for r in rows))[:k]

    def method_ranking(self, method, query='', image=None, k=10):
        if method == 'photo':
            return list(self.photo_results(image, k=k))
        if method in ('hybrid_rerank', 'text+photo'):
            return self.search(query, image if method == 'text+photo' else None, k=k)['movie_id'].tolist()
        if method == 'tfidf':
            rows = top_k(self.text.score(query, 'tfidf', boost=False, expand=False), self.depth)
        elif method == 'bm25':
            rows = top_k(self.text.score(query, 'bm25', boost=False, expand=False), self.depth)
        elif method == 'bm25_aliases':
            rows = top_k(self.text.score(query, 'bm25', boost=True, expand=True), self.depth)
        elif method == 'embeddings':
            rows = top_k(self.semantic.score(query), self.depth)
        elif method == 'hybrid':
            rows = self.hybrid_rows(query)
        else:
            raise ValueError(f'unknown method {method}')
        return self._movies(rows, k)
