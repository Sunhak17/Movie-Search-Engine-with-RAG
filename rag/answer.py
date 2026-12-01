import hashlib
import os

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.cache import AnswerCache
from text_search.build_index import ROOT

MODEL_NAME = os.environ.get('RAG_MODEL', 'Qwen/Qwen2.5-1.5B-Instruct')
SYSTEM = 'You are a helpful assistant that answers questions about movies.'
INSTRUCTION = ("Answer the question in 2-3 sentences. Each passage starts with facts about a movie "
               "(title, release year, director, cast, genre) followed by part of its plot - use both. "
               "Base your answer only on the passages below. "
               "Only say 'I don't know' if none of the passages is about what the question asks.")
PROMPT_VERSION = hashlib.md5((SYSTEM + INSTRUCTION + 'facts-v1').encode()).hexdigest()[:8]


def short(value, limit=150):
    text = '' if pd.isna(value) else str(value).strip()
    return text if len(text) <= limit else text[:limit].rsplit(',', 1)[0] + ', ...'


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def retrieve(engine, question, k=5):
    passages = engine.text.passages
    ranked_rows, ranked_scores = engine.rerank(question, engine.hybrid_rows(question))
    rows, scores, seen = [], [], set()
    for row, score in zip(ranked_rows, ranked_scores):
        text = passages['text'].iat[row]
        if text in seen:
            continue
        seen.add(text)
        rows.append(row)
        scores.append(score)
        if len(rows) == k:
            break
    if not rows:
        return pd.DataFrame(columns=['rank', 'movie_id', 'title', 'year', 'score', 'matched_by', 'passage_id', 'text', 'image_url'])

    top_movie = passages['movie_id'].iat[rows[0]]
    opening = engine.first_passage.get(top_movie)
    if opening is not None and opening not in rows and passages['text'].iat[opening] not in seen:
        rows.insert(1, opening)
        scores.insert(1, scores[0])

    out = []
    for rank, (row, score) in enumerate(zip(rows, scores), start=1):
        movie_id = passages['movie_id'].iat[row]
        out.append({
            'rank': rank,
            'movie_id': movie_id,
            'title': engine.text.movies.at[movie_id, 'title'],
            'year': int(engine.text.movies.at[movie_id, 'year']),
            'score': round(float(score), 4),
            'matched_by': 'text',
            'passage_id': passages['passage_id'].iat[row],
            'text': passages['text'].iat[row],
            'image_url': engine.image_url.get(movie_id),
        })
    return pd.DataFrame(out)


class RAG:
    def __init__(self, engine, model_name=MODEL_NAME, device=None, cache=True):
        self.engine = engine
        self.cache = AnswerCache() if cache and os.environ.get('RAG_CACHE', '').lower() != 'off' else None
        self.model_name = model_name
        self.device = device or pick_device()
        dtype = torch.float16 if self.device in ('cuda', 'mps') else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.details = pd.read_csv(ROOT / 'data' / 'processed' / 'movies.csv',
                                   usecols=['movie_id', 'director', 'cast', 'genre']).set_index('movie_id')

    def retrieve(self, question, k=5):
        return retrieve(self.engine, question, k)

    def movie_facts(self, movie_id, title, year):
        facts = [f'Title: {title}', f'Released: {year}']
        if movie_id in self.details.index:
            d = self.details.loc[movie_id]
            genre = d['genre'].replace('|', ', ') if isinstance(d['genre'], str) else d['genre']
            for label, value in (('Director', d['director']), ('Cast', d['cast']), ('Genre', genre)):
                text = short(value)
                if text and text.lower() != 'unknown':
                    facts.append(f'{label}: {text}')
        return ' | '.join(facts)

    def build_messages(self, question, passages):
        blocks = [f'[{i}] {self.movie_facts(p.movie_id, p.title, p.year)}\nPlot: {p.text}'
                  for i, p in enumerate(passages.itertuples(), start=1)]
        user = f"{INSTRUCTION}\n\nPassages:\n" + '\n\n'.join(blocks) + f'\n\nQuestion: {question}'
        return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=120):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def cache_version(self, k, max_new_tokens):
        return f'{self.model_name}|{PROMPT_VERSION}|k{k}|t{max_new_tokens}'

    def _from_cache(self, question, hit):
        hit['cached_from'] = hit.pop('question')
        hit['question'] = question
        hit['passages'] = pd.DataFrame(hit['passages'])
        return hit

    def answer(self, question, k=5, max_new_tokens=120, use_cache=True):
        cache = self.cache if use_cache else None
        version = self.cache_version(k, max_new_tokens)
        if cache:
            hit = cache.exact(question, version)
            if hit:
                return self._from_cache(question, hit)

        passages = self.retrieve(question, k)
        vector = None
        if cache:
            vector = self.engine.semantic.model.encode([question], normalize_embeddings=True)[0]
            hit = cache.similar(question, vector, passages['passage_id'].tolist(), version)
            if hit:
                return self._from_cache(question, hit)

        answer = self.generate(self.build_messages(question, passages), max_new_tokens)
        sources = passages.drop_duplicates('movie_id')[['title', 'year', 'movie_id']].to_dict('records')
        result = {
            'question': question,
            'answer': answer,
            'sources': sources,
            'passages': passages,
            'cached': None,
            'cached_from': None,
        }
        if cache:
            cache.save(question, vector, result, version)
        return result
