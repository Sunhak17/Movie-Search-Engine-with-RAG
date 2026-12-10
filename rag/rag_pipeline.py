"""RAG: question -> retrieve passages -> answer cache -> LLM answer with sources."""
import os

import pandas as pd

from rag.cache import AnswerCache
from rag.generation.llm import LLM, MODEL_NAME, pick_device
from rag.generation.prompts import PROMPT_VERSION, build_messages
from rag.generation.response_generator import generate_response
from rag.ingestion.document_loader import load_movie_details
from rag.ingestion.document_processor import context_blocks
from rag.retrieval.context_retriever import retrieve

__all__ = ['RAG', 'MODEL_NAME', 'pick_device', 'retrieve']


class RAG:
    def __init__(self, engine, model_name=MODEL_NAME, device=None, cache=True):
        self.engine = engine
        self.cache = AnswerCache() if cache and os.environ.get('RAG_CACHE', '').lower() != 'off' else None
        self.llm = LLM(model_name, device)
        self.model_name = self.llm.model_name
        self.device = self.llm.device
        self.details = load_movie_details()

    def retrieve(self, question, k=5):
        return retrieve(self.engine, question, k)

    def build_messages(self, question, passages):
        return build_messages(question, context_blocks(self.details, passages))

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
            vector = self.engine.semantic.embedder.encode_one(question)
            hit = cache.similar(question, vector, passages['passage_id'].tolist(), version)
            if hit:
                return self._from_cache(question, hit)

        result = generate_response(self.llm, self.details, question, passages, max_new_tokens)
        result.update(cached=None, cached_from=None)
        if cache:
            cache.save(question, vector, result, version)
        return result
