from typing import Literal

from pydantic import BaseModel

from web.backend.schemas.movie import Movie

Method = Literal['boolean', 'tfidf', 'bm25', 'bm25_aliases', 'embeddings', 'hybrid', 'hybrid_rerank']

class SearchResponse(BaseModel):
    results: list[Movie]

class Health(BaseModel):
    search_ready: bool
    image_search_ready: bool
    rag_loaded: bool
    rag_model: str
