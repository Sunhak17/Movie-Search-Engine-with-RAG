from pydantic import BaseModel

from web.backend.schemas.movie import Movie


class SearchResponse(BaseModel):
    results: list[Movie]


class Health(BaseModel):
    search_ready: bool
    image_search_ready: bool
    rag_loaded: bool
    rag_model: str
