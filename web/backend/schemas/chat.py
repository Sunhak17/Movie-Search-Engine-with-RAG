from pydantic import BaseModel

from web.backend.schemas.movie import Movie

class Source(BaseModel):
    title: str
    year: int
    movie_id: str
    wiki_page: str | None = None

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    passages: list[Movie]
    cached: str | None = None
    cached_from: str | None = None
