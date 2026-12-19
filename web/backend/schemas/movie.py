from pydantic import BaseModel

class Movie(BaseModel):
    rank: int
    movie_id: str
    title: str
    year: int
    score: float
    matched_by: str
    passage_id: str | None = None
    text: str | None = None
    image_url: str | None = None
    wiki_page: str | None = None
    has_more: bool = False

class MoviePlot(BaseModel):
    movie_id: str
    plot: str
