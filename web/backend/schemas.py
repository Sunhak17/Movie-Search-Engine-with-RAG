import re

import pandas as pd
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
    has_more: bool = False


class SearchResponse(BaseModel):
    results: list[Movie]


class Source(BaseModel):
    title: str
    year: int
    movie_id: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    passages: list[Movie]
    cached: str | None = None
    cached_from: str | None = None


class MoviePlot(BaseModel):
    movie_id: str
    plot: str


class Health(BaseModel):
    search_ready: bool
    image_search_ready: bool
    rag_loaded: bool
    rag_model: str


SENTENCE_END = re.compile(r'[.!?]["\')\]]*(?=\s+["\'(\[]?[A-Z0-9]|\s*$)')


def whole_sentences(text, plot):
    start = plot.find(text)
    if start < 0:
        return text
    end = start + len(text)
    ends = [m.end() for m in SENTENCE_END.finditer(plot)]
    start = max((e for e in ends if e <= start), default=0)
    end = min((e for e in ends if e >= end), default=len(plot))
    return plot[start:end].strip()


def to_movies(df, plots=None):
    rows = df.astype(object).where(pd.notna(df), None).to_dict('records')
    if plots is not None:
        for row in rows:
            plot = plots.get(row['movie_id'])
            text = row.get('text') or ''
            if isinstance(plot, str) and text:
                text = row['text'] = whole_sentences(text, plot)
            row['has_more'] = isinstance(plot, str) and len(plot.split()) > len(text.split())
    return rows
