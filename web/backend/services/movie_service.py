"""Movie plots and turning result tables into API rows."""
import re

import pandas as pd

from data_hub import MOVIES_CSV

SENTENCE_END = re.compile(r'[.!?]["\')\]]*(?=\s+["\'(\[]?[A-Z0-9]|\s*$)')


def load_plots():
    """movie_id -> full plot."""
    return pd.read_csv(MOVIES_CSV, usecols=['movie_id', 'plot']).set_index('movie_id')['plot']


def get_plot(plots, movie_id):
    """Full plot, or None if the movie does not exist."""
    return plots.at[movie_id] if movie_id in plots.index else None


def whole_sentences(text, plot):
    """Widen a 120-word passage to whole sentences, using the full plot it came from."""
    start = plot.find(text)
    if start < 0:
        return text
    end = start + len(text)
    ends = [m.end() for m in SENTENCE_END.finditer(plot)]
    start = max((e for e in ends if e <= start), default=0)
    end = min((e for e in ends if e >= end), default=len(plot))
    return plot[start:end].strip()


def to_movies(df, plots=None):
    """Results DataFrame -> list of dicts for the Movie schema (NaN -> None, has_more for 'See more')."""
    rows = df.astype(object).where(pd.notna(df), None).to_dict('records')
    if plots is not None:
        for row in rows:
            plot = plots.get(row['movie_id'])
            text = row.get('text') or ''
            if isinstance(plot, str) and text:
                text = row['text'] = whole_sentences(text, plot)
            row['has_more'] = isinstance(plot, str) and len(plot.split()) > len(text.split())
    return rows
