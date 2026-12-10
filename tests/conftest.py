import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def tiny_corpus():
    """3 movies, 4 passages - enough to check ranking without the real data."""
    movies = pd.DataFrame({
        'movie_id': ['movie_0', 'movie_1', 'movie_2'],
        'title': ['Titanic', 'Iron Man', 'Jaws'],
        'year': [1997, 2008, 1975],
        'cast': ['Leonardo DiCaprio, Kate Winslet', 'Robert Downey Jr.', 'Roy Scheider'],
    })
    passages = pd.DataFrame({
        'passage_id': ['movie_0_p0', 'movie_0_p1', 'movie_1_p0', 'movie_2_p0'],
        'movie_id': ['movie_0', 'movie_0', 'movie_1', 'movie_2'],
        'text': ['A huge ship hits an iceberg in the North Atlantic.',
                 'Jack and Rose fall in love on the ship.',
                 'Tony Stark builds an armored suit to escape a cave.',
                 'A great white shark attacks swimmers at a beach town.'],
    })
    return movies, passages
