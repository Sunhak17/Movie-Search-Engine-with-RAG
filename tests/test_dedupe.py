import pandas as pd

from scripts.preprocess_data import drop_duplicate_movies

def make_movies():
    return pd.DataFrame({
        'movie_id': ['movie_0', 'movie_1', 'movie_2', 'movie_3', 'movie_4'],
        'title': ['The Dark Knight', 'The Dark Knight', 'Jaws', 'Unknown A', 'Unknown B'],
        'year': [2008, 2008, 1975, 1950, 1950],
        'origin': ['American', 'British', 'American', 'Tamil', None],
        'wiki_page': ['https://en.wikipedia.org/wiki/The_Dark_Knight', 'https://en.wikipedia.org/wiki/The_Dark_Knight',
                      'https://en.wikipedia.org/wiki/Jaws_(film)', None, None],
    })

def test_keeps_first_copy_and_maps_the_other():
    movies, mapping = drop_duplicate_movies(make_movies())
    assert movies['movie_id'].tolist() == ['movie_0', 'movie_2', 'movie_3', 'movie_4']
    assert mapping == {'movie_1': 'movie_0'}

def test_merges_origins():
    movies, _ = drop_duplicate_movies(make_movies())
    origin = movies.set_index('movie_id')['origin']
    assert origin['movie_0'] == 'American, British'
    assert origin['movie_2'] == 'American'

def test_movies_without_a_page_are_never_merged():
    movies, mapping = drop_duplicate_movies(make_movies())
    assert {'movie_3', 'movie_4'} <= set(movies['movie_id'])
    assert pd.isna(movies.set_index('movie_id').at['movie_4', 'origin'])

def test_no_duplicates_changes_nothing():
    unique = make_movies().drop(index=1)
    movies, mapping = drop_duplicate_movies(unique)
    assert mapping == {} and len(movies) == len(unique)
