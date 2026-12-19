import pandas as pd

from config.data_hub import MOVIES_CSV

def load_movie_details(path=MOVIES_CSV):
    """Director, cast and genre per movie_id: the facts put in front of each passage."""
    return pd.read_csv(path, usecols=['movie_id', 'director', 'cast', 'genre']).set_index('movie_id')
