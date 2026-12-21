import pandas as pd

from config.data_hub import MOVIES_CSV

def load_movie_details(path=MOVIES_CSV):
    return pd.read_csv(path, usecols=['movie_id', 'director', 'cast', 'genre']).set_index('movie_id')
