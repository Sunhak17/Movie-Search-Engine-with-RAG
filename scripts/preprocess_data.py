"""Raw Kaggle CSV -> movies.csv + passages.csv (same as notebook 01). Do not change IDs or chunking."""
# Removed duplicates keep their gap in the ids (movie_<row> = row in the raw CSV), so ids never shift.
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.data_hub import MOVIES_CSV, PASSAGES_CSV, PROCESSED_DIR, RAW_CSV  # noqa: E402
from rag.ingestion.document_processor import CHUNK_WORDS, MIN_TAIL, OVERLAP, make_passages  # noqa: E402
from text_search.preprocessing.cleaner import clean_text  # noqa: E402

GENRE_KEYWORDS = {
    'drama':       ['drama', 'melodrama', 'dramedy', 'docudrama', 'social', 'tragedy'],
    'comedy':      ['comedy', 'comedies', 'comic', 'satire', 'parody', 'spoof', 'slapstick', 'dramedy', 'mockumentary', 'rom com', 'romcom'],
    'horror':      ['horror', 'slasher', 'zombie', 'vampire', 'supernatural'],
    'action':      ['action', 'martial arts', 'kung fu', 'wuxia', 'swashbuckler', 'masala', 'superhero', 'disaster'],
    'thriller':    ['thriller', 'suspense', 'spy', 'espionage'],
    'romance':     ['romance', 'romantic', 'love', 'rom com', 'romcom'],
    'western':     ['western'],
    'crime':       ['crime', 'gangster', 'heist', 'noir', 'detective', 'mafia', 'police', 'yakuza'],
    'adventure':   ['adventure', 'epic'],
    'musical':     ['musical', 'music', 'dance', 'operetta'],
    'sci-fi':      ['science fiction', 'science-fiction', 'sci-fi', 'scifi', 'sci fi', 'tokusatsu', 'kaiju', 'space'],
    'fantasy':     ['fantasy', 'mythology', 'mythological', 'fairy', 'folklore'],
    'mystery':     ['mystery'],
    'war':         ['war', 'military'],
    'animation':   ['animation', 'animated', 'anime', 'cartoon'],
    'family':      ['family', 'children', 'kids'],
    'documentary': ['documentary', 'docudrama'],
    'biography':   ['biography', 'biographical', 'biopic', 'bio-pic', 'historical', 'history', 'period'],
    'sports':      ['sport', 'sports', 'boxing', 'baseball', 'football'],
}
PATTERNS = {g: re.compile(r'\b(' + '|'.join(map(re.escape, kws)) + r')\b') for g, kws in GENRE_KEYWORDS.items()}

def to_groups(raw_genre):
    g = str(raw_genre).lower().strip()
    if g in {'unknown', '', 'nan', '-'}:
        return []
    return [name for name, pat in PATTERNS.items() if pat.search(g)]

def load_movies(raw_path=RAW_CSV):
    raw = pd.read_csv(raw_path)
    return pd.DataFrame({
        'movie_id': [f'movie_{i}' for i in range(len(raw))],
        'title': raw['Title'].str.strip(),
        'year': raw['Release Year'],
        'origin': raw['Origin/Ethnicity'],
        'director': raw['Director'],
        'cast': raw['Cast'],
        'genre_original': raw['Genre'],
        'wiki_page': raw['Wiki Page'],
        'plot': raw['Plot'].map(clean_text),
    })

def drop_duplicate_movies(movies):
    """One row per Wikipedia page -> (movies without duplicates, {removed movie_id: kept movie_id})."""
    # The same film is often listed twice with different origins (e.g. American + British).
    # Keep the first row, and give it all origins: "American, British".
    key = movies['wiki_page'].fillna(movies['movie_id'])  # no page: never merged
    kept_id = movies.groupby(key)['movie_id'].transform('first')
    origins = movies.groupby(key)['origin'].transform(lambda o: ', '.join(dict.fromkeys(o.dropna().astype(str))))
    removed = movies['movie_id'] != kept_id
    mapping = dict(zip(movies.loc[removed, 'movie_id'], kept_id[removed]))
    out = movies.loc[~removed].copy()
    kept_origins = origins[~removed]
    out['origin'] = kept_origins.mask(kept_origins == '')  # no origin at all stays empty (NaN)
    return out.reset_index(drop=True), mapping

def fill_genres(movies):
    """Add 'genre' (joined by |), predicting unknown ones; returns held-out top-genre accuracy."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    movies['genre_list'] = movies['genre_original'].map(to_groups)
    known = movies['genre_list'].str.len() > 0
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(movies.loc[known, 'genre_list'])
    vec = TfidfVectorizer(stop_words='english', max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(movies.loc[known, 'plot'])

    def make_clf():
        return OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4))

    X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=42)
    top = make_clf().fit(X_tr, Y_tr).predict_proba(X_te).argmax(1)
    accuracy = float((Y_te[np.arange(len(top)), top] == 1).mean())

    probs_unknown = make_clf().fit(X, Y).predict_proba(vec.transform(movies.loc[~known, 'plot']))
    movies['genre'] = movies['genre_list'].str.join('|')
    movies.loc[~known, 'genre'] = mlb.classes_[probs_unknown.argmax(1)]
    print(f'Filled {int((~known).sum())} unknown genres (top genre correct {accuracy:.0%} on held-out movies)')
    return movies.drop(columns=['genre_list', 'genre_original']), accuracy

def main():
    movies, removed = drop_duplicate_movies(load_movies())
    print(f'Removed {len(removed)} duplicate movies (same Wikipedia page)')
    movies, _ = fill_genres(movies)
    passages = make_passages(movies)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    movies.to_csv(MOVIES_CSV, index=False)
    passages.to_csv(PASSAGES_CSV, index=False)
    print(f'{len(movies)} movies -> {MOVIES_CSV}\n{len(passages)} passages ({CHUNK_WORDS} words, '
          f'{OVERLAP} overlap, tails under {MIN_TAIL} merged) -> {PASSAGES_CSV}')

if __name__ == '__main__':
    main()
