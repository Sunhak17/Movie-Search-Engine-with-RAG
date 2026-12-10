"""Raw Kaggle CSV -> data/processed/movies.csv + passages.csv (same steps as notebooks/01_preprocessing).

    python scripts/preprocess_data.py

1. Clean the plots (citation marks, whitespace).
2. Group the ~2,000 raw genre spellings into 19 genres; predict the genre from the plot where it is unknown
   (TF-IDF + logistic regression).
3. Split plots into 120-word passages with a 20-word overlap.
Do not change IDs or chunking once shared - indexes and evaluation depend on them.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_hub import MOVIES_CSV, PASSAGES_CSV, PROCESSED_DIR, RAW_CSV  # noqa: E402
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


def fill_genres(movies):
    """Adds 'genre' (genres joined by |). Returns the held-out accuracy of the predicted top genre."""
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
    movies, _ = fill_genres(load_movies())
    passages = make_passages(movies)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    movies.to_csv(MOVIES_CSV, index=False)
    passages.to_csv(PASSAGES_CSV, index=False)
    print(f'{len(movies)} movies -> {MOVIES_CSV}\n{len(passages)} passages ({CHUNK_WORDS} words, '
          f'{OVERLAP} overlap, tails under {MIN_TAIL} merged) -> {PASSAGES_CSV}')


if __name__ == '__main__':
    main()
