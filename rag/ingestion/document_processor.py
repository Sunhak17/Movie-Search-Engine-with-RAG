"""Plots -> passages (chunking), and retrieved passages -> the numbered context blocks the LLM reads."""
import pandas as pd

CHUNK_WORDS = 120
OVERLAP = 20
MIN_TAIL = 30   # a leftover shorter than this is merged into the last chunk


def chunk(text, size=CHUNK_WORDS, overlap=OVERLAP, min_tail=MIN_TAIL):
    """Split a plot into `size`-word passages that overlap by `overlap` words."""
    words = text.split()
    step = size - overlap
    chunks, i = [], 0
    while len(words) - i > size + min_tail:
        chunks.append(' '.join(words[i:i + size]))
        i += step
    chunks.append(' '.join(words[i:]))   # last chunk: up to size + min_tail words
    return chunks


def make_passages(movies):
    """movies (movie_id, plot) -> passages DataFrame: passage_id = <movie_id>_p<n>, movie_id, text."""
    rows = [{'passage_id': f'{movie_id}_p{n}', 'movie_id': movie_id, 'text': text}
            for movie_id, plot in zip(movies['movie_id'], movies['plot'])
            for n, text in enumerate(chunk(plot))]
    return pd.DataFrame(rows)


def short(value, limit=150):
    """Cut long cast lists at a comma so the prompt stays small."""
    text = '' if pd.isna(value) else str(value).strip()
    return text if len(text) <= limit else text[:limit].rsplit(',', 1)[0] + ', ...'


def movie_facts(details, movie_id, title, year):
    """'Title: ... | Released: ... | Director: ... | Cast: ... | Genre: ...' (unknown fields left out)."""
    facts = [f'Title: {title}', f'Released: {year}']
    if movie_id in details.index:
        d = details.loc[movie_id]
        genre = d['genre'].replace('|', ', ') if isinstance(d['genre'], str) else d['genre']
        for label, value in (('Director', d['director']), ('Cast', d['cast']), ('Genre', genre)):
            text = short(value)
            if text and text.lower() != 'unknown':
                facts.append(f'{label}: {text}')
    return ' | '.join(facts)


def context_blocks(details, passages):
    """passages (DataFrame: movie_id, title, year, text) -> ['[1] facts\\nPlot: text', ...]."""
    return [f'[{i}] {movie_facts(details, p.movie_id, p.title, p.year)}\nPlot: {p.text}'
            for i, p in enumerate(passages.itertuples(), start=1)]
