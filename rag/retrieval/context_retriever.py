"""Pick the passages the LLM answers from: hybrid search + re-rank, no duplicate texts,
plus the opening passage of the best movie (it usually names the main characters)."""
import pandas as pd

COLUMNS = ['rank', 'movie_id', 'title', 'year', 'score', 'matched_by', 'passage_id', 'text', 'image_url']


def retrieve(engine, question, k=5):
    passages = engine.text.passages
    ranked_rows, ranked_scores = engine.rerank(question, engine.hybrid_rows(question))
    rows, scores, seen = [], [], set()
    for row, score in zip(ranked_rows, ranked_scores):
        text = passages['text'].iat[row]
        if text in seen:
            continue
        seen.add(text)
        rows.append(row)
        scores.append(score)
        if len(rows) == k:
            break
    if not rows:
        return pd.DataFrame(columns=COLUMNS)

    top_movie = passages['movie_id'].iat[rows[0]]
    opening = engine.first_passage.get(top_movie)
    if opening is not None and opening not in rows and passages['text'].iat[opening] not in seen:
        rows.insert(1, opening)
        scores.insert(1, scores[0])

    out = []
    for rank, (row, score) in enumerate(zip(rows, scores), start=1):
        movie_id = passages['movie_id'].iat[row]
        out.append({
            'rank': rank,
            'movie_id': movie_id,
            'title': engine.text.movies.at[movie_id, 'title'],
            'year': int(engine.text.movies.at[movie_id, 'year']),
            'score': round(float(score), 4),
            'matched_by': 'text',
            'passage_id': passages['passage_id'].iat[row],
            'text': passages['text'].iat[row],
            'image_url': engine.image_url.get(movie_id),
        })
    return pd.DataFrame(out)
