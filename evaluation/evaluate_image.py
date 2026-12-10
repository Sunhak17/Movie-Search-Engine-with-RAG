"""Run photo search on the photo queries (photos in data/test_photos/), save the rankings, print the scores.

    python -m evaluation.evaluate_image
"""
from data_hub import TEST_PHOTOS_DIR
from evaluation.evaluate_ranking import load_queries, main as print_scores, make_runs, save_runs, update_judging_pool


def photo_runs(engine, queries):
    photo_queries = queries[queries['type'] == 'photo']
    missing = [q.query_id for q in photo_queries.itertuples() if not (TEST_PHOTOS_DIR / q.photo).exists()]
    if missing:
        print(f'Photo file missing, skipped: {missing}')

    def args(q):
        photo = TEST_PHOTOS_DIR / q.photo
        return {'image': photo} if photo.exists() else None

    return make_runs(engine, photo_queries, {'photo': args})


def main():
    from ranking.ranking_pipeline import SearchEngine

    queries = load_queries()
    engine = SearchEngine()
    runs = save_runs(photo_runs(engine, queries), ['photo'])
    update_judging_pool(runs, queries, engine.text.movies)
    print_scores()


if __name__ == '__main__':
    main()
