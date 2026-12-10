"""Run every text method on the text queries, save the rankings, add new pairs to judge, print the scores.

    python -m evaluation.evaluate_text
"""
from evaluation.evaluate_ranking import (TEXT_METHODS, load_queries, main as print_scores, make_runs,
                                         save_runs, update_judging_pool)


def text_runs(engine, queries):
    text_queries = queries[queries['type'] != 'photo']
    methods = {m: (lambda q: {'query': q.query}) for m in TEXT_METHODS}
    return make_runs(engine, text_queries, methods)


def main():
    from ranking.ranking_pipeline import SearchEngine

    queries = load_queries()
    engine = SearchEngine()
    runs = save_runs(text_runs(engine, queries), TEXT_METHODS)
    update_judging_pool(runs, queries, engine.text.movies)
    print_scores()


if __name__ == '__main__':
    main()
