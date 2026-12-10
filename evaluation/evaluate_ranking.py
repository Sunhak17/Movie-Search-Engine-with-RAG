"""Score saved rankings (results/runs.csv) against the relevance judgments (datasets/relevance.csv).

    python -m evaluation.evaluate_ranking          # no models needed

Runs are made by evaluate_text.py (text methods) and evaluate_image.py (photo search).
"""
import numpy as np
import pandas as pd

from data_hub import MOVIES_CSV, ROOT
from evaluation.metrics import (average_precision, f1, ndcg_at_k, precision_at_k, recall_at_k,
                                reciprocal_rank)

EVAL_DIR = ROOT / 'evaluation'
QUERIES_CSV = EVAL_DIR / 'datasets' / 'test_queries.csv'
RELEVANCE_CSV = EVAL_DIR / 'datasets' / 'relevance.csv'
RUNS_CSV = EVAL_DIR / 'results' / 'runs.csv'
K = 10
METRICS = ['P@10', 'R@10', 'F1@10', 'MAP', 'MRR', 'NDCG@10']
TEXT_METHODS = ['tfidf', 'bm25', 'bm25_aliases', 'embeddings', 'hybrid', 'hybrid_rerank']
METHOD_ORDER = TEXT_METHODS + ['photo']


def load_queries():
    return pd.read_csv(QUERIES_CSV, dtype=str).fillna('')


def load_runs():
    return pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame(columns=['query_id', 'method', 'rank', 'movie_id'])


def save_runs(new_runs, methods):
    """Replace the rows of `methods` in runs.csv with new_runs, keep the other methods."""
    old = load_runs()
    runs = pd.concat([old[~old['method'].isin(methods)], new_runs], ignore_index=True)
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RUNS_CSV, index=False)
    return runs


def make_runs(engine, queries, methods, k=K, **method_args):
    """methods: {method: function(query_row) -> kwargs for engine.method_ranking, or None to skip}."""
    rows = []
    for q in queries.itertuples():
        for method, args_of in methods.items():
            args = args_of(q)
            if args is None:
                continue
            for rank, movie_id in enumerate(engine.method_ranking(method, k=k, **args), start=1):
                rows.append({'query_id': q.query_id, 'method': method, 'rank': rank, 'movie_id': movie_id})
    return pd.DataFrame(rows, columns=['query_id', 'method', 'rank', 'movie_id'])


def update_judging_pool(runs, queries, movies):
    """Add every new (query, movie) pair from the runs to relevance.csv for the judges; keeps old judgments."""
    plots = pd.read_csv(MOVIES_CSV, usecols=['movie_id', 'plot']).set_index('movie_id')['plot']
    pool = runs[['query_id', 'movie_id']].drop_duplicates()
    pool = pool.merge(queries[['query_id', 'type', 'query', 'photo', 'expected']], on='query_id')
    pool['title'] = pool['movie_id'].map(movies['title'])
    pool['year'] = pool['movie_id'].map(movies['year'])
    pool['plot_start'] = pool['movie_id'].map(plots.str[:300])
    for col in ['judge1', 'judge2', 'relevant']:
        pool[col] = ''
    if RELEVANCE_CSV.exists():
        old = pd.read_csv(RELEVANCE_CSV, dtype=str).fillna('')
        new = pool[~pool.set_index(['query_id', 'movie_id']).index.isin(old.set_index(['query_id', 'movie_id']).index)]
        pool = pd.concat([old, new.astype(str)], ignore_index=True)
        print(f'{len(old)} pairs kept, {len(new)} new pairs added')
    pool.sort_values(['query_id', 'title']).to_csv(RELEVANCE_CSV, index=False)
    return pool


def final_labels(rel):
    """'relevant' if filled, otherwise judge1 when both judges agree; '' = still to judge."""
    agreed = (rel['judge1'] == rel['judge2']) & (rel['judge1'] != '')
    rel = rel.copy()
    rel['final'] = np.where(rel['relevant'] != '', rel['relevant'], np.where(agreed, rel['judge1'], ''))
    return rel


def judge_agreement(rel):
    both = rel[(rel['judge1'] != '') & (rel['judge2'] != '')]
    return (both['judge1'] == both['judge2']).mean() if len(both) else float('nan'), len(both)


def score_runs(runs, rel, k=K):
    """One row per (query, method) with every metric."""
    rel = final_labels(rel)
    label = {(r.query_id, r.movie_id): int(r.final) for r in rel.itertuples() if r.final in ('0', '1')}
    n_relevant = rel[rel['final'] == '1'].groupby('query_id').size()

    rows = []
    for (query_id, method), group in runs.groupby(['query_id', 'method']):
        hits = [label.get((query_id, m), 0) for m in group.sort_values('rank')['movie_id']][:k]
        total = int(n_relevant.get(query_id, 0))
        p, r = precision_at_k(hits, k), recall_at_k(hits, total, k)
        rows.append({'query_id': query_id, 'method': method, 'P@10': p, 'R@10': r, 'F1@10': f1(p, r),
                     'MAP': average_precision(hits, total, k), 'MRR': reciprocal_rank(hits, k),
                     'NDCG@10': ndcg_at_k(hits, total, k)})
    return pd.DataFrame(rows)


def summary(per_query):
    """Mean of every metric per method (MAP/MRR = mean of AP/RR over queries)."""
    return per_query.groupby('method')[METRICS].mean().reindex(METHOD_ORDER).dropna()


def by_query_type(per_query, queries, metric='P@10'):
    df = per_query.merge(queries[['query_id', 'type']], on='query_id')
    return df.pivot_table(index='method', columns='type', values=metric, aggfunc='mean').reindex(METHOD_ORDER).dropna(how='all')


def main():
    queries = load_queries()
    rel = pd.read_csv(RELEVANCE_CSV, dtype=str).fillna('')
    agree, n = judge_agreement(rel)
    print(f'{len(queries)} queries | {len(rel)} judged pairs | judges agree on {agree:.1%} of {n}')
    left = (final_labels(rel)['final'] == '').sum()
    if left:
        print(f'Still to judge or resolve: {left} pairs (they count as not relevant)')
    per_query = score_runs(load_runs(), rel)
    print('\n' + summary(per_query).round(3).to_string())
    print('\nP@10 by query type:\n' + by_query_type(per_query, queries).round(2).to_string())


if __name__ == '__main__':
    main()
