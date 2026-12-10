import pytest

from evaluation.metrics import (average_precision, f1, mean_reciprocal_rank, ndcg_at_k, precision_at_k,
                                recall_at_k, reciprocal_rank)
from ranking.score_fusion import fuse, rrf


def test_rrf_rewards_items_high_in_both_lists():
    fused = rrf([['a', 'b', 'c'], ['b', 'a', 'd']], c=60)
    assert fused['a'] == pytest.approx(1 / 61 + 1 / 62)
    assert fused['d'] == pytest.approx(1 / 63)


def test_fuse_orders_best_first():
    ranking, _ = fuse([['x', 'y'], ['y', 'z']])
    assert ranking[0] == 'y'


HITS = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]


def test_precision_recall_f1():
    p, r = precision_at_k(HITS), recall_at_k(HITS, n_relevant=4)
    assert (p, r) == (0.2, 0.5)
    assert f1(p, r) == pytest.approx(2 * 0.2 * 0.5 / 0.7)
    assert recall_at_k(HITS, n_relevant=0) == 0.0


def test_average_precision():
    assert average_precision(HITS, n_relevant=2) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([0] * 10, n_relevant=0) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([0, 0, 0]) == 0.0
    assert mean_reciprocal_rank([[1], [0, 1]]) == pytest.approx(0.75)


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k([1, 1, 0], n_relevant=2) == pytest.approx(1.0)
    assert 0 < ndcg_at_k([0, 1, 1], n_relevant=2) < 1
