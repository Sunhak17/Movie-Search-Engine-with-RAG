import numpy as np
import pytest

from text_search.indexing import build_index
from text_search.preprocessing import clean_text, preprocess, tokenize
from text_search.text_pipeline import TextSearch

def test_clean_text_removes_citations_and_spaces():
    assert clean_text('Jack dies.[1]\n\n  Rose  lives.[12]') == 'Jack dies. Rose lives.'

def test_tokenize_drops_stop_words_and_single_letters():
    assert tokenize('The ship IS a giant, 1 of 2!') == ['ship', 'giant', '1', '2']

def test_preprocess_stems():
    assert preprocess('He was building a suit of armor') == ['build', 'suit', 'armor']

def test_build_index_postings(tiny_corpus):
    _, passages = tiny_corpus
    index = build_index(passages)
    rows, counts = index['postings']['ship']
    assert list(rows) == [0, 1] and list(counts) == [1, 1]
    assert index['passage_ids'] == passages['passage_id'].tolist()
    assert index['doc_len'].dtype == np.int32 and len(index['doc_len']) == 4

def make_engine(tiny_corpus, **kwargs):
    movies, passages = tiny_corpus
    return TextSearch(build_index(passages), passages, movies, **kwargs)

def test_bm25_ranks_matching_passage_first(tiny_corpus):
    results = make_engine(tiny_corpus).search('iceberg ship', k=3)
    assert results['passage_id'].iloc[0] == 'movie_0_p0'
    assert results['score'].is_monotonic_decreasing

def test_tfidf_ranks_matching_passage_first(tiny_corpus):
    results = make_engine(tiny_corpus).search('shark beach', method='tfidf', boost=False, expand=False)
    assert results['title'].iloc[0] == 'Jaws'

def test_no_match_gives_empty_results(tiny_corpus):
    assert make_engine(tiny_corpus).search('dinosaur').empty

def test_aliases_expand_query(tiny_corpus):
    engine = make_engine(tiny_corpus, aliases={'iron man': ['tony stark']})
    assert engine.expand_query('iron man') == 'iron man tony stark'
    assert engine.search('iron man', k=1)['title'].iloc[0] == 'Iron Man'

def boolean_titles(tiny_corpus, query):
    return make_engine(tiny_corpus).search(query, k=10, method='boolean')['passage_id'].tolist()

def test_boolean_and_or_not(tiny_corpus):
    assert boolean_titles(tiny_corpus, 'ship AND iceberg') == ['movie_0_p0']
    assert boolean_titles(tiny_corpus, 'ship iceberg') == ['movie_0_p0']            # no operator = AND
    assert sorted(boolean_titles(tiny_corpus, 'iceberg OR shark')) == ['movie_0_p0', 'movie_2_p0']
    assert boolean_titles(tiny_corpus, 'ship NOT iceberg') == ['movie_0_p1']
    assert sorted(boolean_titles(tiny_corpus, '(iceberg OR shark) AND NOT beach')) == ['movie_0_p0']

def test_boolean_precedence_and_stop_words(tiny_corpus):
    # NOT > AND > OR: "shark OR ship AND love" = shark OR (ship AND love)
    assert sorted(boolean_titles(tiny_corpus, 'shark OR ship AND love')) == ['movie_0_p1', 'movie_2_p0']
    assert boolean_titles(tiny_corpus, 'the AND iceberg') == ['movie_0_p0']        # stop word sets no condition
    assert boolean_titles(tiny_corpus, 'dinosaur AND ship') == []

def test_boolean_ranks_by_bm25_and_keeps_pure_not(tiny_corpus):
    engine = make_engine(tiny_corpus)
    assert len(engine.search('NOT ship', method='boolean')) == 2                 # Iron Man + Jaws passages
    results = engine.search('ship OR iceberg', method='boolean')
    assert results['passage_id'].iloc[0] == 'movie_0_p0'                        # has both words
    assert results['score'].is_monotonic_decreasing

def test_boolean_bad_syntax(tiny_corpus):
    engine = make_engine(tiny_corpus)
    for query in ['ship AND', '(ship OR iceberg', 'ship )', 'OR ship', '']:
        with pytest.raises(ValueError):
            engine.score(query, method='boolean')

def test_cast_boost(tiny_corpus):
    engine = make_engine(tiny_corpus)
    tokens = preprocess('kate winslet ship')
    plain = engine.score('kate winslet ship', boost=False, expand=False)
    boosted = engine.field_boost(plain, tokens)
    assert boosted[0] > plain[0]          # Titanic passage: Kate Winslet is in the cast
