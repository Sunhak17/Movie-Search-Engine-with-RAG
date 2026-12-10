import numpy as np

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


def test_cast_boost(tiny_corpus):
    engine = make_engine(tiny_corpus)
    tokens = preprocess('kate winslet ship')
    plain = engine.score('kate winslet ship', boost=False, expand=False)
    boosted = engine.field_boost(plain, tokens)
    assert boosted[0] > plain[0]          # Titanic passage: Kate Winslet is in the cast
