import numpy as np
import pandas as pd

from rag.cache import AnswerCache, normalize
from rag.generation.prompts import SYSTEM, build_messages
from rag.generation.response_generator import sources_of
from rag.ingestion.document_processor import chunk, context_blocks, make_passages, movie_facts, short
from rag.vectorstore.vector_db import VectorStore


def test_chunk_overlap_and_tail():
    words = [f'w{i}' for i in range(250)]
    chunks = chunk(' '.join(words), size=120, overlap=20, min_tail=30)
    assert [len(c.split()) for c in chunks] == [120, 150]       # 50-word tail is short enough to merge
    assert chunks[1].split()[0] == 'w100'                        # 20 words overlap


def test_short_plot_is_one_chunk():
    assert chunk('one two three') == ['one two three']


def test_make_passages_ids():
    movies = pd.DataFrame({'movie_id': ['movie_7'], 'plot': [' '.join(['x'] * 250)]})
    assert make_passages(movies)['passage_id'].tolist() == ['movie_7_p0', 'movie_7_p1']


DETAILS = pd.DataFrame({'director': ['James Cameron'], 'cast': ['Unknown'], 'genre': ['drama|romance']},
                       index=pd.Index(['movie_0'], name='movie_id'))


def test_movie_facts_skips_unknown():
    facts = movie_facts(DETAILS, 'movie_0', 'Titanic', 1997)
    assert facts == 'Title: Titanic | Released: 1997 | Director: James Cameron | Genre: drama, romance'


def test_short_cuts_at_comma():
    assert short('a, b, c', limit=4) == 'a, ...'


def test_messages_contain_passages_and_question():
    passages = pd.DataFrame({'movie_id': ['movie_0'], 'title': ['Titanic'], 'year': [1997],
                             'text': ['The ship sinks.']})
    messages = build_messages('How does it end?', context_blocks(DETAILS, passages))
    assert messages[0] == {'role': 'system', 'content': SYSTEM}
    assert '[1] Title: Titanic' in messages[1]['content']
    assert messages[1]['content'].endswith('Question: How does it end?')


def test_sources_one_per_movie():
    passages = pd.DataFrame({'movie_id': ['m1', 'm1', 'm2'], 'title': ['A', 'A', 'B'], 'year': [1, 1, 2]})
    assert [s['movie_id'] for s in sources_of(passages)] == ['m1', 'm2']


def test_vector_store_search():
    store = VectorStore(np.eye(3, dtype=np.float32), ['p0', 'p1', 'p2'])
    assert store.search(np.array([0, 1, 0], dtype=np.float32), k=1)['id'].tolist() == ['p1']


def test_answer_cache_exact_and_similar(tmp_path):
    cache = AnswerCache(tmp_path / 'cache.sqlite')
    vector = np.array([1, 0], dtype=np.float32)
    passages = pd.DataFrame({'passage_id': ['p1', 'p2'], 'text': ['a', 'b']})
    result = {'answer': 'Iron Man.', 'sources': [], 'passages': passages}
    cache.save('Who is Tony Stark?', vector, result, 'v1')

    assert normalize('Who is  Tony Stark??') == 'who is tony stark'
    assert cache.exact('who is tony stark', 'v1')['answer'] == 'Iron Man.'
    assert cache.exact('who is tony stark', 'v2') is None
    assert cache.similar('Tony Stark is who', vector, ['p1', 'p2'], 'v1')['cached'] == 'similar'
    assert cache.stats()['answers'] == 1
