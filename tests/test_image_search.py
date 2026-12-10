import numpy as np
from PIL import Image

from image_search.preprocessing.image_loader import thumb_url
from image_search.preprocessing.image_transform import open_image
from image_search.retrieval.image_retriever import ImageRetriever
from image_search.retrieval.image_similarity import cosine_top_k


def test_thumb_url_for_full_size_image():
    url = 'https://upload.wikimedia.org/wikipedia/en/1/18/Titanic_poster.jpg'
    assert thumb_url(url) == 'https://upload.wikimedia.org/wikipedia/en/thumb/1/18/Titanic_poster.jpg/250px-Titanic_poster.jpg'


def test_thumb_url_svg_becomes_png():
    url = 'https://upload.wikimedia.org/wikipedia/commons/a/ab/Logo.svg'
    assert thumb_url(url).endswith('/250px-Logo.svg.png')


def test_thumb_url_resizes_existing_thumb():
    url = 'https://upload.wikimedia.org/wikipedia/en/thumb/1/18/Poster.jpg/400px-Poster.jpg'
    assert thumb_url(url).endswith('/250px-Poster.jpg')


def test_thumb_url_other_site():
    assert thumb_url('https://example.com/poster.jpg') is None


def test_open_image_gives_rgb():
    assert open_image(Image.new('L', (4, 4))).mode == 'RGB'


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cosine_top_k():
    vectors = np.stack([unit([1, 0]), unit([0, 1]), unit([1, 1])])
    rows, scores = cosine_top_k(vectors, unit([1, 0.1]), k=2)
    assert list(rows) == [0, 2]
    assert scores[0] >= scores[1]


def test_image_retriever_returns_movie_ids():
    retriever = ImageRetriever(np.stack([unit([1, 0]), unit([0, 1])]), ['movie_0', 'movie_1'])
    results = retriever.search(unit([0, 1]), k=1)
    assert results['movie_id'].tolist() == ['movie_1']
    assert results['rank'].tolist() == [1]
