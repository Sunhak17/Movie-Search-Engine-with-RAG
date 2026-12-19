"""The poster index: one CLIP vector per movie poster (indexes/image/)."""
import json

import numpy as np
import pandas as pd

from config.data_hub import IMAGE_IDS, IMAGE_VECTORS
from image_search.retrieval.image_similarity import cosine_top_k

VECTORS_PATH = IMAGE_VECTORS
IDS_PATH = IMAGE_IDS

class ImageRetriever:
    def __init__(self, vectors, movie_ids):
        self.vectors = vectors
        self.movie_ids = movie_ids

    @classmethod
    def load(cls, vectors_path=VECTORS_PATH, ids_path=IDS_PATH):
        return cls(np.load(vectors_path), json.loads(ids_path.read_text(encoding='utf-8')))

    def search(self, query_vector, k=5):
        rows, scores = cosine_top_k(self.vectors, query_vector, k)
        return pd.DataFrame({'rank': range(1, len(rows) + 1),
                             'movie_id': [self.movie_ids[r] for r in rows],
                             'score': scores.round(4)})
