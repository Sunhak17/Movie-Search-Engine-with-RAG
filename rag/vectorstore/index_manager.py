"""Read and write a vector index: vectors.npy + ids.json (row i of the vectors belongs to ids[i])."""
import json

import numpy as np

from config.data_hub import PASSAGE_IDS, PASSAGE_VECTORS

def save_vectors(vectors, ids, vectors_path=PASSAGE_VECTORS, ids_path=PASSAGE_IDS):
    if len(vectors) != len(ids):
        raise ValueError(f'{len(vectors)} vectors but {len(ids)} ids')
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, np.asarray(vectors, dtype=np.float32))
    ids_path.write_text(json.dumps(list(ids)), encoding='utf-8')

def load_vectors(vectors_path=PASSAGE_VECTORS, ids_path=PASSAGE_IDS):
    return np.load(vectors_path), json.loads(ids_path.read_text(encoding='utf-8'))

def index_exists(vectors_path=PASSAGE_VECTORS, ids_path=PASSAGE_IDS):
    return vectors_path.exists() and ids_path.exists()
