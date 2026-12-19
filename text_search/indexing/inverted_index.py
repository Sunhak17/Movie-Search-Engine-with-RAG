"""Save/load the inverted index: {'postings': {term: (rows, counts)}, 'doc_len': [...], 'passage_ids': [...]}."""
import pickle

from config.data_hub import INVERTED_INDEX

INDEX_PATH = INVERTED_INDEX

def save_index(index, path=INDEX_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_index(path=INDEX_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)
