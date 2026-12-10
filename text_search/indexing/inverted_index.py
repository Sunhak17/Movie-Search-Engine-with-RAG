"""The inverted index on disk.

    {'postings': {term: (passage_rows int32[], term_counts uint16[])},
     'doc_len': int32[n_passages],          # terms per passage
     'passage_ids': [passage_id, ...]}      # row -> passage_id, same order as passages.csv
"""
import pickle

from data_hub import INVERTED_INDEX

INDEX_PATH = INVERTED_INDEX


def save_index(index, path=INDEX_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_index(path=INDEX_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)
