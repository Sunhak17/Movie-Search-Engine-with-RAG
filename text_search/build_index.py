import pickle
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from text_search.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
PASSAGES_CSV = ROOT / 'data' / 'processed' / 'passages.csv'
INDEX_PATH = ROOT / 'indexes' / 'inverted_index.pkl'


def build_index(passages):
    postings = defaultdict(lambda: (array('i'), array('H')))
    doc_len = np.zeros(len(passages), dtype=np.int32)

    for row, text in enumerate(tqdm(passages['text'], desc='Indexing')):
        counts = Counter(preprocess(text))
        doc_len[row] = sum(counts.values())
        for word, count in counts.items():
            rows, cnts = postings[word]
            rows.append(row)
            cnts.append(min(count, 65535))

    postings = {w: (np.frombuffer(r, dtype=np.int32).copy(), np.frombuffer(c, dtype=np.uint16).copy())
                for w, (r, c) in postings.items()}
    return {'postings': postings, 'doc_len': doc_len, 'passage_ids': passages['passage_id'].tolist()}


def save_index(index, path=INDEX_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_index(path=INDEX_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)


if __name__ == '__main__':
    index = build_index(pd.read_csv(PASSAGES_CSV))
    save_index(index)
    print(f"{len(index['postings'])} words, {len(index['doc_len'])} passages -> {INDEX_PATH}")
