from array import array
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm

from text_search.preprocessing import preprocess


def build_index(passages):
    """passages (DataFrame with passage_id, text) -> inverted index dict (see inverted_index.py)."""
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
