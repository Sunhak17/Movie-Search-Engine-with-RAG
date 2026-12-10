"""passages.csv -> indexes/text/inverted_index.pkl (~30 s).

    python scripts/build_text_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from data_hub import PASSAGES_CSV  # noqa: E402
from text_search.indexing import INDEX_PATH, build_index, save_index  # noqa: E402

if __name__ == '__main__':
    index = build_index(pd.read_csv(PASSAGES_CSV))
    save_index(index)
    print(f"{len(index['postings'])} words, {len(index['doc_len'])} passages -> {INDEX_PATH}")
