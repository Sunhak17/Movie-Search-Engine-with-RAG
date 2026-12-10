"""passages.csv -> indexes/vector/passage_vectors.npy + passage_ids.json (MiniLM embeddings).

    python scripts/build_vector_index.py           # skips if the vectors already exist
    python scripts/build_vector_index.py --force

~132k passages: a few minutes on a GPU, about an hour on a CPU.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from data_hub import PASSAGE_VECTORS, PASSAGES_CSV  # noqa: E402
from rag.embeddings.text_embedding import TextEmbedder  # noqa: E402
from rag.vectorstore.index_manager import index_exists, save_vectors  # noqa: E402

if __name__ == '__main__':
    if index_exists() and '--force' not in sys.argv:
        sys.exit(f'Already there: {PASSAGE_VECTORS} (use --force to rebuild)')
    passages = pd.read_csv(PASSAGES_CSV)
    embedder = TextEmbedder()
    print(len(passages), 'passages | device:', embedder.model.device)
    vectors = embedder.encode(passages['text'], show_progress_bar=True)
    save_vectors(vectors, passages['passage_id'].tolist())
    print('Saved', vectors.shape, 'to', PASSAGE_VECTORS)
