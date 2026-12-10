"""MiniLM sentence embeddings, normalized to length 1 (cosine similarity = dot product)."""
import numpy as np

MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'


class TextEmbedder:
    def __init__(self, model_name=MODEL_NAME):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, batch_size=128, show_progress_bar=False):
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=show_progress_bar, convert_to_numpy=True).astype(np.float32)

    def encode_one(self, text):
        return self.encode([text])[0]
