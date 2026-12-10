"""Cross-encoder re-ranker: reads the query and a passage together and scores how well they match."""
import numpy as np

RERANKER_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'


class Reranker:
    def __init__(self, model_name=RERANKER_NAME):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query, items, texts):
        """items[i] has text texts[i] -> (items best first, their scores)."""
        if not items:
            return [], np.array([])
        scores = np.asarray(self.model.predict([(query, t) for t in texts]))
        order = np.argsort(-scores)
        return [items[i] for i in order], scores[order]
