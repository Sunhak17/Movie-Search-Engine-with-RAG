# 3. Modern retrieval and RAG

**Code:** [text_search/retrieval/semantic_search.py](../text_search/retrieval/semantic_search.py), [ranking/](../ranking/), [image_search/](../image_search/), [rag/](../rag/), notebooks [05](../notebooks/05_text_semantic_HF.ipynb), [06](../notebooks/06_image_clip_HF.ipynb), [07](../notebooks/07_rag_llm_HF.ipynb)

## Pipeline

```
query ─┬─► BM25 (+ aliases, field boost) top 100 ─┐
       └─► MiniLM embeddings top 100 ─────────────┴─► RRF fusion ─► cross-encoder re-rank top 50 ─► one result per movie
photo ───► CLIP image vectors ───────────────────────────────────────────────────────────────────┘ (RRF again if both)
```

The website uses `SearchEngine.search()` in [ranking_pipeline.py](../ranking/ranking_pipeline.py) for all of these.

## Models (Hugging Face, no fine-tuning)

| Model | Used for | Why this one |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | dense search (384-dim vectors) | small and fast; 129k passages encode in minutes on a GPU |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | re-ranking | trained for query–passage relevance; small enough for 50 pairs per query |
| `openai/clip-vit-base-patch32` | photo search, poster search by words | puts images and text in the same vector space |
| `Qwen/Qwen2.5-1.5B-Instruct` | RAG answers | runs locally on a laptop GPU; `0.5B` option for slow machines |

## Dense search

Every passage gets a MiniLM vector, normalized to length 1, so cosine similarity = dot product.
129k × 384 floats fit in memory, and one NumPy dot product takes a few ms, so we did not need a vector database ([vector_db.py](../rag/vectorstore/vector_db.py)).

## Hybrid search (RRF)

[score_fusion.py](../ranking/score_fusion.py): `score(d) = Σ 1 / (60 + rank of d in each list)`.
We fuse **ranks**, not scores, because BM25 scores and cosine scores are on different scales.

## Re-ranking

The cross-encoder reads the query and each of the top 50 passages **together**, so it sees word order and context that BM25 and single embeddings miss. It is too slow to run on all 129k passages, which is why it only re-ranks the hybrid top 50.

## Photo search

CLIP encodes 30,502 posters ([image_encoder.py](../image_search/embeddings/image_encoder.py)). A user's photo (e.g. a phone picture of a poster) is encoded the same way and compared by cosine similarity. The website searches by words or by photo, one at a time. The API can also take both and fuse the two rankings with RRF.

## RAG

[rag_pipeline.py](../rag/rag_pipeline.py)

1. **Retrieve:** hybrid + re-rank, keep the 5 best different passages, plus the top movie's opening passage ([context_retriever.py](../rag/retrieval/context_retriever.py)).
2. **Build context:** each passage gets the movie's facts first (title, year, director, cast, genre), then the plot text ([document_processor.py](../rag/ingestion/document_processor.py)).
3. **Generate:** Qwen answers in 2–3 sentences, **only from the passages**, and says "I don't know" if none is relevant ([prompts.py](../rag/generation/prompts.py)).
4. **Show sources:** the answer comes with the movies and passages it used.
5. **Cache:** answers are stored in SQLite by question + prompt version ([cache.py](../rag/cache.py)), so repeated demo questions are instant.

## Where these methods help and where they do not

From [04-evaluation.md](04-evaluation.md) (NDCG@10 unless noted):

| Method | Helps | Does not help |
|---|---|---|
| Embeddings | scene descriptions with different words than the plot: *"astronauts travel through a wormhole…"* 0.63 (BM25) → 1.00 | names: person queries 0.13 (BM25 0.35); *"inception"* 0.00 — a rare word has no useful meaning to MiniLM |
| Hybrid (RRF) | gets the best of both: MAP 0.441 (BM25) → 0.570 | if one list is very wrong it still adds noise |
| Re-ranker | best overall (MAP 0.636, MRR 0.740); scenes MRR 0.63 → 0.80; *"tom hanks movies"* 0.00 → 0.95 | title queries NDCG 0.75 → 0.63: it prefers passages that *describe* the word (*"toy story"* 0.95 → 0.38) |
| RAG | "who is" questions about main characters, with sources to check | 64% of answers correct: when search misses the movie, the answer is usually wrong. It also mixes up characters and films of the same series, and cannot know facts we do not have (box office) |
| CLIP | finding the movie from a photo: right movie in the top 10 for 7 of 10 photos, first for 5 | similar-looking films: the *Iron Man* (2008) photo returns other superhero films, and *Mad Max: Fury Road* returns other action films |
