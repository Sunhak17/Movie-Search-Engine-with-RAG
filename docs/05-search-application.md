# 5. Search application

**Code:** [web/backend/](../web/backend/), [web/frontend/](../web/frontend/)

How to install and start it: see [Run the website](../README.md#run-the-website) in the main README.

## Architecture

```
Browser (React + Vite, :5173)
   │  /search /image /image-text /ask /movie/{id}   (Vite proxies to the backend)
   ▼
FastAPI (:8000)  routes ─► services ─► SearchEngine (ranking_pipeline.py) / RAG (rag_pipeline.py)
                                         │
                                         └─ indexes in memory: inverted index, MiniLM vectors, CLIP vectors
```

Models and indexes load once at startup (~15–60 s). Qwen loads on the first question.
Run only one backend process: each process would load its own copy of the models.

## API

Full docs with "try it out": http://localhost:8000/docs

| Endpoint | Input | Returns |
|---|---|---|
| `GET /search` | `q`, `k` (1–50), `method` | top movies: rank, title, year, score, best passage, poster, Wikipedia link |
| `POST /image` | photo file (+ optional text and `method`) | movies whose posters look similar |
| `GET /image-text` | `q` | posters that match a description (CLIP) |
| `GET /ask` | `q` (the question) | RAG answer + source movies and passages, with Wikipedia links |
| `GET /movie/{id}` | movie id | full plot |

## User interface

One page ([HomePage.tsx](../web/frontend/src/pages/HomePage.tsx)):

- **Search tab:** type words or choose a poster photo. Typing removes the photo, and choosing a photo clears the words. The **Ranking** menu chooses the method for words.
- **Ask tab:** type a question and get a RAG answer. It always uses hybrid + re-ranker.
- **Result cards:** poster, title, year, score, matched passage with the query words highlighted, "See more" for the full plot, and a **Wikipedia** link to the source.
- **Answer box:** the answer, its source movies and the passages it used, each linked to Wikipedia.

### Ranking methods

| Menu | `method` | How it ranks |
|---|---|---|
| Hybrid + re-ranker (default) | `hybrid_rerank` | hybrid, then a cross-encoder re-ranks the top 50 |
| Hybrid | `hybrid` | BM25 and embeddings combined with RRF |
| Embeddings | `embeddings` | meaning (MiniLM) |
| _(not in the menu, API only)_ | `bm25_aliases` | BM25 with other character names and a title/cast boost; the keyword half of hybrid |
| BM25 | `bm25` | keywords |
| TF-IDF | `tfidf` | keywords with cosine similarity |
| Boolean | `boolean` | exact `AND` / `OR` / `NOT` matches, ordered by BM25 |

## Demo script (about 5 minutes)

1. `titanic` — title search. Start with TF-IDF (it finds *I Kill Giants*, because "titanic" is stemmed to "titan"), then switch to hybrid + re-ranker. Open a Wikipedia link.
2. `man stuck on mars grows potatoes` — scene search with no title words → *The Martian*.
3. `tony stark` — compare TF-IDF and BM25, then try Boolean: `titanic AND iceberg NOT cameron`.
4. Upload a photo of a poster → photo search.
5. Switch to the Ask tab: *"Who is Bruce Wayne?"* — answer with sources. Ask one question before the demo, because the first one loads the model (about 35 s).
6. Ask *"How much money did Avatar make?"* — the system says it does not know (not in plots).
7. Show one failure: `christopher nolan film` — and explain why (director not indexed).

## Tests

`python -m pytest tests` (~2 s, tiny made-up data, no models): text and Boolean search, duplicate removal, ranking metrics and RRF, image similarity, RAG prompts.
