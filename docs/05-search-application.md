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
| `GET /search` | `q`, `k` (1–50) | top movies: rank, title, year, score, best passage, poster |
| `POST /image` | photo file (+ optional text) | movies whose posters look similar |
| `GET /image-text` | `q` | posters that match a description (CLIP) |
| `GET /ask` | question | RAG answer + source movies and passages |
| `GET /movie/{id}` | movie id | full plot |

## User interface

One page ([HomePage.tsx](../web/frontend/src/pages/HomePage.tsx)):

- Search bar: type words, add a photo, or press **Ask** for a RAG answer.
- Result cards: poster, title, year, score, matched passage, "show full plot".
- Answer box: the answer and the passages it used, with posters.

## Missing for the criteria

> **TODO — method selector:** `/search` always uses hybrid + re-ranker. Add a `method` parameter
> (`tfidf`, `bm25`, `bm25_aliases`, `embeddings`, `hybrid`, `hybrid_rerank`, `boolean`) that calls
> `SearchEngine.method_ranking`, and a dropdown in `SearchBar.tsx`, so the demo can compare methods live.

> **TODO — source links:** return `wiki_page` in the search and ask responses and show it as a "Wikipedia" link
> on `ResultCard.tsx` and in `AnswerBox.tsx`.

## Demo script (about 5 minutes)

1. `titanic` — title search; show the poster and passage. Switch method TF-IDF → hybrid + re-ranker and compare.
2. `man stuck on mars grows potatoes` — scene search with no title words → *The Martian*.
3. `tony stark` — alias expansion finds the Iron Man films.
4. Upload a photo of a poster → photo search.
5. Ask *"What does Mark Watney do to survive on Mars?"* — answer with sources.
6. Ask *"How much money did Avatar make?"* — the system says it does not know (not in plots).
7. Show one failure: `christopher nolan film` — and explain why (director not indexed).

## Tests

`python -m pytest tests` (~2 s, tiny made-up data, no models): text search, ranking metrics and RRF, image similarity, RAG prompts.
