# Movie Search Engine with RAG

A search engine for 34,070 movies, built for our Information Retrieval course. You can:

- **Search by words**: a title, an actor, a character or a scene from the story
- **Search by photo**: upload a picture of a poster
- **Ask a question**: get a short answer with its sources (RAG)

## How it works

```
Wikipedia plots ─► preprocessing ─► inverted index ─► TF-IDF / BM25 / Boolean
                                 └► embeddings ─────► semantic search
                                                      BM25 + semantic ─► hybrid ─► re-ranker ─► top 10 movies
                                                                                            └► Qwen ─► answer
Poster images ───► CLIP vectors ──► photo search
```

- **Data:** *Wikipedia Movie Plots* (Kaggle), with the Wikipedia link of every movie. Poster links were collected from Wikipedia.
- **Models (Hugging Face):** MiniLM (embeddings and re-ranker), CLIP (photos), Qwen2.5-1.5B (answers).
- **Website:** FastAPI backend and React frontend.

## Results

Tested with 40 text queries and 10 photos. The full table and the weak results are in [docs/04](docs/04-evaluation.md).

| Method | MAP | NDCG@10 |
|---|---|---|
| TF-IDF | 0.330 | 0.423 |
| BM25 | 0.441 | 0.528 |
| Embeddings | 0.398 | 0.487 |
| Hybrid | 0.570 | 0.640 |
| **Hybrid + re-ranker** | **0.636** | **0.685** |

Photo search finds the right movie in the top 10 for 7 of 10 photos. RAG answers 64% of 25 questions correctly.

## Setup

You need Python 3.10+, Node.js 18+, Git and about 10 GB of free disk.

```
git clone https://github.com/Sunhak17/Movie-Search-Engine-with-RAG.git Project
cd Project
python -m venv .venv
.venv\Scripts\Activate.ps1           # macOS / Linux: source .venv/bin/activate
pip install -r config/requirements.txt
python -m config.data_hub            # downloads the data and indexes (~565 MB)
cd web/frontend
npm install
```

- **Old data?** Run `python -m config.data_hub --force` to download the newest version.
- **NVIDIA GPU (optional, faster answers):** `pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`
- **Slow computer:** set the environment variable `RAG_MODEL` to `Qwen/Qwen2.5-0.5B-Instruct`.

## Run the website

Use two terminals, both starting in the `Project` folder:

```
# Terminal 1: backend (with .venv active)
python -m uvicorn web.backend.main:app --port 8000

# Terminal 2: frontend
cd web/frontend
npm run dev
```

Open **http://localhost:5173**. The models (about 4 GB) download the first time they are used.

## Tests and evaluation

```
python -m pytest tests
python -m evaluation.evaluate_ranking
```

## Folders

| Folder | What is inside |
|---|---|
| `text_search/` | Preprocessing, inverted index, Boolean, TF-IDF, BM25 |
| `image_search/` | Poster collection and CLIP photo search |
| `ranking/` | Hybrid search and re-ranker |
| `rag/` | Embeddings, passages, answers with Qwen |
| `evaluation/` | Test queries, relevance labels, metrics, results |
| `web/` | Backend and frontend |
| `notebooks/` | The project step by step, 00 to 08 |
| `scripts/` | Rebuild the data and indexes |
| `docs/` | Project write-up |

## Read more

1. [Data collection and crawling](docs/01-data.md)
2. [Indexing and classical search](docs/02-indexing-and-classical-search.md)
3. [Modern retrieval and RAG](docs/03-modern-retrieval-and-rag.md)
4. [Evaluation](docs/04-evaluation.md)
5. [Search application](docs/05-search-application.md)
