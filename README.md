# Movie Search — Information Retrieval Project

Search 34,070 Wikipedia movie plots by **words**, by a **poster photo**, or **ask a question** (RAG).

```
Wikipedia pages ─► preprocessing ─► inverted index ─► TF-IDF / BM25 ─┐
                                    MiniLM embeddings ───────────────┼─► hybrid (RRF) ─► cross-encoder re-rank ─► top 10 movies
poster URLs ─► CLIP vectors ─► photo search ─────────────────────────┘                                          └─► Qwen (RAG answer)
```

Project write-up: [data](docs/01-data.md) · [indexing and classical search](docs/02-indexing-and-classical-search.md) · [modern retrieval and RAG](docs/03-modern-retrieval-and-rag.md) · [evaluation](docs/04-evaluation.md) · [search application](docs/05-search-application.md).

## Folders
```
Project/
├── data/                  data (not in git, download with python -m config.data_hub): raw/, processed/, metadata/, test_photos/
├── indexes/               generated indexes (not in git): text/ (inverted index), vector/ (MiniLM), image/ (CLIP)
├── text_search/
│   ├── preprocessing/     cleaner.py, tokenizer.py, text_normalizer.py (stemming -> preprocess())
│   ├── indexing/          inverted_index.py (save/load), index_builder.py
│   ├── retrieval/         tfidf.py, bm25.py, semantic_search.py, utils.py (top_k, results table)
│   ├── text_pipeline.py   TextSearch: aliases -> TF-IDF/BM25 -> title/cast boost
│   └── aliases.json
├── image_search/
│   ├── preprocessing/     polite.py (Wikipedia access), image_loader.py, image_transform.py
│   ├── embeddings/        clip_model.py, image_encoder.py (builds the poster index)
│   ├── retrieval/         image_similarity.py, image_retriever.py
│   └── image_pipeline.py  ImageSearch: photo or description -> similar posters
├── ranking/               score_fusion.py (RRF), reranker.py (cross-encoder),
│                          ranking_pipeline.py (SearchEngine.search(query, image=None, k=10), used everywhere)
├── rag/
│   ├── ingestion/         document_loader.py (movie facts), document_processor.py (chunking, context blocks)
│   ├── embeddings/        text_embedding.py (MiniLM)
│   ├── vectorstore/       vector_db.py (in-memory vector search), index_manager.py (save/load vectors)
│   ├── retrieval/         context_retriever.py
│   ├── generation/        llm.py (Qwen), prompts.py, response_generator.py
│   ├── cache.py           answer cache (SQLite)
│   └── rag_pipeline.py    RAG.answer(question)
├── evaluation/
│   ├── datasets/          test_queries.csv, relevance.csv (judgments)
│   ├── results/           runs.csv, rag_answers.csv
│   ├── metrics/           precision.py (P@k, AP, F1), recall.py, mrr.py, ndcg.py
│   └── evaluate_text.py, evaluate_image.py, evaluate_ranking.py, evaluate_rag.py
├── notebooks/             step-by-step notebooks 00–08 (see below)
├── web/
│   ├── backend/           main.py, api/ (routes/, dependencies.py), schemas/, services/
│   └── frontend/src/      pages/, components/ (search, movie, chat, image-search), services/, hooks/, types/
├── scripts/               download_dataset.py, preprocess_data.py, build_text_index.py,
│                          build_vector_index.py, build_image_index.py, clip_parts.py
├── tests/                 pytest unit tests (tiny made-up data, no models or downloads)
├── config/data_hub.py     every data/index path + download/upload with Hugging Face
└── requirements.txt
```

## Setup (once per computer)

You need: **Python 3.10+**, **Node.js 18+** (for the website), **Git**, and ~10 GB free disk (packages, models, data).

### 1. Get the code
```
git clone https://github.com/Sunhak17/Movie-Search-Engine-with-RAG.git Project
cd Project
git checkout project-structure      # until this branch is merged into main
```
Every command below runs from this `Project` folder.

### 2. Python environment
Python 3.10 or newer. Run these from the `Project` folder to create a virtual environment `.venv` (already in `.gitignore`) and install the packages:

**Windows (PowerShell)**
```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

**macOS / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The prompt starts with `(.venv)` when the environment is active. **Activate it again in every new terminal** before running
`python`, scripts, or the backend (otherwise you get `ModuleNotFoundError: No module named 'numpy'`). Leave it with `deactivate`.

In VS Code / Jupyter, select `.venv` as the interpreter and notebook kernel (*Python: Select Interpreter* / *Select Kernel*).
Instead of `pip install` in a terminal, you can also run the install cell of `notebooks/00_setup.ipynb` and then **restart the kernel**.

**Linux server without a GPU (e.g. a VPS)**: install the small CPU-only PyTorch first (~200 MB instead of ~2.5 GB), then the rest:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
For long jobs on a server (e.g. `python -m scripts.clip_parts run --part 1 --parts 1`), run them inside `tmux` so they keep
running after you disconnect: `tmux new -s clip`, activate `.venv`, start the job, detach with `Ctrl+B` then `d`;
come back later with `tmux attach -t clip`.

**Windows/Linux with an NVIDIA GPU only** — install the GPU build of PyTorch once, in a terminal with `.venv` active
(~2.5–3 GB, ~10–15 min; run it **once** and wait for it to finish; stop notebooks and the backend first):
```
pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.15.0+cu132 True
```
Mac and computers without NVIDIA need nothing extra — the normal PyTorch from the install cell already uses the Apple GPU (or the CPU).

| Machine | Device used | RAG answer time |
|---|---|---|
| Windows/Linux + NVIDIA GPU (after the GPU install above) | `cuda` | ~2–4 s |
| Mac with Apple Silicon (M1–M4) | `mps` (Apple GPU) | ~5–15 s |
| No NVIDIA GPU / Intel Mac | `cpu` | ~20–60 s |

On slow machines, use the smaller RAG model before starting a notebook or the backend:
`$env:RAG_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"` (PowerShell) or `export RAG_MODEL=Qwen/Qwen2.5-0.5B-Instruct` (macOS/Linux).

The Hugging Face models (~1 GB, plus ~3 GB for Qwen) download automatically the first time they are used.
Optional: `hf auth login` with your own Hugging Face token for faster downloads. Never put tokens in code or git.

### 3. Download the data
Run the data cell of `notebooks/00_setup.ipynb`, or in a terminal with `.venv` active:
```
python -m config.data_hub            # downloads only the files you do not have yet
python -m config.data_hub --force    # downloads everything again (do this once when the team says the data changed)
```
It puts every file below into the right folder (dataset repo `tozenz/movie-search-data`; change it with the `HF_DATA_REPO` environment variable).
The backend also runs this automatically at startup if a file is missing.
Without internet access to Hugging Face, download the same files from the team Google Drive into the **same folders**:

| File | Folder |
|---|---|
| `movies.csv`, `passages.csv`, `movies.jsonl` | `data/processed/` |
| `passage_vectors.npy`, `passage_ids.json` | `indexes/vector/` |
| `image_vectors.npy`, `image_movie_ids.json` | `indexes/image/` |
| `inverted_index.pkl` *(optional — `python scripts/build_text_index.py` rebuilds it in ~30 s)* | `indexes/text/` |

You do **not** need to collect images or build vectors again — that is already done in these files.

### 4. Website frontend
```
cd web/frontend
npm install
cd ../..
```

## Run the website
Two terminals:
```
# Terminal 1 — backend (from the Project folder, .venv active; loads models for ~15–60 s)
python -m uvicorn web.backend.main:app --port 8000

# Terminal 2 — frontend
cd web/frontend
npm run dev
```
Open **http://localhost:5173** (API docs: http://localhost:8000/docs). Run one backend process only, without `--reload`.

## Scripts, evaluation and tests
Run from the Project folder with `.venv` active:

| Command | What |
|---|---|
| `python scripts/download_dataset.py` | Same as `python -m config.data_hub`: download missing data/indexes |
| `python scripts/preprocess_data.py` | Raw CSV → `movies.csv` + `passages.csv` (needs `data/raw/`) |
| `python scripts/build_text_index.py` | `passages.csv` → `indexes/text/inverted_index.pkl` (~30 s) |
| `python scripts/build_vector_index.py` | MiniLM passage vectors → `indexes/vector/` (GPU recommended) |
| `python scripts/build_image_index.py --limit 200` | Encode more posters with CLIP → `indexes/image/` (resumable) |
| `python scripts/clip_parts.py run --part 1 --parts 3` | Share the poster encoding between teammates (see the file) |
| `python -m evaluation.evaluate_ranking` | Scores of every method from the saved runs (no models needed) |
| `python -m evaluation.evaluate_text` / `evaluate_image` | Re-run the methods on the test queries, then score them |
| `python -m evaluation.evaluate_rag --generate` | Answer the RAG test questions → `evaluation/results/rag_answers.csv` |
| `python -m pytest tests` | Unit tests (~2 s) |
| `python -m config.data_hub upload` | Upload new data/indexes to the Hugging Face repo (needs write access) |

## Notebooks
| Notebook | What | Re-run needed? |
|---|---|---|
| `00_setup` | Install packages, download the data | Once per computer |
| `01_preprocessing` | Raw CSV → `movies.csv` (genres filled) + `passages.csv` | No (files shared) |
| `02_eda` | Charts of the data: years, origins, genres, plot length, words, posters | Optional |
| `03_collecting_image` | Image URLs from Wikipedia article pages → `movies.jsonl` | No — slow (~1.7 s per movie) |
| `04_text_bm25` | Preprocessing, inverted index, TF-IDF, BM25, field boost, aliases | Optional |
| `05_text_semantic_HF` | MiniLM embeddings, hybrid search (RRF), cross-encoder re-ranker, `search()` | Optional |
| `06_image_clip_HF` | CLIP photo search and posters by words | Optional |
| `07_rag_llm_HF` | RAG answers with Qwen | Optional |
| `08_evaluation` | P@10, R@10, F1@10, MAP, NDCG@10 for every method (also `evaluation/*.py`) | Optional |

## Data notes
- **IDs:** movie = `movie_<row>` (0-based row in the raw CSV); passage = `movie_<row>_p<number>`. Do not change them — indexes and evaluation depend on them.
- **Passages:** plots split into 120-word chunks with a 20-word overlap (128,928 passages).
- **Genres:** 6,546 movies had no usable genre; it was predicted from the plot (TF-IDF + logistic regression, top genre correct 62% of the time).
- **Images:** only image **URLs** are stored, never image files. Collected newest movies first, following Wikipedia's robots.txt
  (article pages only, 1 request per second, team contact in the User-Agent — set `CONTACT` in `image_search/preprocessing/polite.py`).
  Posters on the website load directly from Wikimedia, so they need internet.

## Models used (Hugging Face, no fine-tuning)
| Model | Used for | License |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Semantic search | Apache 2.0 |
| [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Re-ranker | Apache 2.0 |
| [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | Photo search | MIT |
| [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | RAG answers | Apache 2.0 |

Dataset: *Wikipedia Movie Plots* (Kaggle), plots from Wikipedia. Posters: Wikimedia.

## Evaluation (40 text + 10 photo queries, 1,060 labelled pairs)
`python -m evaluation.evaluate_ranking` prints this table from `evaluation/results/runs.csv`.

| Method | P@10 | R@10 | F1@10 | MAP | MRR | NDCG@10 |
|---|---|---|---|---|---|---|
| TF-IDF | 0.227 | 0.499 | 0.272 | 0.330 | 0.423 | 0.423 |
| BM25 | 0.300 | 0.592 | 0.348 | 0.441 | 0.535 | 0.528 |
| BM25 + aliases + field boost | 0.325 | 0.665 | 0.379 | 0.543 | 0.622 | 0.614 |
| Embeddings (MiniLM) | 0.220 | 0.497 | 0.268 | 0.398 | 0.596 | 0.487 |
| Hybrid (RRF) | 0.305 | 0.645 | 0.365 | 0.570 | 0.707 | 0.640 |
| **Hybrid + re-ranker** | **0.342** | **0.673** | **0.400** | **0.636** | **0.740** | **0.685** |
| Photo search (CLIP), 10 photos | 0.070 | 0.700 | 0.127 | 0.583 | 0.583 | 0.613 |

RAG: 25 questions, 64% of answers correct, 40% fully supported by the passages. How the labels were made: [docs/04](docs/04-evaluation.md).

## Not included on purpose
- `data/images/`: posters are never saved (only URLs; see Data notes).
- A vector database server: 129k vectors fit in memory and one NumPy dot product takes a few ms (`rag/vectorstore/vector_db.py`).
- Separate frontend pages/router, `store/`, `public/`: the website is one page (`pages/HomePage.tsx`) with little shared state.
- `docker-compose.yml`: the app runs with two commands (see Run the website).
- `.env`: the code reads optional settings from environment variables only: `RAG_MODEL` (default `Qwen/Qwen2.5-1.5B-Instruct`),
  `RAG_CACHE` (`off` or a SQLite path), `HF_DATA_REPO` (default `tozenz/movie-search-data`), `HF_TOKEN`.
