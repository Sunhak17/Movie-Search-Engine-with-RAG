# Movie Search — Information Retrieval Project

Search 34,886 Wikipedia movie plots by **words**, by a **poster photo**, or **ask a question** (RAG).

```
Wikipedia pages ─► preprocessing ─► inverted index ─► TF-IDF / BM25 ─┐
                                    MiniLM embeddings ───────────────┼─► hybrid (RRF) ─► cross-encoder re-rank ─► top 10 movies
poster URLs ─► CLIP vectors ─► photo search ─────────────────────────┘                                          └─► Qwen (RAG answer)
```

## Folders
| Folder | What |
|---|---|
| `notebooks/` | Step-by-step notebooks `00`–`07` (see below) |
| `text_search/` | Preprocessing, inverted index, TF-IDF, BM25, embeddings, hybrid search, `aliases.json` |
| `image_search/` | Polite Wikipedia access (`polite.py`), CLIP vectors (`build_image_index.py`), photo search |
| `ranking/` | `pipeline.py` — the one `search(query, image=None, k=10)` used by RAG and the website |
| `rag/` | `answer.py` — RAG answers with a Hugging Face LLM |
| `evaluation/` | Test queries, judging rules, relevance judgments, results |
| `web/backend/` | FastAPI app (`main.py`, `routes/`, `schemas.py`) |
| `web/frontend/` | React + TypeScript + Tailwind website |
| `data/`, `indexes/` | Data and indexes — **not in git**, download from the team Google Drive |

## Setup (once per computer)

### 1. Get the code and data
1. Get the code (GitHub or a copy of the `Project` folder).
2. From the team Google Drive, download these files into the **same folders**:

| File | Folder |
|---|---|
| `movies.csv`, `passages.csv`, `movies.jsonl` | `data/processed/` |
| `passage_vectors.npy`, `passage_ids.json` | `indexes/` |
| `image_vectors.npy`, `image_movie_ids.json` | `indexes/` |
| `inverted_index.pkl` *(optional — notebook 03 rebuilds it in ~30 s)* | `indexes/` |

You do **not** need to collect images or build vectors again — that is already done in these files.

### 2. Python environment
Create a virtual environment (`python -m venv .venv`) and select it as the kernel in VS Code / Jupyter.
Then open `notebooks/00_setup.ipynb`:

1. Run the **install cell** — installs all Python packages.
2. **Restart the kernel.**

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

### 3. Website frontend
```
cd web/frontend
npm install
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

## Notebooks
| Notebook | What | Re-run needed? |
|---|---|---|
| `00_setup` | Install packages, check the data | Once per computer |
| `01_preprocessing` | Raw CSV → `movies.csv` (genres filled) + `passages.csv` | No (files shared) |
| `02_collecting_image` | Image URLs from Wikipedia article pages → `movies.jsonl` | No — slow (~1.7 s per movie) |
| `03_text_bm25` | Preprocessing, inverted index, TF-IDF, BM25, field boost, aliases | Optional |
| `04_text_semantic_HF` | MiniLM embeddings, hybrid search (RRF), cross-encoder re-ranker, `search()` | Optional |
| `05_image_clip_HF` | CLIP photo search and posters by words | Optional |
| `06_rag_llm_HF` | RAG answers with Qwen | Optional |
| `07_evaluation` | P@10, R@10, F1@10, MAP, NDCG@10 for every method | Optional |

## Data notes
- **IDs:** movie = `movie_<row>` (0-based row in the raw CSV); passage = `movie_<row>_p<number>`. Do not change them — indexes and evaluation depend on them.
- **Passages:** plots split into 120-word chunks with a 20-word overlap (132,525 passages).
- **Genres:** 6,546 movies had no usable genre; it was predicted from the plot (TF-IDF + logistic regression, top genre correct 62% of the time).
- **Images:** only image **URLs** are stored, never image files. Collected newest movies first, following Wikipedia's robots.txt
  (article pages only, 1 request per second, team contact in the User-Agent — set `CONTACT` in `image_search/polite.py`).
  Posters on the website load directly from Wikimedia, so they need internet.

## Models used (Hugging Face, no fine-tuning)
| Model | Used for | License |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Semantic search | Apache 2.0 |
| [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Re-ranker | Apache 2.0 |
| [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | Photo search | MIT |
| [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | RAG answers | Apache 2.0 |

Dataset: *Wikipedia Movie Plots* (Kaggle), plots from Wikipedia. Posters: Wikimedia.

## Evaluation (40 text queries, 964 judged pairs, judge agreement 99.6%)
| Method | P@10 | R@10 | F1@10 | MAP | NDCG@10 |
|---|---|---|---|---|---|
| TF-IDF | 0.232 | 0.498 | 0.277 | 0.333 | 0.425 |
| BM25 | 0.300 | 0.566 | 0.344 | 0.434 | 0.517 |
| BM25 + aliases + field boost | 0.330 | 0.645 | 0.380 | 0.537 | 0.607 |
| Embeddings (MiniLM) | 0.230 | 0.485 | 0.277 | 0.396 | 0.486 |
| Hybrid (RRF) | 0.315 | 0.630 | 0.372 | 0.570 | 0.639 |
| **Hybrid + re-ranker** | **0.350** | **0.654** | **0.403** | **0.623** | **0.675** |
