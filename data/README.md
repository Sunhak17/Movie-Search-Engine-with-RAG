# data/

Not in git except this file. Get everything with `python data_hub.py`, which downloads from the Hugging Face dataset
[`tozenz/movie-search-data`](https://huggingface.co/datasets/tozenz/movie-search-data). All paths are defined in `data_hub.py`.

| Folder / file | What | Made by |
|---|---|---|
| `raw/wiki_movie_plots_deduped.csv` | *Wikipedia Movie Plots* (Kaggle), 34,886 movies | download from Kaggle (only needed to re-run preprocessing) |
| `processed/movies.csv` | One row per movie: `movie_id`, title, year, origin, director, cast, wiki_page, plot, genre | `scripts/preprocess_data.py` / notebook 01 |
| `processed/passages.csv` | Plots split into 120-word passages (20-word overlap): `passage_id`, `movie_id`, text | `scripts/preprocess_data.py` / notebook 01 |
| `processed/movies.jsonl` | `movies.csv` + `image_url` (Wikipedia poster URL) and `image_status` | notebook 02, `scripts/clip_parts.py merge` |
| `metadata/image_urls_progress.json` | Which Wikipedia pages were checked for a poster (resume file) | notebook 02 |
| `test_photos/` | Your own poster photos for photo search and evaluation | you |
| `rag_cache.sqlite` | Saved RAG answers (reused for the same or a very similar question) | created automatically |

**IDs:** movie = `movie_<row>` (0-based row in the raw CSV); passage = `movie_<row>_p<number>`.
Do not change them: the indexes and the evaluation depend on them.

**Images:** only image **URLs** are stored, never image files. Posters are downloaded into memory to build the
CLIP index and are shown on the website straight from Wikimedia.
