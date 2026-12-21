# 1. Data collection and crawling

**Code:** [scripts/preprocess_data.py](../scripts/preprocess_data.py), [image_search/preprocessing/polite.py](../image_search/preprocessing/polite.py), [notebooks/01](../notebooks/01_preprocessing.ipynb), [notebooks/03](../notebooks/03_collecting_image.ipynb), [config/data_hub.py](../config/data_hub.py)

## Sources

| Data | Source | License / terms | Size |
|---|---|---|---|
| Movie plots + metadata | *Wikipedia Movie Plots* (Kaggle, `wiki_movie_plots_deduped.csv`) — text scraped from Wikipedia | CC BY-SA (Wikipedia text) | 34,886 rows, 1901–2017 (34,070 movies after removing duplicates) |
| Poster image URLs | Wikipedia article pages (we crawled these ourselves) | Wikimedia file pages; images are not stored | 31,420 URLs found |

Each movie keeps its source: the `wiki_page` column in `movies.csv` is the Wikipedia URL the plot came from.
Posters keep their Wikimedia `image_url` in `movies.jsonl`.

Columns kept from the raw CSV: title, release year, origin (American 17,377 · British 3,670 · Bollywood 2,931 · Tamil 2,599 · …), director, cast, genre, Wikipedia page, plot.

## Responsible crawling

The image crawler ([polite.py](../image_search/preprocessing/polite.py)) only visits Wikipedia **article pages** and follows these rules:

- **robots.txt** is read for each host before any request; blocked URLs are skipped (`blocked_by_robots`).
- **1 request per second**, one at a time.
- On `429` / `503` it waits for `Retry-After` (or 30 s) and retries, up to 3 times.
- **User-Agent** names the project and a contact address, as Wikimedia's policy asks.
- Only the image **URL** is stored, never the image file. The website loads posters from Wikimedia directly.

Crawl result for all 34,886 rows, before duplicates were removed (`image_status` in `movies.jsonl`; 30,698 of the 34,070 movies left have a poster URL):

| Status | Movies |
|---|---|
| ok (poster URL found) | 31,420 |
| no_image (page has no infobox image) | 3,288 |
| http_404 (page gone) | 176 |
| blocked_by_robots | 1 |
| timeout | 1 |

## Cleaning

1. Remove Wikipedia citation marks like `[1]` and collapse whitespace ([cleaner.py](../text_search/preprocessing/cleaner.py)).
2. Give every movie a stable id `movie_<row>` (row in the raw CSV). Do not change ids — indexes and labels depend on them.
3. Map 2,265 raw genre strings to 19 groups (drama, comedy, horror, …). 6,546 movies had no usable genre; we predicted it from the plot with TF-IDF + logistic regression (top genre correct 62% of the time on held-out movies).
4. Split plots into **passages** of 120 words with a 20-word overlap (128,928 passages, id `movie_<row>_p<n>`), so long plots are not one huge document and RAG gets focused context.

## Duplicates

The Kaggle file is already "deduped", but it still had duplicates. We removed every row that repeats a Wikipedia page:

| Check | Before | After |
|---|---|---|
| Movies | 34,886 | 34,070 |
| Passages | 132,525 | 128,928 |
| Same Wikipedia page | 816 | 0 |
| Same title + year | 314 | 47 |
| Same plot text | 1,017 | 202 |

Most were the same film listed under two origins (e.g. *The Dark Knight*, 2008, American and British).

How it works ([preprocess_data.py `drop_duplicate_movies`](../scripts/preprocess_data.py)):
- Keep the first row and merge the origins (`American, British`).
- Keep the old `movie_<row>` ids, so there are gaps but indexes and relevance labels still match.
- [dedupe_movies.py](../scripts/dedupe_movies.py) applied this once to the existing vectors, indexes and labels, without encoding anything again.

The duplicates that remain have different Wikipedia pages, so we did not merge them automatically. They are handled later:
- **Search results:** one result per `title + year` ([ranking_pipeline.py `dedupe`](../ranking/ranking_pipeline.py)).
- **RAG context:** identical passage texts are skipped ([context_retriever.py](../rag/retrieval/context_retriever.py)).
- **Poster crawl/encoding:** the same image URL is encoded only once.

## Where the files live

Data and indexes are not in git. `python -m config.data_hub` downloads them from the Hugging Face dataset repo `tozenz/movie-search-data`.

| File | Content |
|---|---|
| `data/raw/wiki_movie_plots_deduped.csv` | original Kaggle file |
| `data/processed/movies.csv` | one row per movie, cleaned, genres filled |
| `data/processed/passages.csv` | 128,928 passages |
| `data/processed/movies.jsonl` | movies + poster URL + crawl status |
