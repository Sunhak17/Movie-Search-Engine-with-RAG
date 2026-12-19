# 2. Indexing and classical search

**Code:** [text_search/](../text_search/), [notebooks/03_text_bm25.ipynb](../notebooks/03_text_bm25.ipynb)

## Preprocessing

The same steps run on passages (at index time) and on queries (at search time), in `preprocess()` ([text_normalizer.py](../text_search/preprocessing/text_normalizer.py)):

1. **Tokenize:** lowercase, keep words and numbers ([tokenizer.py](../text_search/preprocessing/tokenizer.py)).
2. **Remove stop words:** NLTK English list, plus single letters (single digits are kept).
3. **Stem:** Porter stemmer, so `sinks` and `sinking` both become `sink`. (Irregular forms like `sank` stay as they are.)

Example: `"A ship hits an iceberg and sinks"` → `['ship', 'hit', 'iceberg', 'sink']`

Why stemming and not lemmatization: it is faster on 132k passages, needs no part-of-speech tags, and plot text is informal enough that the small errors do not matter.

## Inverted index

Built by [index_builder.py](../text_search/indexing/index_builder.py) (`python scripts/build_text_index.py`, ~30 s), saved as `indexes/text/inverted_index.pkl`:

```
postings:    term -> (passage rows, term counts)   # NumPy arrays
doc_len:     number of terms in each passage
passage_ids: row -> passage id
```

Storing rows and counts as NumPy arrays lets TF-IDF and BM25 score all matching passages for a term in one vector operation.

## Boolean queries (AND, OR, NOT)

> **TODO:** not built yet. Plan: parse `AND` / `OR` / `NOT` and parentheses, look up each term's posting rows in the inverted index,
> and combine them with set operations (intersection, union, difference against all rows). Return matches ranked by BM25.
> Add it as method `boolean` in the API and the UI method selector.

## TF-IDF with cosine similarity

[tfidf.py](../text_search/retrieval/tfidf.py)

- Term weight: `(1 + log tf) × log(N / df)`
- Score: cosine similarity between the query vector and the passage vector (dot product divided by both lengths).

## BM25

[bm25.py](../text_search/retrieval/bm25.py), `k1 = 1.5`, `b = 0.75`

```
score = Σ idf(t) × tf × (k1 + 1) / (tf + k1 × (1 − b + b × doc_len / avgdl))
```

## Our additions to BM25

[text_pipeline.py](../text_search/text_pipeline.py)

- **Aliases:** [aliases.json](../text_search/aliases.json) adds other names of a character, e.g. `tony stark` → also `iron man`.
- **Field boost:** a passage's score is multiplied by `1 + 0.5 × (share of query words in the title) + 0.3 × (share in the cast)`. Without it, a movie named *Titanic* can lose to movies that only mention the Titanic.

## How TF-IDF and BM25 rank differently

Results on our 40 test queries (details in [04-evaluation.md](04-evaluation.md)):

| Method | P@10 | MAP | NDCG@10 |
|---|---|---|---|
| TF-IDF (cosine) | 0.232 | 0.333 | 0.425 |
| BM25 | 0.300 | 0.434 | 0.517 |
| BM25 + aliases + field boost | 0.330 | 0.537 | 0.607 |

Main differences:

- **Term frequency saturation.** In TF-IDF, a passage that repeats a word many times keeps gaining score. In BM25 the gain levels off (`k1`). Character queries show this best: `tony stark` NDCG 0.41 (TF-IDF) vs 0.98 (BM25).
  > **TODO:** check the TF-IDF top 10 for `tony stark` in notebook 03 and write down what went wrong there (e.g. passages that repeat one of the two words).
- **Length normalization.** Cosine divides by the passage vector's length. BM25 compares the passage length to the average (`b`). With 120-word passages the lengths are similar, so this matters less here than in full documents.
- **Short single-word queries** (`titanic`, `frozen`): both methods rank any passage mentioning the word, so they do about the same. The field boost helps most here (title P@10 0.15 → 0.20).

> **TODO:** add one side-by-side example (top 5 of each method for the same query) from notebook 03.

## Web graph analysis (PageRank, HITS)

The criterion says "if applicable". It does **not** apply to our data as collected:

- The Kaggle dataset has plot text only — no links between pages.
- Our crawler stores only the poster URL from each article, not the article's links.
- Every movie page is written for one film. Links between them (to actors, directors, studios) would mostly point to pages **outside** the dataset, so a graph over only our 34,886 pages would be very sparse.

> **TODO (optional):** if we decide to do it: during the crawl, also save links from each movie page to other movie pages in
> the dataset, build a directed graph (`networkx`), run PageRank and HITS, and check whether high-PageRank movies are the
> well-known ones (sequels and remakes link to the original). Could be used as a small prior in ranking.
