# 2. Indexing and classical search

**Code:** [text_search/](../text_search/), [notebooks/04_text_bm25.ipynb](../notebooks/04_text_bm25.ipynb)

## Preprocessing

The same steps run on passages (at index time) and on queries (at search time), in `preprocess()` ([text_normalizer.py](../text_search/preprocessing/text_normalizer.py)):

1. **Tokenize:** lowercase, keep words and numbers ([tokenizer.py](../text_search/preprocessing/tokenizer.py)).
2. **Remove stop words:** NLTK English list, plus single letters (single digits are kept).
3. **Stem:** Porter stemmer, so `sinks` and `sinking` both become `sink`. (Irregular forms like `sank` stay as they are.)

Example: `"A ship hits an iceberg and sinks"` → `['ship', 'hit', 'iceberg', 'sink']`

Why stemming and not lemmatization: it is faster on 129k passages, needs no part-of-speech tags, and plot text is informal enough that the small errors do not matter.

## Inverted index

Built by [index_builder.py](../text_search/indexing/index_builder.py) (`python scripts/build_text_index.py`, ~30 s), saved as `indexes/text/inverted_index.pkl`:

```
postings:    term -> (passage rows, term counts)   # NumPy arrays
doc_len:     number of terms in each passage
passage_ids: row -> passage id
```

Storing rows and counts as NumPy arrays lets TF-IDF and BM25 score all matching passages for a term in one vector operation.

## Boolean queries (AND, OR, NOT)

[boolean.py](../text_search/retrieval/boolean.py), method `boolean` in the API and the website's Ranking menu.

1. **Parse** the query into a tree. Operators must be in capitals, because lowercase "and", "or", "not" are stop words.
   `NOT` binds tightest, then `AND`, then `OR`; parentheses change the order. Two words with no operator between them mean `AND`.
2. **Look up** each word in the inverted index, after the same preprocessing as the passages.
3. **Combine** the lists of passages: `AND` = intersection, `OR` = union, `NOT` = all passages except these.
4. **Rank** the matches with BM25 on the words that are not under a `NOT`. Boolean logic alone gives no order.

| Query | Matching passages |
|---|---|
| `titanic AND iceberg NOT cameron` | 5 |
| `(batman OR superman) AND joker` | 24 |
| `shark NOT jaws` | 424 |

Each takes a few milliseconds. A mistake such as `titanic AND` returns a clear error message.

Limits: matching is per **passage**, not per movie, so `shark NOT jaws` can still return *Jaws 3-D* through a passage that
does not contain "jaws". There is no phrase search, because the index does not store word positions.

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
| TF-IDF (cosine) | 0.227 | 0.330 | 0.423 |
| BM25 | 0.300 | 0.441 | 0.528 |
| BM25 + aliases + field boost | 0.325 | 0.543 | 0.614 |

Main differences:

- **Rare words.** TF-IDF uses `log(N / df)` in both the query and the passage weight, so a rare word counts twice. BM25 uses it once.
- **Repeated words.** Both dampen repetition, but TF-IDF's `1 + log tf` keeps growing slowly, while BM25 has a ceiling (`k1`).
- **Length normalization.** Cosine divides by the length of the passage *vector*, so a passage full of rare names is pushed down.
  BM25 only compares the number of words with the average (`b`).
- **Single-word queries:** both methods rank by the same word, so they give similar results. The field boost helps most here.

### Example: `tony stark`

| Rank | TF-IDF | BM25 |
|---|---|---|
| 1 | The Tall Men (1955) | **Iron Man (2008)** |
| 2 | All the King's Men (1949) | **Iron Man 2 (2010)** |
| 3 | All the King's Men (2006) | **Iron Man 3 (2013)** |
| 4 | **Iron Man (2008)** | **Avengers: Age of Ultron (2015)** |
| 5 | **Iron Man 2 (2010)** | **Spider-Man: Homecoming (2017)** |

Bold = judged relevant. Both columns are without aliases or field boost.

TF-IDF's first three results contain "stark" but never "tony": they are about other characters named Stark. Two things cause this:

- "stark" is in 159 passages and "tony" in 1,401. Because TF-IDF counts rarity twice, "stark" outweighs "tony" by about 2.2 to 1
  (1.5 to 1 in BM25), so matching both words earns little extra.
- The best *The Tall Men* and *Iron Man* passages both contain "stark" 5 times, and *Iron Man* also has "tony" twice. But *Iron Man*'s passage
  has a longer vector (48 against 36), so cosine puts it lower.

### Example: `titanic`, where both fail

The Porter stemmer turns "titanic" into "titan", so the index cannot tell the ship from a titan.
TF-IDF ranks *I Kill Giants* first and BM25 ranks *Attack on Titan* first. Embeddings do not use the stemmer and avoid this.

## Web graph analysis (PageRank, HITS)

The criterion says "if applicable". We did not do this, because our data has no links between pages:

- The Kaggle dataset has only plot text and movie details.
- Our crawler saved only the poster URL from each article, not the article's links.

Building the graph would mean crawling all 34,070 article pages again. At about 1.7 s per page with polite crawling, that is roughly 16 hours.
We also rank plots by how well they match a query, and a page's popularity does not tell us that.
