# 4. Evaluation

**Code:** [evaluation/](../evaluation/), [notebooks/07_evaluation.ipynb](../notebooks/07_evaluation.ipynb)

All numbers on this page come from `python -m evaluation.evaluate_ranking` (no models needed). Rerun it and paste the new numbers when runs or labels change.

## Test queries

[test_queries.csv](../evaluation/datasets/test_queries.csv): 50 queries, written before looking at results, in 5 types that match how people search for movies:

| Type | Count | Example | Expected |
|---|---|---|---|
| title | 10 | `the godfather` | The Godfather (1972) and sequels |
| person | 10 | `tom hanks movies` | films starring Tom Hanks |
| scene | 10 | `man stuck on mars grows potatoes` | The Martian (2015) |
| character | 10 | `hannibal lecter` | Silence of the Lambs and other Lecter films |
| photo | 10 | `titanic.jpg` | Titanic (1997) |

## Relevance labels

[relevance.csv](../evaluation/datasets/relevance.csv): **pooling**. Every method's top 10 for each query goes into one pool (964 query–movie pairs).
Two judges labelled each pair 0/1 separately, seeing title, year and plot start. They agreed on **99.6%**; the `relevant` column settles disagreements.
Unjudged movies count as not relevant, so recall is measured **against the pool**, not the full dataset.

## Metrics

[evaluation/metrics/](../evaluation/metrics/), all at cut-off 10:

| Metric | What it tells us |
|---|---|
| P@10 | share of the 10 results that are relevant |
| R@10 | share of all known relevant movies found in the top 10 |
| F1@10 | balance of P@10 and R@10 |
| MAP | average precision at each relevant result — rewards putting relevant results high |
| MRR | 1 / rank of the first relevant result — "is the first good answer near the top?" |
| NDCG@10 | ranking quality with a log discount for lower positions |

MRR and NDCG matter most for us: users look at the first few results.
P@10 is low for scene and title queries because many have only 1–3 relevant movies, so even a perfect ranking cannot reach 1.0.

## Results (40 text queries)

| Method | P@10 | R@10 | F1@10 | MAP | MRR | NDCG@10 |
|---|---|---|---|---|---|---|
| TF-IDF | 0.232 | 0.498 | 0.277 | 0.333 | 0.421 | 0.425 |
| BM25 | 0.300 | 0.566 | 0.344 | 0.434 | 0.530 | 0.517 |
| BM25 + aliases + field boost | 0.330 | 0.645 | 0.380 | 0.537 | 0.615 | 0.607 |
| Embeddings (MiniLM) | 0.230 | 0.485 | 0.277 | 0.396 | 0.596 | 0.486 |
| Hybrid (RRF) | 0.315 | 0.630 | 0.372 | 0.570 | 0.707 | 0.639 |
| **Hybrid + re-ranker** | **0.350** | **0.654** | **0.403** | **0.623** | **0.740** | **0.675** |

### By query type (NDCG@10)

| Method | character | person | scene | title |
|---|---|---|---|---|
| TF-IDF | 0.46 | 0.29 | 0.45 | 0.50 |
| BM25 | 0.80 | 0.35 | 0.44 | 0.47 |
| BM25 + aliases + boost | 0.88 | 0.39 | 0.44 | **0.72** |
| Embeddings | 0.75 | 0.13 | 0.53 | 0.53 |
| Hybrid | 0.91 | 0.28 | 0.61 | **0.74** |
| Hybrid + re-ranker | **0.93** | **0.49** | **0.65** | 0.63 |

What this shows:
- **Character** queries are easy for every method except TF-IDF: names are repeated in the plot.
- **Person** queries are the hardest (best 0.49). Plots name characters, not actors; the cast field is only a boost.
- **Scene** queries need meaning, not exact words: embeddings and the re-ranker help most.
- **Title** queries: aliases + field boost help a lot; the re-ranker *hurts* (0.74 → 0.63) — see below.

## Error analysis

Queries where even the best method scores 0:

| Query | Why it fails | Possible fix |
|---|---|---|
| `christopher nolan film`, `steven spielberg film`, `quentin tarantino`, `james cameron`, `hayao miyazaki animated film` | The `director` column is **not indexed**, and plots almost never name the director. Nolan has 12 movies in the data; none were found. | Index the director field, or add a director boost like the cast boost |
| `frozen` | *Frozen* (2013) is in the data but no method put it in the top 10. Likely: one common word, so many other plots that mention "frozen" compete with it, and the title boost is not strong enough (to confirm in notebook 07). | Exact-title match boost; skip re-ranking when the query is a title |
| `the dark knight` | Two copies (American + British) and many Batman films; the right one is outside the top 10 after re-ranking. | Same as above; dedupe at preprocessing |
| `thief steals secrets by entering people's dreams` | No method put *Inception* in the top 10: the query's words ("thief", "steals", "secrets") are common in other plots, while Inception's plot describes the idea in its own terms (check its passages in notebook 07). | Harder: query expansion, or a larger embedding model |
| `clownfish father searches the ocean for his lost son` | Plot calls them "Marlin" and "Nemo", not "clownfish father". | Same |

Where the re-ranker makes things worse: `toy story` NDCG 0.53 (BM25) → 0.38, `shark attacks swimmers at a beach town` 0.77 → 0.64.
The cross-encoder prefers passages that talk *about* toys or sharks over the actual film's passage.

Where it helps most: `tom hanks movies` 0.00 → 0.95, `titanic` 0.16 → 1.00, `the godfather` 0.00 → 0.61.

> **TODO:** add 1–2 concrete result lists (top 5 with titles) for a failure, for the slides.

## Photo search

> **TODO:** run `python -m evaluation.evaluate_image` (needs the 10 photos in `data/test_photos/`), judge new pairs in `relevance.csv`, paste the `photo` row here.

## RAG

[rag_answers.csv](../evaluation/results/rag_answers.csv): 25 questions — 23 the plots can answer, 2 they cannot (actor names, box office), where the right answer is "I don't know".
Judges mark each answer `correct` (0/1) and `supported` by the shown passages (0/1).

> **TODO:** fill `correct` / `supported`, run `python -m evaluation.evaluate_rag`, paste the summary here.

| Answers judged | Correct | Supported by passages |
|---|---|---|
| _0 / 25_ | | |
