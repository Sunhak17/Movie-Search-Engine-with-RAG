# 4. Evaluation

**Code:** [evaluation/](../evaluation/), [notebooks/08_evaluation.ipynb](../notebooks/08_evaluation.ipynb)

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

[relevance.csv](../evaluation/datasets/relevance.csv): **pooling**. Every method's top 10 for each query goes into one pool (1,060 query–movie pairs).

- **941 pairs:** two judges labelled each pair 0/1 separately, seeing title, year and plot start. They agreed on **99.6%**; the `relevant` column settles disagreements.
- **119 pairs** added later (100 photo results, 19 text results after removing duplicate movies): one label each, proposed by an AI assistant from the `expected` column and confirmed by a team member. They are not part of the 99.6%.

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
| TF-IDF | 0.227 | 0.499 | 0.272 | 0.330 | 0.423 | 0.423 |
| BM25 | 0.300 | 0.592 | 0.348 | 0.441 | 0.535 | 0.528 |
| BM25 + aliases + field boost | 0.325 | 0.665 | 0.379 | 0.543 | 0.622 | 0.614 |
| Embeddings (MiniLM) | 0.220 | 0.497 | 0.268 | 0.398 | 0.596 | 0.487 |
| Hybrid (RRF) | 0.305 | 0.645 | 0.365 | 0.570 | 0.707 | 0.640 |
| **Hybrid + re-ranker** | **0.342** | **0.673** | **0.400** | **0.636** | **0.740** | **0.685** |

### By query type (NDCG@10)

| Method | character | person | scene | title |
|---|---|---|---|---|
| TF-IDF | 0.46 | 0.29 | 0.44 | 0.52 |
| BM25 | 0.80 | 0.35 | 0.46 | 0.49 |
| BM25 + aliases + boost | 0.88 | 0.39 | 0.46 | 0.73 |
| Embeddings | 0.75 | 0.13 | 0.53 | 0.54 |
| Hybrid | 0.91 | 0.29 | 0.61 | **0.75** |
| Hybrid + re-ranker | **0.94** | **0.49** | **0.68** | 0.63 |

What this shows:
- **Character** queries are easy for every method except TF-IDF: names are repeated in the plot.
- **Person** queries are the hardest (best 0.49). Plots name characters, not actors; the cast field is only a boost.
- **Scene** queries need meaning, not exact words: embeddings and the re-ranker help most.
- **Title** queries: aliases + field boost help a lot; the re-ranker *hurts* (0.75 → 0.63) — see below.

## Error analysis

Queries where the best method overall (hybrid + re-ranker) scores 0:

| Query | Why it fails | Possible fix |
|---|---|---|
| `christopher nolan film`, `steven spielberg film`, `quentin tarantino`, `james cameron`, `hayao miyazaki animated film` | The `director` column is **not indexed**, and plots almost never name the director. Nolan has 9 movies in the data; none were found. | Index the director field, or add a director boost like the cast boost |
| `frozen` | *Frozen* (2013) is in the data but no method put it in the top 10. Likely: one common word, so many other plots that mention "frozen" compete with it, and the title boost is not strong enough (to confirm in notebook 08). | Exact-title match boost; skip re-ranking when the query is a title |
| `the dark knight` | BM25 + boost finds it at rank 8, but the re-ranker reads "dark knight" as medieval knights (see the list below). | Same as above |
| `thief steals secrets by entering people's dreams` | No method put *Inception* in the top 10: the query's words ("thief", "steals", "secrets") are common in other plots, while Inception's plot describes the idea in its own terms (check its passages in notebook 08). | Harder: query expansion, or a larger embedding model |
| `clownfish father searches the ocean for his lost son` | Embeddings rank *Finding Nemo* 1st, but hybrid drops it to 5th and the re-ranker removes it from the top 10; *Finding Dory* comes first. | Give the first-stage rank some weight in the final score |

Where the re-ranker makes things worse (hybrid → re-ranked NDCG): `toy story` 0.95 → 0.38, `shark attacks swimmers at a beach town` 0.76 → 0.64.
The cross-encoder prefers passages that talk *about* toys or sharks over the actual film's passage.

Where it helps most: `tom hanks movies` 0.00 → 0.95, `man stuck on mars grows potatoes` 0.43 → 1.00, `leonardo dicaprio` 0.53 → 1.00.

### Two failures in detail

Top 5 results. Bold = judged relevant.

`the dark knight` (expected: *The Dark Knight*, 2008)

| Rank | BM25 + aliases + boost | Hybrid + re-ranker |
|---|---|---|
| 1 | The Dark Knight Rises (2012) | The Warriors Gate (2016) |
| 2 | Batman (1966) | Sword of the Valiant (1984) |
| 3 | Justice League: The Flashpoint Paradox (2013) | Dragon Nest: Warriors' Dawn (2014) |
| 4 | Batman Forever (1995) | Gawain and the Green Knight (1973) |
| 5 | Batman (1989) | The Black Arrow (1948) |

BM25 with the boost finds Batman films, and the right one is at rank 8. The re-ranker takes the words literally and prefers films about knights.

`toy story` (expected: the *Toy Story* films)

| Rank | BM25 + aliases + boost | Hybrid + re-ranker |
|---|---|---|
| 1 | **Toy Story 3 (2010)** | The Last Mimzy (2007) |
| 2 | **Toy Story 2 (1999)** | Babes in Toyland (1934) |
| 3 | **Toy Story (1995)** | **Toy Story (1995)** |
| 4 | Toys (1992) | Clownhouse (1988) |
| 5 | Silent Night, Deadly Night 5: The Toy Maker (1992) | Tin Toy (1988) |

The re-ranker reads only the passage text, not the title, so it cannot see that the title matches exactly.

## Photo search

10 photos, one expected movie each:

| P@10 | R@10 | F1@10 | MAP | MRR | NDCG@10 |
|---|---|---|---|---|---|
| 0.070 | 0.700 | 0.127 | 0.583 | 0.583 | 0.613 |

With one relevant movie per photo, P@10 cannot be higher than 0.10, so read MRR and R@10 here.

| Rank of the expected movie | Photos |
|---|---|
| 1 | Inception, Frozen, Interstellar, Inside Out, The Hunger Games |
| 2 | The Martian |
| 3 | Zootopia |
| not in the top 10 | Titanic, Iron Man, Mad Max: Fury Road |

The misses are close in looks: Titanic returns the 1996 version first, and Iron Man returns *Iron Man 3* at rank 4 among other superhero films.
Ten photos is a small test, so one photo changes R@10 by 0.10.

## RAG

[rag_answers.csv](../evaluation/results/rag_answers.csv): 25 questions: 23 about plots and characters, one about an actor (answered from the cast list the model receives), and one we have no data for (box office), where the right answer is "I don't know".
Each answer is marked `correct` (0/1) and `supported` (0/1): everything it says is in the passages or movie facts given to the model.
The labels were made by an AI assistant, one label per answer, so treat them as a guide and not as human judgments.

| Answers judged | Correct | Supported by passages |
|---|---|---|
| 25 / 25 | 64% (16) | 40% (10) |

Why 9 answers are wrong:

| Cause | Count | Example |
|---|---|---|
| Search did not return the right movie | 5 | *Interstellar*, *Avatar*, *Finding Nemo*, *Jaws* and *Mad Max: Fury Road* were not among the sources, so the model describes another film (for *Jaws* it tells the story of *Moonraker*) |
| Right movie found, wrong details | 4 | Jack Sparrow is called a blacksmith (that is Will Turner); the *Matrix* answer mixes in the ending of *The Matrix Reloaded* |

Six more answers are correct but add things that are not in the passages, e.g. that Peter Parker comes from Marvel comics.
The model often answers instead of saying "I don't know" when the right movie is missing.
