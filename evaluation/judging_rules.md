# Judging rules

How to label the results in [relevance.csv](datasets/relevance.csv). One row = one movie found for one query.

## Labels

- `1` = relevant: the movie matches the `expected` column of the query.
- `0` = not relevant: everything else, even if the movie is similar or contains the same words.

| Query type | Relevant when | Not relevant |
|---|---|---|
| title | it is the movie, or another film in the expected series | a different film with a similar title |
| person | the person acts in it, or directed it if the query expects a director | a character has the same name |
| scene | it is the movie the scene describes | another film with a similar scene |
| character | the character is in the film | another character with the same name |
| photo | it is the movie in the photo | a poster that only looks similar |

## Steps

1. Open `relevance.csv`. Read `query`, `expected`, `title`, `year` and `plot_start`. If you are not sure, check the movie's Wikipedia page.
2. Judge A fills `judge1` and judge B fills `judge2`, without looking at each other's column.
3. Where the two differ, discuss it and write the final label in `relevant`.
4. Do not look at which method found the movie. Judge only the movie.
5. Save as CSV, then run `python -m evaluation.evaluate_ranking`.

The final label is `relevant` if it is filled, otherwise the label both judges agree on. A row with no final label counts as not relevant.
Some rows have only `relevant` filled: see "Relevance labels" in [docs/04](../docs/04-evaluation.md) for how those were made.

## RAG answers

In [rag_answers.csv](results/rag_answers.csv):

- `correct` = 1 if the answer is right and answers the question. One clearly wrong fact makes it 0.
- `supported` = 1 only if everything in the answer is in the passages or the movie facts given to the model (title, year, director, cast, genre).
- "I don't know" is correct only when our data does not have the answer.
