"""RAG evaluation: answer the test questions, then judges fill 'correct' and 'supported' (0/1) by hand.

    python -m evaluation.evaluate_rag --generate   # answer the questions not in results/rag_answers.csv yet
    python -m evaluation.evaluate_rag              # summary of the judged answers
"""
import sys

import pandas as pd
from tqdm import tqdm

from data_hub import ROOT

ANSWERS_CSV = ROOT / 'evaluation' / 'results' / 'rag_answers.csv'

QUESTIONS = [
    'Who is Tony Stark?', 'What happens in Inception?', 'How does the ship sink in Titanic?',
    'Who is Katniss Everdeen?', 'What does Mark Watney do to survive on Mars?',
    'Why do the dinosaurs escape in Jurassic Park?', 'What happens to Woody when Buzz Lightyear arrives?',
    'Who is Hannibal Lecter?', 'Who is Bruce Wayne?', 'What is The Matrix about?',
    'What happens in Finding Nemo?', 'Who is Jack Sparrow?', 'What is Interstellar about?',
    'What does Elsa do in Frozen?', 'Who is Forrest Gump?', 'What happens in Jaws?',
    'Who is Peter Parker?', 'What is The Godfather about?', 'Who is Indiana Jones?',
    'What happens in Avatar?', 'Who is Rocky Balboa?', 'What happens in Mad Max: Fury Road?',
    'What is Zootopia about?',
    'What is the name of the actor who played Tony Stark?',   # should be I don't know
    'How much money did Avatar make?',                        # should be I don't know
]


def load_answers():
    return pd.read_csv(ANSWERS_CSV, dtype=str).fillna('') if ANSWERS_CSV.exists() else pd.DataFrame(columns=['question'])


def generate(questions=QUESTIONS):
    from rag.rag_pipeline import RAG
    from ranking.ranking_pipeline import SearchEngine

    old = load_answers()
    todo = [q for q in questions if q not in set(old['question'])]
    if not todo:
        print('Every question already has an answer.')
        return
    rag = RAG(SearchEngine())
    rows = []
    for q in tqdm(todo):
        r = rag.answer(q)
        rows.append({'question': q, 'answer': r['answer'],
                     'sources': '; '.join(f"{s['title']} ({s['year']})" for s in r['sources']),
                     'passages': '\n\n'.join(f'[{p.rank}] {p.title}: {p.text}' for p in r['passages'].itertuples()),
                     'correct': '', 'supported': ''})
    ANSWERS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ANSWERS_CSV, index=False)
    print(f'{len(rows)} new answers -> {ANSWERS_CSV} (fill correct/supported with 0 or 1)')


def summary():
    answers = load_answers()
    judged = answers[(answers['correct'] != '') & (answers['supported'] != '')]
    if judged.empty:
        print('No judged answers yet.')
        return
    print(f"{len(judged)} answers judged | correct: {judged['correct'].astype(int).mean():.0%} | "
          f"supported by passages: {judged['supported'].astype(int).mean():.0%}")


if __name__ == '__main__':
    if '--generate' in sys.argv:
        generate()
    summary()
