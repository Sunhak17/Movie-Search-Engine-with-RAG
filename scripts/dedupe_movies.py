"""Remove duplicate movies (same Wikipedia page) from the current data, indexes and evaluation files."""
# Run once from the Project folder:  python scripts/dedupe_movies.py
# Nothing is re-encoded: passage ids stay the same, so the vectors of removed movies are only deleted.
# A copy of every file it changes goes to data/backup_before_dedupe/ first.
# Safe to run again if it stops halfway: movies.csv (where the duplicates are found) is written last,
# and every other step gives the same result when it runs twice.
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from config.data_hub import (DATA_DIR, IMAGE_FAILED, IMAGE_IDS, IMAGE_VECTORS, MOVIES_CSV, MOVIES_JSONL,  # noqa: E402
                             PASSAGE_IDS, PASSAGE_VECTORS, PASSAGES_CSV, ROOT)
from evaluation.evaluate_ranking import final_labels  # noqa: E402
from rag.vectorstore.index_manager import load_vectors, save_vectors  # noqa: E402
from scripts.preprocess_data import drop_duplicate_movies  # noqa: E402
from text_search.indexing import INDEX_PATH, build_index, save_index  # noqa: E402

BACKUP_DIR = DATA_DIR / 'backup_before_dedupe'
RELEVANCE_CSV = ROOT / 'evaluation' / 'datasets' / 'relevance.csv'
RUNS_CSV = ROOT / 'evaluation' / 'results' / 'runs.csv'
FILES = [MOVIES_CSV, MOVIES_JSONL, PASSAGES_CSV, PASSAGE_VECTORS, PASSAGE_IDS, IMAGE_VECTORS, IMAGE_IDS,
         IMAGE_FAILED, INDEX_PATH, RELEVANCE_CSV, RUNS_CSV]

def backup():
    """Copy every file this script changes to BACKUP_DIR (an older backup is never overwritten)."""
    for path in FILES:
        target = BACKUP_DIR / path.relative_to(ROOT)
        if path.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

def dedupe_jsonl(movies, mapping):
    """movies.jsonl: drop removed movies, use the merged origin, keep a poster the kept copy lacks."""
    j = pd.read_json(MOVIES_JSONL, lines=True)
    image = j.set_index('movie_id')[['image_url', 'image_status']]
    for old, new in mapping.items():
        if old not in image.index:  # already removed by an earlier run
            continue
        if pd.isna(image.at[new, 'image_url']) and pd.notna(image.at[old, 'image_url']):
            image.loc[new] = image.loc[old]
    j = j[~j['movie_id'].isin(mapping)].copy()
    j[['image_url', 'image_status']] = image.loc[j['movie_id']].to_numpy()
    j['origin'] = j['movie_id'].map(movies.set_index('movie_id')['origin'])
    j.to_json(MOVIES_JSONL, orient='records', lines=True, force_ascii=False)
    return len(j)

def dedupe_passage_vectors(passages):
    """Keep only the vectors of passages that are still in passages.csv (same order)."""
    vectors, ids = load_vectors(PASSAGE_VECTORS, PASSAGE_IDS)
    keep = set(passages['passage_id'])
    rows = [i for i, pid in enumerate(ids) if pid in keep]
    new_ids = [ids[i] for i in rows]
    if new_ids != passages['passage_id'].tolist():
        raise SystemExit('passage_vectors.npy and passages.csv were not in the same order - nothing more was changed.')
    save_vectors(vectors[rows], new_ids, PASSAGE_VECTORS, PASSAGE_IDS)
    return len(ids), len(new_ids)

def dedupe_image_vectors(mapping):
    """A removed movie's poster vector is deleted, or moved to the kept movie if that one has none."""
    if not IMAGE_IDS.exists():
        return None
    vectors, ids = load_vectors(IMAGE_VECTORS, IMAGE_IDS)
    have = set(ids)
    rows, new_ids = [], []
    for i, movie_id in enumerate(ids):
        if movie_id in mapping:
            movie_id = mapping[movie_id]
            if movie_id in have:  # the kept movie already has a poster vector
                continue
            have.add(movie_id)
        rows.append(i)
        new_ids.append(movie_id)
    save_vectors(vectors[rows], new_ids, IMAGE_VECTORS, IMAGE_IDS)
    if IMAGE_FAILED.exists():
        failed = json.loads(IMAGE_FAILED.read_text(encoding='utf-8'))
        failed = {m: why for m, why in failed.items() if m not in mapping}
        IMAGE_FAILED.write_text(json.dumps(failed), encoding='utf-8')
    return len(ids), len(new_ids)

def remap_relevance(movies, mapping):
    """Labels of a removed copy now belong to the kept movie; one row per (query, movie)."""
    rel = pd.read_csv(RELEVANCE_CSV, dtype=str).fillna('')
    before = len(rel)
    moved = rel['movie_id'].isin(mapping)
    rel['movie_id'] = rel['movie_id'].replace(mapping)
    info = movies.set_index('movie_id')
    rel.loc[moved, 'title'] = rel.loc[moved, 'movie_id'].map(info['title'])
    rel.loc[moved, 'year'] = rel.loc[moved, 'movie_id'].map(info['year']).astype(str)
    rel.loc[moved, 'plot_start'] = rel.loc[moved, 'movie_id'].map(info['plot'].str[:300])
    # if both copies were judged, keep the row labelled relevant (same film, so labels should agree anyway)
    final = final_labels(rel)['final']  # 'relevant', or judge1 when both judges agree
    rel['_order'] = (final != '1').astype(int)
    labelled = rel.assign(final=final)[final != '']
    conflicts = labelled.groupby(['query_id', 'movie_id'])['final'].nunique().gt(1).sum()
    rel = rel.sort_values(['query_id', 'movie_id', '_order']).drop_duplicates(['query_id', 'movie_id'])
    rel = rel.drop(columns='_order').sort_values(['query_id', 'title'])
    rel.to_csv(RELEVANCE_CSV, index=False)
    return before, len(rel), int(moved.sum()), int(conflicts)

def remap_runs(mapping):
    """Saved rankings: removed copy -> kept movie, keep its best rank, renumber 1, 2, 3, ..."""
    runs = pd.read_csv(RUNS_CSV)
    moved = int(runs['movie_id'].isin(mapping).sum())
    runs['movie_id'] = runs['movie_id'].replace(mapping)
    runs = runs.sort_values(['query_id', 'method', 'rank']).drop_duplicates(['query_id', 'method', 'movie_id'])
    runs['rank'] = runs.groupby(['query_id', 'method']).cumcount() + 1
    runs.to_csv(RUNS_CSV, index=False)
    return moved

def main():
    movies_before = pd.read_csv(MOVIES_CSV)
    movies, mapping = drop_duplicate_movies(movies_before)
    if not mapping:
        print('No duplicate movies - nothing to do.')
        return
    backup()
    print(f'Backup of the old files: {BACKUP_DIR}')

    passages = pd.read_csv(PASSAGES_CSV)
    passages_before = len(passages)
    passages = passages[~passages['movie_id'].isin(mapping)].reset_index(drop=True)
    passages.to_csv(PASSAGES_CSV, index=False)
    print(f'passages.csv    {passages_before:>7} -> {len(passages)}')
    print(f'movies.jsonl    {len(movies_before):>7} -> {dedupe_jsonl(movies, mapping)}')

    old, new = dedupe_passage_vectors(passages)
    print(f'passage vectors {old:>7} -> {new}')
    image = dedupe_image_vectors(mapping)
    if image:
        print(f'poster vectors  {image[0]:>7} -> {image[1]}')

    print('Rebuilding the inverted index (~30 s)...')
    save_index(build_index(passages))

    before, after, moved, conflicts = remap_relevance(movies, mapping)
    print(f'relevance.csv   {before:>7} -> {after} rows ({moved} labels moved to the kept movie, {conflicts} disagreed)')
    print(f'runs.csv        {remap_runs(mapping)} entries moved to the kept movie')

    movies.to_csv(MOVIES_CSV, index=False)  # last: see the note at the top
    print(f'movies.csv      {len(movies_before):>7} -> {len(movies)}')
    print('Done. Upload the new data: python -m config.data_hub upload')

if __name__ == '__main__':
    main()
