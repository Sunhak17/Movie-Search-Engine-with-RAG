"""Finish the CLIP image index by splitting the remaining posters between teammates.

Every teammate needs, in the same folders (python data_hub.py + the team Google Drive):
    data/processed/movies.csv
    data/metadata/image_urls_progress.json       (all 34,886 movies checked)
    indexes/image/image_vectors.npy, image_movie_ids.json, image_failed.json   (what is already encoded)

1. Each teammate runs ONE part (same --parts number for everyone), from the Project folder:
       python -m scripts.clip_parts run --part 1 --parts 3
       python -m scripts.clip_parts run --part 2 --parts 3
       python -m scripts.clip_parts run --part 3 --parts 3
   Safe to stop (Ctrl+C) and run the same command again: it continues where it stopped.
   Output: indexes/image/parts/part_K_of_N.npy + _ids.json + _failed.json -> upload these 3 files to the Drive.

2. One person puts every part file in indexes/image/parts/ and runs:
       python -m scripts.clip_parts merge --parts 3
   This adds the parts to indexes/image/image_vectors.npy / image_movie_ids.json / image_failed.json
   and rewrites data/processed/movies.jsonl with all image URLs. Then upload them: python data_hub.py upload

Check what is left without downloading anything:
       python -m scripts.clip_parts status --parts 3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from data_hub import IMAGE_PARTS_DIR, IMAGE_URLS_PROGRESS, MOVIES_CSV, MOVIES_JSONL  # noqa: E402
from image_search.embeddings.image_encoder import FAILED_PATH, atomic_write as _write  # noqa: E402
from image_search.image_pipeline import ImageSearch  # noqa: E402
from image_search.preprocessing.image_loader import fetch_image  # noqa: E402
from image_search.retrieval.image_retriever import IDS_PATH, VECTORS_PATH  # noqa: E402

PROGRESS = IMAGE_URLS_PROGRESS
PARTS_DIR = IMAGE_PARTS_DIR
BATCH = 32
SAVE_EVERY = 256


def read_json(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def movies_with_urls():
    """movies.csv + image_url from the progress file, newest first (same order as notebook 02)."""
    movies = pd.read_csv(MOVIES_CSV)
    done = read_json(PROGRESS, None)
    if done is None:
        raise SystemExit(f'Missing {PROGRESS} - download it from the team Drive.')
    movies['image_url'] = movies['movie_id'].map(lambda m: done.get(m, {}).get('image_url'))
    movies['image_status'] = movies['movie_id'].map(lambda m: done.get(m, {}).get('status', 'not_checked'))
    return movies


def remaining(movies):
    """Movies whose poster URL is not encoded yet; one movie per URL. Same result on every laptop."""
    ids = read_json(IDS_PATH, [])
    failed = read_json(FAILED_PATH, {})
    pool = movies[movies['image_url'].notna()].sort_values('year', ascending=False, kind='stable')
    encoded_urls = set(pool.loc[pool['movie_id'].isin(ids), 'image_url'])
    todo = pool[~pool['movie_id'].isin(set(ids) | set(failed))]
    todo = todo[~todo['image_url'].isin(encoded_urls)]
    return todo.drop_duplicates('image_url')[['movie_id', 'image_url']].reset_index(drop=True)


def part_paths(part, parts):
    base = PARTS_DIR / f'part_{part}_of_{parts}'
    return base.with_suffix('.npy'), base.with_name(base.name + '_ids.json'), base.with_name(base.name + '_failed.json')


def my_part(todo, part, parts):
    return todo[todo.index % parts == part - 1]           # round-robin: every part gets new and old movies


def save_part(paths, chunks, ids, failed):
    vec_path, ids_path, failed_path = paths
    vectors = np.vstack(chunks) if chunks else np.zeros((0, 512), dtype=np.float32)
    _write(vec_path, lambda f: np.save(f, vectors))
    _write(ids_path, lambda f: f.write(json.dumps(ids).encode('utf-8')))
    _write(failed_path, lambda f: f.write(json.dumps(failed).encode('utf-8')))


def run(part, parts):
    if not 1 <= part <= parts:
        raise SystemExit('--part must be between 1 and --parts')
    paths = part_paths(part, parts)
    chunks, ids, failed = [], [], {}
    if paths[0].exists():                                  # resume
        chunks = [np.load(paths[0])]
        ids = read_json(paths[1], [])
        failed = read_json(paths[2], {})

    mine = my_part(remaining(movies_with_urls()), part, parts)
    todo = mine[~mine['movie_id'].isin(set(ids) | set(failed))]
    print(f'Part {part} of {parts}: {len(mine)} posters | done before: {len(mine) - len(todo)} | '
          f'to do now: {len(todo)} (~{len(todo) * 1.3 / 3600:.1f} h)')
    if todo.empty:
        print(f'Nothing left. Upload {", ".join(p.name for p in paths)} from indexes/image/parts/ to the Drive.')
        return

    clip = ImageSearch()
    batch_ids, batch_imgs = [], []
    unsaved = 0

    def encode_batch():
        if batch_imgs:
            chunks.append(clip.encode_images(batch_imgs))
            ids.extend(batch_ids)
            batch_ids.clear()
            batch_imgs.clear()

    try:
        for row in tqdm(todo.itertuples(), total=len(todo), unit='poster'):
            img, status = fetch_image(row.image_url)
            if img is None:
                failed[row.movie_id] = status
                continue
            batch_ids.append(row.movie_id)
            batch_imgs.append(img)
            if len(batch_imgs) >= BATCH:
                encode_batch()
                unsaved += BATCH
            if unsaved >= SAVE_EVERY:
                save_part(paths, chunks, ids, failed)
                unsaved = 0
    finally:                                               # also runs on Ctrl+C
        encode_batch()
        save_part(paths, chunks, ids, failed)
        print(f'Saved part {part}: {len(ids)} vectors, {len(failed)} failed -> {paths[0].parent}')


def status(parts):
    todo = remaining(movies_with_urls())
    print(f'Posters not in the main index yet: {len(todo)}')
    for part in range(1, parts + 1):
        mine = my_part(todo, part, parts)
        paths = part_paths(part, parts)
        n_done = len(read_json(paths[1], [])) + len(read_json(paths[2], {}))
        print(f'  part {part}: {n_done}/{len(mine)} done' + ('' if paths[0].exists() else ' (no file here)'))


def merge(parts):
    all_paths = [part_paths(k, parts) for k in range(1, parts + 1)]
    missing = [p.name for paths in all_paths for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f'Missing in {PARTS_DIR}: {", ".join(missing)}')

    vectors = np.load(VECTORS_PATH)
    ids = read_json(IDS_PATH, [])
    failed = read_json(FAILED_PATH, {})
    seen = set(ids)
    chunks = [vectors[:len(ids)]]
    for vec_path, ids_path, failed_path in all_paths:
        part_vecs, part_ids = np.load(vec_path), read_json(ids_path, [])
        keep = [i for i, m in enumerate(part_ids) if m not in seen]
        chunks.append(part_vecs[keep])
        ids.extend(part_ids[i] for i in keep)
        seen.update(part_ids)
        failed.update(read_json(failed_path, {}))
        print(f'{vec_path.name}: +{len(keep)} vectors')

    for m in seen:
        failed.pop(m, None)                                # encoded in some part -> not failed
    merged = np.vstack(chunks).astype(np.float32)
    _write(VECTORS_PATH, lambda f: np.save(f, merged))
    _write(IDS_PATH, lambda f: f.write(json.dumps(ids).encode('utf-8')))
    _write(FAILED_PATH, lambda f: f.write(json.dumps(failed).encode('utf-8')))

    movies = movies_with_urls()
    movies.to_json(MOVIES_JSONL, orient='records', lines=True, force_ascii=False)
    print(f'Index now: {len(ids)} vectors, {len(failed)} failed | movies.jsonl: '
          f'{movies["image_url"].notna().sum()} movies with an image URL')
    print('Upload the new index: python data_hub.py upload')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run', 'merge', 'status'])
    parser.add_argument('--parts', type=int, required=True, help='how many teammates share the work (same for everyone)')
    parser.add_argument('--part', type=int, help='your part number, 1..parts (for run)')
    args = parser.parse_args()
    if args.command == 'run':
        if args.part is None:
            parser.error('run needs --part')
        run(args.part, args.parts)
    elif args.command == 'merge':
        merge(args.parts)
    else:
        status(args.parts)
