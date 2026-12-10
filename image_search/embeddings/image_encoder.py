"""Build the poster index: download each poster into memory, encode it with CLIP, save the vectors.

Resumable: progress is saved every SAVE_EVERY posters; a stopped run continues where it stopped.
Run it with scripts/build_image_index.py.
"""
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_hub import IMAGE_FAILED, MOVIES_JSONL
from image_search.preprocessing.image_loader import fetch_image
from image_search.retrieval.image_retriever import IDS_PATH, VECTORS_PATH

FAILED_PATH = IMAGE_FAILED
BATCH = 32
SAVE_EVERY = 256


def atomic_write(path, write_fn):
    """Write to path.tmp, then swap: a stop never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    tmp.replace(path)


def load_progress():
    chunks, ids, failed = [], [], {}
    if VECTORS_PATH.exists() and IDS_PATH.exists():
        vectors = np.load(VECTORS_PATH)
        ids = json.loads(IDS_PATH.read_text(encoding='utf-8'))
        n = min(len(vectors), len(ids))
        chunks, ids = [vectors[:n]], ids[:n]
    if FAILED_PATH.exists():
        failed = json.loads(FAILED_PATH.read_text(encoding='utf-8'))
    return chunks, ids, failed


def save_progress(chunks, ids, failed):
    vectors = np.vstack(chunks) if chunks else np.zeros((0, 512), dtype=np.float32)
    atomic_write(VECTORS_PATH, lambda f: np.save(f, vectors))
    atomic_write(IDS_PATH, lambda f: f.write(json.dumps(ids).encode('utf-8')))
    atomic_write(FAILED_PATH, lambda f: f.write(json.dumps(failed).encode('utf-8')))


def build(limit=None, first_ids=(), clip=None):
    """Encode posters not in the index yet (at most `limit`); `first_ids` go first. Returns a loaded ImageSearch."""
    from image_search.image_pipeline import ImageSearch

    movies = pd.read_json(MOVIES_JSONL, lines=True)[['movie_id', 'image_url']]
    movies = movies[movies['image_url'].notna()]
    chunks, ids, failed = load_progress()

    todo = movies[~movies['movie_id'].isin(set(ids) | set(failed))]
    first = todo['movie_id'].isin(first_ids)
    todo = pd.concat([todo[first], todo[~first]])
    encoded_urls = set(movies.loc[movies['movie_id'].isin(ids), 'image_url'])
    duplicate = todo['image_url'].isin(encoded_urls) | todo['image_url'].duplicated()
    todo = todo[~duplicate]
    if limit:
        todo = todo.head(limit)
    print(f'Already encoded: {len(ids)} | failed before: {len(failed)} | '
          f'skipped duplicate image URLs: {int(duplicate.sum())} | to do now: {len(todo)}')

    clip = clip or ImageSearch()
    batch_ids, batch_imgs = [], []
    unsaved = 0

    def encode_batch():
        if batch_imgs:
            chunks.append(clip.encode_images(batch_imgs))
            ids.extend(batch_ids)
            batch_ids.clear()
            batch_imgs.clear()

    try:
        for row in tqdm(todo.itertuples(), total=len(todo)):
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
                save_progress(chunks, ids, failed)
                unsaved = 0
    finally:
        encode_batch()
        save_progress(chunks, ids, failed)
        print(f'Saved: {len(ids)} vectors, {len(failed)} failed')

    clip.load_index()
    return clip
