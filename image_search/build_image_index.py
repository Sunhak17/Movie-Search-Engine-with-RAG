import argparse
import io
import json
import re

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from image_search.polite import ROOT, get
from image_search.clip_search import IDS_PATH, VECTORS_PATH, ClipSearch

MOVIES_JSONL = ROOT / 'data' / 'processed' / 'movies.jsonl'
FAILED_PATH = ROOT / 'indexes' / 'image_failed.json'
BATCH = 32
SAVE_EVERY = 256


THUMB_WIDTH = 250


def thumb_url(url, width=THUMB_WIDTH):
    if '/thumb/' in url:
        return re.sub(r'/\d+px-([^/]+)$', rf'/{width}px-\1', url)
    m = re.match(r'(https://upload\.wikimedia\.org/wikipedia/[^/]+)/([0-9a-f]/[0-9a-f]{2})/([^/]+)$', url)
    if not m:
        return None
    base, folder, name = m.groups()
    thumb_name = f'{width}px-{name}' + ('.png' if name.lower().endswith('.svg') else '')
    return f'{base}/thumb/{folder}/{name}/{thumb_name}'


def fetch_image(url):
    small = thumb_url(url)
    r, status = get(small) if small else (None, 'no_thumb')
    if r is None:
        r, status = get(url)
    if r is None:
        return None, status
    try:
        return Image.open(io.BytesIO(r.content)).convert('RGB'), 'ok'
    except Exception as e:
        return None, f'bad_image_{type(e).__name__}'


def _write(path, write_fn):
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
    _write(VECTORS_PATH, lambda f: np.save(f, vectors))
    _write(IDS_PATH, lambda f: f.write(json.dumps(ids).encode('utf-8')))
    _write(FAILED_PATH, lambda f: f.write(json.dumps(failed).encode('utf-8')))


def build(limit=None, first_ids=(), clip=None):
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

    clip = clip or ClipSearch()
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--limit', type=int, help='encode at most N movies in this run')
    build(parser.parse_args().limit)
