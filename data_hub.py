"""Dataset access: every data/index path in one place, and download from the Hugging Face dataset repo.

The repo keeps the same folders as the project (data/processed/..., indexes/text|image|vector/...),
so files land exactly where the code looks for them.

    python data_hub.py            # download any missing files
    python data_hub.py --force    # download all files again
    python data_hub.py upload     # (one person) upload local files to the repo; needs `hf auth login`

Use another repo with the HF_DATA_REPO environment variable.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ID = os.environ.get('HF_DATA_REPO', 'tozenz/movie-search-data')

# --- data/ ---
DATA_DIR = ROOT / 'data'
RAW_CSV = DATA_DIR / 'raw' / 'wiki_movie_plots_deduped.csv'
PROCESSED_DIR = DATA_DIR / 'processed'
MOVIES_CSV = PROCESSED_DIR / 'movies.csv'
PASSAGES_CSV = PROCESSED_DIR / 'passages.csv'
MOVIES_JSONL = PROCESSED_DIR / 'movies.jsonl'                     # movies.csv + image_url
METADATA_DIR = DATA_DIR / 'metadata'
IMAGE_URLS_PROGRESS = METADATA_DIR / 'image_urls_progress.json'   # which Wikipedia pages were checked for a poster
TEST_PHOTOS_DIR = DATA_DIR / 'test_photos'
RAG_CACHE_PATH = DATA_DIR / 'rag_cache.sqlite'

# --- indexes/ ---
INDEX_DIR = ROOT / 'indexes'
INVERTED_INDEX = INDEX_DIR / 'text' / 'inverted_index.pkl'
PASSAGE_VECTORS = INDEX_DIR / 'vector' / 'passage_vectors.npy'
PASSAGE_IDS = INDEX_DIR / 'vector' / 'passage_ids.json'
IMAGE_VECTORS = INDEX_DIR / 'image' / 'image_vectors.npy'
IMAGE_IDS = INDEX_DIR / 'image' / 'image_movie_ids.json'
IMAGE_FAILED = INDEX_DIR / 'image' / 'image_failed.json'
IMAGE_PARTS_DIR = INDEX_DIR / 'image' / 'parts'

# Files kept on the Hugging Face dataset repo
HUB_FILES = [MOVIES_CSV, PASSAGES_CSV, MOVIES_JSONL, PASSAGE_VECTORS, PASSAGE_IDS,
             IMAGE_VECTORS, IMAGE_IDS, INVERTED_INDEX]

# Where files were before the indexes/ subfolders (moved automatically by migrate_layout)
OLD_LOCATIONS = {
    INDEX_DIR / 'inverted_index.pkl': INVERTED_INDEX,
    INDEX_DIR / 'passage_vectors.npy': PASSAGE_VECTORS,
    INDEX_DIR / 'passage_ids.json': PASSAGE_IDS,
    INDEX_DIR / 'image_vectors.npy': IMAGE_VECTORS,
    INDEX_DIR / 'image_movie_ids.json': IMAGE_IDS,
    INDEX_DIR / 'image_failed.json': IMAGE_FAILED,
    INDEX_DIR / 'parts': IMAGE_PARTS_DIR,
    PROCESSED_DIR / 'image_urls_progress.json': IMAGE_URLS_PROGRESS,
}


def rel(path):
    return path.relative_to(ROOT).as_posix()


def migrate_layout():
    """Move files from the old flat indexes/ layout into the new folders (no download needed)."""
    for old, new in OLD_LOCATIONS.items():
        if old.exists() and not new.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            old.replace(new)
            print(f'Moved {rel(old)} -> {rel(new)}')


def ensure_data(force=False):
    """Download the files that are missing locally (all of them with force=True)."""
    from huggingface_hub import snapshot_download

    migrate_layout()
    wanted = [rel(p) for p in HUB_FILES if force or not p.exists()]
    if not wanted:
        return
    print(f'Downloading {len(wanted)} file(s) from https://huggingface.co/datasets/{REPO_ID} ...')
    snapshot_download(REPO_ID, repo_type='dataset', local_dir=ROOT, allow_patterns=wanted)


def upload_data(private=False):
    """Create the dataset repo if needed and upload the local files to it."""
    from huggingface_hub import HfApi

    missing = [rel(p) for p in HUB_FILES if not p.exists()]
    if missing:
        sys.exit(f'Missing local files, nothing uploaded: {missing}')
    api = HfApi()
    api.create_repo(REPO_ID, repo_type='dataset', private=private, exist_ok=True)
    api.upload_folder(repo_id=REPO_ID, repo_type='dataset', folder_path=ROOT,
                      allow_patterns=[rel(p) for p in HUB_FILES], commit_message='Upload data and indexes')
    print(f'Uploaded to https://huggingface.co/datasets/{REPO_ID}')


if __name__ == '__main__':
    if 'upload' in sys.argv:
        upload_data(private='--private' in sys.argv)
    else:
        ensure_data(force='--force' in sys.argv)
