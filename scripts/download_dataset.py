"""Download data/processed/ and indexes/ from the Hugging Face dataset repo (only missing files).

    python scripts/download_dataset.py            # missing files only
    python scripts/download_dataset.py --force    # everything again
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_hub import REPO_ID, ensure_data  # noqa: E402

if __name__ == '__main__':
    ensure_data(force='--force' in sys.argv)
    print(f'Data is ready (from https://huggingface.co/datasets/{REPO_ID}).')
