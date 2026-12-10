"""Encode movie posters with CLIP -> indexes/image/ (resumable; safe to stop with Ctrl+C).

    python scripts/build_image_index.py --limit 200

To share the work between teammates, use scripts/clip_parts.py instead.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_search.embeddings.image_encoder import build  # noqa: E402

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--limit', type=int, help='encode at most N movies in this run')
    build(parser.parse_args().limit)
