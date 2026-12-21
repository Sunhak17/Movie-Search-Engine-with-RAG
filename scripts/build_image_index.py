import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_search.embeddings.image_encoder import build  # noqa: E402

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Encode posters with CLIP (resumable)')
    parser.add_argument('--limit', type=int, help='encode at most N movies in this run')
    build(parser.parse_args().limit)
