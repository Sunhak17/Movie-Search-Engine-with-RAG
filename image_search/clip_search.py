import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = 'openai/clip-vit-base-patch32'
VECTORS_PATH = ROOT / 'indexes' / 'image_vectors.npy'
IDS_PATH = ROOT / 'indexes' / 'image_movie_ids.json'


def open_image(path_or_image):
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return ImageOps.exif_transpose(img).convert('RGB')


def _embeds(out):
    if torch.is_tensor(out):
        return out
    return out.pooler_output


class ClipSearch:
    def __init__(self, model_name=MODEL_NAME, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.vectors = None
        self.movie_ids = None

    @torch.no_grad()
    def encode_images(self, images, batch_size=32):
        out = []
        for i in range(0, len(images), batch_size):
            batch = [open_image(x) for x in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors='pt').to(self.device)
            v = _embeds(self.model.get_image_features(**inputs))
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.vstack(out).astype(np.float32)

    @torch.no_grad()
    def encode_text(self, texts):
        inputs = self.processor(text=list(texts), return_tensors='pt', padding=True, truncation=True).to(self.device)
        v = _embeds(self.model.get_text_features(**inputs))
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype(np.float32)

    def load_index(self):
        self.vectors = np.load(VECTORS_PATH)
        self.movie_ids = json.loads(IDS_PATH.read_text(encoding='utf-8'))

    def _top(self, query_vector, k):
        scores = self.vectors @ query_vector
        rows = np.argsort(-scores)[:k]
        return pd.DataFrame({'rank': range(1, len(rows) + 1),
                             'movie_id': [self.movie_ids[r] for r in rows],
                             'score': scores[rows].round(4)})

    def search_by_photo(self, photo, k=5):
        return self._top(self.encode_images([photo])[0], k)

    def search_by_text(self, text, k=5):
        return self._top(self.encode_text([text])[0], k)
