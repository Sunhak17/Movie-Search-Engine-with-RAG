"""CLIP (openai/clip-vit-base-patch32): images and text -> the same 512-number space, normalized."""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from image_search.preprocessing.image_transform import open_image

MODEL_NAME = 'openai/clip-vit-base-patch32'


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def _embeds(out):
    # Newer transformers return a model output object instead of a tensor
    if torch.is_tensor(out):
        return out
    return out.pooler_output


class ClipModel:
    def __init__(self, model_name=MODEL_NAME, device=None):
        self.device = device or pick_device()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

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
