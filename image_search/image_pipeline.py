"""Image search pipeline: a photo or a description -> CLIP vector -> most similar posters."""
from image_search.embeddings.clip_model import MODEL_NAME, ClipModel
from image_search.retrieval.image_retriever import ImageRetriever


class ImageSearch:
    def __init__(self, model_name=MODEL_NAME, device=None):
        self.clip = ClipModel(model_name, device)
        self.device = self.clip.device
        self.retriever = None

    @property
    def vectors(self):
        return self.retriever.vectors if self.retriever else None

    @property
    def movie_ids(self):
        return self.retriever.movie_ids if self.retriever else None

    def encode_images(self, images, batch_size=32):
        return self.clip.encode_images(images, batch_size)

    def encode_text(self, texts):
        return self.clip.encode_text(texts)

    def load_index(self):
        self.retriever = ImageRetriever.load()

    def search_by_photo(self, photo, k=5):
        """photo: file path or PIL image."""
        return self.retriever.search(self.encode_images([photo])[0], k)

    def search_by_text(self, text, k=5):
        """Posters that match a description, e.g. 'a ship sinking in the ocean'."""
        return self.retriever.search(self.encode_text([text])[0], k)
