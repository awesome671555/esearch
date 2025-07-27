import io
from typing import List, Union

import numpy as np
import open_clip
import torch
from app.config import MODEL_NAME, MODEL_PRETRAINED
from PIL import Image


class ClipEmbedder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=MODEL_PRETRAINED, quick_gelu=True
        )
        self.model = self.model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.dims = self.model.visual.output_dim

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a text string."""
        with torch.no_grad():
            text_tokens = self.tokenizer([text]).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            return text_features.cpu().numpy()[0]

    def embed_image(self, image_data: Union[bytes, Image.Image]) -> np.ndarray:
        """Generate embedding for an image."""
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        else:
            image = image_data.convert("RGB")

        with torch.no_grad():
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            image_features = self.model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy()[0]

    def embed_images(self, image_data_list: List[bytes]) -> np.ndarray:
        """Generate embeddings for multiple images and return their average."""
        if not image_data_list:
            raise ValueError("No images provided for embedding")

        embeddings = []
        for image_data in image_data_list:
            try:
                embedding = self.embed_image(image_data)
                embeddings.append(embedding)
            except Exception as e:
                print(f"Error embedding image: {e}")
                continue

        if not embeddings:
            raise ValueError("Failed to embed any of the provided images")

        # Average the embeddings and normalize
        avg_embedding = np.mean(embeddings, axis=0)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

        return avg_embedding


# Singleton instance
_embedder = None


def get_embedder() -> ClipEmbedder:
    """Get or create the singleton embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = ClipEmbedder()
    return _embedder
