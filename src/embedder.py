"""Sentence-transformer embedding wrapper with L2 normalization."""

from __future__ import annotations

import os

# Disable XET CAS client (uses standard HTTPS/SSL_CERT_FILE) and Windows symlink warnings.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Encodes text into L2-normalized vectors so dot product equals cosine similarity."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of strings into float32 unit-norm vectors."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single string into a 1D float32 unit-norm vector."""
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        getter = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        dim = getter()
        if dim is None:
            raise RuntimeError(f"Could not determine dimension for model {self.model_name}")
        return int(dim)
