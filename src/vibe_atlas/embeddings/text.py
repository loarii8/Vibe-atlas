from __future__ import annotations
from typing import Protocol, Sequence
import numpy as np
from vibe_atlas.config import MODEL_ID, QUERY_INSTRUCTION

class Embedder(Protocol):
    model_id: str
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...

class BGEEmbedder:
    """Lazy CPU wrapper; importing the module does not download the model."""
    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self._model = None
    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install dependencies with: pip install -e .") from exc
            self._model = SentenceTransformer(self.model_id, device="cpu")
        return self._model
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        values = self._load().encode(list(texts), batch_size=32, show_progress_bar=True,
                                     convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(values, dtype=np.float32)
    def encode_query(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError("Search query cannot be empty.")
        values = self._load().encode([QUERY_INSTRUCTION + text.strip()], show_progress_bar=False,
                                     convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(values[0], dtype=np.float32)
