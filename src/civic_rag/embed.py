"""Embedding adapters. Default is a small local sentence-transformers model so
the project works with zero API keys. A Voyage AI backend is available behind
an env var for production-quality embeddings.

Both backends expose the same .encode(texts) -> list[list[float]] shape and
.dim attribute, so store + retrieve don't care which one is plugged in.
"""

from __future__ import annotations

import os
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class LocalEmbedder:
    """sentence-transformers all-MiniLM-L6-v2. 384 dim, ~80MB, runs on CPU."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        # Lazy import so import-time cost only hits people who actually use it.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]


class VoyageEmbedder:
    """voyage-3. 1024 dim. Needs VOYAGE_API_KEY."""

    def __init__(self, model: str = "voyage-3") -> None:
        import voyageai

        self._client = voyageai.Client()
        self._model = model
        self.dim = 1024

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Voyage caps a single request at 128 inputs.
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            batch = texts[i : i + 128]
            resp = self._client.embed(batch, model=self._model, input_type="document")
            out.extend(resp.embeddings)
        return out


def get_embedder() -> Embedder:
    """Pick a backend based on env. Voyage wins if its key is set."""
    if os.getenv("VOYAGE_API_KEY"):
        return VoyageEmbedder()
    return LocalEmbedder()
