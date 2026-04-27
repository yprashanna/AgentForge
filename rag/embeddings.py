"""
Local embeddings using sentence-transformers.
Runs on CPU, completely free, no API key needed.
Downloads ~90MB on first run — be patient, it's worth it.
"""

import os
import numpy as np
from typing import Union
from loguru import logger


class EmbeddingModel:
    """
    Wrapper around sentence-transformers for local embedding generation.
    all-MiniLM-L6-v2 is the sweet spot: fast, small, and good enough for most RAG use cases.
    If you need better quality, try all-mpnet-base-v2 (slower but noticeably better).
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self._model = None  # lazy load — don't import until we actually need it

    @property
    def model(self):
        """Lazy initialization — only loads on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name} (first run downloads ~90MB)")
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                logger.info(f"Embedding model loaded: {self.model_name}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed: pip install sentence-transformers"
                )
        return self._model

    def embed(self, texts: Union[str, list[str]], batch_size: int = 32) -> np.ndarray:
        """
        Embed one or more texts. Returns a numpy array of shape (n, embedding_dim).
        Batches automatically to keep memory usage reasonable.
        """
        if isinstance(texts, str):
            texts = [texts]

        # filter out empties — passing empty strings to the model causes weird issues
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            return np.array([])

        logger.debug(f"Embedding {len(texts)} texts (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,  # only show progress for big batches
            normalize_embeddings=True,  # L2 normalization — makes cosine similarity faster
            convert_to_numpy=True,
        )

        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """Convenience method for embedding a single string."""
        result = self.embed([text])
        return result[0] if len(result) > 0 else np.zeros(self.embedding_dim)

    @property
    def embedding_dim(self) -> int:
        """Embedding dimension — needed when setting up FAISS index."""
        # all-MiniLM-L6-v2 → 384, all-mpnet-base-v2 → 768
        # grab it from the model config rather than hardcoding
        return self.model.get_sentence_embedding_dimension()
