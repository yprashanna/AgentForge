"""
FAISS retriever — stores and retrieves document chunks by semantic similarity.
Local, fast, free. No server to manage, no API limits.
"""

import os
import json
import pickle
from pathlib import Path
from typing import Optional
import numpy as np
from loguru import logger

from .document_loader import DocumentLoader, DocumentChunk
from .embeddings import EmbeddingModel


class FAISSRetriever:
    """
    Manages the FAISS vector index for document retrieval.
    Persists to disk so you don't re-embed everything on restart.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel = None,
        index_path: str = None,
    ):
        self.embedder = embedding_model or EmbeddingModel()
        self.index_path = Path(index_path or os.getenv("FAISS_INDEX_PATH", "./data/faiss_index"))

        self._index = None
        self._chunks: list[dict] = []  # parallel list to index — stores the actual text + metadata

        # try loading existing index from disk
        self._try_load()

    def add_documents(self, chunks: list[DocumentChunk]) -> int:
        """
        Add document chunks to the index. Returns the number of chunks added.
        Can be called multiple times — chunks accumulate.
        """
        if not chunks:
            return 0

        import faiss

        texts = [c.text for c in chunks]
        logger.info(f"Embedding {len(texts)} chunks...")
        embeddings = self.embedder.embed(texts)

        if len(embeddings) == 0:
            logger.warning("No embeddings generated — all chunks were empty?")
            return 0

        embeddings = embeddings.astype(np.float32)

        if self._index is None:
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(dim)  # inner product — works with normalized vectors
            logger.info(f"Created new FAISS index (dim={dim})")

        self._index.add(embeddings)

        # store chunk data alongside the index
        for chunk in chunks:
            self._chunks.append({
                "text": chunk.text,
                "metadata": chunk.metadata,
                "chunk_index": chunk.chunk_index,
            })

        logger.info(f"Index now has {self._index.ntotal} vectors")
        self._save()
        return len(chunks)

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """
        Retrieve the top-k most similar chunks for a query.
        Returns a list of dicts with 'text', 'metadata', and 'score'.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("FAISS index is empty — no documents indexed yet")
            return []

        query_embedding = self.embedder.embed_single(query).astype(np.float32)
        query_embedding = query_embedding.reshape(1, -1)

        # actual_k can't exceed what's in the index
        actual_k = min(k, self._index.ntotal)
        distances, indices = self._index.search(query_embedding, actual_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue  # FAISS returns -1 for "not found"
            chunk = self._chunks[idx].copy()
            chunk["score"] = float(dist)
            results.append(chunk)

        # sort by score descending (already sorted by FAISS but let's be explicit)
        results.sort(key=lambda x: x["score"], reverse=True)
        logger.debug(f"Retrieved {len(results)} chunks for query: {query[:60]}...")
        return results

    def delete_source(self, source_name: str) -> int:
        """
        Remove all chunks from a specific source document.
        FAISS doesn't support deletion natively, so we rebuild the index.
        This is slow for large indexes — acceptable for typical use cases.
        """
        original_count = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.get("metadata", {}).get("source") != source_name]
        removed = original_count - len(self._chunks)

        if removed > 0:
            self._rebuild_index()
            logger.info(f"Removed {removed} chunks from source '{source_name}'")

        return removed

    def clear(self) -> None:
        """Wipe the entire index."""
        self._index = None
        self._chunks = []
        # delete persisted files
        for suffix in [".index", "_chunks.pkl"]:
            p = Path(str(self.index_path) + suffix)
            if p.exists():
                p.unlink()
        logger.info("FAISS index cleared")

    @property
    def document_count(self) -> int:
        """Number of vectors in the index."""
        return self._index.ntotal if self._index else 0

    @property
    def sources(self) -> list[str]:
        """Unique source document names in the index."""
        seen = set()
        result = []
        for c in self._chunks:
            src = c.get("metadata", {}).get("source", "unknown")
            if src not in seen:
                seen.add(src)
                result.append(src)
        return result

    def _rebuild_index(self) -> None:
        """Rebuild the FAISS index from scratch using current self._chunks."""
        import faiss

        if not self._chunks:
            self._index = None
            return

        texts = [c["text"] for c in self._chunks]
        embeddings = self.embedder.embed(texts).astype(np.float32)
        dim = embeddings.shape[1]

        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)
        self._save()

    def _save(self) -> None:
        """Persist the index and chunks to disk."""
        import faiss

        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        index_file = Path(str(self.index_path) + ".index")
        chunks_file = Path(str(self.index_path) + "_chunks.pkl")

        if self._index:
            faiss.write_index(self._index, str(index_file))

        with open(chunks_file, "wb") as f:
            pickle.dump(self._chunks, f)

        logger.debug(f"Saved FAISS index to {self.index_path}")

    def _try_load(self) -> None:
        """Try to load an existing index from disk. Silent on failure."""
        try:
            import faiss

            index_file = Path(str(self.index_path) + ".index")
            chunks_file = Path(str(self.index_path) + "_chunks.pkl")

            if index_file.exists() and chunks_file.exists():
                self._index = faiss.read_index(str(index_file))
                with open(chunks_file, "rb") as f:
                    self._chunks = pickle.load(f)
                logger.info(f"Loaded existing FAISS index: {self._index.ntotal} vectors")
        except Exception as e:
            logger.debug(f"No existing index loaded: {e}")
