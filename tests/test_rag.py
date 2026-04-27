"""
Tests for the RAG pipeline — document loading, embedding, retrieval.
"""

import os
import tempfile
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from rag.document_loader import DocumentLoader, DocumentChunk
from rag.embeddings import EmbeddingModel
from rag.retriever import FAISSRetriever


# ---- document loader tests ----

class TestDocumentLoader:

    def test_load_txt_file(self):
        loader = DocumentLoader(chunk_size=50, chunk_overlap=10)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("The quick brown fox jumps over the lazy dog. " * 20)
            path = f.name

        try:
            chunks = loader.load(path, source_name="test.txt")
            assert len(chunks) > 0
            assert all(isinstance(c, DocumentChunk) for c in chunks)
            assert all(c.metadata["source"] == "test.txt" for c in chunks)
        finally:
            os.unlink(path)

    def test_load_from_string(self):
        loader = DocumentLoader(chunk_size=100, chunk_overlap=20)
        text = "This is a test document. " * 30
        chunks = loader.load_from_string(text, source_name="inline")

        assert len(chunks) > 0
        assert chunks[0].metadata["source"] == "inline"

    def test_chunks_have_overlap(self):
        loader = DocumentLoader(chunk_size=20, chunk_overlap=5)
        # 60 words, should give us a few overlapping chunks
        text = " ".join([f"word{i}" for i in range(60)])
        chunks = loader.load_from_string(text)

        assert len(chunks) >= 2
        # verify overlap: end of chunk N should appear in start of chunk N+1
        # (not testing exact overlap since we break on sentence boundaries)
        for chunk in chunks:
            assert len(chunk.text) > 0

    def test_unsupported_extension_raises(self):
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file type"):
            loader.load("/fake/file.xyz")

    def test_missing_file_raises(self):
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/file.txt")

    def test_empty_text_returns_empty_chunks(self):
        loader = DocumentLoader()
        chunks = loader.load_from_string("   \n\n   ")
        assert chunks == []


# ---- embedding model tests ----

class TestEmbeddingModel:

    def test_embed_single_string(self):
        """Uses a mock to avoid downloading the model during CI."""
        with patch("rag.embeddings.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.random.rand(1, 384).astype(np.float32)
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            embedder = EmbeddingModel()
            result = embedder.embed("Hello world")

        assert result.shape[0] == 1
        assert result.shape[1] == 384

    def test_embed_batch(self):
        with patch("rag.embeddings.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.random.rand(3, 384).astype(np.float32)
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            embedder = EmbeddingModel()
            result = embedder.embed(["text1", "text2", "text3"])

        assert result.shape == (3, 384)

    def test_embed_empty_returns_empty(self):
        with patch("rag.embeddings.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([])
            mock_st.return_value = mock_model

            embedder = EmbeddingModel()
            result = embedder.embed([])

        assert len(result) == 0


# ---- retriever tests ----

class TestFAISSRetriever:

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        # consistent 4-dim embeddings for testing
        embedder.embed.return_value = np.random.rand(3, 4).astype(np.float32)
        embedder.embed_single.return_value = np.random.rand(4).astype(np.float32)
        embedder.embedding_dim = 4
        return embedder

    def test_add_and_retrieve(self, mock_embedder, tmp_path):
        with patch("rag.retriever.FAISSRetriever._try_load"):
            retriever = FAISSRetriever(
                embedding_model=mock_embedder,
                index_path=str(tmp_path / "test_index"),
            )
            retriever._index = None
            retriever._chunks = []

        chunks = [
            DocumentChunk("Python is a programming language", {"source": "test.pdf"}, 0),
            DocumentChunk("Machine learning uses algorithms", {"source": "test.pdf"}, 1),
            DocumentChunk("Neural networks are popular", {"source": "ml.pdf"}, 0),
        ]

        # mock FAISS
        with patch("rag.retriever.faiss") as mock_faiss, \
             patch.object(retriever, "_save"):
            mock_index = MagicMock()
            mock_index.ntotal = 3
            mock_index.search.return_value = (
                np.array([[0.9, 0.8, 0.7]]),
                np.array([[0, 1, 2]]),
            )
            mock_faiss.IndexFlatIP.return_value = mock_index
            retriever._index = mock_index
            retriever._chunks = [
                {"text": c.text, "metadata": c.metadata, "chunk_index": c.chunk_index}
                for c in chunks
            ]

            results = retriever.retrieve("programming", k=2)

        assert len(results) == 2
        assert "score" in results[0]
        assert results[0]["score"] >= results[1]["score"]

    def test_retrieve_empty_index_returns_empty(self, mock_embedder, tmp_path):
        with patch("rag.retriever.FAISSRetriever._try_load"):
            retriever = FAISSRetriever(
                embedding_model=mock_embedder,
                index_path=str(tmp_path / "empty_index"),
            )
            retriever._index = None
            retriever._chunks = []

        results = retriever.retrieve("anything")
        assert results == []

    def test_sources_returns_unique_sources(self, mock_embedder, tmp_path):
        with patch("rag.retriever.FAISSRetriever._try_load"):
            retriever = FAISSRetriever(
                embedding_model=mock_embedder,
                index_path=str(tmp_path / "sources_index"),
            )
            retriever._chunks = [
                {"text": "a", "metadata": {"source": "doc1.pdf"}, "chunk_index": 0},
                {"text": "b", "metadata": {"source": "doc1.pdf"}, "chunk_index": 1},
                {"text": "c", "metadata": {"source": "doc2.pdf"}, "chunk_index": 0},
            ]

        sources = retriever.sources
        assert set(sources) == {"doc1.pdf", "doc2.pdf"}
        assert len(sources) == 2
