"""
Document loader — handles PDF, DOCX, TXT, and plain text.
Learned this the hard way: always chunk before embedding,
never try to embed a 50-page PDF as one giant string.
"""

import os
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class DocumentChunk:
    """A chunk of text with its source metadata."""
    text: str
    metadata: dict
    chunk_index: int


class DocumentLoader:
    """
    Loads documents from various formats, splits them into chunks,
    and prepares them for embedding.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", 512))
        self.chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", 64))

    def load(self, file_path: str, source_name: str = None) -> list[DocumentChunk]:
        """Load a file and return chunks. source_name is what shows up in citations."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {self.SUPPORTED_EXTENSIONS}")

        source = source_name or path.name
        logger.info(f"Loading {source} ({ext})...")

        if ext == ".pdf":
            text = self._load_pdf(file_path)
        elif ext == ".docx":
            text = self._load_docx(file_path)
        elif ext in (".txt", ".md"):
            text = self._load_text(file_path)
        else:
            raise ValueError(f"Handler missing for {ext}")

        chunks = self._chunk_text(text, source=source)
        logger.info(f"Loaded {source}: {len(chunks)} chunks from {len(text)} chars")
        return chunks

    def load_from_string(self, text: str, source_name: str = "inline_text") -> list[DocumentChunk]:
        """For when you want to add text directly without a file."""
        chunks = self._chunk_text(text, source=source_name)
        return chunks

    def _load_pdf(self, file_path: str) -> str:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf required for PDF loading: pip install pypdf")

        reader = PdfReader(file_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i+1}]\n{text}")

        return "\n\n".join(pages)

    def _load_docx(self, file_path: str) -> str:
        try:
            from docx import Document
        except ImportError:
            raise ImportError("python-docx required: pip install python-docx")

        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    def _load_text(self, file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _chunk_text(self, text: str, source: str = "unknown") -> list[DocumentChunk]:
        """
        Splits text into overlapping chunks. Tries to break on sentence boundaries
        when possible — mid-sentence splits hurt retrieval quality.
        """
        # normalize whitespace
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if not text:
            return []

        words = text.split()
        chunks = []
        chunk_idx = 0
        i = 0

        while i < len(words):
            end = min(i + self.chunk_size, len(words))
            chunk_words = words[i:end]
            chunk_text = " ".join(chunk_words)

            # try to end on a sentence boundary (. ! ?)
            if end < len(words):
                # look back up to 20 words for a sentence ending
                for j in range(len(chunk_words) - 1, max(len(chunk_words) - 20, -1), -1):
                    if chunk_words[j].endswith((".", "!", "?")):
                        chunk_words = chunk_words[:j+1]
                        chunk_text = " ".join(chunk_words)
                        break

            chunks.append(DocumentChunk(
                text=chunk_text,
                metadata={
                    "source": source,
                    "chunk_index": chunk_idx,
                    "char_count": len(chunk_text),
                },
                chunk_index=chunk_idx,
            ))

            chunk_idx += 1
            # overlap — step back by overlap amount
            i += max(1, len(chunk_words) - self.chunk_overlap)

        return chunks
