"""
ingestion/chunker.py
--------------------
Split raw page text into overlapping chunks suitable for embedding.

Each Chunk is a dataclass carrying its text plus full source metadata
so that downstream retrieval can always trace a chunk back to its
original document, page, and character position.

Image paths from the loader are serialized as JSON in chunk metadata
(ChromaDB metadata values must be scalar), enabling the multimodal
agent to load and analyze relevant images at query time.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    # metadata keys: source, page, chunk_index, has_images, image_count,
    #                image_paths_json (JSON-serialized list of absolute paths)


def chunk_documents(
    pages: list[dict[str, Any]],
    chunk_size: int = 512,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Split a list of page dicts into overlapping text chunks.

    Args:
        pages:         Output of ``ingestion.loader.load_document``.
        chunk_size:    Target character count per chunk.
        chunk_overlap: Character overlap between consecutive chunks.
                       Increased from 50 → 100 to reduce context loss at boundaries.

    Returns:
        List of :class:`Chunk` objects ordered by (source, page, position).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    chunks: list[Chunk] = []

    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue

        splits = splitter.split_text(text)
        image_paths = page.get("image_paths", [])

        for idx, split_text in enumerate(splits):
            chunk = Chunk(
                id=str(uuid.uuid4()),
                text=split_text,
                metadata={
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": idx,
                    "has_images": page.get("has_images", False),
                    # Store image refs by page; resolved later by multimodal agent
                    "image_count": len(image_paths),
                    # JSON-serialized list — ChromaDB metadata must be scalar
                    "image_paths_json": json.dumps(image_paths),
                },
            )
            chunks.append(chunk)

    return chunks
