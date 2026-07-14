"""
retrieval/semantic.py
---------------------
Dense semantic retrieval via cosine similarity on ChromaDB embeddings.

Uses the query prefix from embedder config for instruction-tuned models.
"""

from __future__ import annotations

import os
from typing import Any

from sentence_transformers import SentenceTransformer

from ingestion.embedder import get_collection, get_query_prefix

_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_EMBEDDING_MODEL)
    return _model


def semantic_search(
    query: str,
    collection_name: str = "rag_documents",
    k: int = 10,
) -> list[dict[str, Any]]:
    """Embed the query and retrieve the top-k most similar chunks from ChromaDB.

    Args:
        query:           Natural-language query string.
        collection_name: ChromaDB collection to search.
        k:               Number of results to return.

    Returns:
        List of result dicts: ``{id, text, metadata, score}`` sorted by
        ascending distance (lower = more similar).
    """
    model = _get_model()
    collection = get_collection(collection_name)

    # Apply query prefix for instruction-tuned embedding models
    prefix = get_query_prefix()
    encode_text = f"{prefix}{query}" if prefix else query
    query_embedding = model.encode(encode_text, show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist, chunk_id in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
        results["ids"][0],
    ):
        hits.append(
            {
                "id": chunk_id,
                "text": doc,
                "metadata": meta,
                "score": 1.0 - dist,  # convert cosine distance → similarity
            }
        )

    return hits
