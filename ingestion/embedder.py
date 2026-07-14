"""
ingestion/embedder.py
---------------------
Embed chunks with sentence-transformers and persist to ChromaDB.

Provides:
- ``embed_and_store(chunks, collection_name)``  → upsert to ChromaDB
- ``get_collection(name)``                       → retrieve existing collection
- ``delete_collection(name)``                    → drop a collection

Supports query instruction prefixes for models that require them
(e.g., BGE, Nomic). Configure via EMBEDDING_QUERY_PREFIX env var.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

# ── Config (overridable via env) ───────────────────────────────────────────────
_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "data/vectorstore")
_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
_DEFAULT_COLLECTION = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
_BATCH_SIZE = 64  # chunks per upsert call

# Query prefix for instruction-tuned models (leave empty for standard models)
# Examples:
#   BGE:   "Represent this sentence for searching relevant passages: "
#   Nomic: "search_query: "  (document prefix: "search_document: ")
_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "")
_DOC_PREFIX = os.getenv("EMBEDDING_DOC_PREFIX", "")

# ── Singletons ─────────────────────────────────────────────────────────────────
_chroma_client: chromadb.PersistentClient | None = None
_embedding_model: SentenceTransformer | None = None
_model_warned: bool = False


def _get_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(_PERSIST_DIR, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


def _get_model() -> SentenceTransformer:
    global _embedding_model, _model_warned
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(_EMBEDDING_MODEL)
        max_seq = getattr(_embedding_model, "max_seq_length", None)
        dims = _embedding_model.get_sentence_embedding_dimension()
        logger.info(
            f"[Embedder] Loaded {_EMBEDDING_MODEL} "
            f"(dims={dims}, max_tokens={max_seq})"
        )
        # Warn if max token length is too short for typical chunks
        if max_seq and max_seq < 256 and not _model_warned:
            _model_warned = True
            logger.warning(
                f"[Embedder] ⚠️  Model '{_EMBEDDING_MODEL}' has max_seq_length={max_seq} tokens. "
                f"Chunks exceeding this limit will be SILENTLY TRUNCATED, losing information. "
                f"Consider upgrading to 'BAAI/bge-small-en-v1.5' (512 tokens, same 384 dims) "
                f"or 'nomic-ai/nomic-embed-text-v1.5' (8192 tokens)."
            )
    return _embedding_model


def get_query_prefix() -> str:
    """Return the configured query embedding prefix (may be empty)."""
    return _QUERY_PREFIX


def get_doc_prefix() -> str:
    """Return the configured document embedding prefix (may be empty)."""
    return _DOC_PREFIX


# ── Public API ─────────────────────────────────────────────────────────────────

def embed_and_store(
    chunks: list["Chunk"],
    collection_name: str = _DEFAULT_COLLECTION,
) -> int:
    """Embed chunks and upsert them into ChromaDB.

    Args:
        chunks:          List of Chunk objects from ``ingestion.chunker``.
        collection_name: Target ChromaDB collection name.

    Returns:
        Total number of chunks upserted.
    """
    if not chunks:
        return 0

    client = _get_client()
    model = _get_model()
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    total = 0
    for i in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[i : i + _BATCH_SIZE]
        texts = [c.text for c in batch]
        ids = [c.id for c in batch]
        metadatas = [c.metadata for c in batch]

        # Apply document prefix for instruction-tuned models
        encode_texts = [f"{_DOC_PREFIX}{t}" for t in texts] if _DOC_PREFIX else texts
        embeddings = model.encode(encode_texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total += len(batch)

    return total


def get_collection(name: str = _DEFAULT_COLLECTION) -> chromadb.Collection:
    """Return an existing ChromaDB collection by name.

    Args:
        name: Collection name.

    Returns:
        ChromaDB Collection object.

    Raises:
        chromadb.errors.InvalidCollectionException: If collection doesn't exist.
    """
    return _get_client().get_collection(name)


def delete_collection(name: str = _DEFAULT_COLLECTION) -> None:
    """Drop a ChromaDB collection.

    Args:
        name: Collection name to delete.
    """
    _get_client().delete_collection(name)


def list_collections() -> list[str]:
    """Return names of all available ChromaDB collections."""
    return [c.name for c in _get_client().list_collections()]
