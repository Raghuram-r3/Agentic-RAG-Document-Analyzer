"""
retrieval/bm25.py
-----------------
Sparse keyword retrieval using BM25Okapi (rank-bm25).

The index is built in-memory from a list of chunks. For repeated queries
against the same corpus, call ``build_index`` once and reuse the returned
``BM25Index`` object.

Improved tokenizer with basic stopword removal and lowercase normalization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rank_bm25 import BM25Okapi

# Common English stopwords — removing these improves BM25 precision
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "because", "but", "and", "or", "if", "while", "about", "up", "it",
    "its", "this", "that", "these", "those", "i", "me", "my", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "they", "them", "their",
    "what", "which", "who", "whom", "s", "t", "d", "ll", "re", "ve",
})


def _tokenize(text: str) -> list[str]:
    """Tokenize with lowercase, punctuation removal, and stopword filtering."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


@dataclass
class BM25Index:
    """Wraps a BM25Okapi index alongside the original chunk data."""

    bm25: BM25Okapi
    chunks: list[dict[str, Any]]  # [{id, text, metadata}]
    corpus_tokens: list[list[str]] = field(repr=False)


def build_index(chunks: list[dict[str, Any]]) -> BM25Index:
    """Build a BM25 index from a list of chunk dicts.

    Args:
        chunks: List of dicts with at least ``{id, text, metadata}``.
                Compatible with the output of :func:`retrieval.fusion` or
                any list of raw Chunk-dicts.

    Returns:
        A :class:`BM25Index` ready for querying.
    """
    corpus_tokens = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    return BM25Index(bm25=bm25, chunks=chunks, corpus_tokens=corpus_tokens)


def bm25_search(
    query: str,
    index: BM25Index,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Score all chunks against the query and return the top-k results.

    Args:
        query: Natural-language query string.
        index: Pre-built :class:`BM25Index`.
        k:     Number of top results to return.

    Returns:
        List of result dicts ``{id, text, metadata, score}`` sorted by
        descending BM25 score.
    """
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scores = index.bm25.get_scores(query_tokens)

    # Pair each chunk with its score and sort descending
    ranked = sorted(
        zip(index.chunks, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(score),
        }
        for chunk, score in ranked[:k]
        if score > 0.0  # Skip zero-score results (no keyword overlap)
    ]
