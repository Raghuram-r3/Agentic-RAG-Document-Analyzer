"""
agents/hybrid_retriever.py
--------------------------
Combines semantic, BM25, and GraphRAG retrieval strategies, then fuses
results with Weighted Reciprocal Rank Fusion into a single ranked list.

Each strategy's results are tagged with a label so the fusion layer
can apply the configured per-strategy weights (SEMANTIC_WEIGHT, BM25_WEIGHT,
GRAPH_WEIGHT from .env).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ingestion.chunker import Chunk
from ingestion.embedder import get_collection
from ingestion.entity_extractor import EntityMap, load_entity_map
from retrieval.bm25 import BM25Index, bm25_search, build_index
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.graph_rag import build_graph, graph_search
from retrieval.semantic import semantic_search

logger = logging.getLogger(__name__)

_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "10"))
_COLLECTION = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")


class HybridRetriever:
    """Multi-strategy retriever that fuses semantic + BM25 + GraphRAG results.

    Args:
        collection_name: ChromaDB collection to use for semantic retrieval.
        top_k:           Number of results to return after fusion.
    """

    def __init__(
        self,
        collection_name: str = _COLLECTION,
        top_k: int = _TOP_K,
    ) -> None:
        self._collection_name = collection_name
        self._top_k = top_k
        self._bm25_index: BM25Index | None = None
        self._entity_map: EntityMap | None = None
        self._graph = None
        self._chunks_by_id: dict[str, dict[str, Any]] = {}

    # ── Initialization ─────────────────────────────────────────────────────────

    def load_bm25_index(self, chunks: list[Chunk] | list[dict]) -> None:
        """Build an in-memory BM25 index from a list of Chunk objects or dicts."""
        # Normalise: accept both Chunk dataclasses and plain dicts
        dicts = [
            {"id": c.id, "text": c.text, "metadata": c.metadata}
            if isinstance(c, Chunk)
            else c
            for c in chunks
        ]
        self._bm25_index = build_index(dicts)
        self._chunks_by_id = {d["id"]: d for d in dicts}

    def load_graph(self, entity_map: EntityMap | None = None) -> None:
        """Build the NetworkX entity graph.

        Args:
            entity_map: Pre-loaded entity map. If None, attempts to load from
                        ``data/graphs/entity_map.json``.
        """
        if entity_map is None:
            try:
                entity_map = load_entity_map()
            except FileNotFoundError:
                self._entity_map = None
                self._graph = None
                return

        self._entity_map = entity_map
        self._graph = build_graph(entity_map)

    # ── Core Retrieval ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        queries: list[str],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run all enabled retrieval strategies and return fused results.

        Args:
            queries: One or more query strings (sub-queries from QueryRewriter).
            top_k:   Override default top_k.

        Returns:
            Fused, de-duplicated list of result dicts sorted by weighted RRF score.
        """
        k = top_k or self._top_k
        all_lists: list[list[dict[str, Any]]] = []
        strategy_labels: list[str] = []

        for query in queries:
            # 1. Semantic retrieval
            try:
                semantic_results = semantic_search(
                    query, collection_name=self._collection_name, k=k
                )
                if semantic_results:
                    all_lists.append(semantic_results)
                    strategy_labels.append("semantic")
            except Exception as e:
                logger.debug(f"Semantic retrieval failed for query '{query[:50]}': {e}")

            # 2. BM25 keyword retrieval
            if self._bm25_index is not None:
                try:
                    bm25_results = bm25_search(query, self._bm25_index, k=k)
                    if bm25_results:
                        all_lists.append(bm25_results)
                        strategy_labels.append("bm25")
                except Exception as e:
                    logger.debug(f"BM25 retrieval failed for query '{query[:50]}': {e}")

            # 3. Graph-based retrieval
            if self._graph is not None and self._entity_map is not None:
                try:
                    graph_results = graph_search(
                        query,
                        self._graph,
                        self._entity_map,
                        self._chunks_by_id,
                        k=k,
                    )
                    if graph_results:
                        all_lists.append(graph_results)
                        strategy_labels.append("graph")
                except Exception as e:
                    logger.debug(f"Graph retrieval failed for query '{query[:50]}': {e}")

        if not all_lists:
            return []

        return reciprocal_rank_fusion(
            all_lists,
            top_n=k,
            strategy_labels=strategy_labels,
        )
