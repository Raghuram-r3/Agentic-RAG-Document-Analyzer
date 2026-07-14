"""
retrieval/fusion.py
-------------------
Weighted Reciprocal Rank Fusion (RRF) to merge ranked result lists from
multiple retrieval strategies into a single, unified ranking.

Now supports per-strategy weights read from environment variables
(SEMANTIC_WEIGHT, BM25_WEIGHT, GRAPH_WEIGHT).

Reference: Cormack, Clarke & Buettcher (2009) — "Reciprocal Rank Fusion
outperforms Condorcet and individual Rank Learning Methods".
"""

from __future__ import annotations

import os
from typing import Any

# ── Per-strategy weights (read from env) ───────────────────────────────────────
_STRATEGY_WEIGHTS: dict[str, float] = {
    "semantic": float(os.getenv("SEMANTIC_WEIGHT", "0.5")),
    "bm25":    float(os.getenv("BM25_WEIGHT", "0.3")),
    "graph":   float(os.getenv("GRAPH_WEIGHT", "0.2")),
}


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_n: int = 10,
    strategy_labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Merge multiple ranked result lists using Weighted Reciprocal Rank Fusion.

    Each result dict must contain an ``"id"`` key (chunk ID).
    Other fields (``text``, ``metadata``, ``score``) are preserved from
    the first list in which the chunk appears.

    Weighted RRF score formula:
        RRF(chunk) = Σ  weight_i / (k + rank_i)
      over all lists i where rank_i is the 1-based rank of chunk in list i.

    When ``strategy_labels`` is provided, each list's weight is looked up
    from the configured ``SEMANTIC_WEIGHT``, ``BM25_WEIGHT``, ``GRAPH_WEIGHT``
    environment variables. Unlabelled lists default to weight 1.0.

    Args:
        result_lists:    List of ranked result lists (from semantic, BM25, graph).
        k:               Constant to dampen rank differences (default 60).
        top_n:           Maximum number of fused results to return.
        strategy_labels: Optional list of strategy names parallel to result_lists
                         (e.g., ["semantic", "bm25", "graph"]). Used for weighted
                         fusion. If None, all lists are weighted equally (1.0).

    Returns:
        Single list of result dicts sorted by descending RRF score, each
        containing ``{id, text, metadata, score}`` where ``score`` is the
        fused RRF value.
    """
    rrf_scores: dict[str, float] = {}
    chunk_data: dict[str, dict[str, Any]] = {}

    for idx, result_list in enumerate(result_lists):
        # Determine weight for this list
        if strategy_labels and idx < len(strategy_labels):
            label = strategy_labels[idx]
            weight = _STRATEGY_WEIGHTS.get(label, 1.0)
        else:
            weight = 1.0

        for rank, result in enumerate(result_list, start=1):
            chunk_id = result["id"]
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0) + weight / (k + rank)
            )
            # Cache full chunk data from the first list that provides it
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result

    # Sort by fused score descending
    ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

    fused = []
    for chunk_id in ranked_ids[:top_n]:
        entry = dict(chunk_data[chunk_id])
        entry["score"] = rrf_scores[chunk_id]
        fused.append(entry)

    return fused
