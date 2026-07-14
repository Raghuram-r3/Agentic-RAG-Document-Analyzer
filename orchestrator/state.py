"""
orchestrator/state.py
---------------------
LangGraph state TypedDict for the multi-agent reasoning loop.
"""

from __future__ import annotations

from typing import Any
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between all nodes in the LangGraph graph.

    Attributes:
        query:               Original user query.
        sub_queries:         Rewritten sub-queries from QueryRewriter.
        chunks:              Retrieved chunk dicts after hybrid fusion.
        image_descriptions:  Multimodal analysis results (list of strings).
        answer:              Generated answer string.
        citations:           List of source citation dicts.
        confidence:          Faithfulness score from Verifier (0.0–1.0).
        verification_issues: List of claim issues flagged by Verifier.
        iterations:          Number of reasoning loop iterations completed.
        should_retry:        Whether Verifier has requested a retry.
        collection_name:     ChromaDB collection to search against.
        error:               Set if a fatal error occurred in any node.
    """

    query: str
    sub_queries: list[str]
    chunks: list[dict[str, Any]]
    image_descriptions: list[str]
    answer: str
    citations: list[dict[str, Any]]
    confidence: float
    verification_issues: list[str]
    iterations: int
    should_retry: bool
    collection_name: str
    error: str | None
