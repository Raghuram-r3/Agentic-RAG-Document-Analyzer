"""
orchestrator/orchestrator.py
-----------------------------
LangGraph-based multi-agent reasoning loop that coordinates:
  1. QueryRewriter   → sub-query decomposition
  2. HybridRetriever → semantic + BM25 + GraphRAG retrieval + weighted RRF fusion
  3. MultimodalAnalyzer → chart/table/image understanding (now functional!)
  4. LLM answer generation with citations
  5. Verifier → faithfulness check; loops back if score < threshold

Max iterations controlled by MAX_REASONING_ITERATIONS env var.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

from agents.llm_factory import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, StateGraph
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.hybrid_retriever import HybridRetriever
from agents.multimodal_analyzer import MultimodalAnalyzer
from agents.query_rewriter import QueryRewriter
from agents.verifier import Verifier
from orchestrator.state import AgentState

_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
_MAX_ITERATIONS = int(os.getenv("MAX_REASONING_ITERATIONS", "3"))
_COLLECTION = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")

# ── Answer Generation Prompt ───────────────────────────────────────────────────
_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an expert document analyst and synthesizer. "
                "Your goal is to answer the user's question by synthesizing and analyzing "
                "the provided context in your own words. Do not simply repeat or extract "
                "passages verbatim; instead, provide a concise, precise, and insightful "
                "response that reflects what has been learned and analyzed from the documents.\n\n"
                "For every factual claim, note the source in brackets like [Source: filename, Page X]. "
                "If the context is insufficient to answer, say so explicitly."
            ),
        ),
        (
            "human",
            (
                "## Question\n{query}\n\n"
                "## Retrieved Context\n{context}\n\n"
                "{visual_context}"
                "Answer based strictly on the above context with inline citations."
            ),
        ),
    ]
)


@dataclass
class FinalAnswer:
    """Structured output from the orchestrator.

    Attributes:
        answer:     Full generated answer string with inline citations.
        citations:  List of unique {source, page} dicts referenced in the answer.
        confidence: Final faithfulness score (0.0–1.0).
        iterations: Number of reasoning loop iterations taken.
        sub_queries: Sub-queries that were used for retrieval.
        chunks:     Raw retrieved chunks (for dashboard display).
    """

    answer: str
    citations: list[dict[str, Any]]
    confidence: float
    iterations: int
    sub_queries: list[str]
    chunks: list[dict[str, Any]]


class Orchestrator:
    """Multi-agent reasoning loop orchestrator.

    Args:
        collection_name: ChromaDB collection to retrieve from.
        max_iterations:  Maximum retry loops before accepting current answer.
    """

    def __init__(
        self,
        collection_name: str = _COLLECTION,
        max_iterations: int = _MAX_ITERATIONS,
    ) -> None:
        self._collection_name = collection_name
        self._max_iterations = max_iterations

        # Instantiate agents
        self._rewriter = QueryRewriter()
        self._retriever = HybridRetriever(collection_name=collection_name)
        self._multimodal = MultimodalAnalyzer()
        self._verifier = Verifier()
        self._llm = get_llm(temperature=0.1)
        self._answer_chain = _ANSWER_PROMPT | self._llm | StrOutputParser()

        # Build and compile the LangGraph
        self._graph = self._build_graph()

    # ── Graph Nodes ────────────────────────────────────────────────────────────

    def _node_rewrite(self, state: AgentState) -> AgentState:
        """Node 1: Decompose the query into sub-queries."""
        try:
            t0 = time.time()
            sub_queries = self._rewriter.rewrite(state["query"])
            logger.info(
                f"[Orchestrator] Rewrite took {time.time()-t0:.2f}s → "
                f"{len(sub_queries)} sub-queries"
            )
            return {**state, "sub_queries": sub_queries}
        except Exception as e:
            logger.error(f"[Orchestrator] Rewrite failed: {e}")
            # Fallback: use original query as-is
            return {**state, "sub_queries": [state["query"]]}

    def _node_retrieve(self, state: AgentState) -> AgentState:
        """Node 2: Run hybrid retrieval across all sub-queries."""
        try:
            t0 = time.time()
            chunks = self._retriever.retrieve(state["sub_queries"])
            logger.info(
                f"[Orchestrator] Retrieve took {time.time()-t0:.2f}s → "
                f"{len(chunks)} chunks"
            )
            return {**state, "chunks": chunks}
        except Exception as e:
            logger.error(f"[Orchestrator] Retrieve failed: {e}")
            return {**state, "chunks": [], "error": f"Retrieval error: {e}"}

    def _node_multimodal(self, state: AgentState) -> AgentState:
        """Node 3 (conditional): Analyze images in retrieved chunk pages.

        Loads images from persisted paths in chunk metadata (image_paths_json)
        and runs each through the Qwen VL multimodal analyzer.
        """
        chunks = state.get("chunks", [])

        # Check if any retrieved chunks have associated images
        has_any_images = any(
            chunk.get("metadata", {}).get("image_count", 0) > 0
            for chunk in chunks
        )
        if not has_any_images:
            logger.info("[Orchestrator] Multimodal skipped (no images in chunks)")
            return {**state, "image_descriptions": []}

        t0 = time.time()
        image_descriptions: list[str] = []
        seen_paths: set[str] = set()  # avoid analyzing the same image twice

        for chunk in chunks:
            meta = chunk.get("metadata", {})
            image_count = meta.get("image_count", 0)
            if image_count == 0:
                continue

            # Parse persisted image paths from JSON metadata
            try:
                image_paths = json.loads(meta.get("image_paths_json", "[]"))
            except (json.JSONDecodeError, TypeError):
                image_paths = []

            if not image_paths:
                continue

            source_name = os.path.basename(meta.get("source", "unknown"))
            page_num = meta.get("page", "?")

            for img_path in image_paths:
                # Skip already-analyzed images (multiple chunks may share a page)
                if img_path in seen_paths:
                    continue
                seen_paths.add(img_path)

                if not os.path.exists(img_path):
                    logger.warning(
                        f"[Orchestrator] Image not found: {img_path}"
                    )
                    continue

                try:
                    with open(img_path, "rb") as f:
                        img_bytes = f.read()

                    # Generate a context-aware query for the vision model
                    vision_query = (
                        f"This image is from '{source_name}' page {page_num}. "
                        f"The user's question is: {state.get('query', '')}. "
                        f"Describe the content of this image in detail, focusing on "
                        f"data, figures, charts, tables, or diagrams. "
                        f"Extract any numerical values, labels, and trends."
                    )
                    desc = self._multimodal.analyze_page_image(
                        img_bytes, query=vision_query
                    )

                    if desc and not desc.startswith("[Image analysis error"):
                        image_descriptions.append(
                            f"[Image from {source_name}, Page {page_num}]: {desc}"
                        )

                except Exception as e:
                    logger.warning(
                        f"[Orchestrator] Image analysis failed for {img_path}: {e}"
                    )

        logger.info(
            f"[Orchestrator] Multimodal took {time.time()-t0:.2f}s — "
            f"analyzed {len(seen_paths)} images, "
            f"produced {len(image_descriptions)} descriptions"
        )
        return {**state, "image_descriptions": image_descriptions}

    def _node_generate(self, state: AgentState) -> AgentState:
        """Node 4: Generate an answer with citations."""
        try:
            context_parts = []
            seen_sources: set[str] = set()
            citations: list[dict[str, Any]] = []

            for chunk in state.get("chunks", []):
                meta = chunk.get("metadata", {})
                source_key = f"{meta.get('source', '')}:{meta.get('page', '')}"
                context_parts.append(
                    f"[Source: {os.path.basename(meta.get('source', 'unknown'))}, "
                    f"Page {meta.get('page', '?')}]\n{chunk.get('text', '')}"
                )
                if source_key not in seen_sources:
                    seen_sources.add(source_key)
                    citations.append(
                        {
                            "source": meta.get("source", ""),
                            "filename": os.path.basename(
                                meta.get("source", "unknown")
                            ),
                            "page": meta.get("page", "?"),
                        }
                    )

            context = "\n\n---\n\n".join(context_parts)

            visual_context = ""
            if state.get("image_descriptions"):
                descs = "\n".join(
                    f"- {d}" for d in state["image_descriptions"]
                )
                visual_context = f"## Visual Content Analysis\n{descs}\n\n"

            t0 = time.time()
            answer = self._answer_chain.invoke(
                {
                    "query": state["query"],
                    "context": context or "No relevant passages were retrieved.",
                    "visual_context": visual_context,
                }
            )
            logger.info(f"[Orchestrator] Generate took {time.time()-t0:.2f}s")

            return {
                **state,
                "answer": answer,
                "citations": citations,
                "iterations": state.get("iterations", 0) + 1,
            }

        except Exception as e:
            logger.error(f"[Orchestrator] Generate failed: {e}")
            return {
                **state,
                "answer": f"Error generating answer: {e}",
                "citations": [],
                "iterations": state.get("iterations", 0) + 1,
                "error": f"Generation error: {e}",
            }

    def _node_verify(self, state: AgentState) -> AgentState:
        """Node 5: Verify faithfulness; set should_retry if below threshold."""
        try:
            t0 = time.time()
            result = self._verifier.verify(
                answer=state.get("answer", ""),
                chunks=state.get("chunks", []),
                question=state.get("query", ""),
            )
            should_retry = (
                result.should_retry
                and state.get("iterations", 0) < self._max_iterations
            )
            logger.info(
                f"[Orchestrator] Verify took {time.time()-t0:.2f}s → "
                f"confidence={result.score:.2f}, retry={should_retry}"
            )
            return {
                **state,
                "confidence": result.score,
                "verification_issues": result.issues,
                "should_retry": should_retry,
            }
        except Exception as e:
            logger.error(f"[Orchestrator] Verify failed: {e}")
            return {
                **state,
                "confidence": 0.5,
                "verification_issues": [f"Verification error: {e}"],
                "should_retry": False,
            }

    # ── Routing ────────────────────────────────────────────────────────────────

    @staticmethod
    def _route_after_verify(state: AgentState) -> str:
        """Decides whether to loop back for retrieval or finalize."""
        if state.get("should_retry", False):
            return "retrieve"  # loop back
        return END

    # ── Graph Assembly ─────────────────────────────────────────────────────────

    def _build_graph(self) -> Any:
        workflow = StateGraph(AgentState)

        workflow.add_node("rewrite", self._node_rewrite)
        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("multimodal", self._node_multimodal)
        workflow.add_node("generate", self._node_generate)
        workflow.add_node("verify", self._node_verify)

        workflow.set_entry_point("rewrite")
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("retrieve", "multimodal")
        workflow.add_edge("multimodal", "generate")
        workflow.add_edge("generate", "verify")
        workflow.add_conditional_edges(
            "verify",
            self._route_after_verify,
            {"retrieve": "retrieve", END: END},
        )

        return workflow.compile()

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, query: str) -> FinalAnswer:
        """Execute the full multi-agent reasoning loop for a query.

        Args:
            query: The user's natural-language question.

        Returns:
            :class:`FinalAnswer` with answer, citations, confidence, and metadata.
        """
        initial_state: AgentState = {
            "query": query,
            "sub_queries": [],
            "chunks": [],
            "image_descriptions": [],
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "verification_issues": [],
            "iterations": 0,
            "should_retry": False,
            "collection_name": self._collection_name,
            "error": None,
        }

        final_state = self._graph.invoke(initial_state)

        return FinalAnswer(
            answer=final_state.get("answer", ""),
            citations=final_state.get("citations", []),
            confidence=final_state.get("confidence", 0.0),
            iterations=final_state.get("iterations", 1),
            sub_queries=final_state.get("sub_queries", [query]),
            chunks=final_state.get("chunks", []),
        )
