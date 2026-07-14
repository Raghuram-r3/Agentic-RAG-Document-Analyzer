"""
agents/query_rewriter.py
------------------------
Rewrites and decomposes a user query into focused sub-queries using GPT-4o,
improving retrieval precision for complex or multi-hop questions.
"""

from __future__ import annotations

import os
from typing import Any

from .llm_factory import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tenacity import retry, stop_after_attempt, wait_exponential

_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
_MAX_REWRITES = int(os.getenv("MAX_QUERY_REWRITES", "3"))

_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an expert query reformulator for a document retrieval system. "
                "Your task is to decompose or rephrase a user question into {max_rewrites} "
                "self-contained, specific sub-questions that together cover the full intent of "
                "the original question. Each sub-question should be independently answerable "
                "from the document corpus.\n\n"
                "Respond with ONLY the sub-questions, one per line, no numbering, no preamble."
            ),
        ),
        ("human", "Original question: {query}"),
    ]
)


class QueryRewriter:
    """Decomposes multi-hop queries into targeted sub-queries.

    Args:
        model:       LLM model name (default from env ``LLM_MODEL``).
        max_rewrites: Max number of sub-queries to generate.
    """

    def __init__(
        self,
        model: str = _LLM_MODEL,
        max_rewrites: int = _MAX_REWRITES,
    ) -> None:
        self._max_rewrites = max_rewrites
        self._llm = get_llm(temperature=0.2)
        self._chain = _REWRITE_PROMPT | self._llm | StrOutputParser()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def rewrite(self, query: str) -> list[str]:
        """Generate sub-queries from the original query.

        Args:
            query: The raw user question.

        Returns:
            List of 1–{max_rewrites} sub-query strings. Always includes the
            original query as the first element as a fallback.
        """
        raw = self._chain.invoke(
            {"query": query, "max_rewrites": self._max_rewrites}
        )
        # Parse lines, strip empty / whitespace-only results
        sub_queries = [line.strip() for line in raw.splitlines() if line.strip()]

        if not sub_queries:
            return [query]

        # Always include original query so nothing is lost
        if query not in sub_queries:
            sub_queries.insert(0, query)

        return sub_queries[: self._max_rewrites + 1]
