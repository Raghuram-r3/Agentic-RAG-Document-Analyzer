"""
agents/verifier.py
------------------
Verifies the faithfulness and completeness of a generated answer against
retrieved source chunks using an LLM as judge. Issues a retry signal
when confidence is below the configured threshold.

Improvements over v1:
- Full chunk text (up to 500 chars each) and up to 8 chunks for verification
- Multi-dimension scoring: faithfulness + completeness + relevance
- More robust JSON parsing with multiple fallback strategies
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

from .llm_factory import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
_CONFIDENCE_THRESHOLD = float(os.getenv("VERIFIER_CONFIDENCE_THRESHOLD", "0.7"))

_VERIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict factual verifier for a RAG system. "
                "Given an answer and the retrieved source passages, evaluate the answer "
                "on THREE dimensions:\n\n"
                "1. **Faithfulness** (0.0–1.0): Fraction of answer claims directly supported "
                "by the provided passages. Do NOT penalise for missing information "
                "unless the answer makes unsupported claims.\n"
                "2. **Completeness** (0.0–1.0): How much of the relevant information from "
                "the passages is reflected in the answer.\n"
                "3. **Relevance** (0.0–1.0): How well the answer addresses the original question.\n\n"
                "Respond with a JSON object and nothing else:\n"
                '{{"faithfulness": <float 0-1>, "completeness": <float 0-1>, '
                '"relevance": <float 0-1>, "score": <float 0-1, weighted average>, '
                '"issues": ["<issue1>", ...], "summary": "<one sentence>"}}'
            ),
        ),
        (
            "human",
            (
                "## Original Question\n{question}\n\n"
                "## Retrieved Passages\n{passages}\n\n"
                "## Generated Answer\n{answer}\n\n"
                "Evaluate the answer and respond with JSON only."
            ),
        ),
    ]
)


@dataclass
class VerificationResult:
    """Result of the verification step.

    Attributes:
        score:         Overall faithfulness score (0.0 – 1.0).
        faithfulness:  Fraction of claims supported (0.0 – 1.0).
        completeness:  Fraction of relevant info captured (0.0 – 1.0).
        relevance:     How well the answer addresses the question (0.0 – 1.0).
        issues:        List of unsupported claim descriptions.
        summary:       One-sentence verdict from the LLM.
        should_retry:  True if score is below the configured threshold.
    """

    score: float
    faithfulness: float
    completeness: float
    relevance: float
    issues: list[str]
    summary: str
    should_retry: bool


class Verifier:
    """LLM-as-judge agent for multi-dimensional answer verification.

    Args:
        model:      LLM model for verification (default from env).
        threshold:  Minimum overall score before requesting a retry.
    """

    def __init__(
        self,
        model: str = _LLM_MODEL,
        threshold: float = _CONFIDENCE_THRESHOLD,
    ) -> None:
        self._threshold = threshold
        self._llm = get_llm(temperature=0.0)
        self._chain = _VERIFY_PROMPT | self._llm | StrOutputParser()

    @staticmethod
    def _extract_json(raw: str) -> dict:
        """Robustly extract JSON from LLM output, handling markdown fences
        and other formatting quirks."""
        # Strip markdown fences
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Fallback: find the first {...} block in the text
        match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse JSON from: {raw[:200]}")

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        reraise=True,
    )
    def verify(
        self,
        answer: str,
        chunks: list[dict],
        question: str = "",
    ) -> VerificationResult:
        """Score the answer against the retrieved chunks.

        Args:
            answer:   The LLM-generated answer to verify.
            chunks:   Retrieved context chunks (dicts with ``text`` key).
            question: The original user question (for relevance scoring).

        Returns:
            :class:`VerificationResult` with multi-dimensional scores.
        """
        # Build a comprehensive passages block — more context = better verification
        passages = "\n\n---\n\n".join(
            f"[Source: {c.get('metadata', {}).get('source', 'unknown')}, "
            f"Page {c.get('metadata', {}).get('page', '?')}]\n"
            f"{c.get('text', '')[:500]}"
            for c in chunks[:8]  # increased from 5 to 8 chunks
        )

        try:
            raw = self._chain.invoke({
                "passages": passages,
                "answer": answer,
                "question": question or "(not provided)",
            })

            data = self._extract_json(raw)

            faithfulness = float(data.get("faithfulness", data.get("score", 0.5)))
            completeness = float(data.get("completeness", 0.5))
            relevance = float(data.get("relevance", 0.5))
            # Weighted average: faithfulness matters most
            score = float(data.get(
                "score",
                faithfulness * 0.5 + completeness * 0.25 + relevance * 0.25,
            ))
            issues = data.get("issues", [])
            summary = data.get("summary", "No summary provided.")

        except Exception as e:
            logger.warning(f"[Verifier] Parsing failed: {e}")
            score = 0.5
            faithfulness = 0.5
            completeness = 0.5
            relevance = 0.5
            issues = [f"Verification parsing error: {e}"]
            summary = "Could not parse verification response."

        return VerificationResult(
            score=score,
            faithfulness=faithfulness,
            completeness=completeness,
            relevance=relevance,
            issues=issues,
            summary=summary,
            should_retry=score < self._threshold,
        )
