"""
tests/test_agents.py
---------------------
Unit tests for agent modules. All LLM calls and Qwen model loading
are mocked to avoid requiring API keys or GPU in CI.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestQueryRewriter:
    @patch("agents.query_rewriter.get_llm")
    def test_rewrite_returns_list(self, mock_get_llm):
        """QueryRewriter.rewrite should always return a non-empty list."""
        mock_instance = MagicMock()
        mock_get_llm.return_value = mock_instance
        # Simulate chain invoke returning two sub-queries
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "What is RAG?\nWho uses RAG in healthcare?"
        with patch("agents.query_rewriter._REWRITE_PROMPT") as mock_prompt:
            mock_prompt.__or__ = lambda self, other: mock_chain
            from agents.query_rewriter import QueryRewriter
            rw = QueryRewriter.__new__(QueryRewriter)
            rw._max_rewrites = 3
            rw._chain = mock_chain
            result = rw.rewrite("Tell me about RAG in healthcare")
        assert isinstance(result, list)
        assert len(result) >= 1

    @patch("agents.query_rewriter.get_llm")
    def test_rewrite_includes_original(self, mock_get_llm):
        """Original query should always appear in output."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "sub query one\nsub query two"
        from agents.query_rewriter import QueryRewriter
        rw = QueryRewriter.__new__(QueryRewriter)
        rw._max_rewrites = 3
        rw._chain = mock_chain
        original = "My original question"
        result = rw.rewrite(original)
        assert original in result


class TestVerifier:
    @patch("agents.verifier.get_llm")
    def test_verify_returns_verification_result(self, mock_get_llm):
        """Verifier.verify should return a VerificationResult."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = (
            '{"score": 0.85, "issues": [], "summary": "Highly faithful."}'
        )
        from agents.verifier import Verifier, VerificationResult
        v = Verifier.__new__(Verifier)
        v._threshold = 0.7
        v._chain = mock_chain
        result = v.verify(
            answer="The study found a 15% improvement.",
            chunks=[{"text": "A 15% improvement was recorded.", "metadata": {"source": "doc.pdf", "page": 1}}],
        )
        assert isinstance(result, VerificationResult)
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.should_retry, bool)

    @patch("agents.verifier.get_llm")
    def test_verify_should_retry_when_low_score(self, mock_get_llm):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = (
            '{"score": 0.4, "issues": ["Unsupported claim"], "summary": "Low faithfulness."}'
        )
        from agents.verifier import Verifier
        v = Verifier.__new__(Verifier)
        v._threshold = 0.7
        v._chain = mock_chain
        result = v.verify("Some answer", [{"text": "Context", "metadata": {}}])
        assert result.should_retry is True

    @patch("agents.verifier.get_llm")
    def test_verify_no_retry_when_high_score(self, mock_get_llm):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = (
            '{"score": 0.95, "issues": [], "summary": "Excellent."}'
        )
        from agents.verifier import Verifier
        v = Verifier.__new__(Verifier)
        v._threshold = 0.7
        v._chain = mock_chain
        result = v.verify("Good answer", [{"text": "Context", "metadata": {}}])
        assert result.should_retry is False


class TestMultimodalAnalyzer:
    @patch("agents.multimodal_analyzer._load_model")
    def test_fallback_when_model_unavailable(self, mock_load):
        """When model is None (not loaded), fallback stub is returned."""
        import agents.multimodal_analyzer as ma
        ma._model = None
        ma._processor = None
        ma._model_loaded = True

        analyzer = ma.MultimodalAnalyzer.__new__(ma.MultimodalAnalyzer)
        result = analyzer.analyze_page_image(b"fake_image_bytes", "Describe this chart.")
        assert "model unavailable" in result.lower() or "visual content" in result.lower()
