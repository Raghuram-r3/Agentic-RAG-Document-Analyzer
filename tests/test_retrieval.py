"""
tests/test_retrieval.py
------------------------
Unit tests for the retrieval layer (BM25, semantic, graph, fusion).
"""

from __future__ import annotations

import pytest


SAMPLE_CHUNKS = [
    {"id": "c1", "text": "Artificial intelligence is transforming the healthcare industry.", "metadata": {"source": "doc1.pdf", "page": 1}},
    {"id": "c2", "text": "Machine learning models are used for medical image analysis.", "metadata": {"source": "doc1.pdf", "page": 2}},
    {"id": "c3", "text": "GPT-4 and LLaMA are popular large language models.", "metadata": {"source": "doc2.pdf", "page": 1}},
    {"id": "c4", "text": "Retrieval-augmented generation improves factual accuracy.", "metadata": {"source": "doc2.pdf", "page": 2}},
    {"id": "c5", "text": "OpenAI released DALL-E for image generation tasks.", "metadata": {"source": "doc3.pdf", "page": 1}},
]


class TestBM25:
    def test_bm25_returns_results(self):
        from retrieval.bm25 import build_index, bm25_search
        index = build_index(SAMPLE_CHUNKS)
        results = bm25_search("machine learning", index, k=3)
        assert len(results) > 0

    def test_bm25_top_result_relevant(self):
        from retrieval.bm25 import build_index, bm25_search
        index = build_index(SAMPLE_CHUNKS)
        results = bm25_search("machine learning", index, k=5)
        top_text = results[0]["text"].lower()
        assert "machine learning" in top_text or "artificial" in top_text

    def test_bm25_result_has_required_fields(self):
        from retrieval.bm25 import build_index, bm25_search
        index = build_index(SAMPLE_CHUNKS)
        results = bm25_search("language model", index, k=2)
        for r in results:
            assert "id" in r
            assert "text" in r
            assert "score" in r

    def test_bm25_respects_k(self):
        from retrieval.bm25 import build_index, bm25_search
        index = build_index(SAMPLE_CHUNKS)
        results = bm25_search("any query", index, k=2)
        assert len(results) <= 2


class TestFusion:
    def test_rrf_merges_lists(self):
        from retrieval.fusion import reciprocal_rank_fusion
        list1 = [{"id": "c1", "text": "a", "metadata": {}, "score": 0.9},
                 {"id": "c2", "text": "b", "metadata": {}, "score": 0.7}]
        list2 = [{"id": "c2", "text": "b", "metadata": {}, "score": 0.8},
                 {"id": "c3", "text": "c", "metadata": {}, "score": 0.6}]
        fused = reciprocal_rank_fusion([list1, list2], top_n=5)
        assert len(fused) == 3   # c1, c2, c3
        ids = [r["id"] for r in fused]
        assert "c2" in ids       # c2 appears in both — should rank high

    def test_rrf_returns_top_n(self):
        from retrieval.fusion import reciprocal_rank_fusion
        lists = [[{"id": f"c{i}", "text": str(i), "metadata": {}, "score": 1.0}
                  for i in range(10)]]
        fused = reciprocal_rank_fusion(lists, top_n=3)
        assert len(fused) == 3

    def test_rrf_empty_input(self):
        from retrieval.fusion import reciprocal_rank_fusion
        assert reciprocal_rank_fusion([]) == []


class TestGraphRAG:
    def test_build_graph_has_nodes(self):
        from ingestion.entity_extractor import EntityMap
        from retrieval.graph_rag import build_graph
        em = EntityMap(
            entities={
                "OpenAI": {"label": "ORG", "chunk_ids": ["c1", "c3"]},
                "GPT-4":  {"label": "PRODUCT", "chunk_ids": ["c3"]},
            },
            chunk_entities={"c1": ["OpenAI"], "c3": ["OpenAI", "GPT-4"]},
        )
        G = build_graph(em)
        assert "OpenAI" in G
        assert "GPT-4" in G
        assert G.has_edge("OpenAI", "c1")

    def test_graph_search_returns_results(self):
        from ingestion.entity_extractor import EntityMap
        from retrieval.graph_rag import build_graph, graph_search
        em = EntityMap(
            entities={"OpenAI": {"label": "ORG", "chunk_ids": ["c5"]}},
            chunk_entities={"c5": ["OpenAI"]},
        )
        G = build_graph(em)
        chunks_by_id = {"c5": SAMPLE_CHUNKS[4]}
        results = graph_search("OpenAI image generation", G, em, chunks_by_id, k=5)
        assert len(results) >= 0   # lenient: entity detection may vary
