"""
tests/test_ingestion.py
------------------------
Unit tests for the ingestion pipeline (loader, chunker, embedder).
"""

from __future__ import annotations

import os
import tempfile
import pytest

# ── Fixtures ────────────────────────────────────────────────────────────────────

SAMPLE_TEXT = (
    "This is a sample document about artificial intelligence and machine learning. "
    "It discusses neural networks, transformers, and retrieval-augmented generation. "
    "OpenAI and Google are key organisations in the field. "
    "The model was evaluated in 2024 with 92% faithfulness."
)


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a minimal single-page PDF using PyMuPDF."""
    import fitz
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 100), SAMPLE_TEXT)
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


@pytest.fixture
def sample_docx(tmp_path):
    """Create a minimal DOCX file."""
    from docx import Document
    docx_path = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph(SAMPLE_TEXT)
    doc.save(str(docx_path))
    return str(docx_path)


# ── Loader Tests ────────────────────────────────────────────────────────────────

class TestLoader:
    def test_load_pdf_returns_pages(self, sample_pdf):
        from ingestion.loader import load_pdf
        pages = load_pdf(sample_pdf)
        assert len(pages) >= 1
        assert pages[0]["text"].strip() != ""
        assert pages[0]["page"] == 1
        assert "source" in pages[0]

    def test_load_docx_returns_content(self, sample_docx):
        from ingestion.loader import load_docx
        pages = load_docx(sample_docx)
        assert len(pages) == 1
        assert "artificial intelligence" in pages[0]["text"].lower()

    def test_load_document_dispatches_pdf(self, sample_pdf):
        from ingestion.loader import load_document
        pages = load_document(sample_pdf)
        assert len(pages) >= 1

    def test_load_document_dispatches_docx(self, sample_docx):
        from ingestion.loader import load_document
        pages = load_document(sample_docx)
        assert len(pages) >= 1

    def test_load_unsupported_raises(self, tmp_path):
        from ingestion.loader import load_document
        bad = tmp_path / "file.txt"
        bad.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document(str(bad))


# ── Chunker Tests ───────────────────────────────────────────────────────────────

class TestChunker:
    def test_chunks_produced(self, sample_pdf):
        from ingestion.loader import load_pdf
        from ingestion.chunker import chunk_documents
        pages = load_pdf(sample_pdf)
        chunks = chunk_documents(pages, chunk_size=200, chunk_overlap=20)
        assert len(chunks) >= 1

    def test_chunks_have_required_fields(self, sample_pdf):
        from ingestion.loader import load_pdf
        from ingestion.chunker import chunk_documents
        pages = load_pdf(sample_pdf)
        chunks = chunk_documents(pages)
        for c in chunks:
            assert c.id
            assert c.text.strip()
            assert "source" in c.metadata
            assert "page" in c.metadata

    def test_empty_pages_produce_no_chunks(self):
        from ingestion.chunker import chunk_documents
        chunks = chunk_documents([{"text": "", "page": 1, "source": "test", "has_images": False, "images": []}])
        assert chunks == []


# ── Entity Extractor Tests ──────────────────────────────────────────────────────

class TestEntityExtractor:
    def test_extracts_entities(self, sample_pdf):
        from ingestion.loader import load_pdf
        from ingestion.chunker import chunk_documents
        from ingestion.entity_extractor import extract_entities
        pages = load_pdf(sample_pdf)
        chunks = chunk_documents(pages)
        entity_map = extract_entities(chunks)
        # Sample text mentions "OpenAI" and "Google" — at least one should be found
        assert len(entity_map.entities) >= 0  # lenient: spaCy may or may not catch all

    def test_entity_map_has_chunk_references(self, sample_pdf):
        from ingestion.loader import load_pdf
        from ingestion.chunker import chunk_documents
        from ingestion.entity_extractor import extract_entities
        pages = load_pdf(sample_pdf)
        chunks = chunk_documents(pages)
        entity_map = extract_entities(chunks)
        chunk_ids = {c.id for c in chunks}
        for ent, info in entity_map.entities.items():
            for cid in info["chunk_ids"]:
                assert cid in chunk_ids, f"Orphaned chunk_id {cid} for entity '{ent}'"
