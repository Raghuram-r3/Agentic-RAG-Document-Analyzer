"""
dashboard/pages/1_upload.py
----------------------------
Document upload and ingestion page — modern UI with pipeline visualization,
step indicators, and live progress feedback.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from ingestion.loader import load_document
from ingestion.chunker import chunk_documents
from ingestion.embedder import embed_and_store, list_collections
from ingestion.entity_extractor import extract_entities, save_entity_map

st.set_page_config(page_title="Upload | Agentic RAG", page_icon="📄", layout="wide")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 10px 0 5px 0;">
    <div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 4px;">
        Ingestion Pipeline
    </div>
    <h1 style="margin: 0; font-size: 2rem; font-weight: 700;">
        📄 Upload Documents
    </h1>
    <p style="color: #8b949e; font-size: 0.92rem; margin-top: 4px;">
        Drag and drop PDFs or DOCX files — the pipeline extracts text, images, 
        builds embeddings, and creates a knowledge graph automatically.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Pipeline Steps Indicator ───────────────────────────────────────────────────
st.markdown("""
<div style="display: flex; gap: 12px; margin: 16px 0 24px 0; flex-wrap: wrap;">
    <div style="display: flex; align-items: center; gap: 8px; padding: 8px 14px; 
                background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15); 
                border-radius: 8px; font-size: 0.82rem; color: #c9d1d9;">
        <span style="color: #6366f1; font-weight: 700;">1</span> Parse Document
    </div>
    <div style="color: #4a5568; display:flex; align-items:center;">→</div>
    <div style="display: flex; align-items: center; gap: 8px; padding: 8px 14px; 
                background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15); 
                border-radius: 8px; font-size: 0.82rem; color: #c9d1d9;">
        <span style="color: #8b5cf6; font-weight: 700;">2</span> Chunk Text
    </div>
    <div style="color: #4a5568; display:flex; align-items:center;">→</div>
    <div style="display: flex; align-items: center; gap: 8px; padding: 8px 14px; 
                background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15); 
                border-radius: 8px; font-size: 0.82rem; color: #c9d1d9;">
        <span style="color: #a78bfa; font-weight: 700;">3</span> Embed & Store
    </div>
    <div style="color: #4a5568; display:flex; align-items:center;">→</div>
    <div style="display: flex; align-items: center; gap: 8px; padding: 8px 14px; 
                background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15); 
                border-radius: 8px; font-size: 0.82rem; color: #c9d1d9;">
        <span style="color: #c084fc; font-weight: 700;">4</span> Extract Entities
    </div>
</div>
""", unsafe_allow_html=True)

# ── Upload Area ────────────────────────────────────────────────────────────────
col_upload, col_config = st.columns([3, 1])

with col_upload:
    uploaded = st.file_uploader(
        "Drop your documents here",
        type=["pdf", "docx", "doc"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

with col_config:
    collection_name = st.text_input(
        "Collection",
        value=st.session_state.get("collection_name", "rag_documents"),
        help="ChromaDB vector store collection name.",
    )

# ── File Preview ───────────────────────────────────────────────────────────────
if uploaded:
    st.markdown(f"""
    <div style="padding: 10px 16px; background: rgba(99,102,241,0.06); 
                border: 1px solid rgba(99,102,241,0.12); border-radius: 10px; 
                margin: 8px 0 16px 0;">
        <div style="color: #8b949e; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 6px;">
            {len(uploaded)} file{'s' if len(uploaded) > 1 else ''} selected
        </div>
        <div style="color: #c9d1d9; font-size: 0.88rem;">
            {' · '.join(f.name for f in uploaded)}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Ingest Button ──────────────────────────────────────────────────────────────
if st.button("⚡ Start Ingestion", disabled=not uploaded, type="primary", use_container_width=True):
    st.session_state.collection_name = collection_name
    all_chunks = []
    progress = st.progress(0, text="Initializing pipeline…")
    status = st.empty()

    total_files = len(uploaded)

    for file_idx, uploaded_file in enumerate(uploaded):
        suffix = os.path.splitext(uploaded_file.name)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        pct_base = int((file_idx / total_files) * 80)

        # Step 1: Load
        status.info(f"📖 **Step 1/4** — Parsing `{uploaded_file.name}`…")
        progress.progress(pct_base + 5, text=f"Parsing {uploaded_file.name}")
        try:
            pages = load_document(tmp_path)
        except Exception as e:
            st.error(f"❌ Failed to parse `{uploaded_file.name}`: {e}")
            continue
        finally:
            os.unlink(tmp_path)

        # Step 2: Chunk
        status.info(f"✂️ **Step 2/4** — Chunking `{uploaded_file.name}`…")
        progress.progress(pct_base + 15, text="Chunking text…")
        chunks = chunk_documents(pages)

        # Fix source metadata to use the display filename
        for c in chunks:
            c.metadata["source"] = uploaded_file.name

        all_chunks.extend(chunks)

        image_count = sum(len(p.get("image_paths", [])) for p in pages)
        st.markdown(f"""
        <div style="padding: 8px 14px; background: rgba(34,197,94,0.08); 
                    border: 1px solid rgba(34,197,94,0.15); border-radius: 8px; 
                    margin: 6px 0; color: #c9d1d9; font-size: 0.88rem;">
            ✅ <strong>{uploaded_file.name}</strong> — 
            {len(pages)} pages · {len(chunks)} chunks · {image_count} images
        </div>
        """, unsafe_allow_html=True)

    if all_chunks:
        # Step 3: Embed & Store
        status.info("🔢 **Step 3/4** — Embedding and storing in vector database…")
        progress.progress(85, text="Generating embeddings…")
        chunk_dicts = [
            {"id": c.id, "text": c.text, "metadata": c.metadata} for c in all_chunks
        ]
        total_stored = embed_and_store(all_chunks, collection_name=collection_name)

        # Step 4: Entity Extraction
        status.info("🏷️ **Step 4/4** — Extracting named entities for knowledge graph…")
        progress.progress(93, text="Running NER extraction…")
        try:
            entity_map = extract_entities(all_chunks)
            save_entity_map(entity_map)
            st.session_state.entity_map = entity_map
            entity_count = len(entity_map.entities)
        except Exception as e:
            entity_map = None
            entity_count = 0
            st.warning(f"Entity extraction skipped: {e}")

        progress.progress(100, text="Pipeline complete!")
        status.empty()

        # Success summary
        st.markdown(f"""
        <div style="padding: 16px 20px; background: linear-gradient(135deg, rgba(34,197,94,0.08) 0%, rgba(34,197,94,0.03) 100%); 
                    border: 1px solid rgba(34,197,94,0.2); border-radius: 12px; margin: 16px 0;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #22c55e; margin-bottom: 8px;">
                ✅ Ingestion Complete
            </div>
            <div style="display: flex; gap: 24px; flex-wrap: wrap;">
                <div>
                    <div style="color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px;">Chunks Indexed</div>
                    <div style="color: #e2e8f0; font-size: 1.3rem; font-weight: 700;">{total_stored}</div>
                </div>
                <div>
                    <div style="color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px;">Entities Found</div>
                    <div style="color: #e2e8f0; font-size: 1.3rem; font-weight: 700;">{entity_count}</div>
                </div>
                <div>
                    <div style="color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px;">Collection</div>
                    <div style="color: #a78bfa; font-size: 1rem; font-weight: 600;">{collection_name}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.session_state.ingestion_done = True
        st.session_state.chunks = chunk_dicts

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# ── Existing Collections ───────────────────────────────────────────────────────
st.markdown("""
<div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; 
            letter-spacing: 1.2px; margin-bottom: 8px;">
    Existing Collections
</div>
""", unsafe_allow_html=True)

try:
    cols = list_collections()
    if cols:
        for c in cols:
            st.markdown(f"""
            <div style="padding: 8px 14px; background: rgba(99,102,241,0.05); 
                        border: 1px solid rgba(99,102,241,0.1); border-radius: 8px; 
                        margin: 4px 0; color: #c9d1d9; font-size: 0.88rem;
                        display: flex; align-items: center; gap: 8px;">
                <span style="color: #6366f1;">●</span> {c}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No collections found. Upload a document to create one.")
except Exception as e:
    st.warning(f"Could not list collections: {e}")
