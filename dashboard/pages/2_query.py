"""
dashboard/pages/2_query.py
---------------------------
Interactive Q&A interface — modern chat-style layout with confidence 
gauges, source cards, reasoning transparency, and chunk previews.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Query | Agentic RAG", page_icon="💬", layout="wide")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 10px 0 5px 0;">
    <div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 4px;">
        Multi-Agent Q&A
    </div>
    <h1 style="margin: 0; font-size: 2rem; font-weight: 700;">
        💬 Document Intelligence
    </h1>
    <p style="color: #8b949e; font-size: 0.92rem; margin-top: 4px;">
        Ask complex, multi-hop questions — 4 AI agents collaborate to find, analyze, and verify answers.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Guard: check documents are indexed ────────────────────────────────────────
if not st.session_state.get("ingestion_done", False):
    st.markdown("""
    <div style="padding: 20px 24px; background: rgba(234,179,8,0.08); 
                border: 1px solid rgba(234,179,8,0.2); border-radius: 12px; margin: 20px 0;">
        <div style="font-size: 1.05rem; font-weight: 600; color: #eab308; margin-bottom: 6px;">
            ⚠️ No Documents Indexed
        </div>
        <div style="color: #8b949e; font-size: 0.9rem;">
            Head to the <strong>📄 Upload</strong> page to ingest your documents before querying.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Sidebar Example Prompts ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="color: #6366f1; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; 
                letter-spacing: 1px; margin-bottom: 10px;">
        Quick Prompts
    </div>
    """, unsafe_allow_html=True)

    examples = [
        "What are the key findings?",
        "Compare risk factors across all docs",
        "Summarize compliance requirements",
        "What entities appear most frequently?",
        "What do the charts show about trends?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex[:20]}"):
            st.session_state["_example_query"] = ex

# ── Query Input ────────────────────────────────────────────────────────────────
default_query = st.session_state.pop("_example_query", "")
query = st.text_area(
    "Your question",
    value=default_query,
    height=90,
    placeholder="e.g. What are the main risk factors mentioned in the report?",
    label_visibility="collapsed",
)

run = st.button("🔍 Analyze", type="primary", disabled=not query.strip(), use_container_width=True)

if run and query.strip():
    from orchestrator.orchestrator import Orchestrator

    collection = st.session_state.get("collection_name", "rag_documents")
    orchestrator = Orchestrator(collection_name=collection)

    with st.spinner("🤔 Agents reasoning…"):
        try:
            result = orchestrator.run(query.strip())
        except Exception as e:
            st.error(f"Orchestrator error: {e}")
            st.stop()

    # Persist to session
    st.session_state.last_answer = result.answer
    st.session_state.last_citations = result.citations
    st.session_state.last_confidence = result.confidence
    st.session_state.last_iterations = result.iterations
    # Store scored chunks for the Audit page (different from ingestion chunks which have score=0)
    st.session_state.last_chunks = result.chunks

    # ── Answer Card ────────────────────────────────────────────────────────────
    conf = result.confidence
    if conf >= 0.85:
        conf_color = "#22c55e"
        conf_bg = "rgba(34,197,94,0.08)"
        conf_label = "HIGH"
    elif conf >= 0.65:
        conf_color = "#eab308"
        conf_bg = "rgba(234,179,8,0.08)"
        conf_label = "MEDIUM"
    else:
        conf_color = "#ef4444"
        conf_bg = "rgba(239,68,68,0.08)"
        conf_label = "LOW"

    st.markdown(f"""
    <div style="padding: 24px; background: rgba(22,27,34,0.7); 
                border: 1px solid rgba(99,102,241,0.15); border-radius: 16px; 
                margin: 20px 0; backdrop-filter: blur(10px);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px;">
            <div style="color: #6366f1; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">
                Generated Answer
            </div>
            <div style="display: flex; gap: 12px; align-items: center;">
                <div style="padding: 4px 12px; background: {conf_bg}; border: 1px solid {conf_color}33; 
                            border-radius: 999px; font-size: 0.75rem; font-weight: 600; color: {conf_color};">
                    {conf_label} · {conf:.0%}
                </div>
                <div style="padding: 4px 12px; background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.15); 
                            border-radius: 999px; font-size: 0.75rem; color: #a78bfa;">
                    {result.iterations} iteration{'s' if result.iterations != 1 else ''}
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(result.answer)

    # ── Source Citations ───────────────────────────────────────────────────────
    if result.citations:
        st.markdown("""
        <div style="color: #6366f1; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; 
                    letter-spacing: 1px; margin: 24px 0 10px 0;">
            Source Citations
        </div>
        """, unsafe_allow_html=True)

        cite_cols = st.columns(min(len(result.citations), 4))
        for i, (col, cit) in enumerate(zip(cite_cols, result.citations)):
            with col:
                fname = cit.get('filename', cit.get('source', 'Unknown'))
                page = cit.get('page', '?')
                st.markdown(f"""
                <div style="padding: 12px 16px; background: rgba(99,102,241,0.06); 
                            border: 1px solid rgba(99,102,241,0.12); border-radius: 10px;
                            height: 100%;">
                    <div style="color: #a78bfa; font-size: 0.72rem; font-weight: 600;">
                        SOURCE {i+1}
                    </div>
                    <div style="color: #e2e8f0; font-size: 0.9rem; font-weight: 500; margin-top: 4px;">
                        📄 {fname}
                    </div>
                    <div style="color: #8b949e; font-size: 0.8rem; margin-top: 2px;">
                        Page {page}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Agent Reasoning ────────────────────────────────────────────────────────
    with st.expander("🔬 Agent Reasoning Steps", expanded=False):
        st.markdown("""
        <div style="color: #6366f1; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; 
                    letter-spacing: 1px; margin-bottom: 10px;">Sub-Queries Generated</div>
        """, unsafe_allow_html=True)

        for i, sq in enumerate(result.sub_queries, 1):
            st.markdown(f"""
            <div style="padding: 8px 14px; background: rgba(99,102,241,0.06); 
                        border-left: 3px solid #6366f1; border-radius: 0 8px 8px 0; 
                        margin: 4px 0; color: #c9d1d9; font-size: 0.88rem;">
                <span style="color: #6366f1; font-weight: 600;">Q{i}</span> &nbsp; {sq}
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="display: flex; gap: 20px; margin-top: 16px; flex-wrap: wrap;">
            <div style="color: #8b949e; font-size: 0.85rem;">
                <span style="color: #a78bfa; font-weight: 600;">{len(result.chunks)}</span> chunks retrieved
            </div>
            <div style="color: #8b949e; font-size: 0.85rem;">
                <span style="color: #a78bfa; font-weight: 600;">{result.iterations}</span> reasoning iteration{'s' if result.iterations != 1 else ''}
            </div>
            <div style="color: #8b949e; font-size: 0.85rem;">
                <span style="color: #a78bfa; font-weight: 600;">{conf:.0%}</span> confidence
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Retrieved Context Chunks ───────────────────────────────────────────────
    with st.expander("📚 Retrieved Context Chunks", expanded=False):
        for i, chunk in enumerate(result.chunks[:6], 1):
            meta = chunk.get("metadata", {})
            score = chunk.get("score", 0)

            # Score color
            if score > 0.03:
                score_color = "#22c55e"
            elif score > 0.015:
                score_color = "#eab308"
            else:
                score_color = "#8b949e"

            st.markdown(f"""
            <div style="padding: 14px 18px; background: rgba(22,27,34,0.5); 
                        border: 1px solid rgba(99,102,241,0.1); border-radius: 10px; 
                        margin: 8px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div style="color: #c9d1d9; font-size: 0.82rem; font-weight: 500;">
                        Chunk {i} — <span style="color: #a78bfa;">{os.path.basename(meta.get('source', 'unknown'))}</span> p.{meta.get('page', '?')}
                    </div>
                    <div style="color: {score_color}; font-size: 0.78rem; font-weight: 600; 
                                padding: 2px 8px; background: {score_color}15; border-radius: 4px;">
                        {score:.4f}
                    </div>
                </div>
                <div style="color: #8b949e; font-size: 0.82rem; line-height: 1.5; 
                            font-family: 'Inter', monospace;">
                    {chunk.get("text", "")[:350]}{'…' if len(chunk.get("text", "")) > 350 else ''}
                </div>
            </div>
            """, unsafe_allow_html=True)
