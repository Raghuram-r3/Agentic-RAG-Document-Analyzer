"""
dashboard/app.py
----------------
Main Streamlit entry point — sleek dark-themed dashboard for the
Agentic RAG Document Analyzer.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import os

# Ensure project root is importable from any working directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Document Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium Dark Theme CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Google Font ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ─────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1117 50%, #0a0f1e 100%);
}

/* ── Sidebar ────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.12);
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: #c9d1d9 !important;
    font-size: 0.9rem;
}

/* ── Cards / Containers ─────────────────────────────────────────── */
div[data-testid="stExpander"],
div[data-testid="stForm"] {
    background: rgba(22, 27, 34, 0.7) !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(10px);
}

/* ── Metric cards ───────────────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.08) 0%, rgba(139, 92, 246, 0.05) 100%);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 12px;
    padding: 16px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.4);
}
div[data-testid="stMetric"] label {
    color: #8b949e !important;
    font-weight: 500;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e2e8f0 !important;
    font-weight: 700;
}

/* ── Buttons ────────────────────────────────────────────────────── */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.25);
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
}

.stButton > button[kind="secondary"],
.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) {
    background: rgba(99, 102, 241, 0.08) !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    border-radius: 10px !important;
    color: #c9d1d9 !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):hover {
    background: rgba(99, 102, 241, 0.15) !important;
    border-color: rgba(99, 102, 241, 0.4) !important;
}

/* ── Text inputs / Text areas ───────────────────────────────────── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(22, 27, 34, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.2s ease;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: rgba(99, 102, 241, 0.6) !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
}

/* ── File uploader ──────────────────────────────────────────────── */
div[data-testid="stFileUploader"] > section {
    background: rgba(22, 27, 34, 0.6) !important;
    border: 2px dashed rgba(99, 102, 241, 0.25) !important;
    border-radius: 12px !important;
    transition: border-color 0.3s ease;
}
div[data-testid="stFileUploader"] > section:hover {
    border-color: rgba(99, 102, 241, 0.5) !important;
}

/* ── Progress bar ───────────────────────────────────────────────── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #a78bfa) !important;
    border-radius: 999px;
}

/* ── DataFrames / Tables ────────────────────────────────────────── */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(99, 102, 241, 0.12) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

/* ── Alert boxes ────────────────────────────────────────────────── */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: none !important;
}

/* ── Dividers ───────────────────────────────────────────────────── */
hr {
    border-color: rgba(99, 102, 241, 0.1) !important;
}

/* ── Expander ───────────────────────────────────────────────────── */
details[data-testid="stExpander"] {
    background: rgba(22, 27, 34, 0.5) !important;
    border: 1px solid rgba(99, 102, 241, 0.12) !important;
    border-radius: 12px !important;
}

/* ── Tabs ───────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(99, 102, 241, 0.06);
    border-radius: 8px;
    border: 1px solid transparent;
    padding: 8px 16px;
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(99, 102, 241, 0.12);
}
.stTabs [aria-selected="true"] {
    background: rgba(99, 102, 241, 0.15) !important;
    border-color: rgba(99, 102, 241, 0.3) !important;
}

/* ── Slider ─────────────────────────────────────────────────────── */
div[data-testid="stSlider"] [role="slider"] {
    background: #6366f1 !important;
}

/* ── Scrollbar ──────────────────────────────────────────────────── */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
::-webkit-scrollbar-thumb {
    background: rgba(99, 102, 241, 0.3);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(99, 102, 241, 0.5);
}

/* ── Custom hero section ────────────────────────────────────────── */
.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e2e8f0 0%, #6366f1 40%, #a78bfa 70%, #e2e8f0 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
    line-height: 1.2;
}

.hero-subtitle {
    color: #8b949e;
    font-size: 1.05rem;
    font-weight: 400;
    line-height: 1.6;
    max-width: 680px;
}

.feature-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.06) 0%, rgba(139, 92, 246, 0.04) 100%);
    border: 1px solid rgba(99, 102, 241, 0.12);
    border-radius: 16px;
    padding: 24px;
    height: 100%;
    transition: all 0.3s ease;
}
.feature-card:hover {
    border-color: rgba(99, 102, 241, 0.3);
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.1);
}
.feature-icon {
    font-size: 2rem;
    margin-bottom: 12px;
    display: block;
}
.feature-title {
    color: #e2e8f0;
    font-size: 1.05rem;
    font-weight: 600;
    margin-bottom: 6px;
}
.feature-desc {
    color: #8b949e;
    font-size: 0.88rem;
    line-height: 1.5;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
}
.status-ready {
    background: rgba(34, 197, 94, 0.12);
    color: #22c55e;
    border: 1px solid rgba(34, 197, 94, 0.2);
}
.status-waiting {
    background: rgba(234, 179, 8, 0.1);
    color: #eab308;
    border: 1px solid rgba(234, 179, 8, 0.2);
}

.section-label {
    color: #6366f1;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── Session State Defaults ─────────────────────────────────────────────────────
defaults = {
    "collection_name": os.getenv("CHROMA_COLLECTION_NAME", "rag_documents"),
    "uploaded_files": [],
    "ingestion_done": False,
    "chunks": [],
    "last_answer": None,
    "last_citations": [],
    "last_confidence": 0.0,
    "last_iterations": 0,
    "last_chunks": [],        # scored retrieval chunks — consumed by the Audit page
    "entity_map": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 12px 0 8px 0;">
        <div style="font-size: 2.4rem; margin-bottom: 4px;">🧠</div>
        <div style="font-size: 1.1rem; font-weight: 700; color: #e2e8f0; letter-spacing: 0.5px;">
            Agentic RAG
        </div>
        <div style="font-size: 0.78rem; color: #6366f1; font-weight: 500; letter-spacing: 0.8px; text-transform: uppercase;">
            Document Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style="padding: 4px 0;">
        <div style="color: #8b949e; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px;">
            Navigation
        </div>
    </div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("📄", "Upload", "Ingest documents"),
        ("💬", "Query", "Ask questions"),
        ("🕸️", "Entity Graph", "Knowledge map"),
        ("🔍", "Audit", "Bias & compliance"),
    ]
    for icon, name, desc in nav_items:
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 10px; padding: 6px 8px; margin: 2px 0; border-radius: 8px;">
            <span style="font-size: 1.1rem;">{icon}</span>
            <div>
                <div style="color: #c9d1d9; font-size: 0.88rem; font-weight: 500;">{name}</div>
                <div style="color: #6e7681; font-size: 0.72rem;">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Status
    st.markdown(f"""
    <div style="padding: 4px 0;">
        <div style="color: #8b949e; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">
            System Status
        </div>
        <div style="color: #6e7681; font-size: 0.8rem; margin-bottom: 6px;">
            Collection: <code style="color: #a78bfa; background: rgba(99,102,241,0.1); padding: 2px 6px; border-radius: 4px; font-size: 0.75rem;">{st.session_state.collection_name}</code>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.ingestion_done:
        st.markdown("""
        <div class="status-badge status-ready">● Documents Indexed</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-badge status-waiting">○ Awaiting Documents</div>
        """, unsafe_allow_html=True)


# ── Hero Section ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 40px 0 20px 0;">
    <div class="section-label">Multi-Agent System</div>
    <div class="hero-title">Agentic RAG<br>Document Analyzer</div>
    <p class="hero-subtitle">
        Multi-agent, multimodal Retrieval-Augmented Generation for intelligent 
        document analysis, Q&A, comparison, and compliance auditing — powered by 
        hybrid retrieval and autonomous reasoning loops.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Metric Cards ───────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Target Faithfulness", "≥ 92%", help="RAGAS faithfulness score target")
with col2:
    st.metric("Multi-hop Boost", "+30–50%", help="vs vanilla RAG")
with col3:
    st.metric("Retrieval Strategies", "3", help="Semantic + BM25 + GraphRAG")
with col4:
    st.metric("AI Agents", "4", help="Rewriter, Retriever, Multimodal, Verifier")

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# ── Feature Cards ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">How It Works</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

features = [
    ("📄", "Upload & Ingest", "Drag in PDFs or DOCX files — the system extracts text, images, tables, and builds a searchable knowledge base with vector embeddings."),
    ("💬", "Ask Questions", "Ask complex multi-hop questions — 4 AI agents decompose, retrieve, analyze, and verify answers with inline citations."),
    ("🕸️", "Knowledge Graph", "Explore entity relationships extracted via NER — see how people, organizations, and concepts connect across your documents."),
    ("🔍", "Audit & Verify", "Run Fairlearn bias audits on retrieval fairness, check compliance risk scores, and verify answer faithfulness."),
]

for col, (icon, title, desc) in zip([c1, c2, c3, c4], features):
    with col:
        st.markdown(f"""
        <div class="feature-card">
            <span class="feature-icon">{icon}</span>
            <div class="feature-title">{title}</div>
            <div class="feature-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# ── Architecture Overview ──────────────────────────────────────────────────────
with st.expander("⚙️ Architecture Overview", expanded=False):
    st.markdown("""
    ```
    User Question
         │
         ▼
    ┌─ REWRITE ──────┐    QueryRewriter decomposes into sub-queries
    └────────┬───────┘
             ▼
    ┌─ RETRIEVE ─────┐    HybridRetriever: Semantic + BM25 + GraphRAG
    │  Weighted RRF   │    Results fused with per-strategy weights
    └────────┬───────┘
             ▼
    ┌─ MULTIMODAL ───┐    Qwen2.5-VL analyzes charts, tables, images
    └────────┬───────┘
             ▼
    ┌─ GENERATE ─────┐    LLM synthesizes answer with [Source] citations
    └────────┬───────┘
             ▼
    ┌─ VERIFY ───────┐    Faithfulness + Completeness + Relevance scoring
    │  score < threshold?
    │    YES → loop back to RETRIEVE
    │    NO  → return final answer
    └────────────────┘
    ```
    """)
