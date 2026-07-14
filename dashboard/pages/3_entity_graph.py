"""
dashboard/pages/3_entity_graph.py
----------------------------------
Interactive entity knowledge graph — modern dark UI with PyVis,
entity type filtering, and a styled data table.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Entity Graph | Agentic RAG", page_icon="🕸️", layout="wide")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 10px 0 5px 0;">
    <div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 4px;">
        Knowledge Discovery
    </div>
    <h1 style="margin: 0; font-size: 2rem; font-weight: 700;">
        🕸️ Entity Knowledge Graph
    </h1>
    <p style="color: #8b949e; font-size: 0.92rem; margin-top: 4px;">
        Explore named entities and their connections across your documents — 
        people, organizations, locations, dates, and more.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Label colour palette (refined for dark theme) ─────────────────────────────
LABEL_COLORS = {
    "PERSON":      "#818cf8",   # indigo
    "ORG":         "#f59e0b",   # amber
    "GPE":         "#ef4444",   # red
    "LOC":         "#22d3ee",   # cyan
    "PRODUCT":     "#22c55e",   # green
    "EVENT":       "#eab308",   # yellow
    "DATE":        "#a78bfa",   # violet
    "MONEY":       "#fb923c",   # orange
    "PERCENT":     "#14b8a6",   # teal
    "LAW":         "#94a3b8",   # slate
    "LANGUAGE":    "#f472b6",   # pink
    "WORK_OF_ART": "#38bdf8",   # sky
}
DEFAULT_COLOR = "#6b7280"

# ── Load Entity Map ────────────────────────────────────────────────────────────
entity_map = st.session_state.get("entity_map", None)

if entity_map is None:
    try:
        from ingestion.entity_extractor import load_entity_map
        entity_map = load_entity_map()
        st.session_state.entity_map = entity_map
    except FileNotFoundError:
        st.markdown("""
        <div style="padding: 20px 24px; background: rgba(234,179,8,0.08); 
                    border: 1px solid rgba(234,179,8,0.2); border-radius: 12px; margin: 20px 0;">
            <div style="font-size: 1.05rem; font-weight: 600; color: #eab308; margin-bottom: 6px;">
                ⚠️ No Entity Map Found
            </div>
            <div style="color: #8b949e; font-size: 0.9rem;">
                Upload and ingest documents on the <strong>📄 Upload</strong> page to generate the knowledge graph.
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

# ── Stats Bar ──────────────────────────────────────────────────────────────────
all_labels = sorted({info["label"] for info in entity_map.entities.values()})
total_entities = len(entity_map.entities)
total_chunks = len(entity_map.chunk_entities)

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    st.metric("Total Entities", f"{total_entities:,}")
with col_s2:
    st.metric("Entity Types", len(all_labels))
with col_s3:
    st.metric("Connected Chunks", f"{total_chunks:,}")

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# ── Filters ────────────────────────────────────────────────────────────────────
col_filter, col_slider = st.columns([3, 1])
with col_filter:
    selected_labels = st.multiselect(
        "Filter by entity type",
        options=all_labels,
        default=all_labels,
    )
with col_slider:
    max_nodes = st.slider("Max entities", 10, 300, 80)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_html = " ".join(
    f'<span style="display: inline-flex; align-items: center; gap: 4px; padding: 3px 10px; '
    f'background: {LABEL_COLORS.get(label, DEFAULT_COLOR)}18; border: 1px solid {LABEL_COLORS.get(label, DEFAULT_COLOR)}33; '
    f'border-radius: 6px; font-size: 0.72rem; color: {LABEL_COLORS.get(label, DEFAULT_COLOR)}; '
    f'font-weight: 500; margin: 2px;">'
    f'<span style="width: 8px; height: 8px; border-radius: 50%; background: {LABEL_COLORS.get(label, DEFAULT_COLOR)};"></span>'
    f'{label}</span>'
    for label in selected_labels
)
st.markdown(f'<div style="margin: 8px 0 16px 0;">{legend_html}</div>', unsafe_allow_html=True)

# ── Build PyVis Graph ──────────────────────────────────────────────────────────
try:
    from pyvis.network import Network

    net = Network(
        height="580px", width="100%",
        bgcolor="#0a0a1a", font_color="#c9d1d9",
    )
    net.barnes_hut(spring_length=160, spring_strength=0.035, damping=0.09)
    net.set_options("""
    {
        "nodes": {"font": {"size": 12, "face": "Inter, sans-serif"}},
        "edges": {"smooth": {"type": "continuous"}},
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "zoomView": true,
            "dragView": true
        }
    }
    """)

    added_entities = 0
    added_chunks: set[str] = set()

    for ent_text, info in entity_map.entities.items():
        if info["label"] not in selected_labels:
            continue
        if added_entities >= max_nodes:
            break

        color = LABEL_COLORS.get(info["label"], DEFAULT_COLOR)
        chunks_count = len(info["chunk_ids"])
        net.add_node(
            ent_text,
            label=ent_text,
            title=f"<b>{ent_text}</b><br>Type: {info['label']}<br>Appears in: {chunks_count} chunks",
            color=color,
            size=14 + min(chunks_count * 2.5, 28),
            shape="dot",
            borderWidth=2,
            borderWidthSelected=3,
        )
        added_entities += 1

        for chunk_id in info["chunk_ids"][:3]:
            if chunk_id not in added_chunks:
                net.add_node(
                    chunk_id,
                    label="",
                    title=f"Chunk: {chunk_id[:8]}…",
                    color="#1e1e3a",
                    size=5,
                    shape="dot",
                    borderWidth=1,
                )
                added_chunks.add(chunk_id)
            net.add_edge(ent_text, chunk_id, color=f"{color}40", width=0.8)

    # Render
    html_path = "/tmp/entity_graph.html"
    net.save_graph(html_path)
    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    # Wrap in styled container
    st.markdown("""
    <div style="border: 1px solid rgba(99,102,241,0.12); border-radius: 14px; overflow: hidden; margin: 8px 0;">
    """, unsafe_allow_html=True)
    components.html(html_content, height=595, scrolling=False)
    st.markdown("</div>", unsafe_allow_html=True)

except ImportError:
    st.error("PyVis not installed. Run: `pip install pyvis`")

# ── Entity Table ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="height: 20px;"></div>
<div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; 
            letter-spacing: 1.2px; margin-bottom: 10px;">
    Entity Index
</div>
""", unsafe_allow_html=True)

rows = [
    {
        "Entity": ent,
        "Type": info["label"],
        "Chunks": len(info["chunk_ids"]),
    }
    for ent, info in entity_map.entities.items()
    if info["label"] in selected_labels
]
rows.sort(key=lambda r: r["Chunks"], reverse=True)

st.dataframe(
    rows[:200],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Entity": st.column_config.TextColumn("Entity", width="large"),
        "Type": st.column_config.TextColumn("Type", width="small"),
        "Chunks": st.column_config.ProgressColumn(
            "Chunk References",
            min_value=0,
            max_value=max(r["Chunks"] for r in rows) if rows else 1,
            format="%d",
        ),
    },
)
