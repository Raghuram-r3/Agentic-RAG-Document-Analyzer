"""
dashboard/pages/4_audit.py
---------------------------
Bias & compliance dashboard — modern dark-themed gauges, per-source
metrics, and clear risk indicators.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Audit | Agentic RAG", page_icon="🔍", layout="wide")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 10px 0 5px 0;">
    <div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 4px;">
        Compliance & Ethics
    </div>
    <h1 style="margin: 0; font-size: 2rem; font-weight: 700;">
        🔍 Audit Dashboard
    </h1>
    <p style="color: #8b949e; font-size: 0.92rem; margin-top: 4px;">
        Monitor answer faithfulness, retrieval fairness, and compliance risk.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Risk Score Section ─────────────────────────────────────────────────────────
confidence = st.session_state.get("last_confidence", 0.0)
risk_score = round((1.0 - confidence) * 10, 1)

if risk_score < 4:
    risk_color = "#22c55e"
    risk_label = "LOW RISK"
    risk_desc = "Answer is highly faithful to source documents."
elif risk_score < 7:
    risk_color = "#eab308"
    risk_label = "MODERATE RISK"
    risk_desc = "Some claims may not be fully supported by sources."
else:
    risk_color = "#ef4444"
    risk_label = "HIGH RISK"
    risk_desc = "Answer confidence is low — review citations carefully."

col_gauge, col_details = st.columns([2, 1])

with col_gauge:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": "", "font": {"size": 1}},
            gauge={
                "axis": {
                    "range": [0, 10],
                    "tickwidth": 1,
                    "tickcolor": "#2d3748",
                    "tickfont": {"color": "#8b949e", "size": 11},
                },
                "bar": {"color": risk_color, "thickness": 0.3},
                "bgcolor": "#161b22",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 4],  "color": "rgba(34,197,94,0.08)"},
                    {"range": [4, 7],  "color": "rgba(234,179,8,0.08)"},
                    {"range": [7, 10], "color": "rgba(239,68,68,0.08)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 3},
                    "thickness": 0.8,
                    "value": 7,
                },
            },
            number={
                "suffix": "/10",
                "font": {"size": 48, "color": "#e2e8f0", "family": "Inter"},
            },
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(t=20, b=10, l=40, r=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

with col_details:
    st.markdown(f"""
    <div style="padding: 20px; height: 100%; display: flex; flex-direction: column; justify-content: center;">
        <div style="padding: 6px 14px; display: inline-flex; width: fit-content;
                    background: {risk_color}15; border: 1px solid {risk_color}33; 
                    border-radius: 999px; font-size: 0.78rem; font-weight: 600; 
                    color: {risk_color}; margin-bottom: 16px;">
            ● {risk_label}
        </div>
        <div style="color: #c9d1d9; font-size: 0.95rem; margin-bottom: 12px;">
            {risk_desc}
        </div>
        <div style="display: flex; gap: 16px; flex-wrap: wrap;">
            <div>
                <div style="color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px;">Confidence</div>
                <div style="color: #e2e8f0; font-size: 1.2rem; font-weight: 700;">{confidence:.0%}</div>
            </div>
            <div>
                <div style="color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px;">Iterations</div>
                <div style="color: #e2e8f0; font-size: 1.2rem; font-weight: 700;">{st.session_state.get('last_iterations', 0)}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ── Fairlearn Bias Audit ───────────────────────────────────────────────────────
st.markdown("""
<div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; 
            letter-spacing: 1.2px; margin-bottom: 12px;">
    Fairlearn Bias Audit
</div>
""", unsafe_allow_html=True)

col_btn, col_info = st.columns([1, 2])
with col_btn:
    run_audit = st.button("▶️ Run Bias Audit", type="primary", use_container_width=True)
with col_info:
    st.markdown("""
    <div style="color: #8b949e; font-size: 0.82rem; padding-top: 8px;">
        Analyzes retrieval score distribution fairness across document sources using Fairlearn MetricFrame.
    </div>
    """, unsafe_allow_html=True)

if run_audit:
    # Use SCORED retrieval chunks (from last query), NOT raw ingestion chunks
    chunks = st.session_state.get("last_chunks", [])
    answer = st.session_state.get("last_answer", "")

    if not chunks or not answer:
        st.markdown("""
        <div style="padding: 16px 20px; background: rgba(234,179,8,0.08); 
                    border: 1px solid rgba(234,179,8,0.2); border-radius: 10px; margin: 12px 0;">
            <div style="color: #eab308; font-size: 0.9rem;">
                ⚠️ No query results to audit. Run a query on the <strong>💬 Query</strong> page first.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Running Fairlearn audit…"):
            try:
                from ethics.bias_audit import run_audit as _run_audit

                rows = []
                for chunk in chunks:
                    meta = chunk.get("metadata", {})
                    rows.append(
                        {
                            "source": os.path.basename(meta.get("source", "unknown")),
                            "page": meta.get("page", 0),
                            "score": chunk.get("score", 0.0),
                            "text_length": len(chunk.get("text", "")),
                        }
                    )
                df = pd.DataFrame(rows)

                # Guard: if all scores are zero the audit can't compute a meaningful ratio
                if df["score"].sum() == 0:
                    st.markdown("""
                    <div style="padding: 16px 20px; background: rgba(99,102,241,0.08); 
                                border: 1px solid rgba(99,102,241,0.2); border-radius: 10px; margin: 12px 0;">
                        <div style="color: #a78bfa; font-weight: 600; margin-bottom: 6px;">ℹ️ Audit needs scored results</div>
                        <div style="color: #8b949e; font-size: 0.88rem;">
                            All retrieved chunk scores are 0. This can happen if you are using a retrieval 
                            strategy that doesn't produce numeric scores (e.g. BM25 with no keyword overlap).
                            Try a more specific query with keywords from your document.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    report = _run_audit(df, sensitive_col="source")

                    # Fairness verdict
                    is_fair = report.get("is_fair", True)
                    disparity = report.get("disparity", {})
                    ratio = disparity.get("ratio", 0)

                    if is_fair:
                        verdict_color = "#22c55e"
                        verdict_label = "FAIR"
                        verdict_icon = "✅"
                    else:
                        verdict_color = "#ef4444"
                        verdict_label = "POTENTIALLY BIASED"
                        verdict_icon = "⚠️"

                    st.markdown(f"""
                    <div style="padding: 16px 20px; background: {verdict_color}08; 
                                border: 1px solid {verdict_color}25; border-radius: 12px; margin: 16px 0;">
                        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
                            <div>
                                <div style="font-size: 1.05rem; font-weight: 600; color: {verdict_color};">
                                    {verdict_icon} {verdict_label}
                                </div>
                                <div style="color: #8b949e; font-size: 0.85rem; margin-top: 4px;">
                                    {report.get('summary', '')}
                                </div>
                            </div>
                            <div style="padding: 6px 14px; background: {verdict_color}12; 
                                        border: 1px solid {verdict_color}30; border-radius: 8px;">
                                <div style="color: #8b949e; font-size: 0.68rem; text-transform: uppercase;">Score Ratio</div>
                                <div style="color: {verdict_color}; font-size: 1.2rem; font-weight: 700;">{ratio:.2f}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Per-source metrics
                    if "metric_frame" in report:
                        st.markdown("""
                        <div style="color: #6366f1; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; 
                                    letter-spacing: 1px; margin: 16px 0 8px 0;">
                            Per-Source Metrics
                        </div>
                        """, unsafe_allow_html=True)
                        st.dataframe(
                            pd.DataFrame(report["metric_frame"]).T,
                            use_container_width=True,
                        )

                    # Disparity details
                    if disparity:
                        d_cols = st.columns(4)
                        d_items = [
                            ("Max Score", f"{disparity.get('max_mean_score', 0):.4f}"),
                            ("Min Score", f"{disparity.get('min_mean_score', 0):.4f}"),
                            ("Ratio", f"{ratio:.3f}"),
                            ("Abs Diff", f"{disparity.get('absolute_difference', 0):.4f}"),
                        ]
                        for col, (label, value) in zip(d_cols, d_items):
                            with col:
                                st.metric(label, value)

            except Exception as e:
                st.error(f"Audit error: {e}")

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# ── Last Answer Summary ────────────────────────────────────────────────────────
st.markdown("""
<div style="color: #6366f1; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; 
            letter-spacing: 1.2px; margin-bottom: 10px;">
    Last Answer Summary
</div>
""", unsafe_allow_html=True)

answer = st.session_state.get("last_answer", None)
if answer:
    st.markdown(f"""
    <div style="padding: 16px 20px; background: rgba(22,27,34,0.6); 
                border: 1px solid rgba(99,102,241,0.1); border-radius: 12px;">
        <div style="color: #c9d1d9; font-size: 0.9rem; line-height: 1.6;">
            {answer[:800]}{'…' if len(answer) > 800 else ''}
        </div>
        <div style="margin-top: 12px; display: flex; gap: 12px;">
            <div style="padding: 3px 10px; background: rgba(99,102,241,0.08); border-radius: 6px; 
                        font-size: 0.75rem; color: #a78bfa;">
                Confidence: {st.session_state.get('last_confidence', 0):.0%}
            </div>
            <div style="padding: 3px 10px; background: rgba(99,102,241,0.08); border-radius: 6px; 
                        font-size: 0.75rem; color: #a78bfa;">
                Iterations: {st.session_state.get('last_iterations', 0)}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("No answer yet. Run a query on the **💬 Query** page.")
