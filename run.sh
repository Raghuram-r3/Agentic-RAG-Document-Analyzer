#!/bin/bash
# ─── Agentic RAG Document Analyzer — One-click launcher ───

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "🧠 Agentic RAG Document Analyzer"
echo "──────────────────────────────────"

# ── Activate virtual environment ──
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "✅ Virtual environment activated (.venv)"
elif [ -d "venv" ]; then
    source venv/bin/activate
    echo "✅ Virtual environment activated (venv)"
else
    echo "❌ No virtual environment found. Run: python -m venv .venv && pip install -r requirements.txt"
    exit 1
fi

# ── Check .env ──
if [ ! -f ".env" ]; then
    echo "⚠️  No .env file found. Copying from .env.example..."
    cp .env.example .env
    echo "   Edit .env with your API keys before querying."
fi

# ── Launch Streamlit ──
echo "🚀 Starting Streamlit dashboard on http://localhost:8501 ..."
echo "──────────────────────────────────"
streamlit run dashboard/app.py --server.port 8501
