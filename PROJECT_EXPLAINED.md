# 🧠 Agentic RAG Document Analyzer — Complete Project Explanation

> **A comprehensive guide to understanding every part of this project: what it does, why each technology is chosen, how every module works, and how data flows from document upload to final answer.**

---

## 📌 Table of Contents

1. [What Is This Project?](#-what-is-this-project)
2. [Core Concept: RAG (Retrieval-Augmented Generation)](#-core-concept-rag)
3. [What Makes This "Agentic"?](#-what-makes-this-agentic)
4. [Complete Technology Stack & Why Each Is Used](#-complete-technology-stack--why-each-is-used)
5. [Project Structure — Every File Explained](#-project-structure--every-file-explained)
6. [Data Flow: Upload to Answer](#-data-flow-upload-to-answer)
7. [The Four AI Agents](#-the-four-ai-agents)
8. [Three Retrieval Strategies](#-three-retrieval-strategies)
9. [The Reasoning Loop (LangGraph)](#-the-reasoning-loop-langgraph)
10. [Environment Configuration](#-environment-configuration)
11. [How to Run](#-how-to-run)
12. [Performance Tuning](#-performance-tuning)

---

## 🎯 What Is This Project?

This is an **AI-powered document analysis system**. You upload PDFs or Word documents, and then ask complex questions about them. The system:

1. **Reads and understands** your documents (text, tables, charts, images)
2. **Breaks your question** into smaller, targeted sub-questions
3. **Searches** the documents using 3 different strategies simultaneously
4. **Generates** a synthesized, cited answer in its own words
5. **Verifies** the answer for accuracy against the source material
6. **Re-tries** if the answer isn't faithful enough

This is **not** a simple keyword search. It understands meaning, connects entities across pages, and can handle questions that require reasoning across multiple documents.

---

## 🔍 Core Concept: RAG

**RAG = Retrieval-Augmented Generation**

Traditional LLMs (like GPT, Gemma, LLaMA) can only use knowledge from their training data. RAG solves this by:

```
User Question
    ↓
[Retrieve relevant passages from YOUR documents]
    ↓
[Feed those passages + question to the LLM]
    ↓
Answer grounded in YOUR data (not hallucinated)
```

**Why RAG instead of fine-tuning?**
- No expensive GPU training needed
- Works with any new document instantly (just upload)
- Answers are traceable — every claim cites a source page
- Documents can be updated without retraining the model

---

## 🤖 What Makes This "Agentic"?

A standard RAG system has one step: retrieve → generate. This project uses **multiple AI agents** that collaborate:

| Agent | What It Does | Why It's Needed |
|-------|-------------|-----------------|
| **Query Rewriter** | Breaks complex questions into simpler sub-questions | A question like "Compare revenue in 2023 vs 2024" needs to search for each year separately |
| **Hybrid Retriever** | Searches using 3 strategies and merges results | No single search method catches everything |
| **Multimodal Analyzer** | Understands charts, tables, and images | Many documents have key data in visual form, not text |
| **Verifier** | Checks if the answer is actually supported by sources | Prevents the LLM from making things up (hallucination) |

These agents work in a **loop** — if the Verifier says the answer is poor, the system retries with better retrieval.

---

## 🛠 Complete Technology Stack & Why Each Is Used

### LLM & Agent Frameworks

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **LangChain** | Framework for chaining LLM prompts and tools | Industry standard; provides prompt templates, output parsers, and LLM abstractions |
| **LangGraph** | Builds the multi-agent reasoning loop as a directed graph | Enables conditional looping (verify → retry) that plain LangChain can't do |
| **langchain-openai** | Connects to OpenAI and OpenAI-compatible APIs (Ollama) | Single interface works for GPT, Ollama local models, and any OpenAI-compatible endpoint |
| **langchain-groq** | Connects to Groq's ultra-fast inference API | Groq runs LLMs on custom LPU chips — 10x faster than GPU inference |
| **tenacity** | Retry logic with exponential backoff | LLM API calls can fail (rate limits, timeouts) — this retries automatically |

### Embeddings & Vector Search

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **sentence-transformers** | Converts text into numerical vectors (embeddings) | Fast, local, free. The `all-MiniLM-L6-v2` model is only 80MB but produces high-quality embeddings |
| **ChromaDB** | Stores and searches embeddings (vector database) | Lightweight, runs locally with zero config, persists to disk. Perfect for dev/small-scale |

**How it works:** Each text chunk is converted to a 384-dimensional vector. When you ask a question, your question is also converted to a vector, and ChromaDB finds the chunks with the most similar vectors (cosine similarity).

### Keyword & Graph Retrieval

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **rank-bm25** | BM25 keyword scoring (like traditional search engines) | Catches exact keyword matches that embedding search might miss (e.g., specific product names, codes) |
| **NetworkX** | In-memory graph database for entity relationships | Lightweight, no server needed. Links entities (people, companies, dates) to document chunks |
| **spaCy** | Named Entity Recognition (NER) | Extracts people, organizations, dates, locations from text. Powers the knowledge graph |

### Document Parsing

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **PyMuPDF (fitz)** | Extracts text and images from PDFs | Fastest Python PDF library. Extracts text per-page and embedded images as raw bytes |
| **python-docx** | Reads Word documents (.docx) | Standard library for DOCX parsing |
| **Pillow (PIL)** | Image processing | Converts raw image bytes to processable format for the vision model |

### Multimodal AI (Vision-Language)

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **Qwen2.5-VL-2B-Instruct** | Vision-language model — "sees" and describes images | The 2B version fits in ~4GB VRAM. Understands charts, tables, diagrams, and screenshots |
| **transformers (Hugging Face)** | Loads and runs the Qwen model | Standard ML model hub and inference library |
| **accelerate** | Distributes model across GPU/CPU automatically | Handles device placement without manual code |
| **bitsandbytes** | 4-bit quantization to reduce memory usage | Cuts memory from 4GB to ~1.5GB with minimal quality loss |

### Dashboard & Visualization

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **Streamlit** | Web dashboard framework | Build interactive data apps in pure Python, no HTML/JS needed. Hot-reloads on save |
| **pyvis** | Interactive network graph visualization | Renders the entity knowledge graph as a clickable, zoomable HTML widget |
| **plotly** | Charts and gauges | Rich interactive charts for confidence scores, bias audit results |

### Ethics & Evaluation

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **Fairlearn** | Bias auditing across document sources | Detects if the system favors certain documents over others in retrieval |
| **RAGAS** | RAG-specific evaluation metrics | Measures Faithfulness, Answer Relevancy, Context Recall, Context Precision — the gold-standard metrics for RAG |

### Infrastructure

| Technology | What It Does | Why This One |
|-----------|-------------|--------------|
| **Docker** | Containerized deployment | Reproducible builds, one-command deployment, isolates dependencies |
| **python-dotenv** | Loads `.env` file into environment variables | Keeps API keys and config out of code |
| **pydantic** | Data validation | Type-safe configuration and data structures |

---

## 📁 Project Structure — Every File Explained

```
Agentic RAG Document Analyzer/
│
├── agents/                          # The four AI agents
│   ├── llm_factory.py               # Creates LLM instances (OpenAI / Ollama / Groq)
│   ├── query_rewriter.py            # Decomposes complex questions into sub-queries
│   ├── hybrid_retriever.py          # Orchestrates 3 retrieval strategies + fuses results
│   ├── multimodal_analyzer.py       # Qwen2.5-VL model for image/chart understanding
│   └── verifier.py                  # LLM-as-judge: checks answer faithfulness
│
├── ingestion/                       # Document processing pipeline
│   ├── loader.py                    # PDF/DOCX → list of page dicts (text + images)
│   ├── chunker.py                   # Pages → overlapping 512-char text chunks
│   ├── embedder.py                  # Chunks → vectors → stored in ChromaDB
│   └── entity_extractor.py          # Chunks → named entities (spaCy NER) → JSON map
│
├── retrieval/                       # Three search strategies
│   ├── semantic.py                  # Dense vector search via ChromaDB embeddings
│   ├── bm25.py                      # Sparse keyword search (BM25Okapi)
│   ├── graph_rag.py                 # Entity-graph traversal (NetworkX + spaCy)
│   └── fusion.py                    # Reciprocal Rank Fusion (merges all 3 rankings)
│
├── orchestrator/                    # The brain — agent coordination
│   ├── orchestrator.py              # LangGraph reasoning loop (rewrite→retrieve→generate→verify)
│   └── state.py                     # TypedDict defining shared state between agents
│
├── dashboard/                       # Streamlit web UI
│   ├── app.py                       # Main entry point, sidebar, landing page
│   └── pages/
│       ├── 1_upload.py              # File upload → ingestion pipeline with progress
│       ├── 2_query.py               # Q&A interface → orchestrator → display results
│       ├── 3_entity_graph.py        # Interactive knowledge graph visualization
│       └── 4_audit.py               # Fairlearn bias audit panel
│
├── evaluation/
│   └── evaluate.py                  # RAGAS evaluation: faithfulness, relevancy, recall
│
├── ethics/
│   └── bias_audit.py                # Fairlearn MetricFrame audit on retrieval scores
│
├── tests/
│   ├── test_agents.py               # Unit tests for QueryRewriter, Verifier, MultimodalAnalyzer
│   ├── test_ingestion.py            # Tests for loader, chunker, embedder
│   └── test_retrieval.py            # Tests for semantic, BM25, graph, fusion
│
├── data/
│   ├── uploads/                     # Uploaded documents
│   ├── vectorstore/                 # ChromaDB persistence directory
│   └── graphs/                      # Entity map JSON files
│
├── docker/
│   ├── Dockerfile                   # Container build instructions
│   └── docker-compose.yml           # Multi-service deployment (app + Neo4j)
│
├── .env                             # Configuration (API keys, model settings)
├── .env.example                     # Template for .env
├── requirements.txt                 # Python dependencies
├── run.sh                           # One-click launcher script
├── README.md                        # Project overview
└── PROGRESS.md                      # Development milestone tracker
```

---

## 🔄 Data Flow: Upload to Answer

### Phase 1: Document Ingestion (Upload Page)

```
PDF/DOCX file uploaded via Streamlit
         │
         ▼
┌─────────────────────┐
│  loader.py          │  PyMuPDF extracts text + images per page
│  load_document()    │  python-docx handles Word files
└────────┬────────────┘
         │ List of page dicts: {text, page, source, images}
         ▼
┌─────────────────────┐
│  chunker.py         │  RecursiveCharacterTextSplitter breaks pages
│  chunk_documents()  │  into 512-char chunks with 50-char overlap
└────────┬────────────┘
         │ List of Chunk objects: {id, text, metadata}
         ▼
┌─────────────────────────────────────────┐
│  embedder.py                            │
│  embed_and_store()                      │
│                                         │
│  1. SentenceTransformer encodes text    │  all-MiniLM-L6-v2 → 384-dim vectors
│  2. ChromaDB upserts vectors + text     │  Persisted to data/vectorstore/
└────────┬────────────────────────────────┘
         │
         ▼
┌──────────────────────────┐
│  entity_extractor.py     │
│  extract_entities()      │
│                          │
│  spaCy NER extracts:     │  PERSON, ORG, GPE, DATE, MONEY, etc.
│  - entity → chunk_ids    │  Bidirectional mapping
│  - chunk_id → entities   │  Saved as data/graphs/entity_map.json
└──────────────────────────┘
```

### Phase 2: Query Processing (Query Page)

```
User types a question
         │
         ▼
┌──────────────────────────────────────────────────────────────────┐
│                     ORCHESTRATOR (LangGraph)                     │
│                                                                  │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────────┐  │
│  │ Node 1:     │     │ Node 2:      │     │ Node 3:          │  │
│  │ REWRITE     │────▶│ RETRIEVE     │────▶│ MULTIMODAL       │  │
│  │             │     │              │     │ (if images)      │  │
│  │ LLM breaks  │     │ For each     │     │                  │  │
│  │ question    │     │ sub-query:   │     │ Qwen2.5-VL       │  │
│  │ into 2-3    │     │ • Semantic   │     │ describes any    │  │
│  │ sub-queries │     │ • BM25       │     │ charts/images    │  │
│  └─────────────┘     │ • GraphRAG   │     └────────┬─────────┘  │
│                      │              │              │             │
│                      │ Then: RRF    │              ▼             │
│                      │ fusion       │     ┌──────────────────┐  │
│                      └──────────────┘     │ Node 4:          │  │
│                                           │ GENERATE         │  │
│                                           │                  │  │
│  ┌─────────────────┐                      │ LLM synthesizes  │  │
│  │ Node 5:         │◀─────────────────────│ answer with      │  │
│  │ VERIFY          │                      │ [Source] cites   │  │
│  │                 │                      └──────────────────┘  │
│  │ LLM scores      │                                            │
│  │ faithfulness    │──── score < threshold? ──── YES ────▶ LOOP │
│  │ (0.0 – 1.0)    │                              │       BACK  │
│  │                 │──── score ≥ threshold? ──── DONE           │
│  └─────────────────┘                                            │
└──────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  FinalAnswer                     │
│  • answer (with inline cites)    │
│  • citations [{source, page}]    │
│  • confidence (0.0–1.0)          │
│  • iterations (how many loops)   │
│  • sub_queries (what was asked)  │
│  • chunks (raw retrieved text)   │
└──────────────────────────────────┘
```

---

## 🤖 The Four AI Agents

### 1. Query Rewriter (`agents/query_rewriter.py`)

**Purpose:** Complex questions fail at retrieval because they contain multiple intents. The rewriter decomposes them.

**Example:**
```
Input:  "Compare the revenue growth and employee count between TechCorp and DataInc in 2024"
Output: [
  "What was TechCorp's revenue growth in 2024?",
  "What was DataInc's revenue growth in 2024?",
  "How many employees did TechCorp have in 2024?",
]
```

**How:** Sends the question to the LLM with a system prompt asking for decomposition. The original query is always kept as a fallback.

### 2. Hybrid Retriever (`agents/hybrid_retriever.py`)

**Purpose:** No single search method is perfect. This combines three:

1. **Semantic Search** — Finds passages with similar *meaning* (even if different words are used)
2. **BM25 Keyword Search** — Finds exact keyword matches (catches proper nouns, codes, numbers)
3. **GraphRAG** — Follows entity relationships in the knowledge graph to find related chunks

Results are merged using **Reciprocal Rank Fusion (RRF)** — a proven algorithm that weights each result by `1/(k + rank)` across all three lists, producing a single unified ranking.

### 3. Multimodal Analyzer (`agents/multimodal_analyzer.py`)

**Purpose:** Many documents have critical information in charts, tables, or diagrams that text extraction misses.

**How:** Uses **Qwen2.5-VL-2B-Instruct**, a 2-billion parameter vision-language model that can "see" an image and describe it in natural language.

**Fallback:** If no GPU is available or the model can't load, it gracefully falls back to a text-only stub.

### 4. Verifier (`agents/verifier.py`)

**Purpose:** LLMs can hallucinate — generate plausible but unsupported claims. The Verifier acts as a "fact-checker" that scores the answer against the actual retrieved passages.

**How:** Sends the answer + source passages to the LLM and asks it to score faithfulness (0.0–1.0) and list any unsupported claims. If the score is below the threshold, the orchestrator loops back for another attempt.

---

## 🔎 Three Retrieval Strategies

### 1. Semantic Search (`retrieval/semantic.py`)

- Encodes the query using `all-MiniLM-L6-v2` (same model used during ingestion)
- Queries ChromaDB for the top-k nearest vectors (cosine similarity)
- 🟢 **Strength:** Understands meaning ("company profits" matches "corporate revenue")
- 🔴 **Weakness:** Can miss exact terms, acronyms, and rare proper nouns

### 2. BM25 Keyword Search (`retrieval/bm25.py`)

- Tokenizes query and corpus, scores each chunk using BM25Okapi (TF-IDF family)
- Built in-memory from chunks — no external service needed
- 🟢 **Strength:** Exact keyword matching ("HIPAA" finds "HIPAA" precisely)
- 🔴 **Weakness:** Doesn't understand synonyms or paraphrases

### 3. GraphRAG (`retrieval/graph_rag.py`)

- Extracts entities from the query using spaCy NER
- Traverses the entity-chunk bipartite graph up to 2 hops
- Ranks chunks by proximity to query entities
- 🟢 **Strength:** Finds related information across document sections ("Who did Company X partner with?" → follows entity links)
- 🔴 **Weakness:** Only as good as the NER extraction; misses entities spaCy doesn't recognize

### Fusion: Reciprocal Rank Fusion (`retrieval/fusion.py`)

All three result lists are merged using RRF:
```
RRF_score(chunk) = Σ 1/(60 + rank_in_list_i)
```
This is a well-studied, parameter-free fusion method that consistently outperforms weighted sum approaches.

---

## 🔁 The Reasoning Loop (LangGraph)

The orchestrator uses **LangGraph** to build a directed graph of agent nodes:

```
rewrite → retrieve → multimodal → generate → verify
                                                │
                                     score < threshold?
                                         │         │
                                        YES        NO
                                         │         │
                                    ┌────▼────┐    ▼
                                    │retrieve │   END
                                    └─────────┘
```

**State** is a Python `TypedDict` that flows between nodes:
- Each node reads the current state, does its work, and returns an updated state
- The verify node sets `should_retry=True` if the confidence is below threshold
- A conditional edge routes back to `retrieve` or to `END`

**Max iterations** prevent infinite loops (default: 1 for local models, configurable via `MAX_REASONING_ITERATIONS`).

---

## ⚙️ Environment Configuration

All settings are in `.env`. Here's what each one controls:

### LLM Settings
| Variable | What It Controls | Options |
|---|---|---|
| `LLM_PROVIDER` | Which LLM backend to use | `openai`, `ollama`, `groq` |
| `LLM_MODEL` | Model name | `gpt-4o`, `gemma:2b`, `llama-3.3-70b-versatile`, etc. |
| `LLM_BASE_URL` | Custom API endpoint (for Ollama) | `http://localhost:11434/v1` |
| `OPENAI_API_KEY` | OpenAI API key | `sk-...` |
| `GROQ_API_KEY` | Groq API key | `gsk_...` |

### Embedding & Storage
| Variable | What It Controls | Default |
|---|---|---|
| `EMBEDDING_MODEL` | Sentence transformer model | `all-MiniLM-L6-v2` |
| `CHROMA_PERSIST_DIR` | Where ChromaDB saves data | `data/vectorstore` |
| `CHROMA_COLLECTION_NAME` | Collection name | `rag_documents` |

### Retrieval Tuning
| Variable | What It Controls | Default |
|---|---|---|
| `RETRIEVAL_TOP_K` | Chunks returned per query | `5` |
| `SEMANTIC_WEIGHT` | Weight of semantic results | `0.5` |
| `BM25_WEIGHT` | Weight of keyword results | `0.3` |
| `GRAPH_WEIGHT` | Weight of graph results | `0.2` |

### Agent Behavior
| Variable | What It Controls | Default |
|---|---|---|
| `MAX_QUERY_REWRITES` | Max sub-queries generated | `2` |
| `VERIFIER_CONFIDENCE_THRESHOLD` | Min score before accepting answer | `0.5` |
| `MAX_REASONING_ITERATIONS` | Max retry loops | `1` |

### Multimodal
| Variable | What It Controls | Default |
|---|---|---|
| `QWEN_MODEL_ID` | Vision-language model | `Qwen/Qwen2.5-VL-2B-Instruct` |
| `QWEN_LOAD_IN_4BIT` | Enable 4-bit quantization | `false` |
| `QWEN_DEVICE` | Device for inference | `auto` |

---

## 🚀 How to Run

### Prerequisites
- **Python 3.11+**
- **Ollama** running locally (if using `LLM_PROVIDER=ollama`)
  ```bash
  # Install Ollama, then pull your model:
  ollama pull gemma:2b
  ```

### Quick Start
```bash
# 1. Navigate to project
cd "Agentic RAG Document Analyzer"

# 2. Activate virtual environment
source .venv/bin/activate   # or: source venv/bin/activate

# 3. Configure .env (set your API keys and provider)
cp .env.example .env
nano .env

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

### Or use the one-click launcher:
```bash
./run.sh
```

### Docker deployment:
```bash
cd docker
docker-compose up --build
```

The app opens at **http://localhost:8501**.

### Workflow:
1. **📄 Upload** → Drag in PDFs/DOCX files → Ingestion runs automatically
2. **💬 Query** → Ask questions → Get cited, verified answers
3. **🕸️ Entity Graph** → Explore knowledge connections
4. **🔍 Audit** → Check retrieval fairness across sources

---

## ⚡ Performance Tuning

### If the system is slow (local models like Gemma, LLaMA):

1. **Reduce reasoning iterations** — Set `MAX_REASONING_ITERATIONS=1` (skip retry loop)
2. **Fewer sub-queries** — Set `MAX_QUERY_REWRITES=2` (each sub-query triggers retrieval)
3. **Fewer chunks** — Set `RETRIEVAL_TOP_K=5` (less context = faster LLM generation)
4. **Lower threshold** — Set `VERIFIER_CONFIDENCE_THRESHOLD=0.5` (prevents unnecessary retries)

### If you want maximum quality (GPT-4o, Groq 70B):

1. Set `MAX_REASONING_ITERATIONS=3` — Allow the system to self-correct
2. Set `MAX_QUERY_REWRITES=3` — More thorough decomposition
3. Set `RETRIEVAL_TOP_K=10` — More context for better answers
4. Set `VERIFIER_CONFIDENCE_THRESHOLD=0.7` — Stricter quality gate

### Use Groq for fastest cloud inference:
```env
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=gsk_your_key_here
```
Groq's LPU hardware is ~10x faster than GPU inference for the same model.

---

*This document was generated from the actual source code of the Agentic RAG Document Analyzer project.*