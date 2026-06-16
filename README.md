# 📄 PDF RAG Chatbot Pro

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.109+-blue?style=flat&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.31+-blue?style=flat&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangChain-0.2+-blue?style=flat" alt="LangChain">
  <img src="https://img.shields.io/badge/ChromaDB-v0.5+-blue?style=flat" alt="ChromaDB">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License">
</p>

A production-grade **Retrieval-Augmented Generation (RAG)** chatbot that enables users to upload PDF documents and ask questions about their content. This isn't just a basic Q&A bot—it's a sophisticated document intelligence system featuring hybrid search, adaptive retrieval strategies, conversational memory, and comprehensive evaluation capabilities.

---

## 🚀 Why This Project Stands Out

Most RAG chatbots are simple: upload a PDF, ask questions, get answers. This project goes far beyond that baseline by implementing **research-grade retrieval mechanisms** typically found in advanced AI systems:

| Basic RAG Bots | This Project |
|---------------|--------------|
| Single retrieval method | **Hybrid Search** (dense + sparse + RRF) |
| Fixed document chunks | **Adaptive Semantic Chunking** |
| One-size-fits-all queries | **Query Complexity-Aware Retrieval** |
| No conversation context | **Session-Based Memory** |
| Blind trust in answers | **Relevance Detection System** |
| No performance metrics | **RAGAS Evaluation Framework** |
| Siloed documents | **Cross-Document Relationship Analysis** |

This project demonstrates deep understanding of **modern information retrieval**, **LLM systems**, and **production-grade AI architecture**—skills highly valued in research and industry.

---

## ✨ Key Features

### 🔍 Advanced Hybrid Retrieval Pipeline

The core of this system is a production-grade retrieval pipeline that combines multiple search paradigms:

1. **MultiQueryRetriever** - Generates 3-5 query variants using the LLM to improve recall
2. **Dense Semantic Search** - ChromaDB vector search using `all-MiniLM-L6-v2` embeddings
3. **Sparse Keyword Search** - BM25 algorithm for exact term matching
4. **Reciprocal Rank Fusion (RRF)** - Intelligent combination of all retrieval methods (k=60)
5. **Cross-Encoder Reranking** - Uses `ms-marco-MiniLM-L-6-v2` to precisely reorder final results

This pipeline significantly outperforms any single retrieval method by capturing both semantic meaning and exact keyword matches.

### 🧠 Query Complexity-Aware Retrieval

Instead of treating every question the same, the system **analyzes each query** and adapts its retrieval strategy:

- **Simple** (k=5): Direct factual questions — fast, minimal retrieval
- **Comparative** (k=8): "Compare A vs B" — multi-query enabled
- **Multi-hop** (k=10): Complex reasoning — query decomposition enabled  
- **Open-ended** (k=12): Broad discussions — expanded retrieval

The `QueryComplexityAnalyzer` uses both pattern matching and LLM-based analysis to classify queries with confidence scores.

### 💬 Conversational Memory

The system remembers previous questions within a session and uses that context to improve answers:

- Session-based storage with up to 10 conversation turns
- ~2000 character context window injected into prompts
- Toggle control to enable/disable context inclusion
- Supports multiple concurrent conversation sessions

This demonstrates understanding of **context window limitations** and **memory management in LLM systems**—critical skills for production AI applications.

### ✅ Intelligent Relevance Detection

The system automatically detects when users ask irrelevant questions and responds politely:

- Three-layer detection: keyword matching → semantic similarity → LLM judgment
- Confidence scoring with detailed reasoning
- Generates helpful suggestions for on-topic questions
- Configurable per-query

This prevents hallucinations by ensuring the LLM only answers questions relevant to the uploaded documents.

### 📄 Adaptive Semantic Chunking

Documents are split intelligently, not arbitrarily:

- Respects semantic boundaries (paragraphs, headings)
- Adaptive chunk sizes (200-1000 chars with 150 char overlap)
- Preserves document metadata (page number, chunk index, document ID)
- Heading-aware splitting for better context preservation

### 🔀 Query Decomposition for Multi-Hop Reasoning

For complex questions requiring multiple reasoning steps:

- Decomposes into atomic sub-questions
- Retrieves relevant documents for each sub-question
- Synthesizes answers from all sub-answers
- Deduplicates and reranks combined results

### 📊 Cross-Document Relationship Analysis

When multiple PDFs are uploaded, the system analyzes their relationships:

- Entity extraction (persons, organizations, concepts, dates, numbers)
- Finds shared entities between documents
- Determines relationship types (conceptually related, author-citation related, etc.)
- Calculates connection strength scores
- Provides network visualization data

This demonstrates **knowledge graph construction** and **cross-document reasoning** capabilities.

### 🗜️ Contextual Compression

For large retrieved documents, the system can compress them:

- LLM-based extraction of only relevant spans
- Reduces token usage while maintaining answer quality
- Configurable compression depth

### 📈 Built-in Evaluation Framework

Comprehensive RAG evaluation using **RAGAS** metrics:

- **Faithfulness**: How accurately answer reflects context
- **Answer Relevancy**: How relevant answer is to question
- **Context Precision**: Precision of top-k contexts
- **Context Recall**: Recall of ground truth

Plus custom metrics: latency, completeness, error rate, context diversity. Export results as JSON or CSV.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         RAG Chatbot Pro Architecture                             │
└─────────────────────────────────────────────────────────────────────────────────┘

                              ┌──────────────┐
                              │   User UI    │
                              │  (Streamlit) │
                              └──────┬───────┘
                                     │ HTTP/WebSocket
                              ┌──────▼───────┐
                              │  FastAPI     │
                              │  Backend     │
                              └──────┬───────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         │                           │                           │
  ┌──────▼───────┐         ┌────────▼────────┐       ┌──────────▼──────────┐
  │   Session    │         │  Relevance     │       │      Analytics      │
  │  Management  │         │   Detection    │       │     Tracking        │
  └──────┬───────┘         └────────┬────────┘       └──────────┬──────────┘
         │                          │                           │
         │                   ┌──────▼───────┐                  │
         │                   │   Query      │                  │
         │                   │  Complexity  │                  │
         │                   │   Analyzer   │                  │
         │                   └──────┬───────┘                  │
         │                          │                           │
    ┌────▼──────────────────────────▼──────────────────────────▼─────┐
    │                    RETRIEVAL PIPELINE                           │
    │                                                                    │
    │  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐          │
    │  │  MultiQuery │   │    Dense     │   │   Sparse     │          │
    │  │   Generator │   │   (ChromaDB) │   │    (BM25)    │          │
    │  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘          │
    │         │                  │                  │                   │
    │         └──────────────────┼──────────────────┘                   │
    │                            │                                      │
    │                      ┌──────▼───────┐                            │
    │                      │     RRF      │                            │
    │                      │   (Fusion)   │                            │
    │                      └──────┬───────┘                            │
    │                            │                                      │
    │                      ┌──────▼───────┐                            │
    │                      │  Cross-      │                            │
    │                      │  Encoder     │                            │
    │                      │  Reranking   │                            │
    │                      └──────┬───────┘                            │
    └────────────────────────────┼────────────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    LLM Generation     │
                    │   (ChatOllama/minimax)│
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │     Response with       │
                    │  Sources & Analytics   │
                    └─────────────────────────┘
```

---

## 📦 Tech Stack

| Component | Technology | Purpose |
|------------|------------|---------|
| **Backend** | FastAPI + Uvicorn | REST API with async support |
| **Frontend** | Streamlit | Modern dark-themed UI |
| **Vector Store** | ChromaDB | Persistent embeddings storage |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 | Semantic embeddings |
| **LLM** | ChatOllama (minimax-m2.5:cloud) | Answer generation |
| **Framework** | LangChain | RAG chain orchestration |
| **Sparse Search** | rank_bm25 (BM25Okapi) | Keyword search |
| **Reranking** | Cross-Encoder (ms-marco-MiniLM-L-6-v2) | Precision ranking |
| **Evaluation** | RAGAS | Metrics computation |

---

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.10+
- Ollama installed locally (for local LLM)

### 1. Clone and Setup

```bash
git clone https://github.com/Siri1702/RAG-PDF-Chatbot.git
cd RAG_Chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv myenv
# Windows:
myenv\Scripts\activate
# Linux/Mac:
source myenv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Ollama

```bash
ollama serve
ollama pull minimax-m2.5:cloud
```

### 5. Start Backend API

```bash
uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Start Frontend (in new terminal)

```bash
streamlit run frontend.py
```

The application will be available at **`http://localhost:8500`**

---

## 💻 Usage

### Upload Documents

1. Navigate to the **Chat** tab
2. Expand "Upload Documents" section
3. Select one or more PDF files
4. Click **Process** to build the vector store

### Ask Questions

1. Type your question in the input field
2. Toggle **Conversation Context** for follow-up questions
3. Choose an **Answer Style** (Conversational, Technical, ELI5, etc.)
4. Toggle **Smart Retrieval** for adaptive complexity-based retrieval

### View Analytics

1. Go to the **Analytics** tab
2. See query trends, complexity distribution
3. View strategy performance metrics

### Run Evaluation

1. Go to the **Evaluation** tab
2. Select test mode (Quick/Standard/Comprehensive)
3. Click **Run Evaluation**
4. Download results as JSON or CSV

---

## 🎯 Answer Styles

The chatbot supports multiple answer styles that can be selected from the sidebar:

| Style | Description |
|-------|-------------|
| **Conversational** | Friendly, natural tone as if explaining to a friend |
| **Explain like I'm 5** | Simple language with analogies |
| **Expert / Technical** | Detailed, precise terminology |
| **Concise summary** | Shortest possible complete answer |
| **Bulleted list** | Clear bulleted format |
| **Story / narrative** | Storytelling frame |
| **Formal** | Professional business/academic language |
| **Custom** | Your own custom instructions |

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload_pdf/` | POST | Upload PDFs, builds vector store with hybrid search |
| `/documents/` | GET | List all uploaded documents |
| `/documents/{doc_id}` | DELETE | Delete specific document |
| `/ask_question/` | POST | Ask question with context |
| `/ask_question_stream/` | POST | Streaming responses |
| `/check_relevance/` | POST | Check query relevance |
| `/session/create` | POST | Create new session |
| `/session/{session_id}/history` | GET | Get conversation history |
| `/analyze_query/` | POST | Analyze query complexity |
| `/retrieval_strategies/` | GET | Get strategy info |
| `/analytics/` | GET | Get automatic analytics |
| `/evaluate/` | POST | Run evaluation |
| `/documents/relationships/` | GET | Get cross-document relationships |
| `/feedback/retrieval/` | POST | Record retrieval feedback |

---

## 🔬 Research Competencies Demonstrated

This project showcases expertise in:

1. **Information Retrieval**: Hybrid search, BM25, embeddings, reranking
2. **LLM Systems**: Prompt engineering, RAG chains, context management
3. **Query Analysis**: Complexity classification, decomposition
4. **Evaluation**: RAGAS metrics, performance analytics
5. **System Design**: Session management, async processing, caching
6. **Multi-document Reasoning**: Entity extraction, relationship analysis

---

## 📁 Project Structure

```
RAG_Chatbot/
├── backend.py              # FastAPI application with all endpoints
├── frontend.py             # Streamlit UI with modern dark theme
├── evaluate_rag.py         # Standalone evaluation script
├── requirements.txt        # Python dependencies
├── chroma_db/             # Persisted vector database
├── README.md               # This file
├── CLAUDE.md               # Project instructions for AI assistants
└── PHASE_PLAN.md           # Future enhancement roadmap
```

---

## 📊 What Makes This Different from Other RAG Bots

### 1. Multi-Layer Retrieval

```python
# Most bots use ONE method:
results = vectorstore.similarity_search(query)

# This bot uses FIVE layers:
1. MultiQueryRetriever.generate_variants()  # Query expansion
2. vectorstore.similarity_search()           # Dense search
3. bm25.search()                            # Sparse search  
4. reciprocal_rank_fusion()                 # Result combination
5. cross_encoder.rerank()                    # Final ranking
```

### 2. Adaptive Strategy Selection

```python
# Most bots use fixed k=5 for everything
# This bot adapts based on query type:
if query_complexity == "simple":
    k = 5, no_multi_query
elif query_complexity == "comparative":
    k = 8, multi_query_enabled
elif query_complexity == "multi_hop":
    k = 10, decomposition_enabled
elif query_complexity == "open_ended":
    k = 12, expanded_retrieval
```

### 3. Relevance Filtering

```python
# Most bots answer anything
# This bot detects irrelevance:
if not is_relevant(query):
    return polite_refusal_with_suggestions()
```

### 4. Built-in Evaluation

```python
# Most bots have no metrics
# This bot tracks:
- faithfulness (answer-context alignment)
- answer_relevancy (answer-question alignment)
- context_precision (retrieval accuracy)
- context_recall (coverage)
- latency_ms (performance)
```

---

## 🧪 Testing

### Run Evaluation Script

```bash
python evaluate_rag.py --questions 10 --synthetic
```

### Run with Custom Questions

```bash
python evaluate_rag.py --questions 5 --no-ragas
```

---

## 📝 License

MIT License

---

## 🤝 Contributing

Contributions are welcome! Whether it's bug fixes, new features, or documentation improvements, feel free to submit a Pull Request.

---

## 🙏 Acknowledgments

- [LangChain](https://python.langchain.com/) - Framework for LLM applications
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [RAGAS](https://docs.ragas.io/) - RAG evaluation framework
- [Streamlit](https://streamlit.io/) - UI framework
- [sentence-transformers](https://sbert.net/) - Embedding models

---

<p align="center">
  <sub>Built with ❤️ for educational and research purposes</sub>
</p>
