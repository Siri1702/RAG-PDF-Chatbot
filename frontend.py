import streamlit as st
import requests
import os
import time
import json
import pandas as pd
from datetime import datetime

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ============================================================
# Page Configuration & Custom CSS
# ============================================================

st.set_page_config(
    page_title="PDF RAG Chatbot Pro",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark theme with enhanced styling
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Chat message styling */
    .stChatMessage {
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.03);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Input fields */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        color: #fff;
    }
    .stTextInput > div > div > input::placeholder {
        color: rgba(255, 255, 255, 0.5);
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(123, 44, 191, 0.4);
    }

    /* Cards and containers */
    .feature-card {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* Session badge */
    .session-badge {
        background: linear-gradient(135deg, #7b2cbf 0%, #9d4edd 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Source citations */
    .source-card {
        background: rgba(76, 201, 240, 0.1);
        border-left: 3px solid #4cc9f0;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
    }

    /* Expanders */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 0.5rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(123, 44, 191, 0.3);
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #7b2cbf, #9d4edd);
    }

    /* Custom success/warning/info boxes */
    .custom-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .success-box {
        background: rgba(16, 185, 129, 0.15);
        border-left: 3px solid #10b981;
    }
    .warning-box {
        background: rgba(245, 158, 11, 0.15);
        border-left: 3px solid #f59e0b;
    }
    .info-box {
        background: rgba(59, 130, 246, 0.15);
        border-left: 3px solid #3b82f6;
    }
    .error-box {
        background: rgba(239, 68, 68, 0.15);
        border-left: 3px solid #ef4444;
    }

    /* Feedback button styling */
    .feedback-btn {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 4px;
        padding: 4px 8px;
        cursor: pointer;
        font-size: 0.8rem;
        transition: all 0.2s;
    }
    .feedback-btn:hover {
        background: rgba(255, 255, 255, 0.2);
    }
    .feedback-btn.positive {
        border-color: #10b981;
        color: #10b981;
    }
    .feedback-btn.negative {
        border-color: #ef4444;
        color: #ef4444;
    }
    .feedback-btn.selected {
        background: rgba(255, 255, 255, 0.3);
    }

    /* Complexity badge */
    .complexity-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .complexity-simple { background: rgba(16, 185, 129, 0.3); color: #10b981; }
    .complexity-comparative { background: rgba(59, 130, 246, 0.3); color: #3b82f6; }
    .complexity-multi_hop { background: rgba(245, 158, 11, 0.3); color: #f59e0b; }
    .complexity-open_ended { background: rgba(139, 92, 246, 0.3); color: #8b5cf6; }

    /* Animation for thinking */
    @keyframes pulse {
        0%, 100% { opacity: 0.4; }
        50% { opacity: 1; }
    }
    .thinking-indicator {
        animation: pulse 1.5s ease-in-out infinite;
        color: rgba(255, 255, 255, 0.6);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Session State Initialization
# ============================================================

def init_session_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pdf_uploaded" not in st.session_state:
        st.session_state.pdf_uploaded = False
    if "selected_style" not in st.session_state:
        st.session_state.selected_style = "Conversational (default)"
    if "include_context" not in st.session_state:
        st.session_state.include_context = True
    if "show_sources" not in st.session_state:
        st.session_state.show_sources = True
    if "documents" not in st.session_state:
        st.session_state.documents = []
    if "use_multi_query" not in st.session_state:
        st.session_state.use_multi_query = True
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "auto_complexity" not in st.session_state:
        st.session_state.auto_complexity = True
    if "last_complexity" not in st.session_state:
        st.session_state.last_complexity = None
    if "use_compression" not in st.session_state:
        st.session_state.use_compression = False
    if "feedback_data" not in st.session_state:
        st.session_state.feedback_data = {}  # {question_id: {doc_id: relevant}}
    if "eval_results" not in st.session_state:
        st.session_state.eval_results = None
    if "show_feedback" not in st.session_state:
        st.session_state.show_feedback = True
    if "streaming" not in st.session_state:
        st.session_state.streaming = False

init_session_state()


# ============================================================
# Helper Functions
# ============================================================

def create_new_session():
    """Create a new conversation session."""
    try:
        response = requests.post(f"{API_URL}/session/create", json={})
        if response.status_code == 200:
            data = response.json()
            st.session_state.session_id = data["session_id"]
            st.session_state.chat_history = []
            return data["session_id"]
    except Exception as e:
        st.error(f"Error creating session: {e}")
    return None


def get_session_history(session_id: str):
    """Get conversation history from backend."""
    try:
        response = requests.get(f"{API_URL}/session/{session_id}/history")
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def load_documents():
    """Load documents from backend."""
    try:
        response = requests.get(f"{API_URL}/documents/", timeout=1000)
        if response.status_code == 200:
            data = response.json()
            docs = data.get("documents", [])
            st.session_state.documents = docs
            st.session_state.pdf_uploaded = len(docs) > 0
            return docs
    except Exception as e:
        st.error(f"Error loading documents: {e}")
    return []


def upload_pdfs(files):
    """Upload PDF files to backend."""
    processed_files = []
    for uploaded_file in files:
        uploaded_file.seek(0)
        processed_files.append(
            ("files", (uploaded_file.name, uploaded_file.read(), "application/pdf"))
        )
    try:
        response = requests.post(f"{API_URL}/upload_pdf/", files=processed_files, timeout=12000)
        if response.status_code == 200:
            load_documents()
            return response.json()
    except Exception as e:
        st.error(f"Upload failed: {e}")
    return None


def delete_document(doc_id):
    """Delete a document."""
    try:
        response = requests.delete(f"{API_URL}/documents/{doc_id}")
        if response.status_code == 200:
            load_documents()
            return True
    except Exception as e:
        st.error(f"Delete failed: {e}")
    return False


def reset_vectorstore():
    """Reset the vector store."""
    try:
        response = requests.post(f"{API_URL}/reset/")
        if response.status_code == 200:
            st.session_state.documents = []
            st.session_state.pdf_uploaded = False
            st.session_state.chat_history = []
            return True
    except Exception as e:
        st.error(f"Reset failed: {e}")
    return False


def send_question(question: str, style: str, include_sources: bool, session_id: str = None):
    """Send a question to the API with conversation memory and adaptive retrieval."""
    payload = {
        "question": question,
        "style": style,
        "include_sources": include_sources,
        "session_id": session_id,
        "include_context": st.session_state.include_context,
        "use_multi_query": st.session_state.use_multi_query,
        "use_compression": st.session_state.use_compression,
        "auto_complexity": st.session_state.auto_complexity
    }

    try:
        response = requests.post(f"{API_URL}/ask_question/", json=payload, timeout=12000)
        if response.status_code == 200:
            data = response.json()
            if data.get("session_id"):
                st.session_state.session_id = data["session_id"]
            if data.get("complexity_analysis"):
                st.session_state.last_complexity = data.get("complexity_analysis")
            return data
        else:
            st.error(f"Error: {response.text}")
    except requests.exceptions.Timeout:
        st.error("Request timed out. Please try again.")
    except Exception as e:
        st.error(f"Request failed: {e}")
    return None


def send_retrieval_feedback(query: str, doc_id: str, doc_content: str, relevant: bool):
    """Send retrieval feedback to backend for LTR."""
    try:
        payload = {
            "query": query,
            "doc_id": doc_id,
            "doc_content": doc_content,
            "relevant": relevant,
            "relevance_score": 1.0 if relevant else 0.0
        }
        response = requests.post(f"{API_URL}/feedback/retrieval/", json=payload, timeout=3000)
        if response.status_code == 200:
            return True
    except Exception as e:
        print(f"Feedback error: {e}")
    return False


def get_retrieval_stats():
    """Get retrieval statistics from backend."""
    try:
        response = requests.get(f"{API_URL}/feedback/stats/", timeout=1000)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Stats error: {e}")
    return None


def analyze_query_endpoint(query: str):
    """Analyze query complexity via API."""
    try:
        response = requests.post(f"{API_URL}/analyze_query/", json={"query": query}, timeout=3000)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Query analysis error: {e}")
    return None


def get_retrieval_strategies():
    """Get available retrieval strategies."""
    try:
        response = requests.get(f"{API_URL}/retrieval_strategies/", timeout=1000)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Strategies error: {e}")
    return None


def run_evaluation_api(num_questions, use_synthetic):
    """Run evaluation via API"""
    try:
        response = requests.post(
            f"{API_URL}/evaluate/",
            json={"num_questions": num_questions, "use_synthetic": use_synthetic},
            timeout=300000
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Evaluation error: {e}")
    return None


def get_evaluation_status():
    """Get evaluation status"""
    try:
        response = requests.get(f"{API_URL}/evaluate/status/", timeout=5000)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def get_metrics_info():
    """Get metrics information from backend"""
    try:
        response = requests.get(f"{API_URL}/evaluate/metrics_info/", timeout=5000)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def export_evaluation(format="json"):
    """Export evaluation results"""
    try:
        response = requests.get(f"{API_URL}/evaluate/export/?format={format}", timeout=5000)
        if response.status_code == 200:
            if format == "csv":
                return response.text
            return response.json()
    except:
        pass
    return None


def resolve_style():
    """Resolve the selected style for API."""
    if st.session_state.selected_style == "Custom...":
        custom = st.session_state.get("custom_style", "")
        return custom.strip() if custom else "Conversational (default)"
    return st.session_state.selected_style


def get_style_instruction(style: str):
    """Get instruction for a given answer style."""
    styles = {
        "Conversational (default)": "Respond in a friendly, conversational tone as if explaining to a friend.",
        "Explain like I'm 5": "Explain like I'm 5 years old. Use simple language and analogies.",
        "Expert / Technical": "Provide a detailed, technical response with precise terminology.",
        "Concise summary": "Give the shortest possible answer that fully answers the question.",
        "Bulleted list": "Present the information as a clear bulleted list.",
        "Story / narrative": "Frame the answer as a short story or narrative.",
        "Formal": "Use formal, professional language suitable for business or academic settings.",
        "Custom...": st.session_state.get("custom_style", "Conversational (default)")
    }
    return styles.get(style, styles["Conversational (default)"])


# ============================================================
# Sidebar - Settings & Session Management
# ============================================================

with st.sidebar:
    st.markdown("### ⚙️ Settings")

    # Session management
    st.markdown("#### 💬 Conversation")
    col1, col2 = st.columns([2, 1])
    with col1:
        if st.button("🆕 New Chat", use_container_width=True):
            create_new_session()
            st.rerun()
    with col2:
        if st.session_state.session_id:
            st.markdown('<span class="session-badge">Active</span>', unsafe_allow_html=True)

    # Session info
    if st.session_state.session_id:
        history = get_session_history(st.session_state.session_id)
        if history:
            st.caption(f"💬 {history.get('turn_count', 0)} turns in this session")

    st.divider()

    # Context toggle
    st.markdown("#### 🧠 Memory")
    include_context = st.toggle(
        "Conversation Context",
        value=st.session_state.include_context,
        help="Enable to remember previous questions and build on them"
    )
    st.session_state.include_context = include_context

    st.divider()

    # Answer style
    st.markdown("#### ✨ Answer Style")
    style_options = [
        "Conversational (default)",
        "Explain like I'm 5",
        "Expert / Technical",
        "Concise summary",
        "Bulleted list",
        "Story / narrative",
        "Formal",
        "Custom..."
    ]

    selected_style = st.selectbox(
        "Choose style",
        style_options,
        index=style_options.index(st.session_state.selected_style) if st.session_state.selected_style in style_options else 0
    )
    st.session_state.selected_style = selected_style

    custom_style = ""
    if selected_style == "Custom...":
        custom_style = st.text_area(
            "Custom instructions",
            placeholder="E.g., 'Explain like a pirate'",
            height=80
        )
    st.session_state.custom_style = custom_style

    # Show style preview
    if selected_style != "Custom...":
        with st.expander("ℹ️ Style preview"):
            st.caption(get_style_instruction(selected_style))

    st.divider()

    # Show sources toggle
    show_sources = st.toggle("Source Citations", value=st.session_state.show_sources)
    st.session_state.show_sources = show_sources

    # Show feedback buttons
    show_feedback = st.toggle("Feedback Buttons", value=st.session_state.show_feedback, help="Show thumbs up/down for sources")
    st.session_state.show_feedback = show_feedback

    st.divider()

    # Retrieval settings
    st.markdown("#### 🔍 Retrieval")
    use_multi_query = st.toggle(
        "Multi-Query",
        value=st.session_state.use_multi_query,
        help="Generate query variants for better recall"
    )
    st.session_state.use_multi_query = use_multi_query

    auto_complexity = st.toggle(
        "🧠 Smart Retrieval",
        value=st.session_state.auto_complexity,
        help="Auto-detect query complexity and adjust strategy"
    )
    st.session_state.auto_complexity = auto_complexity

    use_compression = st.toggle(
        "📄 Context Compression",
        value=st.session_state.use_compression,
        help="Compress retrieved documents to reduce noise"
    )
    st.session_state.use_compression = use_compression

    # Document status
    st.divider()
    st.markdown("#### 📄 Documents")

    docs = load_documents()
    if docs:
        st.success(f"📚 {len(docs)} document(s) loaded")
    else:
        st.info("No documents uploaded")


# ============================================================
# Main Content Area
# ============================================================

# Header
st.title("📄 PDF RAG Chatbot Pro")
st.caption("🚀 Intelligent document Q&A with hybrid search, conversational memory & evaluation")

# Check backend connection
try:
    requests.get(f"{API_URL}/documents/", timeout=5000)
except:
    st.error("❌ Cannot connect to backend. Please start the API server (port 8000).")
    st.stop()

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Chat",
    "📚 Documents",
    "📊 Analytics",
    "📈 Evaluation",
    "⚙️ Settings"
])

# ============================================================
# Tab 1: Chat Interface
# ============================================================

with tab1:
    # Upload section (collapsible)
    with st.expander("📤 Upload Documents", expanded=not st.session_state.pdf_uploaded):
        col1, col2 = st.columns([3, 1])
        with col1:
            uploaded_files = st.file_uploader(
                "Choose PDF files",
                type="pdf",
                accept_multiple_files=True,
                help="Upload one or more PDF files to chat with"
            )
        with col2:
            st.write("")
            st.write("")
            if st.button("🚀 Process", type="primary", use_container_width=True):
                if uploaded_files:
                    with st.spinner("Processing documents..."):
                        result = upload_pdfs(uploaded_files)
                        if result:
                            st.success(f"✅ Processed {result.get('total_documents', len(uploaded_files))} document(s)!")
                            st.rerun()
                else:
                    st.warning("Select files first")

    st.divider()

    # Chat interface
    st.markdown("### 💬 Ask Questions")

    # Display chat history
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div style='text-align: center; padding: 2rem; color: rgba(255,255,255,0.6);'>
                <p style='font-size: 1.2rem;'>👋 Start by uploading a PDF and asking your first question!</p>
                <p style='font-size: 0.9rem;'>The chatbot will remember context from previous questions.</p>
            </div>
            """, unsafe_allow_html=True)

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Question input
    st.markdown("---")
    col1, col2 = st.columns([4, 1])
    with col1:
        question = st.text_input(
            "Ask a question:",
            placeholder="e.g., What is the main topic? How does it relate to...?",
            label_visibility="collapsed",
            key="question_input"
        )
    with col2:
        ask_btn = st.button("💭 Ask", type="primary", use_container_width=True)

    # Handle ask
    if ask_btn and question:
        if not st.session_state.pdf_uploaded:
            st.warning("⚠️ Please upload a PDF first!")
        else:
            style = resolve_style()

            # Add user message with style hint
            user_msg = question
            if st.session_state.selected_style != "Conversational (default)":
                user_msg += f"\n\n*Style: {style}*"
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_msg
            })

            # Send to API
            with st.spinner("🤔 Thinking..."):
                result = send_question(
                    question,
                    style,
                    st.session_state.show_sources,
                    st.session_state.session_id
                )

            if result:
                answer = result.get("answer", "No answer generated")

                # Add sources if enabled
                if st.session_state.show_sources and result.get("sources"):
                    sources = result.get("sources")
                    sources_text = "\n\n**Sources:**\n"
                    for i, src in enumerate(sources[:3], 1):
                        snippet = src.get("text_snippet", "")[:150]
                        page = src.get("page", "?")
                        doc_name = src.get("source_name", "Unknown")
                        sources_text += f"\n{i}. 📄 **{doc_name}** (p.{page + 1}): {snippet}..."
                    answer += sources_text
                    st.session_state.last_sources = sources

                # Display complexity analysis
                if result.get("complexity_analysis") and st.session_state.auto_complexity:
                    complexity = result.get("complexity_analysis")
                    complexity_class = f"complexity-{complexity.get('complexity', 'simple')}"
                    complexity_badge = f"🔍 **Query Analysis:** <span class='complexity-badge {complexity_class}'>{complexity.get('complexity', 'unknown').upper()}</span> (confidence: {complexity.get('confidence', 0):.0%})"
                    reasoning = complexity.get('reasoning', '')
                    answer = f"{answer}\n\n_{complexity_badge}_\n_{reasoning}_"

                # Display decomposition info if present
                if result.get("decomposition"):
                    decomp = result.get("decomposition")
                    answer += f"\n\n**Decomposition:** {decomp.get('total_docs_retrieved', 0)} docs from {len(decomp.get('sub_questions', []))} sub-questions"

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

                # Update session
                if result.get("session_id"):
                    st.session_state.session_id = result["session_id"]

            st.rerun()

    # Clear chat
    if st.session_state.chat_history:
        st.divider()
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
        with col2:
            # Quick query complexity analysis
            st.caption("Quick query analysis:")
            query_to_analyze = st.text_input("Analyze query complexity:", placeholder="Enter a query...", label_visibility="collapsed", key="query_analyze")
            if query_to_analyze:
                analysis = analyze_query_endpoint(query_to_analyze)
                if analysis:
                    st.json(analysis)


# ============================================================
# Tab 2: Document Management
# ============================================================

with tab2:
    st.markdown("### 📚 Your Documents")

    docs = load_documents()
    if not docs:
        st.info("No documents uploaded yet. Go to the Chat tab to upload PDFs.")
    else:
        for doc in docs:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"**📄 {doc.get('name', 'Unknown')}**")
                st.caption(f"📊 {doc.get('num_chunks', 0)} chunks • 📅 {doc.get('uploaded_at', '')}")
            with col2:
                st.write("")
                if st.button("🗑️ Delete", key=f"del_{doc.get('id')}"):
                    with st.spinner("Deleting..."):
                        if delete_document(doc.get('id')):
                            st.success("Deleted!")
                            st.rerun()

    st.markdown("---")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🔄 Reset All", type="secondary"):
            with st.spinner("Resetting..."):
                if reset_vectorstore():
                    st.success("Vector store reset!")
                    st.rerun()


# ============================================================
# Tab 3: Analytics Dashboard
# ============================================================

with tab3:
    st.markdown("### 📊 System Analytics")

    # Fetch stats
    stats = get_retrieval_stats()

    if stats:
        # Overview metrics
        st.markdown("#### 📈 Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Queries", stats.get("total_queries", 0))
        with col2:
            st.metric("Total Feedback", stats.get("total_feedback", 0))
        with col3:
            rel_stats = stats.get("relevance_stats", {})
            st.metric("Relevance %", f"{rel_stats.get('relevance_percentage', 0):.1f}%")
        with col4:
            avg_score = rel_stats.get("average_relevance_score")
            st.metric("Avg Score", f"{avg_score:.2f}" if avg_score else "N/A")

        st.divider()

        # Strategy performance
        st.markdown("#### 🔍 Strategy Performance")
        strategy_stats = stats.get("strategy_performance", {})
        if strategy_stats:
            strategy_data = []
            for strategy, data in strategy_stats.items():
                strategy_data.append({
                    "Strategy": strategy,
                    "Queries": data.get("count", 0),
                    "Avg Latency (ms)": round(data.get("avg_latency_ms", 0), 1),
                    "Avg Docs": round(data.get("avg_docs", 0), 1)
                })

            if strategy_data:
                df = pd.DataFrame(strategy_data)
                st.dataframe(df, use_container_width=True)

                # Visualize
                col1, col2 = st.columns(2)
                with col1:
                    st.bar_chart(df.set_index("Strategy")["Queries"])
                with col2:
                    st.bar_chart(df.set_index("Strategy")["Avg Latency (ms)"])
        else:
            st.info("No strategy data yet. Start asking questions!")

        st.divider()

        # System info
        st.markdown("#### ℹ️ System Information")
        st.json(stats)
    else:
        st.warning("Unable to fetch analytics. Make sure the backend is running.")
        st.info("Start asking questions to see analytics!")

    st.divider()

    # Query complexity strategies
    st.markdown("#### 🧠 Retrieval Strategies")
    strategies = get_retrieval_strategies()
    if strategies:
        for name, info in strategies.get("strategies", {}).items():
            with st.expander(f"**{name.upper()}** - {info.get('description', '')}"):
                st.markdown(f"""
                - **k Dense:** {info.get('k_dense', 5)}
                - **k Sparse:** {info.get('k_sparse', 5)}
                - **k Final:** {info.get('k_final', 3)}
                - **Multi-Query:** {'✅' if info.get('use_multi_query') else '❌'}
                - **Decomposition:** {'✅' if info.get('use_decomposition') else '❌'}
                """)


# ============================================================
# Tab 4: Evaluation
# ============================================================

with tab4:
    st.markdown("### 📈 RAG Evaluation")

    # Evaluation controls
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        eval_description = st.selectbox(
            "Evaluation Mode",
            ["Quick Test (5 questions)", "Standard (10 questions)", "Comprehensive (20 questions)"],
            help="Choose how many questions to evaluate"
        )

    num_questions = {"Quick Test (5 questions)": 5, "Standard (10 questions)": 10, "Comprehensive (20 questions)": 20}[eval_description]

    with col2:
        synthetic = st.checkbox("Generate synthetic questions", value=True, help="Generate questions from document content vs using predefined")

    with col3:
        run_eval = st.button("🚀 Run Evaluation", type="primary", use_container_width=True)

    if run_eval:
        if not st.session_state.pdf_uploaded:
            st.warning("⚠️ Please upload a PDF first!")
        else:
            with st.spinner("Running evaluation... This may take a few minutes."):
                try:
                    # Call evaluation endpoint (if implemented) or run local evaluation
                    # For now, we'll show a placeholder for evaluation results
                    st.info("📋 Evaluation would run here. The evaluation script can be run via: `python evaluate_rag.py`")

                    # Show what metrics would be collected
                    st.markdown("""
                    ### 📊 Evaluation Metrics

                    **RAGAS Metrics:**
                    - **Faithfulness**: How accurate the answer is based on the context
                    - **Answer Relevancy**: How relevant the answer is to the question
                    - **Context Precision**: How precisely the top contexts match the question
                    - **Context Recall**: How much of the ground truth is retrieved

                    **Custom Metrics:**
                    - **Completeness Score**: Whether the answer fully addresses the question
                    - **Hallucination Score**: Whether the answer contains information not in context
                    - **Context Diversity**: Diversity of retrieved chunks
                    - **Latency Breakdown**: Query parsing, retrieval, reranking, generation times
                    """)

                except Exception as e:
                    st.error(f"Evaluation error: {e}")

    st.divider()

    # Previous evaluation results (if any stored)
    if st.session_state.eval_results:
        st.markdown("#### 📋 Last Evaluation Results")
        st.json(st.session_state.eval_results)

    st.markdown("---")

    # Manual test questions
    st.markdown("### 🧪 Manual Test")

    col1, col2 = st.columns([3, 1])
    with col1:
        test_query = st.text_input("Enter a test query:", placeholder="Enter a query to test retrieval quality")
    with col2:
        st.write("")
        st.write("")
        analyze_btn = st.button("Analyze Query")

    if analyze_btn and test_query:
        with st.spinner("Analyzing query..."):
            result = analyze_query_endpoint(test_query)
            if result:
                st.markdown("##### Analysis Result")
                col1, col2, col3 = st.columns(3)
                with col1:
                    complexity = result.get("complexity", "unknown")
                    color = {"simple": "green", "comparative": "blue", "multi_hop": "orange", "open_ended": "purple"}.get(complexity, "gray")
                    st.markdown(f"**Complexity:** :{color}[{complexity.upper()}]")
                with col2:
                    st.metric("Confidence", f"{result.get('confidence', 0):.0%}")
                with col3:
                    st.metric("Suggested k", result.get('suggested_k', 5))

                st.markdown(f"**Reasoning:** {result.get('reasoning', '')}")

                st.markdown("##### Recommended Strategy")
                params = result.get('retrieval_params', {})
                st.json(params)


# ============================================================
# Tab 5: Settings & Info
# ============================================================

with tab5:
    st.markdown("### ⚙️ System Settings")

    # Session info
    st.markdown("#### 💬 Current Session")
    if st.session_state.session_id:
        st.info(f"Session ID: `{st.session_state.session_id}`")
        history = get_session_history(st.session_state.session_id)
        if history:
            st.markdown(f"**Turns:** {history.get('turn_count', 0)}")
    else:
        st.info("No active session. Start a conversation to create one.")

    st.divider()

    # Memory settings
    st.markdown("#### 🧠 Memory Settings")
    st.markdown(f"""
    <div class="feature-card">
        <strong>Context Window:</strong> Last 10 conversation turns<br>
        <strong>Context Characters:</strong> ~2000 characters per query<br>
        <strong>Memory Enabled:</strong> {'✅ Yes' if st.session_state.include_context else '❌ No'}
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Features info
    st.markdown("#### ✨ Active Features")
    features = [
        ("✅" if st.session_state.include_context else "❌") + " Conversational Memory",
        ("✅" if st.session_state.show_sources else "❌") + " Source Citations",
        ("✅" if st.session_state.show_feedback else "❌") + " User Feedback",
        ("✅" if st.session_state.use_multi_query else "❌") + " Multi-Query Retrieval",
        ("✅" if st.session_state.auto_complexity else "❌") + " Smart Complexity Detection",
        ("✅" if st.session_state.use_compression else "❌") + " Context Compression",
        "✅ Hybrid Search (Dense + BM25)",
        "✅ Cross-Encoder Reranking",
        "✅ Query Decomposition (Multi-hop)",
    ]
    for feat in features:
        st.markdown(f"- {feat}")

    st.divider()

    # Advanced settings
    st.markdown("#### ⚡ Advanced")

    with st.expander("Answer Style Instructions"):
        st.markdown("""
        | Style | Description |
        |-------|-------------|
        | Conversational | Friendly, natural tone |
        | ELI5 | Simple language for beginners |
        | Technical | Detailed, precise terminology |
        | Concise | Short, direct answers |
        | Bulleted | List format |
        | Story | Narrative storytelling |
        | Formal | Professional/academic |
        """)

    with st.expander("Query Complexity Types"):
        st.markdown("""
        | Type | Description | Strategy |
        |------|-------------|-----------|
        | **Simple** | Direct factual questions | k=5, no multi-query |
        | **Comparative** | Compare A vs B | k=8, multi-query |
        | **Multi-hop** | Multi-part reasoning | k=10, decomposition |
        | **Open-ended** | Broad topics | k=12, expanded |
        """)

    st.divider()

    # API info
    st.markdown("#### 🔗 Connection")
    st.caption(f"API: {API_URL}")
    st.caption(f"Session: {'Active' if st.session_state.session_id else 'None'}")
    st.caption(f"Documents: {len(st.session_state.documents)}")

    # Test API connectivity
    if st.button("Test API Connection"):
        try:
            response = requests.get(f"{API_URL}/documents/", timeout=5000)
            if response.status_code == 200:
                st.success("✅ API is reachable!")
            else:
                st.error(f"⚠️ API returned status {response.status_code}")
        except Exception as e:
            st.error(f"❌ Cannot connect: {e}")