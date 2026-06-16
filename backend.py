from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
import uvicorn
from pathlib import Path
import os
import shutil
import tempfile
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import HuggingFaceHub
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import langchainhub as hub
from langchain_community.chat_models import ChatOllama
from fastapi.responses import StreamingResponse
import asyncio
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from collections import defaultdict
from datetime import datetime
import uuid
import json


class SourceItem(BaseModel):
    page: Optional[int]
    source: Optional[str]
    source_name: Optional[str]  # Added: document name
    score: Optional[float]
    rerank_score: Optional[float]  # Added: rerank score
    text_snippet: Optional[str]

class DocumentInfo(BaseModel):
    id: str
    name: str
    num_chunks: int
    uploaded_at: str

retriever = None
bm25 = None
cross_encoder = None
chunk_docs = []  # Store for BM25 indexing
vectordb_global = None  # Store for hybrid search
document_store = {}  # Track uploaded documents: {doc_id: DocumentInfo}
llm = None  # For MultiQueryRetriever

# ============================================================
# PHASE 2.1: Relevance Detection System
# ============================================================

class RelevanceResult(BaseModel):
    """Result of relevance detection."""
    is_relevant: bool
    confidence: float
    reasoning: str
    detected_topic: Optional[str] = None
    suggested_topic: Optional[str] = None


def detect_relevance(query: str, vectordb, llm, sample_docs: int = 5) -> RelevanceResult:
    """
    Detect if a query is relevant to the uploaded documents.

    Uses a combination of:
    1. Keyword matching with document content
    2. Semantic similarity check via embeddings
    3. LLM-based relevance judgment

    Returns RelevanceResult with is_relevant flag and reasoning.
    """
    global chunk_docs

    if not chunk_docs or vectordb is None:
        return RelevanceResult(
            is_relevant=False,
            confidence=1.0,
            reasoning="No documents uploaded yet"
        )

    # Step 1: Quick keyword check - extract key terms from query
    query_terms = set(query.lower().split())

    # Get a sample of document content for keyword matching
    sample_texts = [doc.page_content.lower() for doc in chunk_docs[:min(20, len(chunk_docs))]]
    combined_text = " ".join(sample_texts)

    # Count matching terms
    matching_terms = query_terms.intersection(set(combined_text.split()))
    keyword_match_ratio = len(matching_terms) / max(len(query_terms), 1)

    # Step 2: Semantic similarity check
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Get query embedding
        query_embedding = embeddings.embed_query(query)

        # Get average document embedding from sample
        doc_embeddings = embeddings.embed_documents(sample_texts[:10])
        doc_avg_embedding = np.mean(doc_embeddings, axis=0)

        # Calculate cosine similarity
        similarity = np.dot(query_embedding, doc_avg_embedding) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(doc_avg_embedding)
        )
    except Exception as e:
        print(f"Semantic similarity check error: {e}")
        similarity = 0.5

    # Step 3: LLM-based judgment for final determination
    doc_sample = "\n\n".join([doc.page_content[:300] for doc in chunk_docs[:3]])

    system_prompt = """You are a relevance classifier. Your task is to determine if a user's question
is related to the content of uploaded documents.

Instructions:
- Analyze the document content and the user question
- Determine if the question can be answered using ONLY the provided document context
- A question is IRRELEVANT if it:
  * Asks about topics not covered in the documents
  * Requires general world knowledge not present in documents
  * Asks about current events, sports, entertainment, or other external topics
  * Asks personal questions or opinions not grounded in documents
- A question is RELEVANT if it:
  * Can be answered using information from the documents
  * Asks about specific content, concepts, or data in the documents
  * Asks for summaries, explanations, or analysis of document content

Respond with ONLY a JSON object in this exact format:
{"relevant": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation", "detected_topic": "what the question is about", "suggested_topic": "what the documents are about if irrelevant"}"""

    user_prompt = f"""Document Content (sample):
{doc_sample}

User Question: {query}

Determine relevance:"""

    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        result = llm.invoke(messages)

        import re
        json_match = re.search(r'\{.*\}', result.content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())

            keyword_threshold = 0.2
            semantic_threshold = 0.3

            llm_relevant = data.get("relevant", True)
            llm_confidence = float(data.get("confidence", 0.5))
            llm_reasoning = data.get("reasoning", "")

            if keyword_match_ratio < keyword_threshold and similarity < semantic_threshold:
                is_relevant = False
                confidence = max(llm_confidence, 0.8)
                reasoning = f"Low keyword match ({keyword_match_ratio:.0%}) and semantic similarity ({similarity:.2f}). Question appears unrelated to document content."
            else:
                is_relevant = llm_relevant
                confidence = llm_confidence
                reasoning = llm_reasoning

            return RelevanceResult(
                is_relevant=is_relevant,
                confidence=confidence,
                reasoning=reasoning,
                detected_topic=data.get("detected_topic"),
                suggested_topic=data.get("suggested_topic")
            )
    except Exception as e:
        print(f"LLM relevance check error: {e}")

    # Fallback: Use keyword matching as primary indicator
    if keyword_match_ratio < 0.15:
        return RelevanceResult(
            is_relevant=False,
            confidence=0.7,
            reasoning=f"Low keyword match ratio ({keyword_match_ratio:.0%}). Question may not be related to documents."
        )

    return RelevanceResult(
        is_relevant=True,
        confidence=0.6,
        reasoning="Question appears to be relevant based on keyword matching"
    )


def generate_polite_refusal(query: str, relevance: RelevanceResult) -> str:
    """Generate a polite refusal message for irrelevant questions."""

    refusal_templates = [
        "I appreciate your question, but it appears to be about {topic} which isn't covered in the documents you've uploaded. I'm specifically designed to answer questions based on the content of your uploaded PDFs.",

        "Thank you for your curiosity! However, this question seems to be about {topic} rather than the content of your uploaded documents. I'd be happy to help with questions about what's in your PDFs instead.",

        "I notice your question relates to {topic}, which isn't part of the document content I have access to. I can only answer questions that can be addressed using your uploaded materials. Would you like to ask something about the documents instead?"
    ]

    import random
    template = random.choice(refusal_templates)

    detected = relevance.detected_topic or "this topic"
    suggested = relevance.suggested_topic or "the uploaded documents"

    message = template.format(topic=detected)

    message += f"\n\n📚 **I can help you with:**\n"
    message += f"- Questions about content in your PDFs\n"
    message += f"- Summaries of specific sections\n"
    message += f"- Comparisons of concepts within the documents\n"
    message += f"- Extracting specific information or data\n"
    message += f"\n💡 **Why not try:** asking about {suggested}?"

    return message


# ============================================================
# PHASE 1.3: Cross-Document Relationship Analysis
# ============================================================

# Document relationship graph
# Structure: {doc_id: {entities: [], citations: [], temporal: [], keywords: []}}
document_relationships = {}
document_entities = {}  # {doc_id: [entity_dicts]}


class EntityExtractor:
    """Extract entities and relationships from documents."""

    def __init__(self, llm):
        self.llm = llm

    def extract_entities(self, text: str, doc_id: str) -> List[Dict]:
        """Extract named entities from document text."""
        system_prompt = """You are a named entity recognition system. Extract all important entities from the document.

Extract and categorize:
1. PERSONS - People names
2. ORGANIZATIONS - Companies, institutions, governments
3. LOCATIONS - Places, countries, cities
4. DATES - Specific dates and time periods
5. CONCEPTS - Key ideas, theories, technologies
6. NUMBERS - Important statistics, percentages, data points

Respond with ONLY a JSON array of objects in this format:
[{"text": "entity name", "type": "PERSON|ORGANIZATION|LOCATION|DATE|CONCEPT|NUMBER", "context": "surrounding text"}]

Extract up to 20 most important entities:"""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Document text:\n{text[:2000]}")
            ]
            result = self.llm.invoke(messages)

            import re
            json_match = re.search(r'\[.*\]', result.content, re.DOTALL)
            if json_match:
                entities = json.loads(json_match.group())
                return entities
        except Exception as e:
            print(f"Entity extraction error: {e}")

        return []

    def find_relationships(self, doc1_entities: List, doc2_entities: List) -> Dict:
        """Find relationships between two documents based on shared entities."""
        doc1_texts = set(e.get("text", "").lower() for e in doc1_entities)
        doc2_texts = set(e.get("text", "").lower() for e in doc2_entities)

        shared = doc1_texts.intersection(doc2_texts)

        if not shared:
            return {"shared_entities": [], "relationship_type": "none", "strength": 0}

        # Determine relationship type
        doc1_types = set(e.get("type") for e in doc1_entities if e.get("text", "").lower() in shared)
        doc2_types = set(e.get("type") for e in doc2_entities if e.get("text", "").lower() in shared)

        rel_type = "related"
        if "CONCEPT" in doc1_types or "CONCEPT" in doc2_types:
            rel_type = "conceptually_related"
        if "PERSON" in doc1_types or "PERSON" in doc2_types:
            rel_type = "author_citation_related"
        if "ORGANIZATION" in doc1_types or "ORGANIZATION" in doc2_types:
            rel_type = "institutionally_related"

        # Calculate strength (0-1)
        min_entities = min(len(doc1_texts), len(doc2_texts))
        strength = len(shared) / min_entities if min_entities > 0 else 0

        return {
            "shared_entities": list(shared),
            "relationship_type": rel_type,
            "strength": min(1.0, strength)
        }


def analyze_documents_relationships() -> Dict:
    """
    Analyze relationships between all uploaded documents.

    Returns a graph of document relationships with:
    - Shared entities
    - Relationship types
    - Connection strength
    """
    global document_entities, document_store, chunk_docs

    if not document_entities or not chunk_docs:
        return {"error": "No documents uploaded yet", "relationships": []}

    doc_ids = list(document_entities.keys())
    relationships = []
    network = {"nodes": [], "links": []}

    # Create nodes for each document
    for doc_id in doc_ids:
        doc_info = document_store.get(doc_id, {})
        network["nodes"].append({
            "id": doc_id,
            "name": doc_info.get("name", "Unknown"),
            "entity_count": len(document_entities.get(doc_id, []))
        })

    # Find relationships between all document pairs
    for i, doc1_id in enumerate(doc_ids):
        for doc2_id in doc_ids[i+1:]:
            doc1_entities = document_entities.get(doc1_id, [])
            doc2_entities = document_entities.get(doc2_id, [])

            extractor = EntityExtractor(llm)
            rel = extractor.find_relationships(doc1_entities, doc2_entities)

            if rel.get("shared_entities"):
                relationships.append({
                    "doc1": doc1_id,
                    "doc2": doc2_id,
                    "doc1_name": document_store.get(doc1_id, {}).get("name", ""),
                    "doc2_name": document_store.get(doc2_id, {}).get("name", ""),
                    "shared_entities": rel.get("shared_entities", []),
                    "relationship_type": rel.get("relationship_type", "none"),
                    "strength": rel.get("strength", 0)
                })

                # Add to network links
                network["links"].append({
                    "source": doc1_id,
                    "target": doc2_id,
                    "strength": rel.get("strength", 0),
                    "type": rel.get("relationship_type", "none")
                })

    return {
        "total_documents": len(doc_ids),
        "total_relationships": len(relationships),
        "relationships": relationships,
        "network": network
    }


def extract_all_entities() -> Dict:
    """Extract entities from all uploaded documents."""
    global document_entities, chunk_docs, document_store, llm

    if not chunk_docs:
        return {"error": "No documents to analyze"}

    # Group chunks by document
    docs_by_id = {}
    for chunk in chunk_docs:
        doc_id = chunk.metadata.get("doc_id")
        if doc_id not in docs_by_id:
            docs_by_id[doc_id] = []
        docs_by_id[doc_id].append(chunk.page_content)

    # Extract entities for each document
    extractor = EntityExtractor(llm)
    document_entities = {}

    for doc_id, texts in docs_by_id.items():
        combined_text = "\n\n".join(texts[:5])  # Use first 5 chunks
        entities = extractor.extract_entities(combined_text, doc_id)
        document_entities[doc_id] = entities
        print(f"Extracted {len(entities)} entities from doc {doc_id}")

    return {
        "total_documents": len(document_entities),
        "total_entities": sum(len(e) for e in document_entities.values()),
        "entities_by_doc": {
            doc_id: len(ents) for doc_id, ents in document_entities.items()
        }
    }


# Global entity extractor instance
entity_extractor = None


# ============================================================
# PHASE 1.3: Learning-to-Rank (LTR) Integration
# ============================================================

# Feedback storage for LTR
# Structure: [{"query": str, "doc_id": str, "doc_content": str, "relevant": bool, "timestamp": str}]
retrieval_feedback = []
query_logs = []  # Store queries for analysis: [{"query": str, "strategy": str, "num_docs": int, "timestamp": str}]
query_analytics = []  # Store detailed query analytics: [{question, answer_length, num_sources, ...}]

# ============================================================
# PHASE 1.1: Conversational Memory System
# ============================================================

class ConversationMemory:
    """In-memory conversation storage with session management."""

    def __init__(self, max_history_turns: int = 10, context_window_chars: int = 2000):
        self.sessions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.max_history_turns = max_history_turns
        self.context_window_chars = context_window_chars

    def create_session(self, session_id: str = None) -> str:
        """Create a new conversation session."""
        if session_id is None:
            session_id = str(uuid.uuid4())
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return session_id

    def add_turn(self, session_id: str, user_query: str, answer: str,
                 sources: List[Dict] = None, metadata: Dict = None):
        """Add a conversation turn to the session history."""
        if session_id not in self.sessions:
            self.create_session(session_id)

        turn = {
            "user_query": user_query,
            "answer": answer,
            "sources": sources or [],
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat()
        }
        self.sessions[session_id].append(turn)

        # Trim history if exceeds max turns
        if len(self.sessions[session_id]) > self.max_history_turns:
            self.sessions[session_id] = self.sessions[session_id][-self.max_history_turns:]

    def get_history(self, session_id: str, include_answers: bool = True) -> List[Dict]:
        """Get conversation history for a session."""
        if session_id not in self.sessions:
            return []

        if include_answers:
            return self.sessions[session_id]
        else:
            # Return only queries (for context injection)
            return [{"user_query": t["user_query"]} for t in self.sessions[session_id]]

    def get_context_for_query(self, session_id: str, current_query: str) -> str:
        """Generate context string from conversation history for injection into prompts."""
        if session_id not in self.sessions or not self.sessions[session_id]:
            return ""

        history = self.sessions[session_id][-self.max_history_turns:]
        context_parts = []
        char_count = 0

        # Build context from most recent to oldest
        for turn in reversed(history):
            query = turn["user_query"]
            answer = turn["answer"][:200] + "..." if len(turn["answer"]) > 200 else turn["answer"]
            turn_context = f"Previous Q: {query}\nPrevious A: {answer}"

            if char_count + len(turn_context) > self.context_window_chars:
                break

            context_parts.append(turn_context)
            char_count += len(turn_context)

        # Reverse to maintain chronological order
        context_parts.reverse()
        return "\n\n".join(context_parts)

    def clear_session(self, session_id: str):
        """Clear a specific session."""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def get_session_info(self, session_id: str) -> Dict:
        """Get session metadata."""
        if session_id not in self.sessions:
            return {"exists": False, "turn_count": 0}

        return {
            "exists": True,
            "turn_count": len(self.sessions[session_id]),
            "created_at": self.sessions[session_id][0]["timestamp"] if self.sessions[session_id] else None,
            "last_activity": self.sessions[session_id][-1]["timestamp"] if self.sessions[session_id] else None
        }

# Global conversation memory instance
conversation_memory = ConversationMemory(max_history_turns=10, context_window_chars=2000)
active_session_id = None  # Track current session

# ============================================================
# PHASE 1.2: Query Complexity Analyzer
# ============================================================

from enum import Enum
from pydantic import BaseModel


class QueryComplexity(str, Enum):
    """Query complexity levels."""
    SIMPLE = "simple"           # Direct factual question
    COMPARATIVE = "comparative" # Compare A vs B
    MULTI_HOP = "multi_hop"     # Multi-part question requiring reasoning
    OPEN_ENDED = "open_ended"   # Broad question without specific answer


class QueryComplexityResult(BaseModel):
    """Result of query complexity analysis."""
    complexity: QueryComplexity
    confidence: float
    reasoning: str
    recommended_strategy: str
    suggested_k: int


class QueryComplexityAnalyzer:
    """Analyzes query complexity and recommends retrieval strategy."""

    # Query patterns for each complexity level
    COMPARATIVE_PATTERNS = [
        "compare", "versus", "vs", "difference between", "better than",
        "more", "less", "vs", "contrast", "advantages", "disadvantages",
        "similarities", "distinguish"
    ]

    MULTI_HOP_PATTERNS = [
        "because", "therefore", "resulted in", "caused by", "led to",
        "how does this relate", "what is the relationship", "connect",
        "explain why", "reason for", "consequence", "impact on",
        "and then", "after that", "follow up", "Building on"
    ]

    OPEN_ENDED_PATTERNS = [
        "discuss", "explain", "describe", "tell me about", "what are",
        "how do you feel", "opinion", "thoughts on", "perspective"
    ]

    def __init__(self, llm):
        self.llm = llm

    def analyze(self, query: str) -> QueryComplexityResult:
        """
        Analyze query complexity using LLM and pattern matching.

        Returns complexity level, confidence, reasoning, and recommended strategy.
        """
        query_lower = query.lower()

        # Step 1: Quick pattern-based detection
        pattern_complexity = self._detect_patterns(query_lower)
        if pattern_complexity:
            return pattern_complexity

        # Step 2: LLM-based analysis for ambiguous cases
        return self._llm_analyze(query)

    def _detect_patterns(self, query: str) -> QueryComplexityResult:
        """Quick pattern-based complexity detection."""
        comparative_score = sum(1 for p in self.COMPARATIVE_PATTERNS if p in query)
        multi_hop_score = sum(1 for p in self.MULTI_HOP_PATTERNS if p in query)
        open_ended_score = sum(1 for p in self.OPEN_ENDED_PATTERNS if p in query)

        max_score = max(comparative_score, multi_hop_score, open_ended_score)

        if max_score == 0:
            return None  # Use LLM analysis

        if comparative_score == max_score:
            return QueryComplexityResult(
                complexity=QueryComplexity.COMPARATIVE,
                confidence=0.7,
                reasoning="Query contains comparative keywords (compare, versus, difference, better)",
                recommended_strategy="comparative",
                suggested_k=8
            )
        elif multi_hop_score == max_score:
            return QueryComplexityResult(
                complexity=QueryComplexity.MULTI_HOP,
                confidence=0.7,
                reasoning="Query contains reasoning/cause-effect keywords (because, therefore, caused by)",
                recommended_strategy="decomposition",
                suggested_k=10
            )
        else:
            return QueryComplexityResult(
                complexity=QueryComplexity.OPEN_ENDED,
                confidence=0.6,
                reasoning="Query is broad/open-ended (discuss, explain, tell me about)",
                recommended_strategy="expanded",
                suggested_k=12
            )

    def _llm_analyze(self, query: str) -> QueryComplexityResult:
        """Use LLM to analyze query complexity."""
        system_prompt = """You are a query complexity analyzer. Your task is to classify
user questions into one of four complexity categories:

- SIMPLE: Direct factual questions with clear, specific answer (e.g., "What is X?", "When did Y happen?")
- COMPARATIVE: Questions comparing two or more things (e.g., "Compare A and B", "Which is better X or Y?")
- MULTI_HOP: Multi-part questions requiring reasoning chains (e.g., "What caused X and what was the effect?")
- OPEN_ENDED: Broad questions without specific answer (e.g., "Discuss the implications", "What are your thoughts on X?")

Respond with ONLY a JSON object in this exact format:
{"complexity": "simple|comparative|multi_hop|open_ended", "confidence": 0.0-1.0, "reasoning": "brief explanation", "strategy": "direct|comparative|decomposition|expanded", "k": 5-12}"""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Analyze this query: {query}")
            ]
            result = self.llm.invoke(messages)

            # Parse JSON from response
            import re
            import json
            json_match = re.search(r'\{.*\}', result.content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return QueryComplexityResult(
                    complexity=QueryComplexity(data.get("complexity", "simple")),
                    confidence=float(data.get("confidence", 0.5)),
                    reasoning=data.get("reasoning", ""),
                    recommended_strategy=data.get("strategy", "direct"),
                    suggested_k=int(data.get("k", 5))
                )
        except Exception as e:
            print(f"LLM complexity analysis error: {e}")

        # Default fallback
        return QueryComplexityResult(
            complexity=QueryComplexity.SIMPLE,
            confidence=0.5,
            reasoning="Default: treated as simple query",
            recommended_strategy="direct",
            suggested_k=5
        )


# Global analyzer instance (will be initialized with LLM)
query_analyzer = None


def get_retrieval_strategy(complexity: QueryComplexity) -> dict:
    """
    Get retrieval parameters based on query complexity.

    Returns dict with: k_dense, k_sparse, k_final, use_multi_query, use_decomposition
    """
    strategies = {
        QueryComplexity.SIMPLE: {
            "k_dense": 5,
            "k_sparse": 5,
            "k_final": 3,
            "use_multi_query": False,  # Not needed for simple queries
            "use_decomposition": False
        },
        QueryComplexity.COMPARATIVE: {
            "k_dense": 8,
            "k_sparse": 8,
            "k_final": 5,
            "use_multi_query": True,   # Generate comparative variants
            "use_decomposition": False
        },
        QueryComplexity.MULTI_HOP: {
            "k_dense": 10,
            "k_sparse": 10,
            "k_final": 8,
            "use_multi_query": True,
            "use_decomposition": True   # Decompose into sub-questions
        },
        QueryComplexity.OPEN_ENDED: {
            "k_dense": 12,
            "k_sparse": 12,
            "k_final": 10,
            "use_multi_query": True,    # Expand search space
            "use_decomposition": False
        }
    }
    return strategies.get(complexity, strategies[QueryComplexity.SIMPLE])


# Configuration: Set to True to reset ChromaDB on every startup
RESET_ON_STARTUP = True  # Change to True if you want fresh database each session


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize app - optionally reset vector store on startup."""
    global vectordb_global, chunk_docs, document_store, bm25, cross_encoder

    if RESET_ON_STARTUP:
        print("RESET_ON_STARTUP is True - clearing vector store...")
        import shutil
        from pathlib import Path

        # Clear ChromaDB
        db_path = Path("./chroma_db")
        if db_path.exists():
            try:
                shutil.rmtree(db_path)
                print("Removed existing chroma_db directory")
            except Exception as e:
                print(f"Error clearing database: {e}")

        # Reset all state
        chunk_docs = []
        document_store = {}
        bm25 = None
        cross_encoder = None

        # Create fresh vector store
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectordb_global = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        print("Fresh vector store created")
    else:
        # Load existing vector store if it exists
        from pathlib import Path
        if Path("./chroma_db").exists():
            try:
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vectordb_global = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
                print(f"Loaded existing vector store with {vectordb_global._collection.count()} documents")
            except Exception as e:
                print(f"Error loading vector store: {e}")
    yield
    print("Shutdown")
app = FastAPI(title="RAG PDF Chat API",lifespan=lifespan)

# Allow CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_text_from_pdf(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()   # returns a list of Document objects (often one per page)
    print(f"Loaded {len(docs)} documents (often page-level).")
    return docs


def adaptive_chunk_text(text: str, min_chunk_size: int = 200, max_chunk_size: int = 1000, overlap: int = 150):
    """
    Adaptive chunking that respects semantic boundaries.

    Strategy:
    1. Split by double newlines to find paragraphs
    2. Detect headings (lines ending with : or ALL CAPS short lines)
    3. Group paragraphs until we hit a heading or max size
    4. Merge small chunks with previous chunks
    """
    import re

    # Split into paragraphs (double newline or single newline with context)
    paragraphs = re.split(r'\n\n+', text)
    chunks = []
    current_chunk = ""
    current_heading = None

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Detect heading patterns
        is_heading = False
        # Lines that are short and all caps, or end with colon
        if (len(para) < 100 and para.isupper()) or (para.endswith(':') and len(para.split()) < 10):
            is_heading = True

        # Check if adding this paragraph would exceed max size
        if len(current_chunk) + len(para) + 1 > max_chunk_size and current_chunk:
            # Save current chunk if it meets minimum size
            if len(current_chunk) >= min_chunk_size:
                chunks.append(current_chunk.strip())
            else:
                # Merge small chunk with previous
                if chunks:
                    chunks[-1] = chunks[-1] + " " + current_chunk.strip()

            # Start new chunk
            if is_heading:
                current_chunk = para + "\n"
                current_heading = para
            else:
                current_chunk = (current_heading + "\n" if current_heading else "") + para
                current_heading = None
        else:
            # Add to current chunk
            if is_heading:
                # Start new section
                if current_chunk and len(current_chunk) >= min_chunk_size:
                    chunks.append(current_chunk.strip())
                current_chunk = para + "\n"
                current_heading = para
            else:
                if current_chunk:
                    current_chunk += " " + para
                else:
                    current_chunk = para

    # Don't forget the last chunk
    if current_chunk and len(current_chunk.strip()) >= min_chunk_size:
        chunks.append(current_chunk.strip())
    elif current_chunk and chunks:
        # Merge with previous
        chunks[-1] = chunks[-1] + " " + current_chunk.strip()

    return chunks


def build_vectorstore(docs: str, pdf_path: str, doc_id: str = None, doc_name: str = None):
    global bm25, cross_encoder, chunk_docs, document_store, vectordb_global
    import time

    # Generate doc_id if not provided
    if doc_id is None:
        doc_id = str(int(time.time() * 1000))
    if doc_name is None:
        doc_name = os.path.basename(pdf_path)

    new_chunks = []
    start_chunk_idx = len(chunk_docs) if chunk_docs else 0

    for i, d in enumerate(docs):
        # Use adaptive chunking per page
        text = d.page_content
        adaptive_chunks = adaptive_chunk_text(text, min_chunk_size=200, max_chunk_size=1000, overlap=150)

        for j, chunk_text in enumerate(adaptive_chunks):
            md = dict(d.metadata) if d.metadata else {}
            md.update({
                "source": pdf_path,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "orig_page": i,
                "chunk": j,
                "global_chunk_idx": start_chunk_idx + len(new_chunks),
                "chunking_method": "adaptive"
            })
            new_chunks.append(Document(page_content=chunk_text, metadata=md))

    print(f"Created {len(new_chunks)} chunks for document '{doc_name}'")

    # Add to existing chunks (multi-PDF support)
    chunk_docs = chunk_docs + new_chunks if chunk_docs else new_chunks

    # Track document
    document_store[doc_id] = {
        "id": doc_id,
        "name": doc_name,
        "num_chunks": len(new_chunks),
        "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Build or update ChromaDB vector store
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    print(f"Using HuggingFace embeddings: {model_name}")
    persist_directory = "./chroma_db"

    if vectordb_global is not None:
        # Add to existing vector store
        vectordb_global.add_documents(new_chunks, embedding=embeddings)
        vectordb_global.persist()
        print(f"Added {len(new_chunks)} chunks to existing vector store")
    else:
        # Create new vector store
        vectordb_global = Chroma.from_documents(documents=chunk_docs, embedding=embeddings,
                                             persist_directory=persist_directory)
        print(f"Created new vector store with {len(chunk_docs)} total chunks")

    # Rebuild BM25 index for all chunks
    print("Rebuilding BM25 index...")
    tokenized_chunks = [doc.page_content.lower().split() for doc in chunk_docs]
    bm25 = BM25Okapi(tokenized_chunks)
    print(f"BM25 index rebuilt with {len(chunk_docs)} chunks.")

    # Initialize cross-encoder for reranking (reuse if already loaded)
    if cross_encoder is None:
        print("Loading cross-encoder for reranking...")
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        print("Cross-encoder loaded.")

    return vectordb_global

    return vectordb

def format_docs(docs):
  return "\n".join(doc.page_content for doc in docs)


def hybrid_search_with_reranking(query: str, vectordb, k_dense: int = 10, k_sparse: int = 10, k_final: int = 5, use_multi_query: bool = True):
    """
    Hybrid search combining:
    1. MultiQueryRetriever - generates query variants for better recall
    2. Dense search (ChromaDB)
    3. Sparse search (BM25)
    4. Reciprocal Rank Fusion (RRF)
    5. Cross-encoder reranking
    """
    global bm25, cross_encoder, chunk_docs, llm

    if not all([bm25, cross_encoder, chunk_docs]):
        print("Warning: BM25 or cross-encoder not initialized, falling back to dense only")
        return vectordb.as_retriever(search_kwargs={"k": k_final}).invoke(query)

    # 0. MultiQueryRetriever - generate query variants
    all_retrieved_docs = []
    if use_multi_query and llm is not None:
        print(f"Generating query variants for: '{query}'")
        base_retriever = vectordb.as_retriever(search_kwargs={"k": k_dense})
        mq_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=llm,
            include_original=True  # Include the original query
        )
        mq_docs = mq_retriever.invoke(query)
        all_retrieved_docs.extend(mq_docs)
        print(f"MultiQueryRetriever retrieved {len(mq_docs)} unique documents")

    # 1. Dense search (ChromaDB) on original query
    dense_retriever = vectordb.as_retriever(search_kwargs={"k": k_dense})
    dense_docs = dense_retriever.invoke(query)

    # 2. Sparse search (BM25) on original query
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:k_sparse]
    sparse_docs = [chunk_docs[i] for i in top_bm25_indices]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60  # Standard RRF parameter
    doc_scores = {}

    # Score multi-query results
    for rank, doc in enumerate(all_retrieved_docs):
        doc_id = id(doc)
        score = 1.0 / (rrf_k + rank + 1)
        doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score

    # Score dense results
    for rank, doc in enumerate(dense_docs):
        doc_id = id(doc)
        score = 1.0 / (rrf_k + rank + 1)
        doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score

    # Score sparse results
    for rank, doc in enumerate(sparse_docs):
        doc_id = id(doc)
        score = 1.0 / (rrf_k + rank + 1)
        doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score

    # Combine all docs (deduplicated)
    all_docs = []
    seen = set()
    for doc in all_retrieved_docs + dense_docs + sparse_docs:
        doc_id = id(doc)
        if doc_id not in seen:
            seen.add(doc_id)
            all_docs.append(doc)

    # 4. Cross-encoder reranking
    if len(all_docs) > 1:
        query_doc_pairs = [[query, doc.page_content] for doc in all_docs]
        rerank_scores = cross_encoder.predict(query_doc_pairs)

        # Attach rerank scores to documents
        for i, doc in enumerate(all_docs):
            doc.metadata['rerank_score'] = float(rerank_scores[i])
            doc.metadata['rrf_score'] = doc_scores.get(id(doc), 0)

        # Sort by rerank score
        all_docs = sorted(all_docs, key=lambda d: d.metadata.get('rerank_score', 0), reverse=True)

    print(f"Hybrid search: {len(dense_docs)} dense + {len(sparse_docs)} sparse -> {len(all_docs)} after RRF -> {len(all_docs[:k_final])} final")
    return all_docs[:k_final]

def build_chain(vectordb):
    global llm, vectordb_global
    global bm25, cross_encoder, chunk_docs, query_analyzer

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    print(f"Using HuggingFace embeddings: {model_name}")

    # Store vectordb for hybrid search
    vectordb_global = vectordb

    try:
        vectordb.persist()
    except Exception as e:
        print("Persist not available / failed:", e)

    print("Vector DB + BM25 + Cross-encoder ready.")
    llm = ChatOllama(model="minimax-m2.5:cloud")

    # Initialize query complexity analyzer (Phase 1.2)
    query_analyzer = QueryComplexityAnalyzer(llm)
    print("Query complexity analyzer initialized.")

    # prompt = hub.pull("rlm/rag-prompt")

    # Create a simple retriever - we'll use hybrid search in the ask endpoint
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    print("Base retriever k=5 for fallback")

    # Note: We skip MultiQueryRetriever + ContextualCompressionRetriever
    # since we're using hybrid search with reranking instead
    # This is more efficient and often more accurate


    return retriever, llm


# ============================================================
# PHASE 1.1: Session Management Endpoints
# ============================================================

class SessionRequest(BaseModel):
    session_id: Optional[str] = None


@app.post("/session/create")
async def create_session(req: SessionRequest = None):
    """Create a new conversation session."""
    global conversation_memory, active_session_id

    session_id = conversation_memory.create_session(req.session_id)
    active_session_id = session_id

    return {
        "session_id": session_id,
        "message": "New conversation session created"
    }


@app.get("/session/{session_id}")
async def get_session_info(session_id: str):
    """Get information about a conversation session."""
    info = conversation_memory.get_session_info(session_id)
    return info


@app.get("/session/{session_id}/history")
async def get_session_history(session_id: str, include_answers: bool = True):
    """Get conversation history for a session."""
    history = conversation_memory.get_history(session_id, include_answers)
    return {
        "session_id": session_id,
        "history": history,
        "turn_count": len(history)
    }


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear a conversation session."""
    conversation_memory.clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}


@app.get("/session/")
async def list_sessions():
    """List all active sessions."""
    global active_session_id
    sessions_info = []
    for session_id in conversation_memory.sessions.keys():
        info = conversation_memory.get_session_info(session_id)
        info["is_active"] = (session_id == active_session_id)
        sessions_info.append(info)

    return {
        "sessions": sessions_info,
        "total_sessions": len(sessions_info),
        "active_session": active_session_id
    }


# ============================================================
# PHASE 1.2: Query Complexity Endpoints
# ============================================================

class AnalyzeQueryRequest(BaseModel):
    query: str
    analyze_with_llm: bool = True  # Use LLM for detailed analysis


@app.post("/analyze_query/")
async def analyze_query_complexity(req: AnalyzeQueryRequest):
    """
    Analyze query complexity and get recommended retrieval strategy.

    Returns:
    - complexity: simple|comparative|multi_hop|open_ended
    - confidence: 0-1 confidence score
    - reasoning: explanation of classification
    - recommended_strategy: strategy to use
    - suggested_k: recommended number of documents to retrieve
    """
    global llm, query_analyzer

    # Initialize analyzer if needed
    if query_analyzer is None and llm is not None:
        query_analyzer = QueryComplexityAnalyzer(llm)

    if query_analyzer is None:
        return {"error": "LLM not initialized. Upload a PDF first to initialize the system."}

    # Analyze query
    result = query_analyzer.analyze(req.query)

    # Get strategy parameters
    strategy = get_retrieval_strategy(result.complexity)

    return {
        "query": req.query,
        "complexity": result.complexity.value,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
        "recommended_strategy": result.recommended_strategy,
        "suggested_k": result.suggested_k,
        "retrieval_params": strategy
    }


@app.get("/retrieval_strategies/")
async def get_available_strategies():
    """
    Get information about all available retrieval strategies.
    """
    return {
        "strategies": {
            "simple": {
                "description": "Direct factual questions",
                "k_dense": 5,
                "k_sparse": 5,
                "k_final": 3,
                "use_multi_query": False,
                "use_decomposition": False
            },
            "comparative": {
                "description": "Compare two or more things",
                "k_dense": 8,
                "k_sparse": 8,
                "k_final": 5,
                "use_multi_query": True,
                "use_decomposition": False
            },
            "multi_hop": {
                "description": "Multi-part reasoning questions",
                "k_dense": 10,
                "k_sparse": 10,
                "k_final": 8,
                "use_multi_query": True,
                "use_decomposition": True
            },
            "open_ended": {
                "description": "Broad discussion topics",
                "k_dense": 12,
                "k_sparse": 12,
                "k_final": 10,
                "use_multi_query": True,
                "use_decomposition": False
            }
        }
    }


@app.post("/upload_pdf/")
async def upload_pdf(files: List[UploadFile] = File(...)):
    global llm, vectordb_global, retriever
    import time

    processed_docs = []
    for file in files:
        doc_id = str(int(time.time() * 1000)) + "_" + file.filename.replace(".pdf", "")
        doc_name = file.filename

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        text = extract_text_from_pdf(tmp_path)
        vectorstore = build_vectorstore(text, tmp_path, doc_id=doc_id, doc_name=doc_name)
        processed_docs.append({"name": doc_name, "doc_id": doc_id, "chunks": len(text)})

    # Rebuild chain with updated vector store
    retriever, llm = build_chain(vectordb_global)

    return {
        "message": f"Processed {len(files)} PDF(s) with hybrid search.",
        "documents": processed_docs,
        "total_documents": len(document_store)
    }


@app.get("/documents/")
async def list_documents():
    """List all uploaded documents."""
    return {"documents": list(document_store.values()), "count": len(document_store)}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a specific document and its chunks."""
    global chunk_docs, vectordb_global, bm25, document_store

    if doc_id not in document_store:
        return {"error": "Document not found"}

    doc_name = document_store[doc_id]["name"]

    # Filter out chunks from this document
    if chunk_docs:
        chunk_docs = [c for c in chunk_docs if c.metadata.get("doc_id") != doc_id]

    # Rebuild vector store
    if vectordb_global is not None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        persist_directory = "./chroma_db"

        # Delete and recreate
        try:
            vectordb_global.delete_collection()
        except:
            pass
        vectordb_global = Chroma.from_documents(documents=chunk_docs, embedding=embeddings,
                                             persist_directory=persist_directory)
        vectordb_global.persist()

    # Rebuild BM25
    if chunk_docs:
        tokenized_chunks = [doc.page_content.lower().split() for doc in chunk_docs]
        bm25 = BM25Okapi(tokenized_chunks)

    del document_store[doc_id]

    return {"message": f"Document '{doc_name}' deleted.", "remaining_docs": len(document_store)}


@app.post("/reset/")
async def reset_vectorstore():
    """Reset the vector store - clears all documents and embeddings."""
    global chunk_docs, vectordb_global, bm25, document_store, cross_encoder

    # Clear all data
    chunk_docs = []
    document_store = {}

    # Delete ChromaDB collection
    if vectordb_global is not None:
        try:
            vectordb_global.delete_collection()
        except Exception as e:
            print(f"Error deleting collection: {e}")

    # Recreate empty vector store
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    persist_directory = "./chroma_db"

    # Remove the persisted database files
    import shutil
    db_path = Path(persist_directory)
    if db_path.exists():
        try:
            shutil.rmtree(db_path)
        except Exception as e:
            print(f"Error removing database files: {e}")

    # Create fresh vector store
    vectordb_global = Chroma(persist_directory=persist_directory, embedding_function=embeddings)

    # Reset BM25
    bm25 = None

    # Reset cross-encoder
    cross_encoder = None

    return {"message": "Vector store reset successfully", "document_count": 0}


class FeedbackRequest(BaseModel):
    query: str
    doc_id: str
    doc_content: str
    relevant: bool
    relevance_score: Optional[float] = None  # 0-1 score


class QueryLogRequest(BaseModel):
    query: str
    strategy: str  # "hybrid", "multi_query", "decomposition", "compression"
    num_docs: int
    latency_ms: float


@app.post("/feedback/retrieval/")
async def record_retrieval_feedback(req: FeedbackRequest):
    """
    Record user feedback on retrieval quality.

    This data can be used for Learning-to-Rank optimization.
    Each feedback entry stores:
    - query: the user's question
    - doc_id: document identifier
    - doc_content: snippet of the document
    - relevant: whether the document was relevant to answer
    - relevance_score: optional 0-1 score
    """
    global retrieval_feedback

    import time
    feedback_entry = {
        "query": req.query,
        "doc_id": req.doc_id,
        "doc_content": req.doc_content[:500] if req.doc_content else "",  # Truncate for storage
        "relevant": req.relevant,
        "relevance_score": req.relevance_score,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    retrieval_feedback.append(feedback_entry)
    print(f"Recorded retrieval feedback. Total feedback: {len(retrieval_feedback)}")

    return {"message": "Feedback recorded", "total_feedback": len(retrieval_feedback)}


@app.post("/feedback/query_log/")
async def log_query(req: QueryLogRequest):
    """
    Log query execution data for analysis.

    Stores information about:
    - query: the user's question
    - strategy: retrieval strategy used
    - num_docs: number of documents retrieved
    - latency_ms: query execution time
    """
    global query_logs

    import time
    log_entry = {
        "query": req.query,
        "strategy": req.strategy,
        "num_docs": req.num_docs,
        "latency_ms": req.latency_ms,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    query_logs.append(log_entry)
    print(f"Logged query. Total logs: {len(query_logs)}")

    return {"message": "Query logged", "total_logs": len(query_logs)}


@app.get("/feedback/stats/")
async def get_retrieval_stats():
    """
    Get retrieval statistics for analysis.

    Returns:
    - total_queries: number of queries logged
    - total_feedback: number of feedback entries
    - strategy_performance: performance by strategy
    - average_relevance: average relevance score
    """
    global query_logs, retrieval_feedback

    # Calculate strategy performance
    strategy_stats = {}
    for log in query_logs:
        strategy = log["strategy"]
        if strategy not in strategy_stats:
            strategy_stats[strategy] = {"count": 0, "total_latency": 0, "total_docs": 0}
        strategy_stats[strategy]["count"] += 1
        strategy_stats[strategy]["total_latency"] += log["latency_ms"]
        strategy_stats[strategy]["total_docs"] += log["num_docs"]

    # Calculate averages
    for strategy in strategy_stats:
        count = strategy_stats[strategy]["count"]
        strategy_stats[strategy]["avg_latency_ms"] = strategy_stats[strategy]["total_latency"] / count
        strategy_stats[strategy]["avg_docs"] = strategy_stats[strategy]["total_docs"] / count

    # Calculate relevance
    relevant_count = sum(1 for f in retrieval_feedback if f.get("relevant", False))
    relevance_score_avg = None
    scores = [f.get("relevance_score", 0) for f in retrieval_feedback if f.get("relevance_score") is not None]
    if scores:
        relevance_score_avg = sum(scores) / len(scores)

    return {
        "total_queries": len(query_logs),
        "total_feedback": len(retrieval_feedback),
        "strategy_performance": strategy_stats,
        "relevance_stats": {
            "relevant_count": relevant_count,
            "total_feedback": len(retrieval_feedback),
            "relevance_percentage": (relevant_count / len(retrieval_feedback) * 100) if retrieval_feedback else 0,
            "average_relevance_score": relevance_score_avg
        }
    }


@app.get("/feedback/export/")
async def export_feedback():
    """Export all feedback data for external analysis."""
    global retrieval_feedback, query_logs

    return {
        "retrieval_feedback": retrieval_feedback,
        "query_logs": query_logs
    }


# ============================================================
# PHASE 2.2: Automatic Analytics Endpoints
# ============================================================

@app.get("/analytics/")
async def get_analytics():
    """
    Get comprehensive analytics data that updates automatically after each query.

    Returns:
    - overview: Summary statistics
    - query_trends: Recent query patterns
    - relevance_stats: Relevance detection statistics
    - complexity_distribution: Distribution of query complexities
    - session_stats: Session-level analytics
    """
    global query_analytics, query_logs, retrieval_feedback

    if not query_analytics:
        return {
            "overview": {
                "total_queries": 0,
                "avg_answer_length": 0,
                "avg_sources_used": 0
            },
            "message": "No analytics data yet. Start asking questions!"
        }

    # Calculate overview metrics
    total_queries = len(query_analytics)
    avg_answer_length = sum(a.get("answer_length", 0) for a in query_analytics) / total_queries
    avg_sources_used = sum(a.get("num_sources", 0) for a in query_analytics) / total_queries

    # Relevance stats
    relevant_queries = sum(1 for a in query_analytics if a.get("relevant", False))
    avg_relevance_confidence = sum(a.get("relevance_confidence", 0) for a in query_analytics) / total_queries

    # Complexity distribution
    complexity_dist = {}
    for a in query_analytics:
        complexity = a.get("complexity", "unknown")
        complexity_dist[complexity] = complexity_dist.get(complexity, 0) + 1

    # Style distribution
    style_dist = {}
    for a in query_analytics:
        style = a.get("style", "unknown")
        style_dist[style] = style_dist.get(style, 0) + 1

    # Recent queries (last 10)
    recent_queries = query_analytics[-10:] if len(query_analytics) > 10 else query_analytics

    # Session stats
    sessions = {}
    for a in query_analytics:
        sid = a.get("session_id", "unknown")
        if sid not in sessions:
            sessions[sid] = {"query_count": 0, "total_answer_length": 0}
        sessions[sid]["query_count"] += 1
        sessions[sid]["total_answer_length"] += a.get("answer_length", 0)

    return {
        "overview": {
            "total_queries": total_queries,
            "avg_answer_length": round(avg_answer_length, 1),
            "avg_sources_used": round(avg_sources_used, 1),
            "relevant_queries": relevant_queries,
            "relevance_percentage": round(relevant_queries / total_queries * 100, 1),
            "avg_relevance_confidence": round(avg_relevance_confidence, 2)
        },
        "complexity_distribution": complexity_dist,
        "style_distribution": style_dist,
        "recent_queries": recent_queries,
        "session_stats": sessions,
        "last_updated": query_analytics[-1].get("timestamp") if query_analytics else None
    }


@app.get("/analytics/export/")
async def export_analytics():
    """Export analytics data for external analysis."""
    global query_analytics, query_logs

    return {
        "query_analytics": query_analytics,
        "query_logs": query_logs,
        "export_timestamp": datetime.now().isoformat()
    }


# ============================================================
# PHASE 4.1: Evaluation Endpoint
# ============================================================

# ============================================================
# PHASE 2.3: Enhanced Evaluation System
# ============================================================

# Global evaluation state
evaluation_results = {}
evaluation_status = {}  # {eval_id: "running" | "completed" | "failed"}
current_eval_id = None


class EvaluateRequest(BaseModel):
    num_questions: int = 10
    use_synthetic: bool = True
    run_ragas: bool = True  # Include RAGAS metrics


@app.get("/evaluate/metrics_info/")
async def get_metrics_info():
    """
    Get information about all evaluation metrics and what they mean.
    """
    return {
        "metrics": {
            "faithfulness": {
                "name": "Faithfulness",
                "description": "Measures how accurately the answer reflects the retrieved context",
                "range": "0-1",
                "interpretation": {
                    "0.8-1.0": "Excellent - Answer is fully supported by context",
                    "0.6-0.8": "Good - Answer mostly aligns with context",
                    "0.4-0.6": "Fair - Some misalignment with context",
                    "0.0-0.4": "Poor - Answer may contain hallucinations"
                },
                "improvement_tips": [
                    "Increase retrieved context window",
                    "Use cross-encoder reranking",
                    "Add prompt instructions to use only context"
                ]
            },
            "answer_relevancy": {
                "name": "Answer Relevancy",
                "description": "Measures how relevant the answer is to the original question",
                "range": "0-1",
                "interpretation": {
                    "0.8-1.0": "Excellent - Answer directly addresses question",
                    "0.6-0.8": "Good - Answer mostly relevant",
                    "0.4-0.6": "Fair - Partially relevant",
                    "0.0-0.4": "Poor - Answer doesn't address question"
                },
                "improvement_tips": [
                    "Improve retrieval召回",
                    "Adjust prompt to focus on question",
                    "Use query decomposition for complex questions"
                ]
            },
            "context_precision": {
                "name": "Context Precision",
                "description": "Measures how precisely the top-k contexts match the question",
                "range": "0-1",
                "interpretation": {
                    "0.8-1.0": "Excellent - Top contexts are highly relevant",
                    "0.6-0.8": "Good - Most top contexts relevant",
                    "0.4-0.6": "Fair - Some irrelevant contexts in top-k",
                    "0.0-0.4": "Poor - Top contexts are irrelevant"
                },
                "improvement_tips": [
                    "Use BM25 for keyword matching",
                    "Apply cross-encoder reranking",
                    "Increase k for retrieval but filter more"
                ]
            },
            "context_recall": {
                "name": "Context Recall",
                "description": "Measures how much of the ground truth is retrieved",
                "range": "0-1",
                "interpretation": {
                    "0.8-1.0": "Excellent - Most relevant content retrieved",
                    "0.6-0.8": "Good - Most important content retrieved",
                    "0.4-0.6": "Fair - Some content missed",
                    "0.0-0.4": "Poor - Important content not retrieved"
                },
                "improvement_tips": [
                    "Increase chunk overlap",
                    "Use adaptive chunking",
                    "Add more documents to vector store"
                ]
            },
            "avg_latency_ms": {
                "name": "Average Latency",
                "description": "Average time taken to process a query in milliseconds",
                "range": "0-infinity",
                "interpretation": {
                    "<1000": "Excellent - Fast response time",
                    "1000-2000": "Good - Acceptable response time",
                    "2000-5000": "Fair - May feel slow to users",
                    ">5000": "Poor - Consider optimization"
                },
                "improvement_tips": [
                    "Reduce number of retrieved documents",
                    "Disable multi-query for simple questions",
                    "Add caching for frequent queries"
                ]
            },
            "completeness_score": {
                "name": "Completeness Score",
                "description": "Custom metric - measures if answer fully addresses the question",
                "range": "0-1",
                "interpretation": {
                    "0.8-1.0": "Excellent - Fully complete answer",
                    "0.6-0.8": "Good - Mostly complete",
                    "0.4-0.6": "Fair - Partially complete",
                    "0.0-0.4": "Poor - Incomplete answer"
                },
                "improvement_tips": [
                    "Include more context in retrieval",
                    "Adjust prompt for completeness",
                    "Use multi-hop for complex questions"
                ]
            }
        },
        "custom_metrics": {
            "avg_answer_length": "Average length of generated answers",
            "total_questions": "Number of questions evaluated",
            "error_rate": "Percentage of failed questions",
            "context_diversity": "Diversity of retrieved chunks"
        }
    }


@app.post("/evaluate/")
async def run_evaluation(req: EvaluateRequest):
    """
    Run RAG evaluation with specified parameters.

    Returns evaluation metrics similar to the evaluate_rag.py script.
    Now supports RAGAS metrics and background processing.
    """
    global llm, vectordb_global, chunk_docs, evaluation_results, evaluation_status, current_eval_id

    if vectordb_global is None:
        return {"error": "Please upload a PDF first."}

    if not chunk_docs:
        return {"error": "No documents in vector store."}

    # Create evaluation ID
    eval_id = str(uuid.uuid4())[:8]
    current_eval_id = eval_id
    evaluation_status[eval_id] = "running"

    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from sentence_transformers import CrossEncoder
        import numpy as np
        from rank_bm25 import BM25Okapi

        # Initialize embeddings
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Generate or get test questions
        if req.use_synthetic:
            test_questions = []
            sample_chunks = chunk_docs[::max(1, len(chunk_docs) // (req.num_questions * 2))][:req.num_questions * 2]

            for chunk in sample_chunks[:req.num_questions]:
                if len(chunk.page_content) < 50:
                    continue
                prompt = f"""Based on the following context, generate 1 clear question that could be answered from it:

Context: {chunk.page_content[:500]}

Generate only the question:"""

                try:
                    result = llm.invoke(prompt)
                    question = result.content.strip() if hasattr(result, 'content') else str(result)
                    if "?" in question and len(question) > 10:
                        test_questions.append(question)
                except:
                    continue

                if len(test_questions) >= req.num_questions:
                    break
        else:
            test_questions = [
                "What is the main topic or subject?",
                "What are the key findings?",
                "What methodology is described?",
                "What are the main arguments?",
                "What evidence supports the claims?",
                "What are the limitations?",
                "What are the recommendations?",
                "How does this compare to other approaches?",
                "What are the key definitions?",
                "What is the overall summary?"
            ][:req.num_questions]

        if not test_questions:
            evaluation_status[eval_id] = "failed"
            return {"error": "Could not generate test questions."}

        # Run evaluation for each question
        results = []
        total_latency = 0
        total_tokens = 0
        errors = 0

        for question in test_questions:
            try:
                start_time = time.perf_counter()

                docs = hybrid_search_with_reranking(
                    question, vectordb_global,
                    k_dense=10, k_sparse=10, k_final=5,
                    use_multi_query=True
                )

                context = "\n\n".join([d.page_content for d in docs])

                prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
                answer_result = llm.invoke(prompt)
                answer = answer_result.content if hasattr(answer_result, 'content') else str(answer_result)

                latency = (time.perf_counter() - start_time) * 1000
                tokens = len(prompt) // 4 + len(answer) // 4

                results.append({
                    "question": question,
                    "answer": answer,
                    "contexts": [d.page_content for d in docs],
                    "latency_ms": latency,
                    "tokens": tokens
                })

                total_latency += latency
                total_tokens += tokens

            except Exception as e:
                errors += 1
                continue

        if not results:
            evaluation_status[eval_id] = "failed"
            return {"error": "Evaluation failed for all questions."}

        avg_latency = total_latency / len(results)
        avg_tokens = total_tokens / len(results)

        # Build response
        response = {
            "eval_id": eval_id,
            "status": "completed",
            "summary": {
                "total_questions": len(results),
                "successful_questions": len(results),
                "failed_questions": errors,
                "avg_latency_ms": round(avg_latency, 1),
                "avg_tokens_per_query": avg_tokens,
                "total_tokens": total_tokens,
                "error_rate": round(errors / len(test_questions) * 100, 1)
            },
            "questions": results,
            "timestamp": datetime.now().isoformat()
        }

        # Store results
        evaluation_results[eval_id] = response
        evaluation_status[eval_id] = "completed"

        return response

    except Exception as e:
        evaluation_status[eval_id] = "failed"
        return {"error": f"Evaluation failed: {str(e)}"}


@app.get("/evaluate/status/")
async def get_evaluation_status():
    """Get current evaluation status."""
    global evaluation_status, current_eval_id, evaluation_results

    if current_eval_id is None:
        return {"status": "no_evaluation", "message": "No evaluation has been run yet"}

    status = evaluation_status.get(current_eval_id, "unknown")
    result = evaluation_results.get(current_eval_id)

    return {
        "eval_id": current_eval_id,
        "status": status,
        "result": result if status == "completed" else None
    }


@app.get("/evaluate/results/")
async def get_evaluation_results():
    """Get the latest evaluation results."""
    global evaluation_results, current_eval_id

    if current_eval_id and evaluation_results.get(current_eval_id):
        return evaluation_results[current_eval_id]

    return {"error": "No evaluation results available. Run an evaluation first."}


@app.get("/evaluate/history/")
async def get_evaluation_history():
    """Get history of all evaluations."""
    global evaluation_results, evaluation_status

    history = []
    for eval_id, status in evaluation_status.items():
        result = evaluation_results.get(eval_id, {})
        history.append({
            "eval_id": eval_id,
            "status": status,
            "total_questions": result.get("summary", {}).get("total_questions", 0),
            "avg_latency_ms": result.get("summary", {}).get("avg_latency_ms", 0),
            "timestamp": result.get("timestamp", "unknown")
        })

    return {"history": history, "total_evaluations": len(history)}


@app.get("/evaluate/export/")
async def export_evaluation_results(format: str = "json"):
    """
    Export evaluation results for download.

    Args:
        format: "json" or "csv" (default: json)

    Returns:
        Evaluation results in requested format
    """
    global evaluation_results, current_eval_id

    if current_eval_id is None or current_eval_id not in evaluation_results:
        return {"error": "No evaluation results to export. Run an evaluation first."}

    result = evaluation_results[current_eval_id]

    if format == "csv":
        # Convert to CSV format
        import csv
        import io

        output = io.StringIO()
        if result.get("questions"):
            writer = csv.DictWriter(output, fieldnames=["question", "answer", "latency_ms", "tokens"])
            writer.writeheader()
            for q in result["questions"]:
                writer.writerow({
                    "question": q.get("question", ""),
                    "answer": q.get("answer", "")[:200],  # Truncate for CSV
                    "latency_ms": q.get("latency_ms", 0),
                    "tokens": q.get("tokens", 0)
                })

        from fastapi.responses import Response
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=evaluation_results_{current_eval_id}.csv"}
        )

    # Default to JSON
    return result


# ============================================================
# PHASE 1.1: Query Decomposition & Multi-Hop Reasoning
# ============================================================

def decompose_query(query: str, llm) -> List[str]:
    """
    Decompose a complex multi-hop question into atomic sub-questions.

    Uses LLM to analyze the query and break it down into simpler,
    answerable sub-questions that can be answered independently.
    """
    system_prompt = """You are a query decomposition assistant. Your task is to break down complex questions
into simpler atomic sub-questions that can be answered independently.

Rules:
- Each sub-question should be self-contained and answerable from document context
- Output ONLY a JSON list of sub-questions, nothing else
- If the question is simple and doesn't need decomposition, return it as a single-element list
- Maximum 4 sub-questions to prevent infinite decomposition
- Sub-questions should be ordered logically (answer Q1 first, then Q2, etc.)"""

    user_prompt = f"""Decompose this question into sub-questions:

Question: {query}

Output as JSON list:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        result = llm.invoke(messages)
        import json
        import re

        # Parse JSON from response
        json_match = re.search(r'\[.*?\]', result.content, re.DOTALL)
        if json_match:
            sub_questions = json.loads(json_match.group())
            if isinstance(sub_questions, list):
                return [q.strip() for q in sub_questions if q.strip()]
    except Exception as e:
        print(f"Query decomposition error: {e}")

    # Fallback: return original query
    return [query]


def multi_hop_retrieval(query: str, vectordb, llm, k: int = 5) -> List[Document]:
    """
    Perform multi-hop retrieval using query decomposition.

    1. Decompose query into sub-questions
    2. Retrieve relevant docs for each sub-question
    3. Combine and rerank all retrieved documents
    """
    global bm25, cross_encoder, chunk_docs

    # Step 1: Decompose the query
    sub_questions = decompose_query(query, llm)
    print(f"Decomposed into {len(sub_questions)} sub-questions: {sub_questions}")

    all_docs = []

    # Step 2: Retrieve for each sub-question
    for sq in sub_questions:
        # Use hybrid search for each sub-question
        sub_docs = hybrid_search_with_reranking(sq, vectordb, k_dense=k, k_sparse=k, k_final=k, use_multi_query=False)
        all_docs.extend(sub_docs)
        print(f"  Sub-question '{sq[:50]}...' retrieved {len(sub_docs)} docs")

    # Step 3: Deduplicate and rerank
    seen = {}
    unique_docs = []
    for doc in all_docs:
        doc_key = doc.page_content[:100]  # Use first 100 chars as key
        if doc_key not in seen:
            seen[doc_key] = True
            unique_docs.append(doc)

    # Rerank combined results
    if len(unique_docs) > 1 and cross_encoder is not None:
        query_doc_pairs = [[query, doc.page_content] for doc in unique_docs]
        rerank_scores = cross_encoder.predict(query_doc_pairs)

        for i, doc in enumerate(unique_docs):
            doc.metadata['rerank_score'] = float(rerank_scores[i])
            doc.metadata['decomposition_score'] = rerank_scores[i]

        unique_docs = sorted(unique_docs, key=lambda d: d.metadata.get('rerank_score', 0), reverse=True)

    return unique_docs[:k * len(sub_questions)]  # Return more docs for synthesis


# ============================================================
# PHASE 1.2: Contextual Compression
# ============================================================

def compress_document(doc: Document, query: str, llm) -> Document:
    """
    Use LLM to extract only the relevant content from a document for the given query.

    This reduces token usage while maintaining the relevant information.
    """
    system_prompt = """You are a document compression assistant. Your task is to extract ONLY the parts of the document
that are relevant to answering the question. Remove all irrelevant information, but keep the answer complete.

Rules:
- Output ONLY the compressed relevant content
- Do NOT add new information
- Do NOT summarize - extract relevant spans
- Keep enough context to make the answer understandable"""

    user_prompt = f"""Question: {query}

Document:
{doc.page_content}

Extract the relevant content:"""

    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        result = llm.invoke(messages)
        compressed_content = result.content.strip()

        # Create new document with compressed content
        return Document(
            page_content=compressed_content,
            metadata={**doc.metadata, "compression": True, "original_length": len(doc.page_content)}
        )
    except Exception as e:
        print(f"Compression error: {e}")
        return doc  # Return original on error


def compress_documents(documents: List[Document], query: str, llm, max_compressed: int = 5) -> List[Document]:
    """
    Compress a list of retrieved documents to extract only relevant spans.

    This is useful when retrieved documents contain a lot of irrelevant information.
    Only compress the top documents to save API calls.
    """
    if not documents:
        return documents

    compressed_docs = []

    # Only compress top documents to save time/cost
    for doc in documents[:max_compressed]:
        compressed = compress_document(doc, query, llm)
        compressed_docs.append(compressed)

    # Keep the rest as-is
    compressed_docs.extend(documents[max_compressed:])

    print(f"Compressed {min(len(documents), max_compressed)} documents")
    return compressed_docs


class QuestionRequest(BaseModel):
    question: str
    style: str
    include_sources: bool
    filter_docs: Optional[List[str]] = None  # Optional: filter by document IDs
    use_multi_query: bool = True  # Enable/disable MultiQueryRetriever for comprehensive results
    use_compression: bool = False  # Enable/disable contextual compression
    session_id: Optional[str] = None  # Session identifier for conversation memory
    include_context: bool = True  # Whether to include previous conversation context
    # Phase 1.2: Adaptive retrieval parameters
    auto_complexity: bool = True  # Enable automatic complexity-based strategy selection
    force_strategy: Optional[str] = None  # Force specific strategy: simple|comparative|multi_hop|open_ended
    # Phase 2.1: Relevance detection
    check_relevance: bool = True  # Enable/disable relevance checking


# ============================================================
# PHASE 2.1: Relevance Detection Endpoints
# ============================================================

class RelevanceCheckRequest(BaseModel):
    query: str


@app.post("/check_relevance/")
async def check_relevance_endpoint(req: RelevanceCheckRequest):
    """
    Manually check if a query is relevant to uploaded documents.

    Returns:
    - is_relevant: boolean indicating if query is on-topic
    - confidence: confidence score (0-1)
    - reasoning: explanation of the determination
    - detected_topic: what the query is about
    - suggested_topic: what the documents are about
    """
    global llm, vectordb_global

    if vectordb_global is None:
        return {"error": "Please upload a PDF first."}

    relevance = detect_relevance(req.query, vectordb_global, llm)

    return {
        "query": req.query,
        "is_relevant": relevance.is_relevant,
        "confidence": relevance.confidence,
        "reasoning": relevance.reasoning,
        "detected_topic": relevance.detected_topic,
        "suggested_topic": relevance.suggested_topic
    }


# ============================================================
# PHASE 1.3: Document Relationship Endpoints
# ============================================================

@app.post("/documents/analyze_entities/")
async def analyze_entities_endpoint():
    """
    Extract and analyze entities from all uploaded documents.

    This runs entity extraction to enable cross-document relationship analysis.
    """
    global llm

    if llm is None:
        return {"error": "System not initialized. Upload a document first."}

    with st.spinner("Extracting entities from documents..."):
        result = extract_all_entities()

    return result


@app.get("/documents/relationships/")
async def get_document_relationships():
    """
    Get relationships between uploaded documents.

    Returns:
    - total_documents: number of documents analyzed
    - total_relationships: number of relationships found
    - relationships: list of all document pairs with relationships
    - network: nodes and links for visualization
    """
    global document_entities

    # Check if we have entity data
    if not document_entities:
        # Extract entities first
        extract_all_entities()

    result = analyze_documents_relationships()
    return result


@app.get("/documents/{doc_id}/entities/")
async def get_document_entities(doc_id: str):
    """Get entities extracted from a specific document."""
    global document_entities, document_store

    if doc_id not in document_entities:
        return {"error": "Document not found or entities not extracted"}

    return {
        "doc_id": doc_id,
        "doc_name": document_store.get(doc_id, {}).get("name", ""),
        "entities": document_entities.get(doc_id, [])
    }


@app.post("/ask_question/")
async def ask_question(req: QuestionRequest):
    global llm, vectordb_global, chunk_docs, conversation_memory, active_session_id, query_analyzer

    if vectordb_global is None:
        return {"error": "Please upload a PDF first."}

    # Handle session management
    session_id = req.session_id
    if session_id is None:
        # Create new session if none provided
        session_id = conversation_memory.create_session()
        active_session_id = session_id
    else:
        # Ensure session exists
        conversation_memory.create_session(session_id)

    # ============================================================
    # PHASE 2.1: Relevance Detection
    # ============================================================

    # Check if query is relevant to uploaded documents (if enabled)
    relevance_check = None
    if req.check_relevance:
        relevance_check = detect_relevance(req.question, vectordb_global, llm)

        if not relevance_check.is_relevant:
            # Generate polite refusal
            refusal_message = generate_polite_refusal(req.question, relevance_check)

            # Log the irrelevant query for analytics
            query_logs.append({
                "query": req.question,
                "strategy": "relevance_check_failed",
                "num_docs": 0,
                "latency_ms": 0,
                "timestamp": datetime.now().isoformat(),
                "rejected": True,
                "rejection_reason": relevance_check.reasoning
            })

            return {
                "answer": refusal_message,
                "session_id": session_id,
                "relevant": False,
                "relevance_analysis": {
                    "confidence": relevance_check.confidence,
                    "reasoning": relevance_check.reasoning,
                    "detected_topic": relevance_check.detected_topic,
                    "suggested_topic": relevance_check.suggested_topic
                },
                "sources": []
            }
    else:
        # Create a default relevance check when disabled
        relevance_check = RelevanceResult(
            is_relevant=True,
            confidence=1.0,
            reasoning="Relevance check disabled by user"
        )

    # ============================================================
    # PHASE 1.2: Adaptive Complexity-Based Retrieval
    # ============================================================

    # Analyze query complexity if auto_complexity is enabled
    complexity_info = None
    retrieval_params = {
        "k_dense": 10,
        "k_sparse": 10,
        "k_final": 5,
        "use_multi_query": req.use_multi_query,
        "use_decomposition": False
    }

    if req.auto_complexity and query_analyzer is not None:
        try:
            complexity_result = query_analyzer.analyze(req.question)
            complexity_info = {
                "complexity": complexity_result.complexity.value,
                "confidence": complexity_result.confidence,
                "reasoning": complexity_result.reasoning
            }
            # Get strategy parameters
            retrieval_params = get_retrieval_strategy(complexity_result.complexity)
            print(f"Query complexity: {complexity_result.complexity.value} (confidence: {complexity_result.confidence:.2f})")
        except Exception as e:
            print(f"Complexity analysis error: {e}")

    # Allow force_strategy override
    if req.force_strategy:
        try:
            forced_complexity = QueryComplexity(req.force_strategy)
            retrieval_params = get_retrieval_strategy(forced_complexity)
            complexity_info = {
                "complexity": req.force_strategy,
                "confidence": 1.0,
                "reasoning": f"Forced strategy: {req.force_strategy}"
            }
        except:
            pass

    # Use multi-hop decomposition for multi-hop queries
    use_decomposition = retrieval_params.get("use_decomposition", False)
    if use_decomposition:
        # Use the decomposition endpoint for multi-hop queries
        decomp_result = await decompose_query_endpoint(req)
        if decomp_result and isinstance(decomp_result, dict) and "answer" in decomp_result:
            # Add complexity info to response
            if complexity_info:
                decomp_result["complexity_analysis"] = complexity_info
            decomp_result["session_id"] = session_id
            return decomp_result

    # Filter chunks by document if specified
    if req.filter_docs and chunk_docs:
        filtered_chunks = [c for c in chunk_docs if c.metadata.get("doc_id") in req.filter_docs]
        if filtered_chunks:
            # Create temporary vector store for filtered docs
            model_name = "sentence-transformers/all-MiniLM-L6-v2"
            embeddings = HuggingFaceEmbeddings(model_name=model_name)
            temp_vectordb = Chroma.from_documents(documents=filtered_chunks, embedding=embeddings)
            docs = hybrid_search_with_reranking(
                req.question, temp_vectordb,
                k_dense=retrieval_params.get("k_dense", 10),
                k_sparse=retrieval_params.get("k_sparse", 10),
                k_final=retrieval_params.get("k_final", 5),
                use_multi_query=retrieval_params.get("use_multi_query", req.use_multi_query)
            )
        else:
            docs = []
    else:
        # Use hybrid search with reranking on all docs (adaptive k)
        docs = hybrid_search_with_reranking(
            req.question, vectordb_global,
            k_dense=retrieval_params.get("k_dense", 10),
            k_sparse=retrieval_params.get("k_sparse", 10),
            k_final=retrieval_params.get("k_final", 5),
            use_multi_query=retrieval_params.get("use_multi_query", req.use_multi_query)
        )

    # Apply contextual compression if enabled
    if req.use_compression and docs and llm is not None:
        docs = compress_documents(docs, req.question, llm)

    if not docs:
        return {"answer": "No relevant information found in the selected documents.", "sources": [], "session_id": session_id}

    context = format_docs(docs)
    question = req.question
    style = req.style

    # Build conversation context if enabled
    conversation_context = ""
    if req.include_context:
        conversation_context = conversation_memory.get_context_for_query(session_id, req.question)

    system_prompt = """
You are a helpful AI assistant that answers questions using ONLY the provided context.

Rules:
- Do NOT use external knowledge
- Do NOT hallucinate
- If the answer is not in the context, say so clearly
- Follow the requested answer style exactly
- Use the conversation history to maintain context and reference previous answers when relevant
"""

    # Build user prompt with conversation history
    user_prompt_parts = []

    if conversation_context:
        user_prompt_parts.append(f"Conversation History:\n{conversation_context}\n")

    user_prompt_parts.append(f"Document Context:\n{context}\n")
    user_prompt_parts.append(f"Current Question: {question}\n")
    user_prompt_parts.append(f"Answer Style: {style}\n")
    user_prompt_parts.append("Instructions:\n- Answer strictly using the document context above\n- Match the tone, depth, and structure to the Answer Style\n- Be concise but complete\n- If this question refers to previous answers, use the conversation history\n\nAnswer:")

    user_prompt = "\n".join(user_prompt_parts)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    print('user_prompt',user_prompt)
    result = llm.invoke(messages)
    answer_text = result.content
    source_docs = docs
    sources_out: List[SourceItem] = []
    for idx, d in enumerate(source_docs):
        md = getattr(d, "metadata", {}) or {}
        snippet = d.page_content.strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:297] + "..."
        src_item = {
            "page": md.get("orig_page"),
            "source": md.get("source"),
            "source_name": md.get("doc_name"),  # Document name
            "score": md.get("rerank_score"),  # Rerank score
            "text_snippet": snippet
        }
        sources_out.append(src_item)
    print('result',result)
    print('answer_text',answer_text)
    print('source docs',source_docs)
    # Save conversation turn to memory
    sources_for_memory = []
    if req.include_sources:
        for s in source_docs:
            sources_for_memory.append({
                "page": s.get("page"),
                "source_name": s.get("source_name"),
                "text_snippet": s.get("text_snippet", "")[:200]
            })

    conversation_memory.add_turn(
        session_id=session_id,
        user_query=req.question,
        answer=answer_text,
        sources=sources_for_memory,
        metadata={"style": style, "complexity": complexity_info.get("complexity") if complexity_info else None}
    )

    response = {
        "answer": answer_text,
        "session_id": session_id
    }

    # Add relevance analysis to response (for analytics)
    response["relevant"] = True
    response["relevance_analysis"] = {
        "confidence": relevance_check.confidence,
        "reasoning": relevance_check.reasoning,
        "detected_topic": relevance_check.detected_topic
    }

    # Add complexity analysis to response
    if complexity_info:
        response["complexity_analysis"] = complexity_info
        response["retrieval_params"] = retrieval_params

    if req.include_sources:
        response["sources"] = source_docs

    # ============================================================
    # PHASE 2.2: Automatic Analytics Tracking
    # ============================================================

    # Automatically log query analytics after every request
    import time as query_time
    analytics_entry = {
        "question": req.question,
        "answer_length": len(answer_text),
        "num_sources": len(source_docs) if req.include_sources else 0,
        "session_id": session_id,
        "style": req.style,
        "relevant": True,
        "relevance_confidence": relevance_check.confidence if relevance_check else 1.0,
        "complexity": complexity_info.get("complexity") if complexity_info else "simple",
        "strategy_used": retrieval_params.get("use_multi_query", False),
        "timestamp": datetime.now().isoformat()
    }

    # Add to analytics store (new structured analytics)
    if "query_analytics" not in globals():
        global query_analytics
        query_analytics = []

    query_analytics.append(analytics_entry)

    # Also update the query_logs for backward compatibility
    query_logs.append({
        "query": req.question,
        "strategy": complexity_info.get("complexity", "simple") if complexity_info else "simple",
        "num_docs": len(source_docs) if req.include_sources else 0,
        "latency_ms": 0,  # Could add timing if needed
        "timestamp": datetime.now().isoformat(),
        "relevant": True
    })

    # Add analytics summary to response
    response["_analytics"] = {
        "query_number": len(query_analytics),
        "total_queries": len(query_analytics)
    }

    return response

@app.post("/ask_question_stream/")
async def ask_question_stream(req: QuestionRequest):
   global llm, vectordb_global
#    if qa_chain is None:
#        return StreamingResponse(iter(["Please upload a PDF first."]), media_type="text/plain")

   if vectordb_global is None:
       return StreamingResponse(iter(["Please upload a PDF first."]), media_type="text/plain")

   # Use hybrid search
   docs = hybrid_search_with_reranking(req.question, vectordb_global, k_dense=10, k_sparse=10, k_final=5, use_multi_query=req.use_multi_query if hasattr(req, 'use_multi_query') else True)
   context = format_docs(docs)

   system_prompt = """You are a helpful AI assistant that answers questions using ONLY the provided context.

Rules:
- Do NOT use external knowledge
- Do NOT hallucinate
- If the answer is not in the context, say so clearly"""

   async def generate():
      user_prompt = f"Context: {context}\n\nQuestion: {req.question}\n\nAnswer:"
      messages = [
          SystemMessage(content=system_prompt),
          HumanMessage(content=user_prompt),
      ]
      result = llm.invoke(messages)
      for token in result.content:
            yield token
            await asyncio.sleep(0.02)

   return StreamingResponse(generate(), media_type="text/plain")


@app.post("/decompose_query/")
async def decompose_query_endpoint(req: QuestionRequest):
    """
    Decompose a complex question into sub-questions and retrieve for each.

    This endpoint is useful for multi-hop questions like:
    - "What is the relationship between X and Y?"
    - "Compare A and B in terms of C"
    - "What caused X and what was the effect on Y?"
    """
    global llm, vectordb_global

    if vectordb_global is None:
        return {"error": "Please upload a PDF first."}

    # Decompose the query
    sub_questions = decompose_query(req.question, llm)

    # Retrieve for each sub-question
    all_docs = []
    sub_answers = []

    for sq in sub_questions:
        sub_docs = hybrid_search_with_reranking(sq, vectordb_global, k_dense=5, k_sparse=5, k_final=3, use_multi_query=False)
        all_docs.extend(sub_docs)

        # Get answer for this sub-question
        if sub_docs:
            context = format_docs(sub_docs)
            sub_system_prompt = """Answer the question using ONLY the provided context. Be concise."""
            sub_user_prompt = f"Context: {context}\n\nQuestion: {sq}\n\nAnswer:"
            messages = [
                SystemMessage(content=sub_system_prompt),
                HumanMessage(content=sub_user_prompt),
            ]
            result = llm.invoke(messages)
            sub_answers.append({
                "sub_question": sq,
                "answer": result.content,
                "num_docs": len(sub_docs)
            })

    # Deduplicate and rerank all retrieved docs
    seen = {}
    unique_docs = []
    for doc in all_docs:
        doc_key = doc.page_content[:100]
        if doc_key not in seen:
            seen[doc_key] = True
            unique_docs.append(doc)

    # Rerank
    if len(unique_docs) > 1 and cross_encoder is not None:
        query_doc_pairs = [[req.question, doc.page_content] for doc in unique_docs]
        rerank_scores = cross_encoder.predict(query_doc_pairs)
        for i, doc in enumerate(unique_docs):
            doc.metadata['rerank_score'] = float(rerank_scores[i])
        unique_docs = sorted(unique_docs, key=lambda d: d.metadata.get('rerank_score', 0), reverse=True)

    # Final synthesis
    context = format_docs(unique_docs[:10])
    style = req.style

    system_prompt = f"""You are a helpful AI assistant that answers questions using ONLY the provided context.

The user asked a complex question that was decomposed into sub-questions:
{chr(10).join([f"- {sq}" for sq in sub_questions])}

Sub-answers:
{chr(10).join([f"- {sa['answer'][:200]}..." for sa in sub_answers])}

Rules:
- Do NOT use external knowledge
- Do NOT hallucinate
- Synthesize the sub-answers into a coherent final answer
- Follow the requested answer style: {style}
- If the answer is not in the context, say so clearly"""

    user_prompt = f"""
Original Question: {req.question}

Context:
{context}

Answer Style: {style}

Synthesize a comprehensive answer:
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    result = llm.invoke(messages)

    response = {
        "answer": result.content,
        "decomposition": {
            "sub_questions": sub_questions,
            "sub_answers": sub_answers,
            "total_docs_retrieved": len(unique_docs)
        }
    }

    if req.include_sources:
        sources_out = []
        for d in unique_docs[:10]:
            md = getattr(d, "metadata", {}) or {}
            snippet = d.page_content.strip().replace("\n", " ")
            if len(snippet) > 300:
                snippet = snippet[:297] + "..."
            sources_out.append({
                "page": md.get("orig_page"),
                "source_name": md.get("doc_name"),
                "score": md.get("rerank_score"),
                "text_snippet": snippet
            })
        response["sources"] = sources_out

    return response


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)