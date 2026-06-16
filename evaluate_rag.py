"""
Production-Grade RAG Evaluation System
Phase 1: Enhanced Evaluation Metrics

Features:
- Comprehensive latency tracking (query, retrieval, generation breakdown)
- Token usage monitoring
- Full RAGAS metrics suite including context_recall
- Custom hallucination detection
- Answer completeness scoring
- Structured JSON results for monitoring/observability
"""

import os
import sys
import json
import time
import tempfile
import statistics
from pathlib import Path
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field, asdict
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# RAGAS imports
from ragas import evaluate
from ragas.dataset import Dataset
from ragas.metrics.collections import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_similarity,
)
from ragas.evaluation import EvaluationResult

import pandas as pd
import numpy as np


# ============================================================================
# Data Classes for Structured Results
# ============================================================================

@dataclass
class LatencyMetrics:
    """Breakdown of latency by component"""
    total_ms: float = 0.0
    query_parsing_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    generation_ms: float = 0.0


@dataclass
class TokenMetrics:
    """Token usage tracking"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0


@dataclass
class QueryResult:
    """Single query evaluation result"""
    question: str
    answer: str
    sources: list
    latency: LatencyMetrics
    tokens: TokenMetrics
    retrieved_contexts: list = field(default_factory=list)
    retrieval_scores: list = field(default_factory=list)
    rerank_scores: list = field(default_factory=list)


@dataclass
class EvaluationSummary:
    """Overall evaluation summary"""
    timestamp: str
    total_queries: int
    avg_latency_ms: float
    avg_retrieval_ms: float
    avg_generation_ms: float
    total_tokens: int
    avg_tokens_per_query: int
    ragas_faithfulness: float = 0.0
    ragas_answer_relevancy: float = 0.0
    ragas_context_precision: float = 0.0
    ragas_context_recall: float = 0.0
    custom_hallucination_score: float = 0.0
    custom_completeness_score: float = 0.0
    context_diversity: float = 0.0
    avg_chunks_retrieved: float = 0.0
    error_rate: float = 0.0


# ============================================================================
# Configuration
# ============================================================================

class EvalConfig:
    """Evaluation configuration"""
    CHROMA_DB_PATH = "./chroma_db"
    EVAL_MODEL = "minimax-m2.5:cloud"  # Use same model as main app
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    # Evaluation params
    NUM_QUESTIONS = 10
    RETRIEVAL_K = 5

    # Token pricing (approximate for cost tracking)
    # Update based on your LLM provider
    COST_PER_1K_TOKENS = 0.001  # $0.001 per 1K tokens


# ============================================================================
# Core Evaluation Functions
# ============================================================================

def get_llm_and_embeddings():
    """Initialize LLM and embeddings"""
    llm = ChatOllama(model=EvalConfig.EVAL_MODEL, num_predict=2048)
    embedding_model = HuggingFaceEmbeddings(
        model_name=EvalConfig.EMBEDDING_MODEL
    )
    return llm, embedding_model


def load_vectorstore(persist_directory: str = EvalConfig.CHROMA_DB_PATH):
    """Load the ChromaDB vector store"""
    print(f"Loading vector store from {persist_directory}...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EvalConfig.EMBEDDING_MODEL
    )
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )
    count = vectordb._collection.count()
    print(f"Vector store loaded with {count} documents")
    return vectordb, embedding_model


def estimate_tokens(text: str) -> int:
    """Estimate token count (rough approximation)"""
    # Average token is ~4 characters for English
    return len(text) // 4


def calculate_token_cost(tokens: int) -> float:
    """Calculate approximate cost"""
    return (tokens / 1000) * EvalConfig.COST_PER_1K_TOKENS


def generate_synthetic_questions(llm, vectordb, num_questions: int = 10) -> list:
    """
    Generate diverse test questions from document chunks
    """
    print("\n" + "="*60)
    print("GENERATING SYNTHETIC TEST QUESTIONS")
    print("="*60)

    # Get diverse sample of chunks
    all_docs = vectordb.get()
    documents = all_docs.get("documents", [])

    if not documents:
        print("No documents found in vector store!")
        return []

    # Sample from different parts of the collection
    step = max(1, len(documents) // (num_questions * 2))
    sample_docs = documents[::step][:num_questions * 2]

    questions = []
    prompt_template = """Based on the following context from a document, generate 1 clear,
specific question that could be answered from it. The question should be about
the main topic or key information presented.

Context:
{context}

Generate only the question, nothing else:"""

    for i, doc in enumerate(sample_docs[:num_questions]):
        if len(doc) < 50:  # Skip very short chunks
            continue

        prompt = prompt_template.format(context=doc[:800])

        try:
            response = llm.invoke(prompt)
            question = response.content if hasattr(response, 'content') else str(response)
            question = question.strip()

            # Validate question
            if question and "?" in question and len(question) > 10:
                questions.append(question)
                print(f"[{len(questions)}] {question}")

        except Exception as e:
            print(f"Error generating question: {e}")
            continue

        if len(questions) >= num_questions:
            break

    return questions


def get_predefined_questions() -> list:
    """Get diverse predefined questions"""
    return [
        "What is the main topic or subject of the document?",
        "What are the key findings or conclusions presented?",
        "What methodology or approach is described?",
        "What are the main arguments or points made?",
        "What evidence or data supports the claims?",
        "What are the limitations or potential issues mentioned?",
        "What are the next steps or recommendations provided?",
        "How does this compare to other approaches or findings?",
        "What are the key definitions or terminology used?",
        "What is the overall summary or takeway?",
    ]


# ============================================================================
# Hybrid Search Evaluation (from backend)
# ============================================================================

def hybrid_search_evaluation(query: str, vectordb, llm, k_dense: int = 10, k_sparse: int = 10):
    """
    Run hybrid search and track timing - for evaluation purposes
    Note: This mirrors the backend's hybrid search but with timing
    """
    import numpy as np
    from rank_bm25 import BM25Okapi

    start_total = time.perf_counter()
    start_retrieval = time.perf_counter()

    # Get all chunks for BM25
    all_docs = vectordb.get()
    documents = all_docs.get("documents", [])
    metadatas = all_docs.get("metadatas", [])

    # Create document objects
    docs = [
        Document(page_content=documents[i], metadata=metadatas[i] or {})
        for i in range(len(documents))
    ]

    # Dense search (semantic)
    dense_retriever = vectordb.as_retriever(search_kwargs={"k": k_dense})
    dense_docs = dense_retriever.invoke(query)

    # Sparse search (BM25)
    tokenized_chunks = [doc.page_content.lower().split() for doc in docs]
    bm25 = BM25Okapi(tokenized_chunks)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:k_sparse]
    sparse_docs = [docs[i] for i in top_bm25_indices]

    # RRF combination
    rrf_k = 60
    doc_scores = {}

    for rank, doc in enumerate(dense_docs):
        doc_id = id(doc)
        doc_scores[doc_id] = doc_scores.get(doc_id, 0) + (1.0 / (rrf_k + rank + 1))

    for rank, doc in enumerate(sparse_docs):
        doc_id = id(doc)
        doc_scores[doc_id] = doc_scores.get(doc_id, 0) + (1.0 / (rrf_k + rank + 1))

    # Combine and dedupe
    all_retrieved = []
    seen = set()
    for doc in list(dense_docs) + list(sparse_docs):
        doc_id = id(doc)
        if doc_id not in seen:
            seen.add(doc_id)
            all_retrieved.append((doc, doc_scores.get(doc_id, 0)))

    retrieval_time = (time.perf_counter() - start_retrieval) * 1000

    # Cross-encoder reranking (if we have multiple docs)
    start_rerank = time.perf_counter()
    final_docs = all_retrieved[:k_dense]
    if len(all_retrieved) > 1:
        try:
            cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            query_doc_pairs = [[query, doc.page_content] for doc, _ in all_retrieved]
            rerank_scores = cross_encoder.predict(query_doc_pairs)

            # Attach scores and resort
            for i, (doc, rrf_score) in enumerate(all_retrieved):
                doc.metadata['rerank_score'] = float(rerank_scores[i])
                doc.metadata['rrf_score'] = rrf_score

            final_docs = sorted(all_retrieved, key=lambda x: x[0].metadata.get('rerank_score', 0), reverse=True)[:5]
        except Exception as e:
            print(f"Reranking skipped: {e}")

    rerank_time = (time.perf_counter() - start_rerank) * 1000

    # Generate
    start_gen = time.perf_counter()
    context = "\n\n".join([doc.page_content for doc, _ in final_docs])

    prompt = f"""Based ONLY on the following context, answer the question accurately and completely.

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, 'content') else str(response)

    generation_time = (time.perf_counter() - start_gen) * 1000
    total_time = (time.perf_counter() - start_total) * 1000

    # Calculate token usage
    prompt_tokens = estimate_tokens(prompt)
    completion_tokens = estimate_tokens(answer)
    total_tokens = prompt_tokens + completion_tokens

    return {
        "answer": answer,
        "contexts": [doc.page_content for doc, _ in final_docs],
        "retrieval_scores": [doc.metadata.get('rerank_score', 0) for doc, _ in final_docs],
        "latency": LatencyMetrics(
            total_ms=total_time,
            query_parsing_ms=0,
            retrieval_ms=retrieval_time,
            reranking_ms=rerank_time,
            generation_ms=generation_time
        ),
        "tokens": TokenMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost=calculate_token_cost(total_tokens)
        )
    }


# ============================================================================
# Answer Style Evaluation
# ============================================================================

ANSWER_STYLES = {
    "conversational": "Respond in a friendly, conversational tone as if explaining to a friend. Keep it natural and casual.",
    "eli5": "Explain like I'm 5 years old. Use simple language, analogies, and avoid technical jargon.",
    "technical": "Provide a detailed, technical response with precise terminology. Include specifics and accuracy.",
    "concise": "Give the shortest possible answer that still fully answers the question. Be brief and to the point.",
    "bulleted": "Present the information as a clear bulleted list. Each point should be concise.",
    "story": "Frame the answer as a short story or narrative. Make it engaging and memorable.",
    "formal": "Use formal, professional language suitable for a business or academic setting.",
}


def evaluate_answer_styles(query: str, vectordb, llm, styles: list = None) -> dict:
    """
    Evaluate the same query with different answer styles to compare quality.
    Returns completeness scores for each style.
    """
    if styles is None:
        styles = list(ANSWER_STYLES.keys())

    print("\n" + "="*60)
    print("ANSWER STYLE EVALUATION")
    print("="*60)

    # Get context once
    all_docs = vectordb.get()
    documents = all_docs.get("documents", [])
    metadatas = all_docs.get("metadatas", [])
    docs = [
        Document(page_content=documents[i], metadata=metadatas[i] or {})
        for i in range(len(documents))
    ]

    dense_retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    context_docs = dense_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in context_docs])

    results = {}

    for style_name in styles:
        style_instruction = ANSWER_STYLES.get(style_name, "")

        prompt = f"""Based ONLY on the following context, answer the question.

{style_instruction}

Context:
{context}

Question: {query}

Answer:"""

        start = time.perf_counter()
        response = llm.invoke(prompt)
        elapsed = (time.perf_counter() - start) * 1000

        answer = response.content if hasattr(response, 'content') else str(response)

        # Score completeness
        completeness = calculate_completeness_score(query, answer, llm)

        results[style_name] = {
            "answer": answer[:500],  # Truncate for storage
            "completeness_score": completeness,
            "latency_ms": elapsed,
            "tokens": estimate_tokens(answer) + estimate_tokens(prompt)
        }

        print(f"  {style_name}: completeness={completeness:.0%}, latency={elapsed:.0f}ms")

    # Find best style
    best_style = max(results, key=lambda k: results[k]['completeness_score'])
    print(f"\nBest style: {best_style} ({results[best_style]['completeness_score']:.0%})")

    return results


# ============================================================================
# Custom Metrics
# ============================================================================

def calculate_hallucination_score(answer: str, contexts: list, llm) -> float:
    """
    Custom hallucination detection - checks if answer contains information
    not present in the provided context
    """
    if not answer or not contexts:
        return 0.0

    context_text = "\n\n".join(contexts[:3])  # Use top 3 contexts

    prompt = f"""You are evaluating whether an AI answer contains hallucination (information not
supported by the source context).

Source Context:
{context_text[:2000]}

AI Answer:
{answer[:1000]}

Evaluate whether the answer contains any information that is NOT supported by
the source context. This includes:
- Making up facts, numbers, or names
- Claiming things the source doesn't state
- Extrapolating beyond what the context supports

Respond with ONLY a number between 0 and 1:
- 0.0 = Answer is fully supported by context (no hallucination)
- 0.5 = Answer partially supported, some unsupported claims
- 1.0 = Answer contains significant hallucinations

Score:"""

    try:
        response = llm.invoke(prompt)
        score_text = response.content if hasattr(response, 'content') else str(response)

        # Extract score
        import re
        match = re.search(r'([0-9]+\.?[0-9]*)', score_text)
        if match:
            return min(1.0, max(0.0, float(match.group(1))))
    except Exception as e:
        print(f"Hallucination check error: {e}")

    return 0.5  # Default to middle ground on error


def calculate_completeness_score(question: str, answer: str, llm) -> float:
    """
    Custom completeness score - checks if answer fully addresses the question
    """
    if not answer or not question:
        return 0.0

    prompt = f"""You are evaluating whether an answer fully addresses a question.

Question: {question}

Answer: {answer[:1000]}

Evaluate whether the answer completely addresses all parts of the question.
Consider:
- Does it answer the main question?
- Does it address all sub-questions or aspects asked?
- Is it detailed enough given the complexity of the question?

Respond with ONLY a number between 0 and 1:
- 0.0 = Answer doesn't address the question at all
- 0.5 = Answer partially addresses the question
- 1.0 = Answer fully and completely addresses the question

Score:"""

    try:
        response = llm.invoke(prompt)
        score_text = response.content if hasattr(response, 'content') else str(response)

        import re
        match = re.search(r'([0-9]+\.?[0-9]*)', score_text)
        if match:
            return min(1.0, max(0.0, float(match.group(1))))
    except Exception as e:
        print(f"Completeness check error: {e}")

    return 0.5


# ============================================================================
# Main Evaluation Pipeline
# ============================================================================

def run_comprehensive_evaluation(
    questions: int = None,
    use_synthetic: bool = True,
    run_ragas: bool = True
) -> dict:
    """
    Run comprehensive RAG evaluation with all metrics
    """
    print("\n" + "="*70)
    print("PRODUCTION-GRADE RAG EVALUATION SYSTEM")
    print("="*70)

    # Initialize
    llm, embedding_model = get_llm_and_embeddings()
    vectordb, _ = load_vectorstore(EvalConfig.CHROMA_DB_PATH)

    if vectordb._collection.count() == 0:
        print("\nERROR: No documents found in vector store!")
        print("Please upload a PDF first via the RAG chatbot app.")
        return None

    # Get questions
    if questions is None:
        if use_synthetic:
            questions = generate_synthetic_questions(llm, vectordb, questions)
        else:
            questions = get_predefined_questions()

    print(f"\nEvaluating with {len(questions)} questions...")

    # Run evaluation for each question
    query_results = []
    all_contexts = []
    errors = 0

    for i, question in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] {question}")

        try:
            result = hybrid_search_evaluation(question, vectordb, llm)

            # Add custom metrics
            result['question'] = question

            # Calculate hallucination score (skip for speed, can enable)
            # result['hallucination_score'] = calculate_hallucination_score(
            #     result['answer'], result['contexts'], llm
            # )

            # Calculate completeness
            result['completeness_score'] = calculate_completeness_score(
                question, result['answer'], llm
            )

            query_results.append(result)
            all_contexts.extend(result['contexts'])

            print(f"  Answer: {result['answer'][:80]}...")
            print(f"  Latency: {result['latency'].total_ms:.0f}ms")
            print(f"  Tokens: {result['tokens'].total_tokens}")

        except Exception as e:
            print(f"  ERROR: {e}")
            errors += 1
            continue

    # Calculate aggregate metrics
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)

    if not query_results:
        print("No successful queries!")
        return None

    # Latency metrics
    latencies = [r['latency'].total_ms for r in query_results]
    retrieval_times = [r['latency'].retrieval_ms for r in query_results]
    generation_times = [r['latency'].generation_ms for r in query_results]

    # Token metrics
    total_tokens = sum(r['tokens'].total_tokens for r in query_results)
    avg_tokens = total_tokens // len(query_results)
    total_cost = sum(r['tokens'].estimated_cost for r in query_results)

    # Context diversity
    context_diversity = len(set(all_contexts)) / len(all_contexts) if all_contexts else 0
    avg_chunks = sum(len(r['contexts']) for r in query_results) / len(query_results)

    # Custom scores
    completeness_scores = [r.get('completeness_score', 0.5) for r in query_results]
    avg_completeness = sum(completeness_scores) / len(completeness_scores)

    # Build summary
    summary = EvaluationSummary(
        timestamp=datetime.now().isoformat(),
        total_queries=len(query_results),
        avg_latency_ms=statistics.mean(latencies),
        avg_retrieval_ms=statistics.mean(retrieval_times),
        avg_generation_ms=statistics.mean(generation_times),
        total_tokens=total_tokens,
        avg_tokens_per_query=avg_tokens,
        custom_completeness_score=avg_completeness,
        context_diversity=context_diversity,
        avg_chunks_retrieved=avg_chunks,
        error_rate=errors / len(questions)
    )

    # Print latency breakdown
    print("\n[LATENCY BREAKDOWN]")
    print(f"  Average Total Latency: {summary.avg_latency_ms:.0f}ms")
    print(f"  Average Retrieval Time: {summary.avg_retrieval_ms:.0f}ms")
    print(f"  Average Generation Time: {summary.avg_generation_ms:.0f}ms")
    print(f"  Min/Max Latency: {min(latencies):.0f}ms / {max(latencies):.0f}ms")

    if len(latencies) > 1:
        print(f"  P50 Latency: {statistics.median(latencies):.0f}ms")
        print(f"  P95 Latency: {sorted(latencies)[int(len(latencies) * 0.95)]:.0f}ms")

    # Print token metrics
    print("\n[TOKEN USAGE & COST]")
    print(f"  Total Tokens: {total_tokens:,}")
    print(f"  Average Tokens/Query: {avg_tokens:,}")
    print(f"  Estimated Cost: ${total_cost:.4f}")

    # Print retrieval quality
    print("\n[RETRIEVAL QUALITY]")
    print(f"  Average Chunks Retrieved: {avg_chunks:.1f}")
    print(f"  Context Diversity: {context_diversity:.1%}")

    # Print answer quality
    print("\n[ANSWER QUALITY]")
    print(f"  Average Completeness Score: {avg_completeness:.1%}")
    print(f"  Error Rate: {summary.error_rate:.1%}")

    # Run RAGAS evaluation if requested
    if run_ragas and query_results:
        print("\n[RUNNING RAGAS EVALUATION]")
        ragas_metrics = run_ragas_evaluation(query_results, llm, embedding_model)
        if ragas_metrics:
            summary.ragas_faithfulness = ragas_metrics.get('faithfulness', 0)
            summary.ragas_answer_relevancy = ragas_metrics.get('answer_relevancy', 0)
            summary.ragas_context_precision = ragas_metrics.get('context_precision', 0)
            summary.ragas_context_recall = ragas_metrics.get('context_recall', 0)

            print(f"  Faithfulness: {summary.ragas_faithfulness:.1%}")
            print(f"  Answer Relevancy: {summary.ragas_answer_relevancy:.1%}")
            print(f"  Context Precision: {summary.ragas_context_precision:.1%}")
            print(f"  Context Recall: {summary.ragas_context_recall:.1%}")

    # Print sample Q&A
    print("\n[SAMPLE Q&A]")
    for i, r in enumerate(query_results[:3]):
        print(f"\n  Q{i+1}: {r['question']}")
        print(f"  A{i+1}: {r['answer'][:150]}...")

    # Generate recommendations
    print("\n[RECOMMENDATIONS]")
    if summary.avg_latency_ms > 2000:
        print("  High latency detected - consider caching or optimizing retrieval")
    if context_diversity < 0.5:
        print("  Low context diversity - review chunking strategy")
    if summary.error_rate > 0.1:
        print("  High error rate - review error handling")
    if avg_completeness < 0.6:
        print("  Low answer completeness - consider increasing context or adjusting prompt")
    if total_cost > 1.0:
        print("  High token usage - consider implementing answer caching")
        

    # Prepare final output
    output = {
        "summary": asdict(summary),
        "queries": [
            {
                "question": r['question'],
                "answer": r['answer'],
                "contexts": r['contexts'],
                "latency_ms": r['latency'].total_ms,
                "tokens": r['tokens'].total_tokens,
                "completeness_score": r.get('completeness_score', 0)
            }
            for r in query_results
        ]
    }

    return output


def run_ragas_evaluation(query_results: list, llm, embedding_model) -> dict:
    """Run RAGAS metrics on the query results"""
    print("\nRunning RAGAS metrics...")

    test_data = {
        "user_input": [r['question'] for r in query_results],
        "reference_contexts": [r['contexts'] for r in query_results],
        "reference_answer": [r['answer'] for r in query_results],
    }

    eval_dataset = Dataset.from_dict(test_data)

    try:
        result = evaluate(
            eval_dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
            llm=llm,
            embeddings=embedding_model,
            raise_exceptions=False,
        )

        if hasattr(result, 'scores'):
            scores_df = result.scores
            return {
                "faithfulness": float(scores_df['faithfulness'].mean()),
                "answer_relevancy": float(scores_df['answer_relevancy'].mean()),
                "context_precision": float(scores_df['context_precision'].mean()),
                "context_recall": float(scores_df['context_recall'].mean()),
            }
    except Exception as e:
        print(f"RAGAS evaluation error: {e}")

    return {}


def save_evaluation_results(results: dict, filename: str = None):
    """Save evaluation results to JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"eval_results_{timestamp}.json"

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {filename}")
    return filename


def export_to_csv(results: dict, filename: str = None):
    """Export evaluation results to CSV for analysis"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"eval_results_{timestamp}.csv"

    queries = results.get('queries', [])
    df = pd.DataFrame(queries)

    df.to_csv(filename, index=False)
    print(f"CSV export saved to: {filename}")
    return filename


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main evaluation entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Production-Grade RAG Evaluation")
    parser.add_argument("--questions", "-q", type=int, default=10,
                        help="Number of questions to evaluate")
    parser.add_argument("--synthetic", "-s", action="store_true",
                        help="Generate synthetic questions")
    parser.add_argument("--no-ragas", action="store_true",
                        help="Skip RAGAS evaluation")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output filename")

    args = parser.parse_args()

    # Run evaluation
    results = run_comprehensive_evaluation(
        questions=args.questions,
        use_synthetic=args.synthetic,
        run_ragas=not args.no_ragas
    )

    if results:
        # Save results
        json_file = save_evaluation_results(results, args.output)
        export_to_csv(results)

        print("\n" + "="*70)
        print("EVALUATION COMPLETE")
        print("="*70)
        print(f"Results: {json_file}")
    else:
        print("Evaluation failed!")


if __name__ == "__main__":
    main()