"""RAG retrieval, hybrid fusion, reranking, and AI chat services."""

from doc_intelligence.rag.chat import RAGService
from doc_intelligence.rag.hybrid import BM25SearchIndex, reciprocal_rank_fusion
from doc_intelligence.rag.reranker import (
    BaseReranker,
    CohereReranker,
    LLMReranker,
    LexicalOverlapReranker,
)
from doc_intelligence.rag.search import SearchService

__all__ = [
    "BM25SearchIndex",
    "BaseReranker",
    "CohereReranker",
    "LLMReranker",
    "LexicalOverlapReranker",
    "RAGService",
    "SearchService",
    "reciprocal_rank_fusion",
]
