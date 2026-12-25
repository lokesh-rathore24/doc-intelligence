"""RAG and retrieval evaluation utilities (Recall@K, MRR, NDCG, Faithfulness)."""

from doc_intelligence.evaluation.evaluator import (
    EvalCase,
    EvalCaseResult,
    EvalReport,
    RAGEvaluator,
)

__all__ = ["EvalCase", "EvalCaseResult", "EvalReport", "RAGEvaluator"]
