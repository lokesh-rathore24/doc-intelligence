"""Offline retrieval metrics (Recall@K, MRR, NDCG@K) and optional LLM faithfulness evaluation."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class EvalCase(BaseModel):
    """Single evaluation query with expected source documents and optional reference answer."""

    query: str
    expected_document_ids: List[str] = Field(default_factory=list)
    expected_filenames: List[str] = Field(default_factory=list)
    reference_answer: Optional[str] = None


class EvalCaseResult(BaseModel):
    """Per-query evaluation breakdown."""

    query: str
    retrieved_filenames: List[str] = Field(default_factory=list)
    retrieved_document_ids: List[str] = Field(default_factory=list)
    recall_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    faithfulness_score: Optional[float] = None
    answer: Optional[str] = None


class EvalReport(BaseModel):
    """Aggregate benchmark report across evaluation cases."""

    knowledge_base_id: str
    total_cases: int
    k: int
    mean_recall_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: Optional[float] = None
    case_results: List[EvalCaseResult] = Field(default_factory=list)


def _compute_ndcg(relevances: List[int], total_relevant: int) -> float:
    if not relevances or total_relevant == 0:
        return 0.0
    dcg = sum(
        rel / math.log2(idx + 2) for idx, rel in enumerate(relevances) if rel > 0
    )
    ideal_len = min(total_relevant, len(relevances))
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_len))
    return dcg / idcg if idcg > 0 else 0.0


class RAGEvaluator:
    """Runs retrieval and optional answer-faithfulness benchmarks over a Knowledge Base."""

    async def evaluate(
        self,
        client: Any,
        kb_id: str,
        cases: Sequence[EvalCase],
        *,
        limit: int = 5,
        min_score: float = 0.0,
        search_mode: Optional[str] = None,
        evaluate_answers: bool = False,
    ) -> EvalReport:
        if not cases:
            return EvalReport(
                knowledge_base_id=kb_id,
                total_cases=0,
                k=limit,
                mean_recall_at_k=0.0,
                mean_mrr=0.0,
                mean_ndcg_at_k=0.0,
            )

        results: List[EvalCaseResult] = []
        faith_scores: List[float] = []
        kb_docs = await client.list_documents(kb_id)
        ids_by_filename: Dict[str, List[str]] = {}
        for d in kb_docs:
            ids_by_filename.setdefault(d.filename, []).append(d.id)

        for case in cases:
            search_res = await client.search(
                kb_id,
                case.query,
                limit=limit,
                min_score=min_score,
                search_mode=search_mode,
            )
            ret_doc_ids = [
                str(c.metadata.get("document_id") or "") for c in search_res.results
            ]
            ret_filenames = [
                str(c.metadata.get("document_filename") or "") for c in search_res.results
            ]

            targets = set(case.expected_document_ids)
            for fname in case.expected_filenames:
                mapped_ids = ids_by_filename.get(fname)
                if mapped_ids:
                    targets.update(mapped_ids)
                else:
                    targets.add(f"missing:{fname}")

            # Binary relevance per retrieved rank (deduped by canonical document_id)
            seen_hits = set()
            relevances: List[int] = []
            first_hit_rank: Optional[int] = None

            for rank, did in enumerate(ret_doc_ids, 1):
                if did in targets and did not in seen_hits:
                    seen_hits.add(did)
                    relevances.append(1)
                    if first_hit_rank is None:
                        first_hit_rank = rank
                else:
                    relevances.append(0)

            recall = (len(seen_hits) / len(targets)) if targets else 0.0
            mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
            ndcg = _compute_ndcg(relevances, len(targets)) if targets else 0.0

            answer_text: Optional[str] = None
            faith_score: Optional[float] = None
            if evaluate_answers:
                chat_res = await client.chat(
                    kb_id,
                    case.query,
                    limit=limit,
                    min_score=min_score,
                    search_mode=search_mode,
                    max_per_document=None,
                )
                try:
                    answer_text = chat_res.message.content
                    kb = await client.get_knowledge_base(kb_id)
                    pname, mname = client.providers.resolve_llm(
                        provider=kb.llm_provider, model=kb.llm_model
                    )
                    backend = client.providers.get(pname)
                    if chat_res.sources:
                        src_lookup = {c.chunk_id: c.text for c in search_res.results if c.chunk_id}
                        ctx_parts = [
                            src_lookup.get(s.chunk_id or "", s.text_preview)
                            for s in chat_res.sources
                        ]
                        ctx_text = "\n\n".join(p for p in ctx_parts if p)
                    else:
                        ctx_text = "\n\n".join(c.text for c in search_res.results)

                    judge_prompt = (
                        "Evaluate if the answer is strictly grounded in the provided context.\n"
                        'Return ONLY JSON: {"score": <0.0 to 1.0>}\n\n'
                        f"Context:\n{ctx_text[:24000]}\n\nQuestion: {case.query}\nAnswer: {answer_text}"
                    )
                    try:
                        raw, _ = await backend.chat_complete(
                            model=mname,
                            messages=[
                                {"role": "system", "content": "You are a strict RAG faithfulness judge. Output JSON only."},
                                {"role": "user", "content": judge_prompt},
                            ],
                            temperature=0.0,
                            json_mode=True,
                        )
                        cleaned = re.sub(r"^```(?:json)?\s*\n?|\n?```\s*$", "", raw.strip())
                        parsed_score = float(json.loads(cleaned)["score"])
                        if math.isfinite(parsed_score):
                            faith_score = max(0.0, min(1.0, parsed_score))
                            faith_scores.append(faith_score)
                    except Exception as exc:
                        logger.warning(
                            "Evaluation faithfulness judge failed for query '%s': %s",
                            case.query[:80],
                            exc,
                        )
                        faith_score = None
                finally:
                    try:
                        await client.delete_conversation(chat_res.conversation_id, kb_id=kb_id)
                    except Exception:
                        pass

            results.append(
                EvalCaseResult(
                    query=case.query,
                    retrieved_filenames=ret_filenames,
                    retrieved_document_ids=ret_doc_ids,
                    recall_at_k=recall,
                    mrr=mrr,
                    ndcg_at_k=ndcg,
                    faithfulness_score=faith_score,
                    answer=answer_text,
                )
            )

        n = len(results)
        return EvalReport(
            knowledge_base_id=kb_id,
            total_cases=n,
            k=limit,
            mean_recall_at_k=sum(r.recall_at_k for r in results) / n,
            mean_mrr=sum(r.mrr for r in results) / n,
            mean_ndcg_at_k=sum(r.ndcg_at_k for r in results) / n,
            mean_faithfulness=(
                sum(faith_scores) / len(faith_scores) if faith_scores else None
            ),
            case_results=results,
        )
