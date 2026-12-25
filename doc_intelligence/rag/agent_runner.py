"""Multi-step Agentic RAG runner using provider tool calling."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Agent, KnowledgeBase
from doc_intelligence.ingestion.chunking import count_units
from doc_intelligence.prompts import USER_MESSAGE_WITH_CONTEXT
from doc_intelligence.providers.base import BaseModelProvider
from doc_intelligence.rag.hybrid import reciprocal_rank_fusion
from doc_intelligence.rag.search import SearchService
from doc_intelligence.repositories.document_repo import DocumentRepository
from doc_intelligence.utils import chunk_matches_filters, matches_metadata_filter

logger = logging.getLogger(__name__)


def _strip_tool_messages_for_synthesis(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert tool_calls/tool history into plain text turns for final no-tool synthesis."""
    cleaned: List[Dict[str, Any]] = []
    notes: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "tool":
            name = m.get("name") or "tool"
            notes.append(f"[{name} result]: {m.get('content', '')}")
        elif role == "assistant" and m.get("tool_calls"):
            txt = str(m.get("content") or "").strip()
            if txt:
                cleaned.append({"role": "assistant", "content": txt})
        else:
            cleaned.append({"role": role, "content": m.get("content", "")})

    if notes:
        summary_block = "\n".join(notes[-8:])
        cleaned.append(
            {
                "role": "user",
                "content": (
                    "Based on the tool findings below, provide a complete final answer with citations:\n\n"
                    f"{summary_block}"
                ),
            }
        )
    return cleaned


def _agent_tools_schema(allow_kb_filter: bool) -> List[Dict[str, Any]]:
    search_props: Dict[str, Any] = {
        "query": {"type": "string", "description": "Search query to find relevant passages."},
        "limit": {"type": "integer", "description": "Number of passages to return (1-20)."},
    }
    if allow_kb_filter:
        search_props["knowledge_base_id"] = {
            "type": "string",
            "description": "Optional knowledge base ID to scope search.",
        }

    return [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": "Search attached knowledge base documents for relevant passages.",
                "parameters": {
                    "type": "object",
                    "properties": search_props,
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_documents",
                "description": "List available document filenames and IDs in attached knowledge bases.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename_filter": {
                            "type": "string",
                            "description": "Optional substring to filter document filenames.",
                        }
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_neighbor_chunks",
                "description": "Read surrounding chunks around a specific document chunk index for full context.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "document_id": {"type": "string"},
                        "chunk_index": {"type": "integer"},
                        "window": {"type": "integer", "description": "Chunks before/after to read (default 1)."},
                    },
                    "required": ["document_id", "chunk_index"],
                },
            },
        },
    ]


class AgenticRAGRunner:
    """Executes bounded multi-step tool-calling RAG for an Agent."""

    def __init__(
        self,
        *,
        search_service: SearchService,
        doc_repo: DocumentRepository,
    ) -> None:
        self.search_service = search_service
        self.doc_repo = doc_repo

    async def run(
        self,
        session: AsyncSession,
        *,
        agent: Agent,
        target_kbs: Sequence[KnowledgeBase],
        provider: BaseModelProvider,
        model: str,
        messages: List[Dict[str, Any]],
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        max_steps: int = 4,
        max_context_tokens: Optional[int] = 16000,
    ) -> tuple[str, List[Dict[str, Any]], Dict[str, int]]:
        """Execute tool-calling loop returning `(assistant_text, collected_chunks, total_usage)`."""
        kb_by_id = {kb.id: kb for kb in target_kbs}
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        collected_chunks: Dict[str, Dict[str, Any]] = {}

        def _add_usage(u: Optional[Dict[str, int]]) -> None:
            if not u:
                return
            for k in total_usage:
                total_usage[k] += int(u.get(k) or 0)

        # Graceful standard RAG fallback when provider does not support native tool calling
        if not getattr(provider, "supports_tools", False):
            query_text = next(
                (str(m.get("content") or "").strip() for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            per_kb = []
            for kb in target_kbs:
                hits = await self.search_service.retrieve_raw(
                    session,
                    kb=kb,
                    query=query_text or "summary",
                    limit=agent.retrieval_limit,
                    min_score=agent.min_similarity_score,
                    filters=filters,
                    max_per_document=agent.max_per_document,
                    search_mode=search_mode,
                )
                if hits:
                    per_kb.append(hits)
            merged = (
                []
                if not per_kb
                else (
                    per_kb[0]
                    if len(per_kb) == 1
                    else reciprocal_rank_fusion(per_kb, limit=agent.retrieval_limit)
                )
            )
            for item in merged:
                collected_chunks[item["chunk_id"]] = item
            fallback_msgs = list(messages)
            if merged and fallback_msgs and fallback_msgs[-1].get("role") == "user":
                ctx = "\n\n".join(
                    f"[{i}] ({m.get('document_filename') or 'doc'}): {m.get('text', '')}"
                    for i, m in enumerate(merged, 1)
                )
                fallback_msgs[-1] = {
                    "role": "user",
                    "content": USER_MESSAGE_WITH_CONTEXT.format(
                        context_text=ctx, query=fallback_msgs[-1]["content"]
                    ),
                }
            text, usage = await provider.chat_complete(
                model=model,
                messages=fallback_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            _add_usage(usage)
            return text, list(collected_chunks.values()), total_usage

        tools = _agent_tools_schema(allow_kb_filter=len(target_kbs) > 1)
        working_msgs: List[Dict[str, Any]] = list(messages)

        def _trim_working_msgs() -> None:
            if not max_context_tokens:
                return
            while len(working_msgs) > 2:
                tok = sum(count_units(str(m.get("content") or ""), unit="tokens") + 8 for m in working_msgs)
                if tok <= max_context_tokens:
                    break
                # Drop oldest non-system message after the initial user turn cleanly
                drop_idx = 2 if len(working_msgs) > 2 and working_msgs[0].get("role") == "system" else 1
                if drop_idx < len(working_msgs) - 1:
                    working_msgs.pop(drop_idx)
                else:
                    break

        for _step in range(max(1, max_steps)):
            _trim_working_msgs()
            res = await provider.chat_complete_with_tools(
                model=model,
                messages=working_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            _add_usage(res.get("usage"))
            tool_calls = res.get("tool_calls") or []
            content = res.get("content") or ""
            if not tool_calls:
                return content, list(collected_chunks.values()), total_usage

            working_msgs.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                name = tc.get("name")
                raw_args = tc.get("arguments")
                if raw_args is None:
                    args: Dict[str, Any] = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}

                tool_output: Any
                try:
                    if not isinstance(raw_args, (dict, type(None))):
                        raise ValueError("Tool arguments must be a JSON object")

                    if name == "search_knowledge_base":
                        q = str(args.get("query") or "").strip()
                        raw_lim = args.get("limit")
                        lim = min(
                            20,
                            max(1, int(raw_lim) if raw_lim is not None else agent.retrieval_limit),
                        )
                        req_kb = args.get("knowledge_base_id")
                        if req_kb and req_kb not in kb_by_id:
                            tool_output = {
                                "error": f"Knowledge base '{req_kb}' is not attached to this agent"
                            }
                        else:
                            kbs_to_search = [kb_by_id[req_kb]] if req_kb else list(target_kbs)
                            per_kb = []
                            for kb in kbs_to_search:
                                hits = await self.search_service.retrieve_raw(
                                    session,
                                    kb=kb,
                                    query=q or "summary",
                                    limit=lim,
                                    min_score=agent.min_similarity_score,
                                    filters=filters,
                                    max_per_document=agent.max_per_document,
                                    search_mode=search_mode,
                                )
                                if hits:
                                    per_kb.append(hits)
                            merged = (
                                []
                                if not per_kb
                                else (
                                    per_kb[0]
                                    if len(per_kb) == 1
                                    else reciprocal_rank_fusion(per_kb, limit=lim)
                                )
                            )
                            for item in merged:
                                collected_chunks[item["chunk_id"]] = item
                            tool_output = [
                                {
                                    "document_id": m.get("document_id"),
                                    "filename": m.get("document_filename"),
                                    "chunk_index": m.get("chunk_index"),
                                    "page_number": (m.get("metadata") or {}).get("page_number"),
                                    "score": round(float(m.get("similarity_score") or 0.0), 3),
                                    "text": m.get("text"),
                                }
                                for m in merged
                            ]
                    elif name == "list_documents":
                        substr = str(args.get("filename_filter") or "").strip().lower()
                        docs_list = []
                        allowed_doc_ids = None
                        if filters:
                            if filters.get("document_id") is not None and not isinstance(
                                filters["document_id"], dict
                            ):
                                val = filters["document_id"]
                                allowed_doc_ids = set(val) if isinstance(val, (list, tuple, set)) else {val}
                            if filters.get("document_ids") is not None:
                                raw_dids = filters["document_ids"]
                                dset = {raw_dids} if isinstance(raw_dids, (str, bytes)) else set(raw_dids)
                                allowed_doc_ids = dset if allowed_doc_ids is None else (allowed_doc_ids & dset)
                        for kb in target_kbs:
                            for doc, cnt in await self.doc_repo.list_by_kb(session, kb.id):
                                if allowed_doc_ids is not None and doc.id not in allowed_doc_ids:
                                    continue
                                if filters:
                                    fn_f = filters.get("filename") or filters.get("document_filename")
                                    if fn_f is not None and not matches_metadata_filter(doc.filename, fn_f):
                                        continue
                                if substr and substr not in doc.filename.lower():
                                    continue
                                docs_list.append(
                                    {
                                        "document_id": doc.id,
                                        "knowledge_base_id": kb.id,
                                        "filename": doc.filename,
                                        "status": doc.status,
                                        "chunk_count": cnt,
                                    }
                                )
                        tool_output = docs_list
                    elif name == "read_neighbor_chunks":
                        did = str(args.get("document_id") or "")
                        cidx = int(args.get("chunk_index") or 0)
                        win = min(3, max(1, int(args.get("window") or 1)))
                        doc = await self.doc_repo.get(session, did)
                        if doc is None or doc.knowledge_base_id not in kb_by_id:
                            tool_output = {"error": "Document not found in allowed KBs"}
                        else:
                            neighbors = await self.doc_repo.get_neighbor_chunks(
                                session, did, cidx, window=win
                            )
                            filtered_neighbors = [
                                n
                                for n in neighbors
                                if not filters or chunk_matches_filters(n, doc.filename, filters)
                            ]
                            for n in filtered_neighbors:
                                collected_chunks.setdefault(
                                    n.id,
                                    {
                                        "chunk_id": n.id,
                                        "text": n.text,
                                        "chunk_index": n.chunk_index,
                                        "document_id": n.document_id,
                                        "knowledge_base_id": n.knowledge_base_id,
                                        "document_filename": doc.filename,
                                        "similarity_score": None,
                                        "metadata": n.meta_data or {},
                                    },
                                )
                            tool_output = [
                                {
                                    "chunk_index": n.chunk_index,
                                    "text": n.text,
                                }
                                for n in filtered_neighbors
                            ]
                    else:
                        tool_output = {"error": f"Unknown tool '{name}'"}
                except Exception as exc:
                    tool_output = {"error": f"Invalid arguments for tool '{name}': {exc}"}

                working_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": name,
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

        # Final synthesis turn converts prior tool history into text for provider portability
        final_msgs = _strip_tool_messages_for_synthesis(working_msgs)
        final_text, usage = await provider.chat_complete(
            model=model,
            messages=final_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        _add_usage(usage)
        return final_text, list(collected_chunks.values()), total_usage
