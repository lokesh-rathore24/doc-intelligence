"""Multi-step Agentic RAG runner using provider tool calling."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Agent, KnowledgeBase
from doc_intelligence.providers.base import BaseModelProvider
from doc_intelligence.rag.hybrid import reciprocal_rank_fusion
from doc_intelligence.rag.search import SearchService
from doc_intelligence.repositories.document_repo import DocumentRepository

logger = logging.getLogger(__name__)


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
    ) -> tuple[str, List[Dict[str, Any]], Dict[str, int]]:
        """Execute tool-calling loop returning `(assistant_text, collected_chunks, total_usage)`."""
        kb_by_id = {kb.id: kb for kb in target_kbs}
        tools = _agent_tools_schema(allow_kb_filter=len(target_kbs) > 1)
        working_msgs: List[Dict[str, Any]] = list(messages)
        collected_chunks: Dict[str, Dict[str, Any]] = {}
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        def _add_usage(u: Optional[Dict[str, int]]) -> None:
            if not u:
                return
            for k in total_usage:
                total_usage[k] += int(u.get(k) or 0)

        for _step in range(max(1, max_steps)):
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
                args = tc.get("arguments") or {}
                tool_output: Any

                if name == "search_knowledge_base":
                    q = str(args.get("query") or "").strip()
                    lim = min(20, max(1, int(args.get("limit") or agent.retrieval_limit)))
                    req_kb = args.get("knowledge_base_id")
                    kbs_to_search = (
                        [kb_by_id[req_kb]]
                        if req_kb and req_kb in kb_by_id
                        else list(target_kbs)
                    )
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
                        per_kb[0]
                        if len(per_kb) == 1
                        else reciprocal_rank_fusion(per_kb, limit=lim)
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
                    for kb in target_kbs:
                        for doc, cnt in await self.doc_repo.list_by_kb(session, kb.id):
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
                        tool_output = [
                            {
                                "chunk_index": n.chunk_index,
                                "text": n.text,
                            }
                            for n in neighbors
                        ]
                else:
                    tool_output = {"error": f"Unknown tool '{name}'"}

                working_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": name,
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

        # Final synthesis turn without tools if step budget reached
        final_text, usage = await provider.chat_complete(
            model=model,
            messages=working_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        _add_usage(usage)
        return final_text, list(collected_chunks.values()), total_usage
