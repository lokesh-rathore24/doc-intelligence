"""RAG search, hybrid retrieval, streaming, agents, callbacks, and evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

from doc_intelligence import (
    AsyncDocIntelligence,
    CallbackHandler,
    ConflictError,
    DocIntelligence,
    DocIntelligenceConfig,
    EvalCase,
    LexicalOverlapReranker,
    NotFoundError,
    QdrantVectorStore,
    ValidationError,
)
from doc_intelligence.db.models import Conversation, Message
from tests.fakes import FakeAsyncOpenAI


@pytest.mark.asyncio
async def test_knowledge_base_isolation_and_lifecycle(sdk_client):
    client, fake_openai = sdk_client

    kb_finance = await client.create_knowledge_base(
        "Finance KB",
        description="Accounting docs",
        system_prompt="You are a finance specialist.",
    )
    kb_hr = await client.create_knowledge_base("HR KB", description="HR policies")

    with pytest.raises(ConflictError):
        await client.create_knowledge_base("Finance KB")

    doc_fin = await client.upload_text(
        kb_finance.id,
        "QuickBooks OAuth tokens expire every 60 minutes and must be refreshed.",
        title="quickbooks.md",
        metadata={"team": "accounting"},
    )
    assert doc_fin.status == "ready"
    assert doc_fin.chunk_count >= 1

    dup_doc = await client.upload_text(
        kb_finance.id,
        "QuickBooks OAuth tokens expire every 60 minutes and must be refreshed.",
        title="quickbooks_copy.md",
    )
    assert dup_doc.deduplicated is True
    assert dup_doc.id == doc_fin.id

    await client.upload_text(
        kb_hr.id,
        "Annual paid time off policy provides twenty vacation days per year.",
        title="pto_policy.md",
    )

    fin_search = await client.search(kb_finance.id, "QuickBooks OAuth refresh")
    assert fin_search.total_found >= 1
    assert all(
        r.metadata["knowledge_base_id"] == kb_finance.id for r in fin_search.results
    )
    assert "QuickBooks" in fin_search.results[0].text

    hr_cross_search = await client.search(
        kb_hr.id, "QuickBooks OAuth tokens", min_score=0.75
    )
    assert all(
        r.metadata["knowledge_base_id"] == kb_hr.id for r in hr_cross_search.results
    )

    resp1 = await client.chat(kb_finance.id, "How do QuickBooks OAuth tokens work?")
    assert resp1.knowledge_base_id == kb_finance.id
    assert len(resp1.sources) >= 1
    assert resp1.sources[0].document_filename == "quickbooks.md"
    assert (
        fake_openai.chat.completions.calls[-1]["messages"][0]["content"]
        == "You are a finance specialist."
    )

    resp2 = await client.chat(
        kb_finance.id,
        "What did I just ask?",
        conversation_id=resp1.conversation_id,
        use_knowledge_base=False,
    )
    assert resp2.sources == []
    conv_detail = await client.get_conversation(
        resp1.conversation_id, kb_id=kb_finance.id
    )
    assert len(conv_detail.messages) == 4

    await client.delete_document(doc_fin.id, kb_id=kb_finance.id)
    assert await client.list_documents(kb_finance.id) == []
    after_del = await client.search(kb_finance.id, "QuickBooks")
    assert after_del.total_found == 0

    await client.delete_knowledge_base(kb_finance.id)
    with pytest.raises(NotFoundError):
        await client.get_knowledge_base(kb_finance.id)


@pytest.mark.asyncio
async def test_metadata_filters_and_streaming(sdk_client):
    client, _ = sdk_client
    kb = await client.create_knowledge_base("Product Docs")

    doc_a = await client.upload_document(
        kb.id,
        b"Shopify GraphQL webhook retries and inventory sync.",
        filename="shopify.md",
        metadata={"category": "ecommerce"},
    )
    await client.upload_document(
        kb.id,
        b"NetSuite SuiteScript order export and inventory sync.",
        filename="netsuite.md",
        metadata={"category": "erp"},
    )

    filtered = await client.search(
        kb.id,
        "inventory sync",
        filters={"document_ids": [doc_a.id]},
        min_score=0.0,
    )
    assert filtered.total_found >= 1
    assert all(r.metadata["document_id"] == doc_a.id for r in filtered.results)

    deltas = []
    final_chunk = None
    async for chunk in client.chat_stream(
        kb.id, "How does Shopify inventory sync work?"
    ):
        if chunk.delta:
            deltas.append(chunk.delta)
        if chunk.done:
            final_chunk = chunk

    assert "".join(deltas) == "Mocked stream answer."
    assert final_chunk is not None
    assert final_chunk.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }
    assert len(final_chunk.sources or []) >= 1


def test_sync_doc_intelligence_facade(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync.db'}",
        storage_dir=str(tmp_path / "sync_uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb = client.create_knowledge_base("Sync KB")
        doc = client.upload_text(
            kb.id, "Sync client document content.", title="sync.txt"
        )
        assert doc.status == "ready"
        res = client.chat(kb.id, "Summarize sync client document")
        assert res.conversation_id is not None
        assert len(res.sources) >= 1


@pytest.mark.asyncio
async def test_cross_kb_conversation_guard_and_sync_stream(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync_stream.db'}",
        storage_dir=str(tmp_path / "sync_stream_uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb1 = client.create_knowledge_base("KB One")
        kb2 = client.create_knowledge_base("KB Two")
        client.upload_text(kb1.id, "Alpha knowledge content.", title="alpha.txt")

        chunks = list(client.chat_stream(kb1.id, "Tell me about Alpha"))
        assert "".join(c.delta for c in chunks) == "Mocked stream answer."
        conv_id = chunks[-1].conversation_id

        with pytest.raises(ValidationError):
            client.chat(kb2.id, "Follow-up", conversation_id=conv_id)


@pytest.mark.asyncio
async def test_streaming_failure_does_not_persist_orphan_user_turn(tmp_path: Path):
    class FailingStreamOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            original_chat = self.chat.completions

            class _FailCompletions:
                async def create(self, **kwargs):
                    if kwargs.get("stream"):
                        async def _boom():
                            yield SimpleNamespace(
                                choices=[
                                    SimpleNamespace(delta=SimpleNamespace(content="Partial "))
                                ],
                                usage=None,
                            )
                            raise RuntimeError("Upstream stream dropped")

                        return _boom()
                    return await original_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_FailCompletions())

    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'stream_tx.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=FailingStreamOpenAI()) as client:
        kb = await client.create_knowledge_base("Stream TX KB")
        await client.upload_text(kb.id, "Atomic streaming turns.", title="tx.txt")

        with pytest.raises(RuntimeError, match="Upstream stream dropped"):
            async for _chunk in client.chat_stream(kb.id, "Will this persist?"):
                pass

        assert await client.list_conversations(kb.id) == []
        async with client.database.session() as session:
            assert (await session.execute(select(Conversation))).scalars().all() == []
            assert (await session.execute(select(Message))).scalars().all() == []


@pytest.mark.asyncio
async def test_kb_validation_and_sync_early_stream_cancel(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'val.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_openai) as client:
        with pytest.raises(ValidationError):
            await client.create_knowledge_base("   ")
        kb = await client.create_knowledge_base(
            "Valid KB", chunk_size=100, chunk_overlap=20
        )
        with pytest.raises(ValidationError):
            await client.update_knowledge_base(kb.id, chunk_overlap=150)
        with pytest.raises(ValidationError):
            await client.update_knowledge_base(kb.id, name="  ")
        reloaded = await client.get_knowledge_base(kb.id)
        assert reloaded.chunk_overlap == 20
        assert reloaded.name == "Valid KB"

    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync_cancel.db'}",
        storage_dir=None,
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as sync_client:
        kb = sync_client.create_knowledge_base("Sync Cancel KB")
        sync_client.upload_text(kb.id, "Cancel test content.", title="c.txt")
        it = sync_client.chat_stream(kb.id, "Stream cancel test")
        first = next(it)
        assert first.delta
        it.close()


@pytest.mark.asyncio
async def test_agent_lifecycle_and_kb_scoping(sdk_client):
    client, fake_openai = sdk_client

    kb_legal = await client.create_knowledge_base(
        "Legal KB", system_prompt="KB default legal prompt."
    )
    kb_fin = await client.create_knowledge_base("Finance KB")

    await client.upload_text(
        kb_legal.id,
        "Mutual NDA confidentiality term lasts three years.",
        title="nda.txt",
    )
    await client.upload_text(
        kb_fin.id,
        "Quarterly revenue recognition follows ASC 606.",
        title="accounting.txt",
    )

    agent = await client.create_agent(
        "Legal Reviewer",
        system_prompt="You are a strict legal analyst. Cite contract clauses.",
        description="Reviews legal contracts",
        knowledge_base_id=kb_legal.id,
        temperature=0.2,
    )
    assert agent.knowledge_base_ids == [kb_legal.id]
    assert agent.temperature == 0.2

    with pytest.raises(ConflictError):
        await client.create_agent("Legal Reviewer", system_prompt="Duplicate")

    reply = await client.chat_with_agent(
        agent.id, "How long is the NDA confidentiality term?"
    )
    assert reply.agent_id == agent.id
    assert reply.knowledge_base_id == kb_legal.id
    assert len(reply.sources) >= 1
    assert reply.sources[0].document_filename == "nda.txt"

    last_call = fake_openai.chat.completions.calls[-1]
    assert (
        last_call["messages"][0]["content"]
        == "You are a strict legal analyst. Cite contract clauses."
    )
    assert last_call["temperature"] == 0.2

    with pytest.raises(ValidationError):
        await client.chat_with_agent(
            agent.id,
            "What about ASC 606?",
            knowledge_base_id=kb_fin.id,
        )

    updated = await client.assign_knowledge_base(agent.id, kb_fin.id)
    assert set(updated.knowledge_base_ids) == {kb_legal.id, kb_fin.id}
    assert len(await client.list_agents(knowledge_base_id=kb_fin.id)) == 1

    multi_reply = await client.chat_with_agent(
        agent.id, "Summarize NDA term and ASC 606 revenue rules.", min_score=0.0
    )
    assert multi_reply.knowledge_base_id is None
    assert set(multi_reply.knowledge_base_ids) == {kb_legal.id, kb_fin.id}
    assert len(multi_reply.sources) >= 2

    scoped_reply = await client.chat_with_agent(
        agent.id,
        "What does ASC 606 cover?",
        knowledge_base_id=kb_fin.id,
        min_score=0.0,
    )
    assert scoped_reply.knowledge_base_id == kb_fin.id
    assert all(s.knowledge_base_id == kb_fin.id for s in scoped_reply.sources)

    detached = await client.unassign_knowledge_base(agent.id, kb_fin.id)
    assert detached.knowledge_base_ids == [kb_legal.id]

    convs = await client.list_agent_conversations(agent.id)
    assert len(convs) == 3

    await client.delete_agent(agent.id)
    with pytest.raises(NotFoundError):
        await client.get_agent(agent.id)

    preserved_conv = await client.get_conversation(reply.conversation_id)
    assert preserved_conv.agent_id is None
    assert len(preserved_conv.messages) == 2


def test_agent_zero_kb_streaming_and_sync_facade(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'agent_sync.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb = client.create_knowledge_base("Runbooks")
        client.upload_text(
            kb.id, "Restart service with systemctl restart worker.", title="ops.txt"
        )

        prompt_only_agent = client.create_agent(
            "Writing Coach",
            system_prompt="Improve clarity and grammar.",
            use_knowledge_base=False,
        )
        direct_reply = client.chat_with_agent(
            prompt_only_agent.id, "Rewrite: server go down fast."
        )
        assert direct_reply.sources == []
        assert direct_reply.knowledge_base_ids == []

        client.assign_knowledge_base(prompt_only_agent.id, kb.id)
        client.update_agent(
            prompt_only_agent.id,
            system_prompt="You are an SRE assistant.",
            use_knowledge_base=True,
        )
        chunks = list(
            client.chat_with_agent_stream(
                prompt_only_agent.id, "How do I restart worker?"
            )
        )
        assert "".join(c.delta for c in chunks) == "Mocked stream answer."
        assert chunks[-1].agent_id == prompt_only_agent.id
        assert len(chunks[-1].sources or []) >= 1
        assert len(client.list_agent_conversations(prompt_only_agent.id)) == 2


@pytest.mark.asyncio
async def test_hybrid_search_metadata_operators_reranker_neighbors_and_query_rewrite(
    tmp_path: Path,
):
    class RewriteFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            self.rewrites = []
            base_chat = self.chat.completions

            class _RewriteChat:
                async def create(_, **kwargs):
                    msgs = kwargs.get("messages") or []
                    sys_msg = msgs[0]["content"] if msgs else ""
                    if "standalone search query" in sys_msg:
                        rewritten = "Acme Enterprise SLA uptime target"
                        self.rewrites.append(rewritten)
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(message=SimpleNamespace(content=rewritten))
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=8, completion_tokens=4, total_tokens=12
                            ),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_RewriteChat())

    fake_oai = RewriteFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase4.db'}",
        storage_dir=None,
        openai_api_key="ok",
        default_chunk_size=70,
        default_chunk_overlap=0,
        default_min_chunk_size=10,
        max_context_tokens=500,
    )
    async with AsyncDocIntelligence(
        cfg, openai_client=fake_oai, reranker=LexicalOverlapReranker()
    ) as client:
        kb = await client.create_knowledge_base("Phase4 KB")
        await client.upload_text(
            kb.id,
            "Section 1 intro.\n\nError code ERR-9942-XYZ indicates upstream gateway timeout.\n\nSection 3 conclusion.",
            title="errors.txt",
            metadata={"priority": 10, "service": "gateway-api"},
        )
        await client.upload_text(
            kb.id,
            "Acme Enterprise SLA guarantees 99.99% monthly uptime.",
            title="sla.txt",
            metadata={"priority": 2, "service": "billing"},
        )

        kw_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="hybrid",
            filters={
                "priority": {"$gte": 5, "$in": [5, 10]},
                "service": {"$contains": "gateway", "$nin": ["billing", "legacy"]},
            },
            min_score=0.2,
        )
        assert kw_hits.total_found >= 1
        assert "ERR-9942-XYZ" in kw_hits.results[0].text

        empty_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="keyword",
            filters={"priority": {"$lte": 1}},
            min_score=0.0,
        )
        assert empty_hits.total_found == 0

        neighbor_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="keyword",
            expand_neighbors=1,
            limit=1,
            min_score=0.0,
        )
        assert neighbor_hits.total_found == 1
        assert "Section 1 intro" in neighbor_hits.results[0].text
        assert "Section 3 conclusion" in neighbor_hits.results[0].text

        turn1 = await client.chat(
            kb.id, "Tell me about Acme Enterprise SLA.", min_score=0.0
        )
        turn2 = await client.chat(
            kb.id,
            "What uptime does it guarantee?",
            conversation_id=turn1.conversation_id,
            rewrite_query=True,
            min_score=0.0,
        )
        assert fake_oai.rewrites == ["Acme Enterprise SLA uptime target"]
        assert len(turn2.sources) >= 1


@pytest.mark.asyncio
async def test_agentic_rag_callbacks_evaluation_and_qdrant_adapter(tmp_path: Path):
    events = []

    class RecordingCallbacks(CallbackHandler):
        def on_retrieval_start(self, *, kb_ids, query, search_mode):
            events.append(("retrieval_start", search_mode))

        def on_retrieval_end(self, *, kb_ids, query, result_count, latency_ms):
            events.append(("retrieval_end", result_count))

        def on_llm_start(self, *, provider, model, message_count):
            events.append(("llm_start", provider))

        def on_llm_end(self, *, provider, model, usage, latency_ms):
            events.append(("llm_end", latency_ms >= 0.0))

        def on_ingestion_end(
            self, *, kb_id, document_id, filename, chunk_count, status
        ):
            events.append(("ingestion_end", filename, status))

    class AgenticFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            self.tool_round = 0
            base_chat = self.chat.completions

            class _AgenticChat:
                async def create(_, **kwargs):
                    msgs = kwargs.get("messages") or []
                    sys_msg = msgs[0]["content"] if msgs else ""
                    if "faithfulness judge" in sys_msg:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content='{"score": 0.95}')
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=5, completion_tokens=3, total_tokens=8
                            ),
                        )
                    if kwargs.get("tools"):
                        self.tool_round += 1
                        if self.tool_round % 2 == 1:
                            return SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        message=SimpleNamespace(
                                            content="",
                                            tool_calls=[
                                                SimpleNamespace(
                                                    id="call_1",
                                                    function=SimpleNamespace(
                                                        name="search_knowledge_base",
                                                        arguments=json.dumps(
                                                            {
                                                                "query": "PTO vacation policy",
                                                                "limit": 2,
                                                            }
                                                        ),
                                                    ),
                                                )
                                            ],
                                        )
                                    )
                                ],
                                usage=SimpleNamespace(
                                    prompt_tokens=10,
                                    completion_tokens=5,
                                    total_tokens=15,
                                ),
                            )
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Employees receive 20 PTO days per year.",
                                        tool_calls=[],
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=15, completion_tokens=8, total_tokens=23
                            ),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_AgenticChat())

    qdrant_points = {}

    def qdrant_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if path.endswith("/points") and request.method == "PUT":
            for pt in body.get("points", []):
                qdrant_points[pt["id"]] = pt
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/points/search"):
            hits = [
                {"id": pid, "score": 0.92, "payload": pt["payload"]}
                for pid, pt in qdrant_points.items()
            ]
            return httpx.Response(200, json={"result": hits[: body.get("limit", 10)]})
        if path.endswith("/points/delete"):
            qdrant_points.clear()
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"status": "ok"})

    qdrant_vs = QdrantVectorStore(
        url="http://qdrant.local:6333",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(qdrant_handler)),
    )
    fake_oai = AgenticFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase5_ag.db'}",
        storage_dir=None,
        openai_api_key="ok",
    )
    async with AsyncDocIntelligence(
        cfg,
        openai_client=fake_oai,
        vector_store=qdrant_vs,
        callback_handler=RecordingCallbacks(),
    ) as client:
        kb = await client.create_knowledge_base("HR Policies")
        doc = await client.upload_text(
            kb.id,
            "Vertex employees receive 20 PTO vacation days per year.",
            title="pto.txt",
        )
        assert len(qdrant_points) >= 1

        ag = await client.create_agent(
            "HR Agent",
            system_prompt="Answer HR questions accurately.",
            knowledge_base_id=kb.id,
        )
        ag_reply = await client.chat_with_agent(
            ag.id, "How many PTO days?", agentic=True, max_agent_steps=3
        )
        assert "20 PTO days" in ag_reply.message.content
        assert ag_reply.usage["total_tokens"] == 38
        assert len(ag_reply.sources) >= 1
        assert ag_reply.latency_ms and "total_ms" in ag_reply.latency_ms

        stream_chunks = []
        stream_done = None
        async for ev in client.chat_with_agent_stream(
            ag.id, "How many PTO days?", agentic=True, max_agent_steps=3
        ):
            if ev.delta:
                stream_chunks.append(ev.delta)
            if ev.done:
                stream_done = ev
        assert "20 PTO days" in "".join(stream_chunks)
        assert stream_done is not None and len(stream_done.sources or []) >= 1

        std_reply = await client.chat(kb.id, "Summarize PTO", min_score=0.0)
        assert std_reply.latency_ms and "retrieval_ms" in std_reply.latency_ms
        assert any(e[0] == "ingestion_end" and e[1] == "pto.txt" for e in events)
        assert any(e[0] == "retrieval_start" for e in events)
        assert any(e[0] == "llm_end" for e in events)

        report = await client.evaluate(
            kb.id,
            [
                EvalCase(
                    query="How many PTO days?",
                    expected_document_ids=[doc.id],
                    expected_filenames=["pto.txt"],
                )
            ],
            limit=3,
            min_score=0.0,
            evaluate_answers=True,
        )
        assert report.mean_recall_at_k == 1.0
        assert report.mean_mrr == 1.0
        assert report.mean_faithfulness == pytest.approx(0.95)
