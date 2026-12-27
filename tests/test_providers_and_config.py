"""Multi-provider, Ollama config, and model-resolution tests."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import httpx
import pytest

from doc_intelligence import (
    AsyncDocIntelligence,
    BaseModelProvider,
    DocIntelligence,
    DocIntelligenceConfig,
    ProviderError,
    ProviderRegistry,
)
from doc_intelligence.providers import AnthropicProvider, GeminiProvider, OpenAIProvider
from tests.fakes import FakeAsyncOpenAI, build_fake_gemini_http_client


def test_provider_config_and_model_inference(monkeypatch):
    cfg = DocIntelligenceConfig(
        default_llm_provider="gemini",
        default_embedding_provider="gemini",
    )
    assert cfg.default_llm_model == "gemini-3.5-flash-lite"
    assert cfg.default_embedding_model == "gemini-embedding-001"

    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("DEFAULT_EMBEDDING_PROVIDER", "gemini")
    monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    env_cfg = DocIntelligenceConfig.from_env()
    assert env_cfg.resolve_gemini_api_key() == "g-key"
    assert env_cfg.default_llm_provider == "gemini"
    assert env_cfg.default_llm_model == "gemini-2.5-pro"
    assert env_cfg.default_embedding_provider == "gemini"
    assert env_cfg.default_embedding_model == "gemini-embedding-001"


@pytest.mark.asyncio
async def test_gemini_provider_full_rag_llm_chunking_and_cross_provider(
    tmp_path: Path,
):
    gemini_calls = []
    gemini_http = build_fake_gemini_http_client(gemini_calls)
    fake_openai = FakeAsyncOpenAI()

    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'multi_model.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="openai-test-key",
        gemini_api_key="gemini-test-key",
    )

    async with AsyncDocIntelligence(
        config, openai_client=fake_openai, gemini_http_client=gemini_http
    ) as client:
        kb_gemini = await client.create_knowledge_base(
            "Gemini Docs",
            embedding_provider="gemini",
            llm_provider="gemini",
            chunking_strategy="llm",
        )
        assert kb_gemini.embedding_provider == "gemini"
        assert kb_gemini.embedding_model == "gemini-embedding-001"
        assert kb_gemini.llm_provider == "gemini"
        assert kb_gemini.llm_model == "gemini-3.5-flash-lite"

        doc = await client.upload_text(
            kb_gemini.id,
            "Gemini embeddings and Gemini Flash support semantic chunking.",
            title="gemini_guide.txt",
        )
        assert doc.chunk_count == 2

        gemini_reply = await client.chat(
            kb_gemini.id, "How does Gemini handle chunking?", min_score=0.0
        )
        assert gemini_reply.message.content.startswith("Gemini response for:")
        assert gemini_reply.usage == {
            "prompt_tokens": 30,
            "completion_tokens": 11,
            "total_tokens": 41,
        }
        assert len(gemini_reply.sources) >= 1

        deltas = []
        final_chunk = None
        async for chunk in client.chat_stream(
            kb_gemini.id, "Stream Gemini reply", min_score=0.0
        ):
            if chunk.delta:
                deltas.append(chunk.delta)
            if chunk.done:
                final_chunk = chunk
        assert "".join(deltas) == "Gemini stream reply."
        assert final_chunk is not None
        assert final_chunk.usage == {
            "prompt_tokens": 14,
            "completion_tokens": 6,
            "total_tokens": 20,
        }

        openai_override = await client.chat(
            kb_gemini.id,
            "Answer with OpenAI instead",
            llm_provider="openai",
            min_score=0.0,
        )
        assert openai_override.message.content.startswith("Mocked answer for:")

        kb_openai = await client.create_knowledge_base(
            "OpenAI KB",
            embedding_provider="openai",
            llm_provider="openai",
        )
        await client.upload_text(
            kb_openai.id,
            "OpenAI text-embedding-3-small vectors stored locally.",
            title="openai_vec.txt",
        )
        gemini_agent = await client.create_agent(
            "Gemini Analyst",
            system_prompt="You are a Gemini analyst summarizing OpenAI-indexed docs.",
            knowledge_base_ids=[kb_openai.id, kb_gemini.id],
            llm_provider="gemini",
            llm_model="gemini-2.5-pro",
        )
        assert gemini_agent.llm_provider == "gemini"
        assert gemini_agent.llm_model == "gemini-2.5-pro"

        cross_reply = await client.chat_with_agent(
            gemini_agent.id,
            "Compare OpenAI vectors and Gemini chunking",
            min_score=0.0,
        )
        assert cross_reply.message.content.startswith("Gemini response for:")
        assert len(cross_reply.sources) >= 2
        last_gen = [c for c in gemini_calls if ":generateContent" in c["url"]][-1]
        assert (
            last_gen["body"]["systemInstruction"]["parts"][0]["text"]
            == "You are a Gemini analyst summarizing OpenAI-indexed docs."
        )
        assert "models/gemini-2.5-pro:generateContent" in last_gen["url"]


@pytest.mark.asyncio
async def test_custom_provider_registry_and_ollama_config(tmp_path: Path):
    class CustomEchoProvider(BaseModelProvider):
        provider_name = "custom_echo"
        default_llm_model = "echo-v1"
        default_embedding_model = "echo-emb-v1"

        async def embed(self, texts, model, *, dimensions=None):
            dim = dimensions or 8
            return [[1.0] * dim for _ in texts]

        async def chat_complete(
            self,
            *,
            model,
            messages,
            temperature=0.7,
            max_tokens=None,
            json_mode=False,
            response_schema=None,
        ):
            return f"echo({model}): {messages[-1]['content'][:40]}", {
                "prompt_tokens": 5,
                "completion_tokens": 5,
                "total_tokens": 10,
            }

        async def chat_stream(
            self, *, model, messages, temperature=0.7, max_tokens=None
        ):
            yield "echo-stream", {
                "prompt_tokens": 2,
                "completion_tokens": 2,
                "total_tokens": 4,
            }

    registry = ProviderRegistry(
        default_llm_provider="custom_echo", default_embedding_provider="custom_echo"
    )
    registry.register("custom_echo", CustomEchoProvider())

    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'custom_prov.db'}",
        storage_dir=None,
        default_llm_provider="custom_echo",
        default_embedding_provider="custom_echo",
    )
    async with AsyncDocIntelligence(cfg, provider_registry=registry) as client:
        kb = await client.create_knowledge_base("Custom Provider KB")
        assert kb.llm_provider == "custom_echo"
        assert kb.llm_model == "echo-v1"
        assert kb.embedding_model == "echo-emb-v1"
        await client.upload_text(kb.id, "Custom provider embeddings.", title="cp.txt")
        reply = await client.chat(kb.id, "Hello custom", min_score=0.0)
        assert reply.message.content.startswith("echo(echo-v1):")

    ollama_cfg = DocIntelligenceConfig.for_ollama(
        llm_model="qwen2.5", embedding_model="bge-m3"
    )
    assert ollama_cfg.openai_base_url == "http://localhost:11434/v1"
    assert ollama_cfg.openai_api_key == "ollama"
    assert ollama_cfg.default_llm_model == "qwen2.5"

    sig = inspect.signature(DocIntelligence.create_knowledge_base)
    assert "embedding_provider" in sig.parameters
    assert "chunk_size" in sig.parameters


@pytest.mark.asyncio
async def test_gemini_batch_limit_safety_block_and_anthropic_and_openai_reasoning(
    tmp_path: Path,
):
    embed_batches = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if ":batchEmbedContents" in str(request.url):
            reqs = body["requests"]
            embed_batches.append(len(reqs))
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1, 0.2]} for _ in reqs]},
            )
        if ":generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]
                },
            )
        return httpx.Response(404)

    gem = GeminiProvider(
        api_key="g-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)),
    )
    vecs = await gem.embed(
        [f"text-{i}" for i in range(150)], "gemini-embedding-001", dimensions=2
    )
    assert len(vecs) == 150
    assert embed_batches == [100, 50]
    with pytest.raises(ProviderError, match="SAFETY"):
        await gem.chat_complete(
            model="gemini-3.5-flash-lite",
            messages=[{"role": "user", "content": "x"}],
        )
    await gem.close()

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Claude "},
                    },
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "reply"},
                    },
                    {"type": "message_delta", "usage": {"output_tokens": 4}},
                ]
                payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
                return httpx.Response(200, content=payload.encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "Claude sync reply"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        return httpx.Response(404)

    ant_http = httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler))
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'ant.db'}",
        storage_dir=None,
        openai_api_key="ok",
        anthropic_api_key="ak",
    )
    async with AsyncDocIntelligence(
        cfg, openai_client=fake_openai, anthropic_http_client=ant_http
    ) as client:
        kb = await client.create_knowledge_base(
            "Anthropic KB", llm_provider="anthropic"
        )
        assert kb.llm_model == "claude-sonnet-4-20250514"
        await client.upload_text(
            kb.id, "Claude answers over OpenAI embeddings.", title="ant.txt"
        )
        r = await client.chat(kb.id, "Who answers?", min_score=0.0)
        assert r.message.content == "Claude sync reply"
        parts = []
        async for chunk in client.chat_stream(kb.id, "Stream?", min_score=0.0):
            if chunk.delta:
                parts.append(chunk.delta)
        assert "".join(parts) == "Claude reply"

    oai = OpenAIProvider(client=fake_openai)
    await oai.chat_complete(
        model="o3-mini",
        messages=[{"role": "user", "content": "Reason"}],
        temperature=0.2,
        max_tokens=256,
        json_mode=True,
    )
    last_kwargs = fake_openai.chat.completions.calls[-1]
    assert "temperature" not in last_kwargs
    assert last_kwargs["max_completion_tokens"] == 256
    assert last_kwargs["response_format"] == {"type": "json_object"}
