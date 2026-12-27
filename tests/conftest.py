"""Pytest configuration isolating test runs from .env and providing shared fixtures."""

from __future__ import annotations

import os

os.environ.setdefault("DOC_INTEL_DISABLE_DOTENV", "1")

from pathlib import Path

import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_doc_intelligence
from app.api.routes import router
from doc_intelligence import AsyncDocIntelligence, DocIntelligenceConfig
from tests.fakes import FakeAsyncOpenAI


@pytest_asyncio.fixture
async def sdk_client(tmp_path: Path):
    """Provide an initialized AsyncDocIntelligence client backed by FakeAsyncOpenAI."""
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
        default_chunk_size=120,
        default_chunk_overlap=20,
        default_min_chunk_size=20,
    )
    async with AsyncDocIntelligence(config, openai_client=fake_openai) as client:
        yield client, fake_openai


@pytest_asyncio.fixture
async def api_client(tmp_path: Path):
    """Provide an httpx AsyncClient wired to the FastAPI router with FakeAsyncOpenAI."""
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api_test.db'}",
        storage_dir=str(tmp_path / "api_uploads"),
        openai_api_key="test-key",
        default_chunk_size=300,
        default_chunk_overlap=40,
        default_min_chunk_size=20,
    )
    doc_intel = AsyncDocIntelligence(config, openai_client=fake_openai)
    await doc_intel.initialize()

    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")
    test_app.dependency_overrides[get_doc_intelligence] = lambda: doc_intel

    try:
        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            yield http, doc_intel, fake_openai
    finally:
        await doc_intel.close()
