"""FastAPI dependency providers for the shared DocIntelligence client."""

from __future__ import annotations

from fastapi import Request

from doc_intelligence import AsyncDocIntelligence, DocIntelligenceConfig


async def get_doc_intelligence(request: Request) -> AsyncDocIntelligence:
    """Return the app-scoped AsyncDocIntelligence instance, initializing lazily if needed."""
    client = getattr(request.app.state, "doc_intel", None)
    if client is None:
        client = AsyncDocIntelligence(DocIntelligenceConfig.from_env())
        await client.initialize()
        request.app.state.doc_intel = client
    return client
