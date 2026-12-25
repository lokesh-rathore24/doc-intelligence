"""FastAPI dependency providers for the shared DocIntelligence client and auth."""

from __future__ import annotations

import asyncio
import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, Request, status

from doc_intelligence import AsyncDocIntelligence, DocIntelligenceConfig


async def get_doc_intelligence(request: Request) -> AsyncDocIntelligence:
    """Return the app-scoped AsyncDocIntelligence instance, initializing lazily if needed."""
    client = getattr(request.app.state, "doc_intel", None)
    if client is not None:
        return client

    lock = getattr(request.app.state, "_doc_intel_init_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        request.app.state._doc_intel_init_lock = lock

    async with lock:
        client = getattr(request.app.state, "doc_intel", None)
        if client is None:
            client = AsyncDocIntelligence(DocIntelligenceConfig.from_env())
            await client.initialize()
            request.app.state.doc_intel = client
        return client


async def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """Verify API key when DOC_INTEL_API_KEY is configured."""
    expected = (os.getenv("DOC_INTEL_API_KEY") or "").strip()
    if not expected:
        return

    token = x_api_key.strip() if x_api_key else None
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not hmac.compare_digest(
        token.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
