"""
This module provides the SQLAlchemy middleware for the application.
- It is used to create a new session for each request.
- The session is used to execute the database operations.
- The session is closed after the request is processed.
- The session is reset after the request is processed.
"""
from uuid import uuid4

from starlette.types import ASGIApp, Receive, Scope, Send

from app.db.session import reset_session_context, session, set_session_context


class SQLAlchemyMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        session_id = str(uuid4())
        context = set_session_context(session_id=session_id)

        try:
            await self.app(scope, receive, send)
        except Exception as e:
            raise e
        finally:
            await session.close()
            reset_session_context(context=context)
