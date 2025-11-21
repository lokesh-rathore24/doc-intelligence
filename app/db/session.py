"""Context-based per-request database session management for async operations."""

from contextvars import ContextVar, Token
from functools import wraps
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import async_sessionmaker

# Context variable to store session per request
_session_context: ContextVar[Optional[Token]] = ContextVar(
    "_session_context", default=None
)
_session_id_context: ContextVar[Optional[str]] = ContextVar(
    "_session_id_context", default=None
)

# Global session accessor
_session: ContextVar[Optional[AsyncSession]] = ContextVar("_session", default=None)


def set_session_context(session_id: str) -> Token:
    """Set session context for current request."""
    session = async_sessionmaker()
    token = _session.set(session)
    _session_id_context.set(session_id)
    return token


def reset_session_context(context: Token) -> None:
    """Reset session context after request."""
    _session.reset(context)
    _session_id_context.set(None)


def get_session() -> AsyncSession:
    """Get current session from context."""
    session = _session.get()
    if session is None:
        raise RuntimeError(
            "Session not found in context. Make sure SQLAlchemyMiddleware is installed."
        )
    return session


# Export session as a module-level property-like accessor
class SessionProxy:
    """Proxy to access session from context."""

    def __getattr__(self, name):
        """Delegate attribute access to the session from context."""
        return getattr(get_session(), name)

    def __call__(self, *args, **kwargs):
        """Allow session to be called as a function to get the actual session."""
        return get_session()


# Create singleton instance
session = SessionProxy()


class Transactional:
    """Decorator to handle database transactions automatically."""

    def __call__(self, func):
        @wraps(func)
        async def _transactional(*args, **kwargs):
            try:
                result = await func(*args, **kwargs)
                await session.commit()
                return result
            except Exception as e:
                await session.rollback()
                raise e
            finally:
                await session.close()

        return _transactional


# Create an instance to use as decorator
transactional = Transactional()
