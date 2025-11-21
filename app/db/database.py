"""Database engine and session factory setup for async SQLAlchemy operations."""

import os

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.db.models import Base

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./rag_pipeline.db")

engine = create_async_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
    poolclass=StaticPool if "sqlite" in DATABASE_URL else None,
    echo=False,
)

async_sessionmaker = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


async def init_db():
    """Initialize the database by creating all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


class Database:
    """Interface for the database."""

    def __init__(self):
        """Initialize the database."""
        self.engine = engine
        self.async_sessionmaker = async_sessionmaker

    async def get_session(self) -> AsyncSession:
        """Get a new database session."""
        return async_sessionmaker()

    async def init_database(self):
        """Initialize database tables."""
        await init_db()
