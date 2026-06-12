"""
database.py
-----------
Async SQLAlchemy engine and session factory.

We use `asyncpg` as the underlying PostgreSQL driver, which gives us
true async I/O without threading.  The `DATABASE_URL` is read from the
environment (injected via docker-compose .env file).
"""

import os
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base

# ── Engine ────────────────────────────────────────────────────────────────────
# echo=True logs every SQL statement to stdout – handy during development.
# Set echo=False (or read from env) in production.
DATABASE_URL: str = os.environ["DATABASE_URL"]

engine = create_async_engine(
    DATABASE_URL,
    echo=True,          # set to False in production
    pool_pre_ping=True, # verify connections are alive before using them
)

# ── Session factory ───────────────────────────────────────────────────────────
# expire_on_commit=False keeps ORM objects usable after a commit, which is
# important when returning them from FastAPI endpoints.
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# ── Declarative base ──────────────────────────────────────────────────────────
# All SQLAlchemy models inherit from this Base so that
# Base.metadata.create_all() can discover and create their tables.
Base = declarative_base()


# ── FastAPI dependency ────────────────────────────────────────────────────────
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a database session and guarantee it is closed afterwards,
    even if an exception is raised inside the request handler.

    Usage in a route:
        async def my_endpoint(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
