"""Database configuration and session management."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import get_settings


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""
    pass


def _get_sqlite_connect_args(url: str) -> dict:
    """Get SQLite connection arguments."""
    if url.startswith("sqlite"):
        return {"check_same_thread": False, "timeout": 30}
    return {}


def _resolve_sqlite_path(url: str) -> str:
    """Resolve relative SQLite path to absolute path."""
    if url.startswith("sqlite:///./"):
        rel_path = url.replace("sqlite:///./", "")
        base_dir = Path(__file__).resolve().parents[2]
        abs_path = (base_dir / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return url


def make_engine():
    """Create database engine with appropriate configuration."""
    settings = get_settings()
    url = _resolve_sqlite_path(settings.database_url)
    
    pool_kwargs = {}
    if settings.database_url.startswith("sqlite") or url.startswith("sqlite"):
        # Use NullPool for SQLite to avoid file locking issues on Windows
        pool_kwargs["poolclass"] = NullPool
    
    return create_engine(
        url,
        connect_args=_get_sqlite_connect_args(settings.database_url),
        **pool_kwargs,
    )


engine = make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Initialize database tables."""
    from app.db import models
    Base.metadata.create_all(bind=engine)


def get_db():
    """Database session dependency for FastAPI."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
