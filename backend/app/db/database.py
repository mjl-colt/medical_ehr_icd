from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _sqlite_connect_args(url: str) -> dict:
    if url.startswith("sqlite"):
        return {"check_same_thread": False, "timeout": 30}
    return {}


def make_engine():
    settings = get_settings()
    url = settings.database_url
    if url.startswith("sqlite:///./"):
        rel = url.replace("sqlite:///./", "")
        base = Path(__file__).resolve().parents[2]
        path = (base / rel).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path.as_posix()}"
    # Windows 上默认连接池会长时间占用 .db 句柄，易导致「另一程序正在使用此文件」；SQLite 建议 NullPool
    pool_kw = {}
    if settings.database_url.startswith("sqlite") or url.startswith("sqlite"):
        pool_kw["poolclass"] = NullPool
    return create_engine(
        url,
        connect_args=_sqlite_connect_args(settings.database_url),
        **pool_kw,
    )


engine = make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
