"""PostgreSQL 连接（医学知识 pgvector 库）。"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg


@contextmanager
def connect_pg(db_url: str) -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(db_url)
    try:
        yield conn
    finally:
        conn.close()