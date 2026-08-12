"""Main FastAPI application entry point."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, extract, health, sessions
from app.core.config import get_settings
from app.db import crud
from app.db.database import SessionLocal, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager: initialize database and default session."""
    init_db()
    db = SessionLocal()
    try:
        if not crud.list_sessions(db):
            crud.create_session(db, "Welcome Session")
    finally:
        db.close()
    yield


settings = get_settings()
origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]

app = FastAPI(
    title="Medical EHR ICD Pipeline API",
    version="1.0.0",
    description="Chinese EHR: NER+RR entity extraction → ICD-10 automatic coding",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    """API root endpoint with navigation links."""
    return {
        "service": "medical_ehr_icd",
        "health": "/api/health",
        "sessions": "/api/sessions",
        "docs": "/docs",
    }


app.include_router(health.router, prefix="/api")
app.include_router(extract.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
