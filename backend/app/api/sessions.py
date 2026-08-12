"""Session and message management API."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db import crud
from app.db.database import get_db
from app.db import models as orm_models
from app.schemas.message import MessageOut
from app.schemas.session import SessionCreate, SessionOut, SessionUpdate

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _utc_now() -> datetime:
    """Get current UTC datetime."""
    return datetime.now(timezone.utc)


@router.get("", response_model=List[SessionOut])
def list_sessions(db: Session = Depends(get_db)) -> List[orm_models.Session]:
    """List all sessions ordered by last update."""
    return crud.list_sessions(db)


@router.post("", response_model=SessionOut, status_code=201)
def create_session(body: SessionCreate, db: Session = Depends(get_db)) -> orm_models.Session:
    """Create a new chat session."""
    now = _utc_now()
    title = (body.title or "").strip() if body.title else f"New Session {now.strftime('%m-%d %H:%M')}"
    return crud.create_session(db, title)


@router.get("/{session_id}/messages", response_model=List[MessageOut])
def list_messages(session_id: str, db: Session = Depends(get_db)) -> List[orm_models.Message]:
    """List all messages in a session."""
    if not crud.get_session(db, session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return crud.list_messages(db, session_id)


@router.patch("/{session_id}", response_model=SessionOut)
def update_session(
    session_id: str, 
    body: SessionUpdate, 
    db: Session = Depends(get_db)
) -> orm_models.Session:
    """Update session title."""
    row = crud.update_session_title(db, session_id, body.title)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")
    return row


@router.delete("/{session_id}", status_code=204)
def delete_session(session_id: str, db: Session = Depends(get_db)) -> None:
    """Delete a session and all its messages."""
    if not crud.delete_session(db, session_id):
        raise HTTPException(status_code=404, detail="Session not found")
