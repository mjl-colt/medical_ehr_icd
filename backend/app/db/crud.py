from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import models


def _now() -> datetime:
    return datetime.now(timezone.utc)


def list_sessions(db: Session) -> List[models.Session]:
    return list(db.scalars(select(models.Session).order_by(models.Session.updated_at.desc())))


def get_session(db: Session, session_id: str) -> Optional[models.Session]:
    return db.get(models.Session, session_id)


def create_session(db: Session, title: str) -> models.Session:
    sid = str(uuid.uuid4())
    now = _now()
    row = models.Session(id=sid, title=title, created_at=now, updated_at=now)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def update_session_title(db: Session, session_id: str, title: str) -> Optional[models.Session]:
    row = get_session(db, session_id)
    if not row:
        return None
    row.title = title.strip()
    row.updated_at = _now()
    db.commit()
    db.refresh(row)
    return row


def delete_session(db: Session, session_id: str) -> bool:
    row = get_session(db, session_id)
    if not row:
        return False
    db.delete(row)
    db.commit()
    return True


def list_messages(db: Session, session_id: str) -> List[models.Message]:
    return list(
        db.scalars(
            select(models.Message)
            .where(models.Message.session_id == session_id)
            .order_by(models.Message.created_at.asc()),
        ),
    )


def create_message(
    db: Session,
    *,
    session_id: str,
    role: str,
    content: str,
    ehr_text: str | None = None,
    final_codes_json: str | None = None,
    trace_json: str | None = None,
) -> models.Message:
    mid = str(uuid.uuid4())
    msg = models.Message(
        id=mid,
        session_id=session_id,
        role=role,
        content=content,
        ehr_text=ehr_text,
        final_codes_json=final_codes_json,
        trace_json=trace_json,
    )
    db.add(msg)
    sess = get_session(db, session_id)
    if sess:
        sess.updated_at = _now()
    db.commit()
    db.refresh(msg)
    return msg


def update_message_trace(
    db: Session,
    message_id: str,
    *,
    trace: Any,
    final_codes: Any,
    content: str | None = None,
) -> Optional[models.Message]:
    row = db.get(models.Message, message_id)
    if not row:
        return None
    row.trace_json = json.dumps(trace, ensure_ascii=False)
    row.final_codes_json = json.dumps(final_codes, ensure_ascii=False)
    if content is not None:
        row.content = content
    db.commit()
    db.refresh(row)
    return row
