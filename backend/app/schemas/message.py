from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class MessageOut(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    ehr_text: Optional[str] = None
    final_codes_json: Optional[str] = None
    trace_json: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}
