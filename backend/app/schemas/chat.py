from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from app.core.config import get_settings


class ChatStreamRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, description="会话 ID")
    ehr_text: str = Field(..., min_length=1, max_length=100000, description="EHR 自由文本")

    @model_validator(mode="after")
    def normalize_ehr(self) -> "ChatStreamRequest":
        t = self.ehr_text.strip()
        if not t:
            raise ValueError("ehr_text 不能为空或仅空白")
        max_c = get_settings().ehr_max_chars
        if len(t) > max_c:
            raise ValueError(f"ehr_text 超过上限 {max_c} 字，请分段或精简后重试")
        self.ehr_text = t
        return self
