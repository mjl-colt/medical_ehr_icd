from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError


def test_ehr_whitespace_422():
    from app.main import app

    c = TestClient(app)
    r = c.post("/api/chat/stream", json={"session_id": "a", "ehr_text": "  \n\t  "})
    assert r.status_code == 422


def test_ehr_hard_len_422():
    from app.main import app

    c = TestClient(app)
    r = c.post("/api/chat/stream", json={"session_id": "a", "ehr_text": "x" * 100_001})
    assert r.status_code == 422


def test_ehr_soft_limit_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EHR_MAX_CHARS", "80")
    import app.core.config as cfg

    cfg.get_settings.cache_clear()
    from app.schemas.chat import ChatStreamRequest

    with pytest.raises(ValidationError):
        ChatStreamRequest(session_id="s", ehr_text="n" * 200)


def test_mock_sse_stream_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_MOCK_SSE", "true")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    import app.core.config as cfg

    cfg.get_settings.cache_clear()
    import app.main as main

    importlib.reload(main)
    c = TestClient(main.app)
    raw = b""
    with c.stream(
        "POST",
        "/api/chat/stream",
        json={"session_id": "demo", "ehr_text": "头晕一天"},
        headers={"Accept": "text/event-stream"},
    ) as r:
        assert r.status_code == 200
        for chunk in r.iter_bytes():
            raw += chunk
    assert b"event:" in raw or b"final" in raw
    assert b"final" in raw


def test_expert_rank_empty_candidates():
    import asyncio

    from app.services import pipeline_llm

    out = asyncio.run(pipeline_llm.expert_rank("x", []))
    assert out == []
