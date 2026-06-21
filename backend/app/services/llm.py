from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from app.core.config import get_settings


def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.embedding_key_effective or "dummy",
        base_url=s.embedding_url_effective or None,
        check_embedding_ctx_length=False,
    )
