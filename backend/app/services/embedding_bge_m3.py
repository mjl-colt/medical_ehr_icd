"""BGE-M3 稠密向量；须与离线写入 medical_knowledge_chunks.embedding 的方式一致。"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from app.core.config import get_settings


class BGEM3Embedder:
    def __init__(self, model_name: str, *, use_fp16: bool = False, max_length: int = 512) -> None:
        from FlagEmbedding import BGEM3FlagModel

        self._model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        self._max_length = max_length

    def encode(self, texts: Sequence[str], batch_size: int = 12) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        raw = self._model.encode(
            list(texts),
            batch_size=batch_size,
            max_length=self._max_length,
        )
        dense = raw["dense_vecs"] if isinstance(raw, dict) and "dense_vecs" in raw else raw
        return np.asarray(dense, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder_singleton() -> BGEM3Embedder:
    s = get_settings()
    return BGEM3Embedder(
        model_name=(s.bge_m3_model_name or "BAAI/bge-m3").strip(),
        use_fp16=s.bge_m3_use_fp16,
        max_length=s.bge_m3_max_length,
    )