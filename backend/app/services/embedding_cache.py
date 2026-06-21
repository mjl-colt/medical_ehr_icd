from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import TYPE_CHECKING, List, Sequence

if TYPE_CHECKING:
    from langchain_openai import OpenAIEmbeddings

_lock = asyncio.Lock()
_docs_cache: "OrderedDict[tuple[str, ...], List[List[float]]]" = OrderedDict()
_MAX_ENTRIES = 256


async def aembed_documents_cached(embedder: "OpenAIEmbeddings", texts: Sequence[str]) -> List[List[float]]:
    """
    构建 Chroma / 索引脚本时使用：对相同文本批次的嵌入结果做进程内 LRU 缓存，减轻限流与费用。
    运行期主路径（关键词 ICD 检索）可不调用。
    """
    if not texts:
        return []
    key = tuple(t[:8000] for t in texts)
    async with _lock:
        hit = _docs_cache.get(key)
        if hit is not None:
            _docs_cache.move_to_end(key)
            return hit
    vecs = await asyncio.to_thread(embedder.embed_documents, list(texts))
    async with _lock:
        while len(_docs_cache) >= _MAX_ENTRIES:
            _docs_cache.popitem(last=False)
        _docs_cache[key] = vecs
    return vecs
