from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI

from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger("openai_client")

_client: Optional[AsyncOpenAI] = None

# 连接/代理/TLS 等问题：降级为空输出，避免整条 ICD 流水线在 NER 首步即失败
_LLM_TRANSIENT_EXC: tuple[type[BaseException], ...] = (
    APIConnectionError,
    APITimeoutError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.ProxyError,
    httpx.RemoteProtocolError,
)


def _normalize_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return "https://api.deepseek.com"
    return u


def get_async_client() -> AsyncOpenAI:
    global _client
    s = get_settings()
    if _client is None:
        read_timeout = max(30.0, float(getattr(s, "llm_http_timeout_sec", 180.0)))
        timeout = httpx.Timeout(connect=15.0, read=read_timeout, write=120.0, pool=10.0)
        _client = AsyncOpenAI(
            api_key=s.llm_credential or "dummy",
            base_url=_normalize_base_url(s.llm_base_url),
            timeout=timeout,
        )
    return _client


def reset_client() -> None:
    """测试或热重载配置时清空客户端缓存。"""
    global _client
    _client = None


def _deepseek_extra_kwargs(*, thinking: bool | None = None) -> Dict[str, Any]:
    s = get_settings()
    enabled = s.llm_deepseek_thinking if thinking is None else bool(thinking)
    extra: Dict[str, Any] = {}
    if enabled:
        extra["reasoning_effort"] = s.llm_deepseek_reasoning_effort
        extra["extra_body"] = {"thinking": {"type": "enabled"}}
    return extra


async def chat_completion_text(
    messages: List[Dict[str, str]],
    *,
    stream: bool,
    temperature: float = 0.15,
    thinking: bool | None = None,
) -> str:
    """非流式：返回完整文本。流式：聚合 delta.content 后返回（用于 JSON 解析等）。"""
    client = get_async_client()
    s = get_settings()
    kwargs: Dict[str, Any] = {
        "model": s.llm_model,
        "messages": messages,
        "temperature": temperature,
        "stream": stream,
    }
    kwargs.update(_deepseek_extra_kwargs(thinking=thinking))

    try:
        if not stream:
            try:
                resp = await client.chat.completions.create(**kwargs)
            except TypeError:
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("extra_body", None)
                resp = await client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("extra_body", None)
                resp = await client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()

        # stream=True：聚合为完整字符串
        try:
            stream_resp = await client.chat.completions.create(**kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("extra_body", None)
            stream_resp = await client.chat.completions.create(**kwargs)
        except Exception:
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("extra_body", None)
            stream_resp = await client.chat.completions.create(**kwargs)

        # 勿拼接 reasoning/thinking：会与正文混在一起导致 JSON/Markdown 解析失败（NER 恒 0 条）
        parts: List[str] = []
        async for chunk in stream_resp:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                parts.append(delta.content)
        return "".join(parts).strip()
    except _LLM_TRANSIENT_EXC as e:
        logger.warning(
            "LLM 网络不可用（已降级为空响应），请检查 LLM_BASE_URL、HTTPS 代理与防火墙：%s",
            e,
        )
        reset_client()
        return ""


async def chat_completion_text_stream(
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.35,
) -> AsyncIterator[str]:
    """仅输出面向用户的正文 delta（流式片段，可为多字符）。"""
    client = get_async_client()
    s = get_settings()
    kwargs: Dict[str, Any] = {
        "model": s.llm_model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    kwargs.update(_deepseek_extra_kwargs())

    try:
        try:
            stream_resp = await client.chat.completions.create(**kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("extra_body", None)
            stream_resp = await client.chat.completions.create(**kwargs)
        except Exception:
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("extra_body", None)
            stream_resp = await client.chat.completions.create(**kwargs)

        async for chunk in stream_resp:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                yield delta.content
    except _LLM_TRANSIENT_EXC as e:
        logger.warning(
            "LLM 流式输出中断（网络不可用）：%s",
            e,
        )
        reset_client()
        yield (
            "无法连接模型服务，请检查网络、系统代理（HTTP_PROXY）或防火墙；"
            "修复前将仅使用规则检索等非 LLM 结果。"
        )
