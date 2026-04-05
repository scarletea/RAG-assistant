"""
LangChain ChatOpenAI 工厂：与 OpenAI 兼容网关统一配置，输出长度规则与 llm_api 一致。
"""

from __future__ import annotations

import os
from typing import Any, Optional

from langchain_openai import ChatOpenAI

from .llm_api import completion_length_kwargs


def build_chat_openai(
    model: str,
    *,
    temperature: float = 0.1,
    max_output_tokens: int = 2048,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
    max_retries: int = 0,
    extra_model_kwargs: Optional[dict[str, Any]] = None,
) -> ChatOpenAI:
    """
    构造 ChatOpenAI。max_output_tokens 通过 model_kwargs 传入，以支持 max_completion_tokens / max_tokens 切换。
    """
    key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("请设置 OPENAI_API_KEY 环境变量")

    url = base_url if base_url is not None else os.getenv(
        "OPENAI_BASE_URL", "https://api.moonshot.cn/v1"
    )

    tok_kw = completion_length_kwargs(max_output_tokens)
    model_kwargs: dict[str, Any] = dict(tok_kw)
    if extra_model_kwargs:
        model_kwargs.update(extra_model_kwargs)

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=key,
        base_url=url,
        timeout=timeout,
        max_retries=max_retries,
        model_kwargs=model_kwargs,
    )
