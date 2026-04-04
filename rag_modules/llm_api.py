"""LLM 请求参数：兼容仅支持 max_completion_tokens 的 OpenAI 兼容网关。"""
import os
from typing import Any, Dict


def completion_length_kwargs(max_output_tokens: int) -> Dict[str, Any]:
    """
    新接口常用 max_completion_tokens；旧接口仍用 max_tokens。
    对接旧网关时设置环境变量 LLM_USE_MAX_TOKENS_LEGACY=1。
    """
    if os.getenv("LLM_USE_MAX_TOKENS_LEGACY", "").strip().lower() in ("1", "true", "yes"):
        return {"max_tokens": max_output_tokens}
    return {"max_completion_tokens": max_output_tokens}
