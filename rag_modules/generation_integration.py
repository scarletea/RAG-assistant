"""
生成集成模块
"""

import logging
import os
import time
from typing import Any, List, Optional, Union

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from openai import OpenAI

from .langchain_llm import build_chat_openai
from .llm_api import completion_length_kwargs

logger = logging.getLogger(__name__)


def _safe_stream_chunk_text(chunk) -> Optional[str]:
    """
    兼容 OpenAI 及部分网关：流末尾可能出现 choices 为空的 chunk（用量、结束包等），
    直接访问 choices[0] 会 list index out of range。
    """
    try:
        choices = getattr(chunk, "choices", None)
        if not choices:
            return None
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            return None
        content = getattr(delta, "content", None)
        if content:
            return content
        return None
    except (IndexError, AttributeError, TypeError):
        return None


def _aimessage_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                else:
                    parts.append(str(block))
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content).strip()


class GenerationIntegrationModule:
    """生成集成模块 - 负责答案生成"""

    def __init__(
        self,
        model_name: str = "kimi-k2-0711-preview",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("请设置 OPENAI_API_KEY 环境变量")

        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.moonshot.cn/v1")

        self._use_legacy_openai = os.getenv(
            "GENERATION_USE_LEGACY_OPENAI", ""
        ).strip().lower() in ("1", "true", "yes")

        if self._use_legacy_openai:
            self.client = OpenAI(api_key=api_key, base_url=self.base_url)
            self._chat = None
            logger.info(
                "生成模块使用原生 OpenAI 客户端（GENERATION_USE_LEGACY_OPENAI）；模型: %s, API: %s",
                model_name,
                self.base_url,
            )
        else:
            self.client = None
            self._chat = build_chat_openai(
                model_name,
                temperature=temperature,
                max_output_tokens=max_tokens,
                api_key=api_key,
                base_url=self.base_url,
            )
            logger.info(
                "生成模块使用 LangChain ChatOpenAI；模型: %s, API: %s",
                model_name,
                self.base_url,
            )

    def _build_prompt(self, question: str, context: str) -> str:
        """构建统一的提示词（上下文仅供模型使用，勿在话术上暴露 RAG）。"""
        return f"""
        你是一位「膳食助手」：帮助用户做饮食与搭配决策，而不是只做随机推荐。

        以下是与用户问题相关的参考摘录（仅供你组织答案时使用）：
        {context}

        用户问题：{question}

        作答要求：
        - 用自然、直接的口吻回答，就像你作为膳食助手在讲解；**不要**在回答中出现「检索」「检索内容」「上下文」「知识库」「资料里」「从你给到的内容」等暴露信息来源的说法。
        - 若涉及多个菜品或一餐搭配，给出清晰结构（如主食/菜/汤）与简要理由。
        - 若问做法，步骤与材料须与参考摘录一致，勿编造参考摘录中未出现的食材。
        - 不提供精确营养成分数值，不做医学诊断或治疗建议。

        重要：参考摘录中出现的具体菜谱名、食材与搭配，须在事实层面严格遵循；表述上仍对用户自然陈述，勿引用「摘录」「材料」等词。

        回答：
        """

    @staticmethod
    def _documents_context(documents: List[Document]) -> str:
        context_parts: List[str] = []
        for doc in documents:
            content = doc.page_content.strip()
            if content:
                level = doc.metadata.get("retrieval_level", "")
                if level:
                    context_parts.append(f"[{level.upper()}] {content}")
                else:
                    context_parts.append(content)
        return "\n\n".join(context_parts)

    def generate_adaptive_answer(self, question: str, documents: List[Document]) -> str:
        """
        智能统一答案生成
        自动适应不同类型的查询，无需预先分类
        """
        context = self._documents_context(documents)
        prompt = self._build_prompt(question, context)

        try:
            if self._use_legacy_openai:
                assert self.client is not None
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    **completion_length_kwargs(self.max_tokens),
                )
                msg = response.choices[0].message
                text = (msg.content or "").strip() if msg else ""
                return text

            assert self._chat is not None
            out: Union[AIMessage, Any] = self._chat.invoke([HumanMessage(content=prompt)])
            return _aimessage_text(getattr(out, "content", out))

        except Exception as e:
            logger.error(f"LightRAG答案生成失败: {e}")
            return f"抱歉，生成回答时出现错误：{str(e)}"

    def generate_adaptive_answer_stream(self, question: str, documents: List[Document], max_retries: int = 3):
        """
        LightRAG风格的流式答案生成（带重试机制）
        """
        context = self._documents_context(documents)
        prompt = self._build_prompt(question, context)

        for attempt in range(max_retries):
            try:
                if self._use_legacy_openai:
                    assert self.client is not None
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.temperature,
                        **completion_length_kwargs(self.max_tokens),
                        stream=True,
                        timeout=60,
                    )
                    if attempt == 0:
                        print("开始流式生成回答...\n")
                    else:
                        print(f"第{attempt + 1}次尝试流式生成...\n")

                    for chunk in response:
                        content = _safe_stream_chunk_text(chunk)
                        if content:
                            yield content
                    return

                assert self._chat is not None
                if attempt == 0:
                    print("开始流式生成回答...\n")
                else:
                    print(f"第{attempt + 1}次尝试流式生成...\n")

                for chunk in self._chat.stream([HumanMessage(content=prompt)]):
                    if not isinstance(chunk, AIMessageChunk):
                        continue
                    c = chunk.content
                    if not c:
                        continue
                    if isinstance(c, str):
                        yield c
                    else:
                        piece = _aimessage_text(c)
                        if piece:
                            yield piece
                return

            except Exception as e:
                logger.warning(f"流式生成第{attempt + 1}次尝试失败: {e}")

                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"⚠️ 连接中断，{wait_time}秒后重试...")
                    time.sleep(wait_time)
                    continue

                logger.error("流式生成完全失败，尝试非流式后备方案")
                print("⚠️ 流式生成失败，切换到标准模式...")

                try:
                    fallback_response = self.generate_adaptive_answer(question, documents)
                    yield fallback_response
                    return
                except Exception as fallback_error:
                    logger.error(f"后备生成也失败: {fallback_error}")
                    error_msg = f"抱歉，生成回答时出现网络错误，请稍后重试。错误信息：{str(e)}"
                    yield error_msg
                    return
