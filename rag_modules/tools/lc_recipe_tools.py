"""
LangChain Tool 封装 RecipeTools，供后续 Agent / LangGraph 绑定；检索主路径仍可直接调 RecipeTools。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

from langchain_core.documents import Document
from langchain_core.tools import tool

if TYPE_CHECKING:
    from rag_modules.tools.recipe_tools import RecipeTools

logger = logging.getLogger(__name__)


def _format_docs_for_tool(docs: List[Document], max_chars: int = 12000) -> str:
    parts: List[str] = []
    for i, d in enumerate(docs):
        meta = d.metadata or {}
        name = meta.get("recipe_name") or ""
        header = f"[{i + 1}] {name}\n" if name else f"[{i + 1}]\n"
        parts.append(header + (d.page_content or "").strip())
    text = "\n\n---\n\n".join(parts)
    if len(text) > max_chars:
        return text[:max_chars] + "\n...(truncated)"
    return text


def make_recipe_langchain_tools(recipe_tools: "RecipeTools") -> list:
    """返回已绑定 recipe_tools 的 LangChain tool 列表（retrieve_recipes, retrieve_graphrag_evidence）。"""

    @tool
    def retrieve_recipes(query: str, top_k: int) -> str:
        """BM25 与 Milvus 向量混合检索菜谱文本块。query 为检索语句；top_k 为返回条数上限。"""
        try:
            docs = recipe_tools.retrieve_recipes(query, top_k=top_k)
            return _format_docs_for_tool(docs)
        except Exception as e:
            logger.exception("retrieve_recipes tool failed: %s", e)
            return f"检索失败: {e}"

    @tool
    def retrieve_graphrag_evidence(query: str, top_k: int) -> str:
        """GraphRAG 子图/关系证据检索，适合搭配、替料、步骤关联等问题。query 为检索语句；top_k 为条数上限。"""
        try:
            docs = recipe_tools.retrieve_graphrag_evidence(query, top_k=top_k)
            return _format_docs_for_tool(docs)
        except Exception as e:
            logger.exception("retrieve_graphrag_evidence tool failed: %s", e)
            return f"GraphRAG 检索失败: {e}"

    return [retrieve_recipes, retrieve_graphrag_evidence]
