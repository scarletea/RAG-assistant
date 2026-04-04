"""
膳食助手工具层：统一检索入口 + GraphRAG 增强 + 偏好读取。
"""

import logging
from typing import TYPE_CHECKING, List, Optional

from langchain_core.documents import Document

if TYPE_CHECKING:
    from rag_modules.hybrid_retrieval import HybridRetrievalModule
    from rag_modules.graph_rag_retrieval import GraphRAGRetrieval
    from rag_modules.memory.long_term_memory import LongTermMemory

logger = logging.getLogger(__name__)


class RecipeTools:
    """封装 hybrid / graph_rag / 长期记忆，供 RetrievalAgent 调用。"""

    def __init__(
        self,
        hybrid: "HybridRetrievalModule",
        graph_rag: "GraphRAGRetrieval",
        long_term_memory: "LongTermMemory",
    ):
        self.hybrid = hybrid
        self.graph_rag = graph_rag
        self.long_term_memory = long_term_memory

    def retrieve_recipes(self, query: str, top_k: int) -> List[Document]:
        return self.hybrid.bm25_milvus_hybrid_search(query, top_k=top_k)

    def retrieve_graphrag_evidence(self, query: str, top_k: int) -> List[Document]:
        try:
            docs = self.graph_rag.graph_rag_search(query, top_k=top_k)
            for d in docs:
                d.metadata = dict(d.metadata or {})
                d.metadata["retrieval_source"] = "graph_rag"
                d.metadata["search_method"] = "graph_rag"
            return docs
        except Exception as e:
            logger.error("GraphRAG 工具调用失败: %s", e)
            return []

    def user_preference_hint(self, session_id: Optional[str]) -> str:
        return self.long_term_memory.get_prefs_text(session_id)
