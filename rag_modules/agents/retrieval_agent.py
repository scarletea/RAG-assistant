"""
检索 Agent：默认 BM25+Milvus；复杂/需关系时追加 GraphRAG 证据。
"""

from typing import List

from langchain_core.documents import Document

from rag_modules.tools.recipe_tools import RecipeTools


class RetrievalAgent:
    def retrieve(
        self,
        tools: RecipeTools,
        query: str,
        top_k: int,
        use_graph: bool,
    ) -> List[Document]:
        docs = tools.retrieve_recipes(query, top_k=top_k)
        if not use_graph:
            return docs

        graph_docs = tools.retrieve_graphrag_evidence(query, top_k=top_k)
        if not graph_docs:
            return docs

        merged: List[Document] = []
        seen = set()

        def _key(d: Document):
            m = d.metadata or {}
            return m.get("chunk_id") or m.get("node_id") or hash(d.page_content)

        for d in docs + graph_docs:
            k = _key(d)
            if k not in seen:
                seen.add(k)
                merged.append(d)
        return merged[: max(top_k * 2, top_k)]
