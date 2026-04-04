"""
混合检索模块
BM25（chunk 级）+ Milvus 向量召回，轮询合并去重；向量命中可用 Neo4j 邻居增强正文。
"""

import logging
from typing import List, Any, Set

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class HybridRetrievalModule:
    """BM25 + 向量混合检索（单一实现路径）。"""

    def __init__(self, config, milvus_module, data_module, llm_client):
        self.config = config
        self.milvus_module = milvus_module
        self.data_module = data_module
        self.llm_client = llm_client
        self.driver = None
        self.bm25_retriever = None

    def initialize(self, chunks: List[Document]):
        logger.info("初始化混合检索模块...")
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password),
        )
        if chunks:
            self.bm25_retriever = BM25Retriever.from_documents(chunks)
            logger.info("BM25检索器初始化完成，文档数量: %s", len(chunks))

    def vector_search_enhanced(self, query: str, top_k: int = 5) -> List[Document]:
        try:
            vector_docs = self.milvus_module.similarity_search(query, k=top_k * 2)
            enhanced_docs = []
            for result in vector_docs:
                content = result.get("text", "")
                metadata = result.get("metadata", {})
                node_id = metadata.get("node_id")

                if node_id:
                    neighbors = self._get_node_neighbors(node_id)
                    if neighbors:
                        content += f"\n相关信息: {', '.join(neighbors[:3])}"

                recipe_name = metadata.get("recipe_name", "未知菜品")
                vector_score = result.get("score", 0.0)
                logger.debug("向量检索得分: %s = %s", recipe_name, vector_score)

                enhanced_docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            **metadata,
                            "recipe_name": recipe_name,
                            "score": vector_score,
                            "search_type": "vector_enhanced",
                        },
                    )
                )

            return enhanced_docs[:top_k]

        except Exception as e:
            logger.error("增强向量检索失败: %s", e)
            return []

    def _get_node_neighbors(self, node_id: str, max_neighbors: int = 3) -> List[str]:
        try:
            with self.driver.session() as session:
                query = """
                MATCH (n {nodeId: $node_id})-[r]-(neighbor)
                RETURN neighbor.name as name
                LIMIT $limit
                """
                result = session.run(
                    query, {"node_id": node_id, "limit": max_neighbors}
                )
                return [record["name"] for record in result if record["name"]]
        except Exception as e:
            logger.error("获取邻居节点失败: %s", e)
            return []

    def _doc_dedup_key(self, doc: Document) -> Any:
        meta = doc.metadata or {}
        if meta.get("chunk_id"):
            return meta["chunk_id"]
        nid = meta.get("node_id")
        if nid:
            return f"node:{nid}:{hash(doc.page_content)}"
        return hash(doc.page_content)

    def bm25_milvus_hybrid_search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        BM25 + Milvus 各取 top_k，轮询合并去重，最多返回约 2*top_k 条。
        """
        bm25_docs: List[Document] = []
        if self.bm25_retriever and query.strip():
            try:
                self.bm25_retriever.k = top_k
                if hasattr(self.bm25_retriever, "invoke"):
                    bm25_docs = list(self.bm25_retriever.invoke(query))
                else:
                    bm25_docs = list(
                        self.bm25_retriever.get_relevant_documents(query)
                    )
                for d in bm25_docs:
                    d.metadata = dict(d.metadata or {})
                    d.metadata["search_method"] = "bm25"
                    d.metadata["retrieval_source"] = "bm25"
                    d.metadata.setdefault(
                        "final_score",
                        float(d.metadata.get("relevance_score", 1.0)),
                    )
            except Exception as e:
                logger.error("BM25 检索失败: %s", e)
                bm25_docs = []

        vector_docs: List[Document] = []
        try:
            vector_docs = self.vector_search_enhanced(query, top_k)
            for d in vector_docs:
                d.metadata = dict(d.metadata or {})
                d.metadata["search_method"] = "milvus"
                d.metadata["retrieval_source"] = "milvus"
                vs = d.metadata.get("score", 0.0)
                sim = max(0.0, 1.0 - vs) if vs <= 1.0 else 0.0
                d.metadata["final_score"] = sim
        except Exception as e:
            logger.error("Milvus 向量检索失败: %s", e)

        merged: List[Document] = []
        seen: Set[Any] = set()
        max_len = max(len(bm25_docs), len(vector_docs), 1)
        for i in range(max_len):
            for bucket in (bm25_docs, vector_docs):
                if i < len(bucket):
                    doc = bucket[i]
                    key = self._doc_dedup_key(doc)
                    if key not in seen:
                        seen.add(key)
                        merged.append(doc)
        cap = max(top_k * 2, top_k)
        out = merged[:cap]
        logger.info(
            "BM25+Milvus 混合完成: bm25=%s, vector=%s, merged=%s",
            len(bm25_docs),
            len(vector_docs),
            len(out),
        )
        return out

    def close(self):
        if self.driver:
            self.driver.close()
            logger.info("Neo4j连接已关闭")
