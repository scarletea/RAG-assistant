"""
膳食助手主链路 LangGraph：分类 -> 追问或规划 -> 检索 -> 日志 -> 无文档或进入生成前状态。
生成仍在 AssistantWorkflow 中调用 MealDesignAgent（流式方案 A）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from rag_modules.query_complexity_classifier import (
    ComplexityClassification,
    classify_query_complexity,
)

logger = logging.getLogger(__name__)


class OrchestratorState(TypedDict, total=False):
    enhanced_query: str
    session_id: Optional[str]
    classification: ComplexityClassification
    use_graph: bool
    docs: List[Document]
    stage: Literal["clarify", "no_docs", "answer"]
    early_reply: Optional[str]
    final_question: Optional[str]


def build_orchestrator_graph(orchestrator: Any):
    """闭包绑定 AssistantWorkflow 实例（入参名保留为 orchestrator 以减小图内 diff），返回已 compile 的 StateGraph。"""

    def node_classify(state: OrchestratorState) -> Dict[str, Any]:
        c = classify_query_complexity(state["enhanced_query"])
        return {"classification": c}

    def route_after_classify(state: OrchestratorState) -> Literal["clarify", "plan"]:
        c = state["classification"]
        if c.needs_clarification and c.clarification_prompt:
            return "clarify"
        return "plan"

    def node_clarify(state: OrchestratorState) -> Dict[str, Any]:
        c = state["classification"]
        return {
            "stage": "clarify",
            "early_reply": c.clarification_prompt,
        }

    def node_plan(state: OrchestratorState) -> Dict[str, Any]:
        c = state["classification"]
        plan = orchestrator.planner.plan(c)
        return {"use_graph": plan["use_graph"]}

    def node_retrieve(state: OrchestratorState) -> Dict[str, Any]:
        top_k = orchestrator.rag.config.top_k
        docs = orchestrator.retrieval.retrieve(
            orchestrator.tools,
            state["enhanced_query"],
            top_k=top_k,
            use_graph=state["use_graph"],
        )
        return {"docs": docs}

    def node_log_retrieval(state: OrchestratorState) -> Dict[str, Any]:
        c = state["classification"]
        docs = state.get("docs") or []
        meta = {
            "path": c.path,
            "is_complex": c.is_complex,
            "needs_graph_enhancement": c.needs_graph_enhancement,
            "use_graph": state["use_graph"],
            "num_docs": len(docs),
        }
        try:
            orchestrator.rag.long_term_memory.log_retrieval(
                state.get("session_id"),
                state["enhanced_query"],
                meta,
            )
        except Exception as e:
            logger.debug("log_retrieval skip: %s", e)
        return {}

    def route_after_retrieve(state: OrchestratorState) -> Literal["no_docs", "prepare"]:
        docs = state.get("docs") or []
        if not docs:
            return "no_docs"
        return "prepare"

    def node_no_docs(state: OrchestratorState) -> Dict[str, Any]:
        return {
            "stage": "no_docs",
            "early_reply": (
                "抱歉，没有找到与问题相关的菜谱信息，请换种说法或缩小范围试试。"
            ),
        }

    def node_prepare_answer(state: OrchestratorState) -> Dict[str, Any]:
        q = orchestrator._compose_question(
            state["enhanced_query"], state.get("session_id")
        )
        return {"stage": "answer", "final_question": q}

    g = StateGraph(OrchestratorState)
    g.add_node("classify", node_classify)
    g.add_node("clarify", node_clarify)
    g.add_node("plan", node_plan)
    g.add_node("retrieve", node_retrieve)
    g.add_node("log_retrieval", node_log_retrieval)
    g.add_node("no_docs", node_no_docs)
    g.add_node("prepare", node_prepare_answer)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route_after_classify,
        {"clarify": "clarify", "plan": "plan"},
    )
    g.add_edge("clarify", END)
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "log_retrieval")
    g.add_conditional_edges(
        "log_retrieval",
        route_after_retrieve,
        {"no_docs": "no_docs", "prepare": "prepare"},
    )
    g.add_edge("no_docs", END)
    g.add_edge("prepare", END)

    return g.compile()
