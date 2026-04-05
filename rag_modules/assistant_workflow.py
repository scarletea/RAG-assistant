"""
膳食助手主工作流：LangGraph 状态图 + 图外 MealDesign；对外统一入口（替代原 AgentOrchestrator 门面）。
"""

import copy
import logging
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from langchain_core.documents import Document

from rag_modules.agents.meal_design_agent import MealDesignAgent
from rag_modules.agents.planner_agent import PlannerAgent
from rag_modules.agents.retrieval_agent import RetrievalAgent
from rag_modules.graph_app import build_orchestrator_graph
from rag_modules.query_complexity_classifier import (
    ComplexityClassification,
    classify_query_complexity,
)
from rag_modules.memory.preference_extractor import extract_and_persist
from rag_modules.tools.recipe_tools import RecipeTools

logger = logging.getLogger(__name__)


class AssistantWorkflow:
    """持有编译后的 StateGraph，提供 run_turn / run_turn_stream 与观测接口。"""

    def __init__(self, rag_system: Any):
        self.rag = rag_system
        self.tools: RecipeTools = rag_system.recipe_tools
        self.planner = PlannerAgent()
        self.retrieval = RetrievalAgent()
        self.meal_design = MealDesignAgent(rag_system.generation_module)
        self._stats_lock = threading.Lock()
        self._stats: Dict[str, Any] = {
            "total_queries": 0,
            "by_stage": {"clarify": 0, "no_docs": 0, "answer": 0},
            "by_path": {"simple": 0, "complex": 0},
            "answer_with_graph": 0,
            "answer_hybrid_only": 0,
        }
        self._last_stream_meta: Dict[str, Any] = {}
        self._graph = build_orchestrator_graph(self)

    @staticmethod
    def _doc_preview(docs: List[Document], limit: int = 3) -> List[str]:
        names = []
        for d in docs[:limit]:
            m = d.metadata or {}
            names.append(str(m.get("recipe_name", "未知")))
        return names

    def _record_outcome(
        self,
        classification: ComplexityClassification,
        stage: str,
        use_graph: Optional[bool] = None,
    ) -> None:
        with self._stats_lock:
            self._stats["total_queries"] += 1
            bs = self._stats["by_stage"]
            bs[stage] = bs.get(stage, 0) + 1
            bp = self._stats["by_path"]
            p = classification.path
            bp[p] = bp.get(p, 0) + 1
            if stage == "answer" and use_graph is not None:
                if use_graph:
                    self._stats["answer_with_graph"] += 1
                else:
                    self._stats["answer_hybrid_only"] += 1

    def get_run_statistics(self) -> Dict[str, Any]:
        with self._stats_lock:
            return copy.deepcopy(self._stats)

    def get_last_stream_meta(self) -> Dict[str, Any]:
        return copy.copy(self._last_stream_meta)

    def explain_routing(self, query: str) -> str:
        c = classify_query_complexity(query)
        plan = self.planner.plan(c)
        lines = [
            "编排分流（与 Web /api/chat 同源）：",
            f"  path: {c.path}",
            f"  is_complex: {c.is_complex}",
            f"  needs_graph_enhancement: {c.needs_graph_enhancement}",
            f"  needs_clarification: {c.needs_clarification}",
            f"  plan.use_graph: {plan.get('use_graph')}",
        ]
        if c.clarification_prompt:
            lines.append(f"  clarification_prompt: {c.clarification_prompt}")
        return "\n".join(lines)

    def schedule_preference_learning(
        self, session_id: Optional[str], user_message: str
    ) -> None:
        """对话回合结束后异步从用户话里抽偏好，不阻塞请求。"""
        if not session_id or not (user_message or "").strip():
            return
        mem = self.rag.long_term_memory

        def _run() -> None:
            extract_and_persist(mem, session_id, user_message)

        threading.Thread(target=_run, daemon=True).start()

    def _compose_question(
        self, enhanced_query: str, session_id: Optional[str]
    ) -> str:
        hint = self.tools.user_preference_hint(session_id)
        if hint:
            return f"{hint}\n\n用户问题：{enhanced_query}"
        return enhanced_query

    def _invoke_graph(
        self, enhanced_query: str, session_id: Optional[str]
    ) -> Dict[str, Any]:
        return self._graph.invoke(
            {
                "enhanced_query": enhanced_query,
                "session_id": session_id,
            }
        )

    def run_until_retrieval(
        self,
        enhanced_query: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """离线评估：执行 LangGraph 至检索结束（含 clarify / no_docs），不调用 LLM 生成。"""
        return self._invoke_graph(enhanced_query, session_id)

    def run_turn(
        self,
        enhanced_query: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        state = self._invoke_graph(enhanced_query, session_id)
        c = state["classification"]
        meta_base: Dict[str, Any] = {
            "path": c.path,
            "is_complex": c.is_complex,
            "needs_graph_enhancement": c.needs_graph_enhancement,
        }
        stage = state["stage"]

        if stage == "clarify":
            self._record_outcome(c, "clarify")
            return state["early_reply"] or "", {**meta_base, "stage": "clarify"}

        if stage == "no_docs":
            self._record_outcome(c, "no_docs")
            return state["early_reply"] or "", {**meta_base, "stage": "no_docs"}

        docs = state.get("docs") or []
        use_graph = bool(state["use_graph"])
        question = state.get("final_question") or self._compose_question(
            enhanced_query, session_id
        )
        answer = self.meal_design.compose(question, docs)
        self._record_outcome(c, "answer", use_graph=use_graph)
        return answer, {
            **meta_base,
            "stage": "answer",
            "use_graph": use_graph,
            "num_docs": len(docs),
            "doc_preview": self._doc_preview(docs),
        }

    def run_turn_stream(
        self,
        enhanced_query: str,
        session_id: Optional[str] = None,
    ) -> Iterator[str]:
        self._last_stream_meta = {}
        state = self._invoke_graph(enhanced_query, session_id)
        c = state["classification"]
        meta_base = {
            "path": c.path,
            "is_complex": c.is_complex,
            "needs_graph_enhancement": c.needs_graph_enhancement,
        }
        stage = state["stage"]

        if stage == "clarify":
            self._last_stream_meta = {
                **meta_base,
                "stage": "clarify",
                "use_graph": None,
            }
            self._record_outcome(c, "clarify")
            yield state["early_reply"] or ""
            return

        if stage == "no_docs":
            use_graph = state.get("use_graph")
            self._last_stream_meta = {
                **meta_base,
                "stage": "no_docs",
                "use_graph": use_graph,
                "num_docs": 0,
                "doc_preview": [],
            }
            self._record_outcome(c, "no_docs")
            yield state["early_reply"] or ""
            return

        docs = state.get("docs") or []
        use_graph = bool(state["use_graph"])
        self._last_stream_meta = {
            **meta_base,
            "stage": "answer",
            "use_graph": use_graph,
            "num_docs": len(docs),
            "doc_preview": self._doc_preview(docs),
        }
        self._record_outcome(c, "answer", use_graph=use_graph)
        question = state.get("final_question") or self._compose_question(
            enhanced_query, session_id
        )
        yield from self.meal_design.compose_stream(question, docs)
