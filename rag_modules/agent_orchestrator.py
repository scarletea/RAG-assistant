"""
多 Agent 编排：分类 ->（可选追问）-> Planner -> Retrieval -> MealDesign。
Web /api/chat 与 CLI ask_question_with_routing 共用此链路。
"""

import copy
import logging
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from langchain_core.documents import Document

from rag_modules.agents.meal_design_agent import MealDesignAgent
from rag_modules.agents.planner_agent import PlannerAgent
from rag_modules.agents.retrieval_agent import RetrievalAgent
from rag_modules.query_complexity_classifier import (
    ComplexityClassification,
    classify_query_complexity,
)
from rag_modules.memory.preference_extractor import extract_and_persist
from rag_modules.tools.recipe_tools import RecipeTools

logger = logging.getLogger(__name__)


class AgentOrchestrator:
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

    def run(
        self,
        enhanced_query: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        classification = classify_query_complexity(enhanced_query)
        meta: Dict[str, Any] = {
            "path": classification.path,
            "is_complex": classification.is_complex,
            "needs_graph_enhancement": classification.needs_graph_enhancement,
        }

        if classification.needs_clarification and classification.clarification_prompt:
            self._record_outcome(classification, "clarify")
            return classification.clarification_prompt, {**meta, "stage": "clarify"}

        plan = self.planner.plan(classification)
        top_k = self.rag.config.top_k
        docs = self.retrieval.retrieve(
            self.tools,
            enhanced_query,
            top_k=top_k,
            use_graph=plan["use_graph"],
        )

        try:
            self.rag.long_term_memory.log_retrieval(
                session_id,
                enhanced_query,
                {
                    **meta,
                    "use_graph": plan["use_graph"],
                    "num_docs": len(docs),
                },
            )
        except Exception as e:
            logger.debug("log_retrieval skip: %s", e)

        if not docs:
            self._record_outcome(classification, "no_docs")
            return (
                "抱歉，没有找到与问题相关的菜谱信息，请换种说法或缩小范围试试。",
                {**meta, "stage": "no_docs"},
            )

        question = self._compose_question(enhanced_query, session_id)
        answer = self.meal_design.compose(question, docs)
        self._record_outcome(
            classification, "answer", use_graph=bool(plan["use_graph"])
        )
        return answer, {
            **meta,
            "stage": "answer",
            "use_graph": plan["use_graph"],
            "num_docs": len(docs),
            "doc_preview": self._doc_preview(docs),
        }

    def run_stream(
        self,
        enhanced_query: str,
        session_id: Optional[str] = None,
    ) -> Iterator[str]:
        self._last_stream_meta = {}
        classification = classify_query_complexity(enhanced_query)
        meta_base = {
            "path": classification.path,
            "is_complex": classification.is_complex,
            "needs_graph_enhancement": classification.needs_graph_enhancement,
        }

        if classification.needs_clarification and classification.clarification_prompt:
            self._last_stream_meta = {
                **meta_base,
                "stage": "clarify",
                "use_graph": None,
            }
            self._record_outcome(classification, "clarify")
            yield classification.clarification_prompt
            return

        plan = self.planner.plan(classification)
        top_k = self.rag.config.top_k
        docs = self.retrieval.retrieve(
            self.tools,
            enhanced_query,
            top_k=top_k,
            use_graph=plan["use_graph"],
        )

        try:
            self.rag.long_term_memory.log_retrieval(
                session_id,
                enhanced_query,
                {
                    **meta_base,
                    "use_graph": plan["use_graph"],
                    "num_docs": len(docs),
                },
            )
        except Exception as e:
            logger.debug("log_retrieval skip: %s", e)

        if not docs:
            self._last_stream_meta = {
                **meta_base,
                "stage": "no_docs",
                "use_graph": plan["use_graph"],
                "num_docs": 0,
                "doc_preview": [],
            }
            self._record_outcome(classification, "no_docs")
            yield "抱歉，没有找到与问题相关的菜谱信息，请换种说法或缩小范围试试。"
            return

        self._last_stream_meta = {
            **meta_base,
            "stage": "answer",
            "use_graph": plan["use_graph"],
            "num_docs": len(docs),
            "doc_preview": self._doc_preview(docs),
        }
        self._record_outcome(
            classification, "answer", use_graph=bool(plan["use_graph"])
        )
        question = self._compose_question(enhanced_query, session_id)
        yield from self.meal_design.compose_stream(question, docs)
