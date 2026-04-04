"""
复杂问题轻量规划：是否启用 GraphRAG、是否需要先追问（由分类器结果驱动）。
"""

from typing import Any, Dict

from rag_modules.query_complexity_classifier import ComplexityClassification


class PlannerAgent:
    def plan(self, classification: ComplexityClassification) -> Dict[str, Any]:
        use_graph = classification.needs_graph_enhancement or classification.is_complex
        return {
            "use_graph": use_graph,
            "path": classification.path,
            "needs_clarification": classification.needs_clarification,
            "clarification_prompt": classification.clarification_prompt,
        }
