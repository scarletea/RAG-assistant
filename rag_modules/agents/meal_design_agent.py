"""
膳食回答组织：底层仍使用现有生成模块。
"""

from typing import Iterator, List

from langchain_core.documents import Document

from rag_modules.generation_integration import GenerationIntegrationModule


class MealDesignAgent:
    def __init__(self, generation_module: GenerationIntegrationModule):
        self._gen = generation_module

    def compose(self, question: str, documents: List[Document]) -> str:
        return self._gen.generate_adaptive_answer(question, documents)

    def compose_stream(
        self, question: str, documents: List[Document]
    ) -> Iterator[str]:
        yield from self._gen.generate_adaptive_answer_stream(question, documents)
