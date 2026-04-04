"""
简单 / 复杂问题分流（规则为主，避免额外 LLM 调用与主链路改动）。
"""

from dataclasses import dataclass
from typing import Literal, Optional

Path = Literal["simple", "complex"]


@dataclass
class ComplexityClassification:
    is_complex: bool
    needs_graph_enhancement: bool
    needs_clarification: bool
    clarification_prompt: Optional[str]
    path: Path


def classify_query_complexity(query: str) -> ComplexityClassification:
    q = (query or "").strip()
    if not q:
        return ComplexityClassification(
            is_complex=False,
            needs_graph_enhancement=False,
            needs_clarification=True,
            clarification_prompt="你想了解哪类菜品或场景？例如：晚饭、快手菜、少辣、某种食材做法。",
            path="simple",
        )

    vague = len(q) < 6 and not any(
        x in q
        for x in (
            "菜",
            "饭",
            "汤",
            "面",
            "肉",
            "素",
            "辣",
            "甜",
            "酸",
            "鸡",
            "鱼",
            "蛋",
            "豆腐",
        )
    )
    if vague and any(x in q for x in ("吃", "推荐", "什么", "啥")):
        return ComplexityClassification(
            is_complex=False,
            needs_graph_enhancement=False,
            needs_clarification=True,
            clarification_prompt=(
                "可以补充一下人数、口味（清淡/辣）、时间和想用的食材吗？"
                "例如：「两个人，30 分钟，少油清淡的晚饭」。"
            ),
            path="simple",
        )

    complex_kw = (
        "安排",
        "搭配",
        "一顿",
        "一桌",
        "菜单",
        "两人",
        "三人",
        "几人",
        "人吃",
        "分钟",
        "小时",
        "为什么",
        "关系",
        "区别",
        "比较",
        "营养",
    )
    is_complex = any(k in q for k in complex_kw) or len(q) > 40

    graph_kw = (
        "为什么",
        "关系",
        "配什么",
        "搭配",
        "和什么",
        "联系",
        "区别",
        "比较",
    )
    needs_graph = any(k in q for k in graph_kw)

    path: Path = "complex" if is_complex else "simple"
    return ComplexityClassification(
        is_complex=is_complex,
        needs_graph_enhancement=needs_graph,
        needs_clarification=False,
        clarification_prompt=None,
        path=path,
    )
