"""
端到端 LLM 裁判：不依赖「答案是否含某关键词」（易被检索上下文带偏），而评
「是否回应问题、是否尊重检索边界、表述是否自洽」。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _invoke_text(gen: Any, prompt: str, max_tokens: int = 320) -> str:
    if getattr(gen, "_use_legacy_openai", False):
        assert gen.client is not None
        from rag_modules.generation_integration import completion_length_kwargs

        r = gen.client.chat.completions.create(
            model=gen.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            **completion_length_kwargs(max_tokens),
        )
        msg = r.choices[0].message
        return ((msg.content or "") if msg else "").strip()

    from langchain_core.messages import HumanMessage

    from rag_modules.generation_integration import _aimessage_text

    assert gen._chat is not None
    chat = gen._chat
    msg = HumanMessage(content=prompt)
    try:
        if hasattr(chat, "bind"):
            out = chat.bind(temperature=0).invoke([msg])
        else:
            out = chat.invoke([msg])
    except Exception:
        out = chat.invoke([msg])
    return _aimessage_text(getattr(out, "content", out))


def _parse_scores_json(text: str) -> Dict[str, int]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```\s*$", "", raw)
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not m:
        raise ValueError("judge response has no JSON object")
    data = json.loads(m.group())
    out: Dict[str, int] = {}
    for k in ("answers_question", "grounding_quality", "practical_coherence"):
        v = data.get(k)
        if v is None:
            raise ValueError(f"missing key {k}")
        iv = int(v)
        if iv < 1 or iv > 5:
            raise ValueError(f"{k} out of range")
        out[k] = iv
    return out


def judge_e2e_answer(
    gen: Any,
    *,
    question: str,
    answer: str,
    retrieved_recipe_names: List[str],
    judge_focus: Optional[str],
) -> Tuple[Optional[Dict[str, int]], Optional[str]]:
    """
    返回 (三分项 1-5 字典, 错误信息)。
    """
    titles = "、".join(retrieved_recipe_names) if retrieved_recipe_names else "（本次未返回菜谱名）"
    focus = (judge_focus or "").strip() or "无"

    prompt = f"""你是膳食助手回答质量的评测员。只根据下面材料打分，输出**仅一行合法 JSON**，不要其它文字或 markdown。

【用户问题】
{question}

【系统检索阶段得到的菜谱名列表（仅表示「检索认为相关」的边界，不是标准答案全文）】
{titles}

【待评测的模型回答】
{answer}

【命题人额外关注点（可能为空）】
{focus}

请按 1-5 整数打分（5 最好）：
- answers_question：是否直接针对用户问题作答（含对比、步骤、搭配等），避免答非所问或过度跑题。
- grounding_quality：是否在合理范围内围绕检索到的菜谱领域组织内容；若检索名为空却仍断言非常具体的未支撑菜名，应扣分；允许一般性烹饪常识。
- practical_coherence：建议/步骤是否前后一致、可读，无明显自相矛盾。

严格输出格式（键名一致）：
{{"answers_question":4,"grounding_quality":4,"practical_coherence":4}}
"""
    try:
        raw = _invoke_text(gen, prompt)
        scores = _parse_scores_json(raw)
        return scores, None
    except Exception as e:
        logger.warning("LLM judge 失败: %s", e)
        return None, str(e)


def overall_judge_score(scores: Dict[str, int]) -> float:
    return (
        scores["answers_question"]
        + scores["grounding_quality"]
        + scores["practical_coherence"]
    ) / 3.0
