"""
从用户自然语言中规则抽取口味/场景/忌口等偏好，写入 LongTermMemory（轻量、可测）。
"""

import logging
import re
from typing import Dict

from rag_modules.memory.long_term_memory import LongTermMemory

logger = logging.getLogger(__name__)


def extract_preference_kv(user_message: str) -> Dict[str, str]:
    """返回若干 (人类可读 key -> 简短 value)，无命中则空 dict。"""
    text = (user_message or "").strip()
    if len(text) < 2:
        return {}

    out: Dict[str, str] = {}

    if re.search(r"清淡|少油|低脂|低油", text):
        out["口味倾向"] = "清淡少油"
    if re.search(r"下饭|开胃", text):
        out["场景倾向"] = "下饭"
    if re.search(r"少辣|微辣|不辣|免辣", text):
        out["辣度"] = "少辣或不辣"
    if re.search(r"重辣|很辣|特辣|多辣", text):
        out["辣度"] = "偏辣"
    if "素食" in text or "全素" in text or "素菜" in text:
        out["饮食类型"] = "素食"
    if re.search(r"不吃香菜|忌香菜|不要香菜", text):
        out["忌口"] = "不吃香菜"
    if re.search(r"不吃葱|忌葱|不要葱", text):
        cur = out.get("忌口", "")
        out["忌口"] = (cur + "；不吃葱").strip("；") if cur else "不吃葱"
    if re.search(r"一人食|一个人吃|单人", text):
        out["用餐人数"] = "一人食"
    if re.search(r"两人|两个人|二人", text):
        out["用餐人数"] = "两人"
    if re.search(r"晚饭|晚餐|夜宵", text):
        out["用餐时段"] = "晚餐/晚间"
    if re.search(r"午饭|午餐|中午", text):
        out["用餐时段"] = "午餐"
    if re.search(r"早饭|早餐|早上", text):
        out["用餐时段"] = "早餐"
    if re.search(r"快手|快一点|赶时间|十分钟|15分钟|二十分钟|半小时内|30分钟", text):
        out["时间预算"] = "快手/时间紧"

    return out


def extract_and_persist(
    memory: LongTermMemory, session_id: str, user_message: str
) -> None:
    if not session_id:
        return
    try:
        kv = extract_preference_kv(user_message)
        if not kv:
            return
        for key, value in kv.items():
            memory.set_pref(session_id, key, value)
        logger.info("已异步写入偏好 session=%s keys=%s", session_id, list(kv.keys()))
    except Exception as e:
        logger.warning("偏好抽取/写入失败: %s", e)
