"""
SQLite 长期记忆：偏好、检索日志（最小依赖）。
"""

import json
import logging
import os
import sqlite3
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class LongTermMemory:
    def __init__(self, db_path: str):
        directory = os.path.dirname(os.path.abspath(db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_prefs (
                    session_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (session_id, key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    query TEXT,
                    meta_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def get_prefs_text(self, session_id: Optional[str]) -> str:
        if not session_id:
            return ""
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT key, value FROM user_prefs WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
        except Exception as e:
            logger.warning("读取长期偏好失败: %s", e)
            return ""
        if not rows:
            return ""
        lines = [f"- {k}: {v}" for k, v in rows]
        return (
            "【用户长期偏好（仅基于已存储项，勿编造未出现的信息）】\n"
            + "\n".join(lines)
        )

    def set_pref(self, session_id: str, key: str, value: str) -> None:
        if not session_id or not key:
            return
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO user_prefs (session_id, key, value, updated_at)
                    VALUES (?, ?, ?, datetime('now'))
                    ON CONFLICT(session_id, key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (session_id, key, value),
                )
                conn.commit()
        except Exception as e:
            logger.warning("写入长期偏好失败: %s", e)

    def log_retrieval(
        self, session_id: Optional[str], query: str, meta: Dict[str, Any]
    ) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO retrieval_log (session_id, query, meta_json) VALUES (?, ?, ?)",
                    (session_id or "", query, json.dumps(meta, ensure_ascii=False)),
                )
                conn.commit()
        except Exception as e:
            logger.warning("检索日志写入失败: %s", e)
