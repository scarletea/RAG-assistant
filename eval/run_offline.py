"""
离线评估：retrieve_only（recall@K）与 full（must_contain 约束满足）。

方式一 — 复用已在跑的 Flask（推荐 Docker，不重复加载模型/知识库）：

  1. 在 .env 设置 EVAL_API_SECRET=任意长随机串，重启 backend
  2. docker compose exec backend python -m eval.run_offline --use-running-server --mode retrieve_only
  3. 或项目根目录 eval.bat（默认走此方式）

方式二 — 独立进程全量初始化（本地调试或无后端时）：

  python -m eval.run_offline --standalone --mode retrieve_only --dataset eval/data/gold_v1.jsonl

结果目录默认 eval_runs/<时间戳>/（宿主机 ./eval_runs/）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("eval.run_offline")


def _run_via_http(
    base_url: str,
    secret: str,
    mode: str,
    dataset: str,
    limit: int,
    output_dir: str,
    timeout: int,
) -> int:
    import requests

    url = f"{base_url.rstrip('/')}/api/internal/offline-eval"
    payload: Dict[str, Any] = {
        "mode": mode,
        "dataset": dataset,
        "limit": limit,
    }
    if output_dir:
        payload["output_dir"] = output_dir

    e2e_j = os.environ.get("EVAL_FULL_LLM_JUDGE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    payload["e2e_llm_judge"] = e2e_j

    try:
        r = requests.post(
            url,
            headers={"X-Eval-Secret": secret, "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as e:
        logger.error("请求失败: %s", e)
        return 1

    try:
        body = r.json()
    except Exception:
        logger.error("非 JSON 响应 (%s): %s", r.status_code, r.text[:500])
        return 1

    if r.status_code != 200:
        logger.error("API 错误 %s: %s", r.status_code, body)
        return 1

    summary = body.get("summary") or body
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    exit_code = int(body.get("exit_code", 0))
    return exit_code


def _run_standalone(
    dataset_path: Path,
    mode: str,
    limit: int,
    output_dir: str,
) -> int:
    from config import DEFAULT_CONFIG
    from eval.engine import ensure_output_dir, load_jsonl, run_offline_evaluation
    from main import AdvancedGraphRAGSystem

    rows = load_jsonl(dataset_path)
    if limit > 0:
        rows = rows[:limit]

    logger.info("初始化系统（Neo4j / Milvus / 嵌入）…")
    rag = AdvancedGraphRAGSystem(DEFAULT_CONFIG)
    rag.initialize_system()
    rag.build_knowledge_base()
    wf = rag.assistant_workflow
    top_k = rag.config.top_k

    out = ensure_output_dir(_ROOT, output_dir or None)
    try:
        _ds_rel = dataset_path.relative_to(_ROOT)
    except ValueError:
        _ds_rel = dataset_path

    e2e_judge = os.environ.get("EVAL_FULL_LLM_JUDGE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    try:
        summary, code = run_offline_evaluation(
            wf,
            top_k,
            dataset_path=dataset_path,
            project_root=_ROOT,
            mode=mode,
            rows=rows,
            output_dir=out,
            dataset_display=str(_ds_rel),
            e2e_llm_judge_enabled=e2e_judge,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return code
    finally:
        try:
            rag._cleanup()
        except Exception as e:
            logger.debug("cleanup: %s", e)


def main() -> int:
    parser = argparse.ArgumentParser(description="膳食助手离线评估")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--standalone",
        action="store_true",
        help="本进程内完整初始化 RAG（重复加载，适合无后端时）",
    )
    src.add_argument(
        "--use-running-server",
        action="store_true",
        help="请求已运行的 Flask（/api/internal/offline-eval），复用内存中的知识库",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval/data/gold_v1.jsonl",
        help="金标 JSONL（--standalone 下支持相对项目根；HTTP 下相对容器工作目录 /app）",
    )
    parser.add_argument(
        "--mode",
        choices=("retrieve_only", "full", "retrieve_compare"),
        required=True,
        help="retrieve_only: 走 LangGraph 检索; full: 端到端 LLM; retrieve_compare: hybrid vs Graph 对照",
    )
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全部")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="输出目录；默认 eval_runs/<UTC 时间戳>（相对项目根或 HTTP 下相对 /app）",
    )
    parser.add_argument(
        "--http-base",
        type=str,
        default=os.environ.get("EVAL_HTTP_BASE", "http://127.0.0.1:8000"),
        help="仅 --use-running-server：Flask 根地址（默认同容器内 127.0.0.1:8000）",
    )
    parser.add_argument(
        "--http-timeout",
        type=int,
        default=int(os.environ.get("EVAL_HTTP_TIMEOUT", "7200")),
        help="HTTP 超时秒数（full 模式 20 条可能较久）",
    )
    args = parser.parse_args()

    if args.use_running_server:
        secret = (os.environ.get("EVAL_API_SECRET") or "").strip()
        if not secret:
            logger.error(
                "未设置 EVAL_API_SECRET。请在 .env 中添加后重启 backend，或改用 --standalone。"
            )
            return 1
        return _run_via_http(
            args.http_base,
            secret,
            args.mode,
            args.dataset,
            args.limit,
            args.output_dir,
            args.http_timeout,
        )

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = _ROOT / dataset_path
    if not dataset_path.is_file():
        logger.error("找不到数据集: %s", dataset_path)
        return 1

    return _run_standalone(
        dataset_path,
        args.mode,
        args.limit,
        args.output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
