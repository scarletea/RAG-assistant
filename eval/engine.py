"""
离线评测核心逻辑：给定已就绪的 AssistantWorkflow，写 per_sample.jsonl 与 summary.json。
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _leak_check_phrases_from_env() -> List[str]:
    raw = os.environ.get("EVAL_E2E_LEAK_PHRASES")
    if raw is None:
        return ["知识库", "检索到的", "根据检索", "从你给到的", "参考摘录"]
    if not raw.strip():
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def norm_name(s: str) -> str:
    return (s or "").strip().casefold()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} JSON 解析失败: {e}") from e
    return rows


def recipe_names_from_docs(docs: List[Any]) -> List[str]:
    out: List[str] = []
    for d in docs:
        meta = getattr(d, "metadata", None) or {}
        name = meta.get("recipe_name")
        if name:
            out.append(str(name))
    return out


def recall_per_expected(expected: List[str], docs: List[Any]) -> Optional[float]:
    if not expected:
        return None
    retrieved = {norm_name(n) for n in recipe_names_from_docs(docs)}
    hits = sum(1 for e in expected if norm_name(e) in retrieved)
    return hits / len(expected)


def keyword_hit_rate(must: List[str], answer: str) -> Optional[Tuple[float, bool]]:
    if not must:
        return None
    text = answer or ""
    hit = sum(1 for m in must if m in text)
    strict = hit == len(must)
    return hit / len(must), strict


def ensure_output_dir(project_root: Path, override: Optional[str]) -> Path:
    from datetime import datetime, timezone

    if override:
        p = Path(override)
        if not p.is_absolute():
            p = project_root / p
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        p = project_root / "eval_runs" / ts
    p.mkdir(parents=True, exist_ok=True)
    return p


def mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def run_offline_evaluation(
    wf: Any,
    top_k: int,
    *,
    dataset_path: Path,
    project_root: Path,
    mode: str,
    rows: List[Dict[str, Any]],
    output_dir: Path,
    dataset_display: str,
    e2e_llm_judge_enabled: bool = True,
) -> Tuple[Dict[str, Any], int]:
    """
    执行评测并写入 output_dir。
    返回 (summary, exit_code)，exit_code 为 0 或 2（存在 error 样本）。
    """
    per_sample_path = output_dir / "per_sample.jsonl"
    recall_values: List[float] = []
    n_recall_skipped = 0
    n_full_skipped = 0
    errors = 0
    judge_overall_vals: List[float] = []
    judge_a_vals: List[float] = []
    judge_g_vals: List[float] = []
    judge_p_vals: List[float] = []
    forbidden_ok_vals: List[float] = []
    leak_phrases = _leak_check_phrases_from_env()
    # retrieve_compare 聚合
    hybrid_scores: List[float] = []
    graph_at_k_scores: List[float] = []
    graph_full_scores: List[float] = []
    deltas_at_k: List[float] = []

    with per_sample_path.open("w", encoding="utf-8") as pf:
        for row in rows:
            qid = row.get("id", "")
            query = (row.get("query") or "").strip()
            expected = row.get("expected_recipes") or []
            if isinstance(expected, str):
                expected = [expected]
            must = row.get("must_contain") or []
            if isinstance(must, str):
                must = [must]

            record: Dict[str, Any] = {
                "id": qid,
                "query": query,
                "mode": mode,
                "top_k_config": top_k,
            }

            if not query:
                record["error"] = "empty_query"
                errors += 1
                pf.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            t0 = time.perf_counter()
            try:
                if mode == "retrieve_compare":
                    # 强制对比：hybrid-only vs hybrid+GraphRAG 合并（与线上 RetrievalAgent 一致）
                    if not expected:
                        record["recipe_recall_hybrid"] = None
                        record["recipe_recall_graph_at_k"] = None
                        record["recipe_recall_graph_full"] = None
                        record["compare_note"] = "no_expected_recipes"
                        record["latency_ms"] = int(
                            (time.perf_counter() - t0) * 1000
                        )
                    else:
                        docs_h = list(
                            wf.retrieval.retrieve(
                                wf.tools, query, top_k=top_k, use_graph=False
                            )
                        )
                        docs_g = list(
                            wf.retrieval.retrieve(
                                wf.tools, query, top_k=top_k, use_graph=True
                            )
                        )
                        r_h = recall_per_expected(expected, docs_h)
                        r_g_k = recall_per_expected(expected, docs_g[:top_k])
                        r_g_full = recall_per_expected(expected, docs_g)
                        record["expected_recipes"] = expected
                        record["recipe_recall_hybrid"] = r_h
                        record["recipe_recall_graph_at_k"] = r_g_k
                        record["recipe_recall_graph_full"] = r_g_full
                        record["delta_recall_at_k"] = (
                            (r_g_k - r_h) if r_h is not None and r_g_k is not None else None
                        )
                        record["num_docs_hybrid"] = len(docs_h)
                        record["num_docs_graph_merged"] = len(docs_g)
                        record["names_hybrid"] = recipe_names_from_docs(docs_h)[:15]
                        record["names_graph"] = recipe_names_from_docs(docs_g)[:20]
                        record["latency_ms"] = int(
                            (time.perf_counter() - t0) * 1000
                        )
                        if r_h is not None:
                            hybrid_scores.append(r_h)
                        if r_g_k is not None:
                            graph_at_k_scores.append(r_g_k)
                        if r_g_full is not None:
                            graph_full_scores.append(r_g_full)
                        if r_h is not None and r_g_k is not None:
                            deltas_at_k.append(r_g_k - r_h)

                elif mode == "retrieve_only":
                    state = wf.run_until_retrieval(query, session_id=None)
                    stage = state.get("stage", "")
                    c = state.get("classification")
                    path = getattr(c, "path", "") if c is not None else ""
                    record["stage"] = stage
                    record["path"] = path
                    docs = list(state.get("docs") or [])
                    record["num_docs"] = len(docs)
                    record["retrieved_recipe_names"] = recipe_names_from_docs(docs)[:20]

                    if stage != "answer":
                        record["recipe_recall"] = None
                        record["recall_note"] = "not_answer_stage"
                        n_recall_skipped += 1
                    elif not expected:
                        record["recipe_recall"] = None
                        record["recall_note"] = "no_expected_recipes"
                        n_recall_skipped += 1
                    else:
                        r = recall_per_expected(expected, docs)
                        record["expected_recipes"] = expected
                        record["recipe_recall"] = r
                        if r is not None:
                            recall_values.append(r)

                    record["latency_ms"] = int((time.perf_counter() - t0) * 1000)

                elif mode == "full":
                    answer, meta = wf.run_turn(enhanced_query=query, session_id=None)
                    stage = meta.get("stage", "")
                    record["stage"] = stage
                    record["path"] = meta.get("path", "")
                    record["answer_preview"] = (answer or "")[:500]
                    record["num_docs"] = meta.get("num_docs", 0)

                    if stage != "answer":
                        record["e2e_note"] = "not_answer_stage"
                        n_full_skipped += 1
                    else:
                        titles = list(meta.get("doc_preview") or [])
                        must_not = row.get("must_not_contain") or []
                        if isinstance(must_not, str):
                            must_not = [must_not]
                        check_phrases = leak_phrases + [x for x in must_not if x]
                        ans = answer or ""
                        hits = [p for p in check_phrases if p in ans]
                        record["forbidden_hits"] = hits
                        ok = len(hits) == 0
                        record["forbidden_pass"] = ok
                        forbidden_ok_vals.append(1.0 if ok else 0.0)

                        gen_mod = getattr(wf.meal_design, "_gen", None)
                        jf_raw = row.get("judge_focus")
                        jf = (
                            jf_raw.strip()
                            if isinstance(jf_raw, str) and jf_raw.strip()
                            else None
                        )

                        if e2e_llm_judge_enabled and gen_mod is not None:
                            from eval.llm_judge import judge_e2e_answer, overall_judge_score

                            scores, jerr = judge_e2e_answer(
                                gen_mod,
                                question=query,
                                answer=ans,
                                retrieved_recipe_names=titles,
                                judge_focus=jf,
                            )
                            if scores:
                                record["judge_scores"] = scores
                                ov = overall_judge_score(scores)
                                record["judge_overall"] = round(ov, 4)
                                judge_overall_vals.append(ov)
                                judge_a_vals.append(float(scores["answers_question"]))
                                judge_g_vals.append(float(scores["grounding_quality"]))
                                judge_p_vals.append(float(scores["practical_coherence"]))
                            else:
                                record["judge_error"] = jerr
                        else:
                            record["judge_note"] = "llm_judge_disabled_or_no_gen"

                        if must:
                            kr = keyword_hit_rate(must, ans)
                            if kr is not None:
                                record["must_contain_keyword_rate_diagnostic"] = kr[0]

                    record["latency_ms"] = int((time.perf_counter() - t0) * 1000)

            except Exception as e:
                logger.exception("样本失败 id=%s", qid)
                record["error"] = str(e)
                errors += 1
                record["latency_ms"] = int((time.perf_counter() - t0) * 1000)

            pf.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary: Dict[str, Any] = {
        "dataset": dataset_display,
        "mode": mode,
        "top_k": top_k,
        "n_rows": len(rows),
        "errors": errors,
        "output_dir": str(output_dir),
    }

    if mode == "retrieve_compare":
        summary["recipe_recall_hybrid_macro_mean"] = mean(hybrid_scores)
        summary["recipe_recall_graph_at_k_macro_mean"] = mean(graph_at_k_scores)
        summary["recipe_recall_graph_full_macro_mean"] = mean(graph_full_scores)
        summary["delta_recall_at_k_macro_mean"] = mean(deltas_at_k)
        summary["n_compare_scored"] = len(deltas_at_k)
    elif mode == "retrieve_only":
        summary["recipe_recall_macro_mean"] = mean(recall_values)
        summary["n_recipe_recall_scored"] = len(recall_values)
        summary["n_recipe_recall_skipped"] = n_recall_skipped
    elif mode == "full":
        summary["judge_overall_mean"] = mean(judge_overall_vals)
        summary["judge_answers_question_mean"] = mean(judge_a_vals)
        summary["judge_grounding_quality_mean"] = mean(judge_g_vals)
        summary["judge_practical_coherence_mean"] = mean(judge_p_vals)
        summary["forbidden_pass_rate"] = (
            mean(forbidden_ok_vals) if forbidden_ok_vals else None
        )
        summary["n_e2e_judge_scored"] = len(judge_overall_vals)
        summary["n_e2e_skipped_no_answer"] = n_full_skipped

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)

    logger.info("评测已写入 %s 与 %s", summary_path, per_sample_path)
    exit_code = 0 if errors == 0 else 2
    return summary, exit_code
