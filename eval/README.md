# 离线评测说明

## 模式

| 模式 | 是否调 LLM | 用途 |
|------|------------|------|
| `retrieve_only` | 否 | 与线上一致走 LangGraph 检索，算 `recipe_recall` |
| `full` | 是（每条约 **2 次**：主回答 + **裁判**） | 端到端：主指标为 **LLM 裁判**（答非所问 / 是否尊重检索边界 / 表述自洽），辅以 **禁止话术** 检测 |
| `retrieve_compare` | 否 | **同一问句**下强制 `use_graph=false` vs `true`，对比 hybrid 与 GraphRAG 合并检索 |

## 数据集字段

| 字段 | 用途 |
|------|------|
| `id`, `query` | 必填 |
| `expected_recipes` | 检索类模式：`retrieve_only` / `retrieve_compare` |
| `must_not_contain` | 可选；答案中**不得出现**的子串（与系统默认「泄露 RAG 话术」列表合并检查） |
| `judge_focus` | 可选；端到端裁判时的**命题人一句话**（如「应对比两种做法」） |
| `must_contain` | 可选；仅写入 `must_contain_keyword_rate_diagnostic`，**不参与主分**（易被检索上下文带偏） |
| `tag` | 仅文档，不参与打分 |

## 端到端（`full`）主指标说明

- **`judge_*_mean`**：第二个 LLM 按 1–5 给分后取平均（见 `summary.json` 的 `note`）。
- **`forbidden_pass_rate`**：未命中「泄露话术」且未命中金标 `must_not_contain` 的样本比例。
- 默认泄露话术列表由环境变量 **`EVAL_E2E_LEAK_PHRASES`** 控制（逗号分隔）；设为空字符串可关闭默认列表，仅保留金标 `must_not_contain`。
- 关闭裁判（只跑生成 + 禁止项，**不再多一次 LLM**）：**`EVAL_FULL_LLM_JUDGE=0`**。

## 运行（Docker）

```bat
eval.bat
eval.bat full
eval.bat graph
eval.bat init graph
```

需 `.env` 中 `EVAL_API_SECRET` 且已起栈。

## Graph 对照（`retrieve_compare`）

见各 run 目录下 `summary.json` 中 `recipe_recall_*` 与 `delta_recall_at_k_macro_mean`。

## 局限

同一题「关图 / 开图」各生成一版答案再对比，需工作流支持强制 `use_graph`；当前可用 `retrieve_compare` 看检索侧，`full` 看生成与表述质量。
