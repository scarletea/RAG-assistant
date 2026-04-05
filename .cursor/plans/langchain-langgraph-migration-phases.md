# LangChain / LangGraph 三阶段迁移计划（合并稿）

本文档合并「阶段一、二：LangChain 基建 + LangGraph 薄封装」与「阶段三：取缔门面、彻底重构」的约定，与仓库实现进度可在文末勾选同步。

---

## 阶段一：LangChain 基础设施（历史：当时编排门面仍为独立模块）

**目标**：统一 Chat 模型与 `@tool` 工具封装；阶段三前控制流在 `agent_orchestrator.py`（**已删除**），现为 [assistant_workflow.py](../../rag_modules/assistant_workflow.py)。

1. **依赖**：见 [requirements.txt](../../requirements.txt)（**LangChain 1.x / LangGraph 1.x**，需 **Python ≥3.10**；后端镜像为 `python:3.11-slim`）。若本机 Python 低于 3.10，`pip` 会过滤掉 1.x 发行版，并非 pip 过旧；`openai` 需 **2.26+** 以匹配 `langchain-openai` 1.x。Docker 构建见 [Dockerfile.backend](../../Dockerfile.backend) 的双索引配置。
2. **Chat 工厂**：[langchain_llm.py](../../rag_modules/langchain_llm.py) — `build_chat_openai(...)`，环境变量 `OPENAI_API_KEY`、`OPENAI_BASE_URL`，输出长度沿用 [llm_api.py](../../rag_modules/llm_api.py) 的 `completion_length_kwargs` 与 `LLM_USE_MAX_TOKENS_LEGACY`。
3. **生成模块**：[generation_integration.py](../../rag_modules/generation_integration.py) 使用 `ChatOpenAI.invoke` / `stream`；对外仍保留 `generate_adaptive_answer` / `generate_adaptive_answer_stream`。可选环境变量 `GENERATION_USE_LEGACY_OPENAI=1` 回退原生 `openai.OpenAI`。
4. **工具层**：[lc_recipe_tools.py](../../rag_modules/tools/lc_recipe_tools.py) — `make_recipe_langchain_tools(RecipeTools)` 封装 `retrieve_recipes`、`retrieve_graphrag_evidence`；[RetrievalAgent](../../rag_modules/agents/retrieval_agent.py) 可继续直接调用 `RecipeTools`。
5. **验收**：`/api/chat`、`/api/chat/stream` 与统计字段行为与迁移前一致（现含 `workflow_stats` / `orchestrator_stats` 别名）。

---

## 阶段二：LangGraph 替换编排（历史：曾由 AgentOrchestrator 薄封装）

**目标**：用 `StateGraph` 表达分类 / 追问 / 规划 / 检索 / 日志 / 空文档 / 生成；编排类负责 `invoke`、`_last_stream_meta` 与统计。**现**见 [assistant_workflow.py](../../rag_modules/assistant_workflow.py)。

1. **依赖**：`langgraph`。
2. **新模块**：例如 `graph_app.py` — 定义 `StateGraph`、`compile()`。
3. **状态与节点**：与当前 `run_turn`/`run_turn_stream` 分支对齐；节点内复用 `classify_query_complexity`、`PlannerAgent`、`RetrievalAgent`、`MealDesignAgent`。
4. **流式**：方案 A — 图 `invoke` 至生成前，图外调用 `meal_design.compose_stream`，保持 Flask SSE `chunk` / `[DONE]` 不变。
5. **后续**：checkpoint（SqliteSaver）可选，为人机确认铺路；不设 `USE_LANGGRAPH_ORCHESTRATOR`，主链路仅 LangGraph。

---

## 阶段三：取缔薄封装、彻底重构入口

**目标**：删除以 `AgentOrchestrator` 为对外边界；由单一 **`AssistantWorkflow`**（或等价命名）持有 `compile()` 结果，并提供 `run_turn`、`run_turn_stream`、`get_run_statistics`、`get_last_stream_meta`、`schedule_preference_learning`、`explain_routing`。

1. **main.py**：`agent_orchestrator` 改为 `assistant_workflow`（或选定命名）。
2. **web_service_handler.py**：全部改为调用新服务；`/api/stats` 可增加 `workflow_stats`，并短期保留 `orchestrator_stats` 别名。
3. **删除** `agent_orchestrator.py`（**已完成**）。
4. **文档**：更新 [膳食助手改造_f8961745.plan.md](膳食助手改造_f8961745.plan.md) 主链路描述。

---

## 进度勾选（维护时更新）

- [x] 阶段一：依赖 + `langchain_llm` + 生成模块 LangChain 化 + `lc_recipe_tools`
- [x] 阶段二：LangGraph + 编排类 `graph.invoke` + 图外生成（后并入 `AssistantWorkflow`）
- [x] 阶段三：`AssistantWorkflow`（[`assistant_workflow.py`](../../rag_modules/assistant_workflow.py)）+ 已删除 `agent_orchestrator.py`；`/api/stats` 含 `workflow_stats` 与 `orchestrator_stats` 别名
