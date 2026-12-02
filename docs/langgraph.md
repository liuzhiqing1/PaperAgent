# LangGraph 工作流

网页、终端和端到端评测共用 `ResearchPipeline.run()`，由编译后的 `StateGraph` 执行七节点及条件分支。完整图见 [langgraph.mmd](langgraph.mmd)。

| 节点 | 作用 |
| --- | --- |
| Guardrails | 判断原始请求、领域范围、来源、篇数和导入要求，控制放行、介绍、澄清与拒答 |
| NLU | 结构化意图、指代消解、Query 改写与来源约束，保持用户原始请求优先 |
| Retrieve | 本地混合召回，或本地／arXiv 文献目录查找，累积补检证据 |
| Rerank | 对本地候选执行 Cross-Encoder 重排 |
| Reflect | 检查原始问题的证据覆盖；文献发现按标题、摘要及日期筛选 |
| Generate | 生成回答、核验论断与引用、推送流式事件；明确要求时执行文献导入 |
| Memory | 更新当前任务、来源事实与历史摘要，执行规则去重和语义压缩 |

## 意图与执行动作

五分类由 Guardrails 与 NLU 联合完成。`meta` 问题经 Guardrails 路由，其他问题使用结构化 NLU。

| 意图 | 说明 |
| --- | --- |
| new_search | 可独立理解的新领域问题或文献查询 |
| follow_up | 依赖历史对话或来源记忆的追问 |
| clarification | 缺少关键对象或条件，且无法从历史恢复 |
| out_of_scope | 领域外请求或恶意操作 |
| meta | 关于助手功能、使用方式或机制的问题 |

意图与披露权限分别记录。例如内部提示请求属于 `meta`，执行动作仍可为拒答。

Reflect 经 `Reflect → Retrieve` 条件边执行补检，默认最多一次，由 `retrieval.max_second_retrievals` 配置。节点、条件边和递归上限共同约束预算。检索失败进入 Generate 返回具体错误，不再对空候选调用 Reflect。

## 图状态与节点恢复

`ResearchGraphState` 保存当前查询、候选、证据、反思、补检次数、阶段结果及用量。`AgentState` 是会话持久化数据模型，位于 `pipeline/state.py`；`agent.AgentState` 保留兼容导出。

网页默认使用官方 `SqliteSaver`，每轮 `job_id` 对应独立 `thread_id`。`durability="sync"` 在节点完成后保存边界状态，包括证据、记忆、Trace 和已完成节点的用量。

- 服务启动恢复未完成问答；已有检查点时从下一节点继续。
- 中断且有检查点的问答支持手动恢复，接口为 `POST /api/jobs/{job_id}/resume`。
- 恢复前校验原问题、会话基线、代码、模型设置与语料／索引指纹。
- 会话、Trace 与任务结果统一事务提交，通过执行ID避免重复提交消息、轮次和Token。
- 正在执行且未保存的节点会重新运行；论文导入按文献标识去重。

```python
from pathlib import Path
from pipeline.checkpoints import CheckpointStore
from pipeline.orchestrator import ResearchPipeline
from pipeline.state import AgentState

store = CheckpointStore(Path(".paperagent/checkpoints.sqlite3"))
pipeline = ResearchPipeline.with_native_provider(config)
pipeline.enable_checkpoints(store.saver)
state = AgentState()
result = pipeline.run("Self-RAG 的实验设置是什么？", state, execution_id="stable-turn-id")
# 重建进程后加载同一会话、配置和execution_id，再调用pipeline.resume()。
store.close()
```

`GET /api/status` 可检查 `orchestrator: langgraph` 与 `durable_checkpoints: true`。恢复粒度为节点边界；终端默认保持JSON会话存储，Python API可显式启用相同检查点能力。

## 工具与验证

科研问答图直接调用本地检索、重排与arXiv HTTP客户端；结构化输出传递控制字段，不依赖Function Calling或MCP。旧的通用编码工具循环保留在 `--coding` 兼容入口。

```bash
python -m pytest tests/test_langgraph_pipeline.py tests/test_checkpoints.py -q
```

联网行为见[联网文献查找](online-search.md)，算法评测与恢复验收摘要见[实测口径](evaluation-results.md)。
