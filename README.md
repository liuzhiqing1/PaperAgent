# PaperAgent

[![Tests and publication checks](https://github.com/liuzhiqing1/PaperAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/liuzhiqing1/PaperAgent/actions/workflows/ci.yml)

基于 **LangGraph** 的科研论文多轮检索问答 Agent，结合本地论文阅读、混合检索、证据反思、联网文献发现与带来源的会话记忆。

支持中文提问、跨论文比较、指代追问、引用回查与原文高亮；网页工作台提供流式进度、会话持久化和节点中断恢复。

## 能力与架构

| 能力 | 实现 |
| --- | --- |
| 意图识别 | Guardrails 与结构化 NLU 联合识别独立查询、历史追问、澄清、领域外及助手自身五类意图 |
| 论文检索 | BGE-M3／FAISS 稠密召回、BM25 稀疏召回、RRF 融合、Cross-Encoder 重排 |
| 证据反思 | 判断证据覆盖，通过有预算的条件回边补检，证据不足时部分回答或拒答 |
| 引用溯源 | 保留论文、章节、页码与证据块关联，生成后核验论断和引用，支持 PDF 原文高亮 |
| 联网查找 | arXiv API 优先、官方搜索页备用，按原始请求筛选主题、篇数和日期 |
| 分层记忆 | 当前任务、来源事实与历史摘要，结合规则去重、语义压缩及旧摘要再压缩 |
| 节点恢复 | SQLite Checkpointer 同步保存节点边界，支持重启续跑、手动恢复与结果幂等提交 |
| 执行追踪 | TurnTrace／StageTrace 记录输入输出、耗时、异常和 API Token 用量 |

```mermaid
flowchart LR
    U[用户问题] --> G[Guardrails]
    G --> N[NLU]
    N --> R[Retrieve]
    R --> K[Rerank]
    K --> F[Reflect]
    F -->|预算内补检| R
    F --> A[Generate]
    A --> M[Memory]
    G -->|介绍、澄清或拒答| A
    N -->|基础概念| F
    R -->|文献候选| F
    R -->|检索失败| A
```

普通基础概念可以直接回答，具体论文结论使用检索证据。联网查找由图节点直接调用 Python 检索函数；科研问答链路不依赖 Function Calling 或 MCP。

## 快速开始

需要 Python 3.11+。以下命令从本仓库根目录运行。

### 1. 安装

```bash
git clone https://github.com/liuzhiqing1/PaperAgent.git
cd PaperAgent
python -m venv .venvs/paperagent
```

Windows PowerShell：

```powershell
.\.venvs\paperagent\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS／Linux：

```bash
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. 配置模型

编辑本地 `.env`，只填写所用服务对应的空配置项。环境变量优先于该文件；请使用服务实际支持的模型名。

| 服务 | 配置项 | 启动参数示例 |
| --- | --- | --- |
| DeepSeek | `DEEPSEEK_API_KEY` | `--model deepseek/deepseek-chat` |
| OpenAI | `OPENAI_API_KEY` | `--model openai/gpt-4.1-mini` |
| OpenAI 兼容服务 | `CUSTOM_API_KEY`、`CUSTOM_BASE_URL` | `--model custom/YOUR_MODEL` |

兼容服务的 Base URL 应使用该服务要求的 API 地址，例如带 `/v1` 的接口前缀。所有密钥由使用者自行配置。

### 3. 启动网页

```bash
python -m web --model deepseek/deepseek-chat --port 8001
```

打开 <http://127.0.0.1:8001>。OpenAI 或兼容服务替换 `--model` 即可。

- **基础问答**：如“RAG 是什么”，只需要配置模型服务。
- **论文问答**：在“论文库”导入 PDF／Markdown／TXT，更新检索索引后提问。
- **联网文献发现**：打开“联网模式”，输入“帮我找最新的 RAG 论文”。默认最多返回5篇，支持明确指定主题和篇数。
- **论文导入**：明确要求“查找并下载导入”才执行下载和索引更新，仅查找不会自动下载。
- **查看依据**：点击回答中的引用打开原文；展开回答过程查看改写、检索、反思及用量。

本地模式仍会调用所配置的模型 API；“本地”指论文检索来源。服务默认仅监听 `127.0.0.1`。

### 4. 准备示例论文（可选）

项目提供[20篇示例论文清单](corpus/selected_papers.md)，公开仓库包含清单与构建脚本。下载论文及索引在本机生成：

```bash
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
```

首次下载检索模型需要联网及数 GB 磁盘空间。CUDA 环境可将 `--device cpu` 改为 `--device cuda`；Apple Silicon 可选择 `mps`。示例论文由各自作者和出版方提供。

终端问答：

```bash
python paperagent.py --model deepseek/deepseek-chat
python paperagent.py --model custom/YOUR_MODEL --online -p "帮我找两篇 RAG 相关论文"
```

终端支持 `/corpus`、`/trace`、`/memory`、`/save`、`/load`，详细说明见[记忆设计](docs/memory.md)。

## 评测与测试

自建数据包含30组120轮主对话、100条意图题、100条检索题、55条边界题、70轮端到端子集，以及50条补充中英文意图题。子集之间存在重叠，不能相加为独立样本数。

| 指标 | 已保存的实测结果 |
| --- | --- |
| 五类意图识别，I100固定模型对照 | 80.0% → 89.0% |
| Query 改写严格字段保留 | 41/46，89.1% |
| 单金标准 Recall@5，100题 | 纯稠密57.0% → 混合65.0% → 重排78.0% |
| 边界动作，55题 | 55/55 |

指标版本、分母及端到端结果见[实测口径](docs/evaluation-results.md)，运行方法见[评测指南](docs/evaluation.md)。这些算法结果来自各自冻结版本，不代表每次执行的保证值。

安装开发依赖后运行不需要真实密钥的离线测试：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_public_files.py
```

公开整理版本地验证：534项通过、1项因未准备示例论文语料而跳过。CI复用离线测试和发布文件检查，不需要配置模型密钥。

实网检查 arXiv API，可显式关闭网页备用以区分两条来源：

```bash
python scripts/check_arxiv_api.py --method GET
```

官方 API 的可用性取决于当前网络及服务端响应。开发环境曾出现 GET／POST 均返回403的情况，官方搜索页备用路径已通过真实问答验收。详见[联网检索说明](docs/online-search.md)。

## 项目结构

```text
pipeline/       LangGraph 节点、证据反思、记忆、检查点与执行追踪
retrieval/      分块、稠密/稀疏检索、融合、重排和 arXiv 检索
web/            FastAPI、SQLite 会话、原文阅读与静态网页
corpus/         论文清单、下载和索引构建
eval/           自建评测集、指标与消融脚本
tests/          离线单元与集成测试、合成场景
scripts/        API 检查、发布前检查及实验导出
docs/           架构、记忆、评测与联网说明
```

配置与本地数据处理见 [SECURITY.md](SECURITY.md)，既有代码来源与依赖见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
