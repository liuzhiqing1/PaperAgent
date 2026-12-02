# 来源与依赖

项目包含既有代码及开源依赖：

- [PaperAgent](https://github.com/DaoshanGui/PaperAgent)：既有项目代码与文档来源；部分兼容入口和通用编码循环保留在 `nano_claude.py`、`agent.py` 等文件。
- [LangGraph](https://github.com/langchain-ai/langgraph)：问答状态图与节点检查点。
- [FAISS](https://github.com/facebookresearch/faiss)、[Sentence Transformers](https://github.com/huggingface/sentence-transformers)、[FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)：本地向量检索和重排相关实现或模型。
- [FastAPI](https://github.com/fastapi/fastapi)、[PyMuPDF](https://github.com/pymupdf/PyMuPDF) 等依赖的许可由各自项目提供，详见依赖清单及其发行包。

本仓库保留适用的来源和许可要求；不对既有来源代码统一重新授权。示例论文通过 `corpus/selection.json` 中的原始来源获取，论文版权与许可由各自作者和出版方规定。
