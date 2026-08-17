# 基于 LangGraph 的 Multi-Agent 学术研究助手

输入一个研究问题，自动完成文献检索、解析、分析、综述生成，将传统数小时的人工调研压缩至 3-5 分钟。

## 架构

从线性 Agent 调用链重构为 LangGraph 状态机，引入两条条件边驱动的自反馈闭环：

```
search → read → analyze → critic ──(覆盖不足)──┐
                            │                    │
                          (覆盖充分)              │
                            ↓                    │
                          write ←─────────────────┘
                            ↓
                       fact_check ──(核查不过)──┐
                            │                   │
                         (核查通过)               │
                            ↓                   │
                           END ←─────────────────┘
```

| 节点 | 作用 |
|---|---|
| Search Agent | 用 Claude 生成多个改写查询，检索 Arxiv 论文并去重 |
| Reader Agent | 下载 PDF，PyMuPDF 提取全文，分块存入 ChromaDB 向量库 |
| Analyst Agent | 检索相关内容并生成对比分析 |
| **Critic Agent** | LLM-as-judge：评估当前分析对研究问题的覆盖度，覆盖不足则驱动系统回溯补充检索 |
| Writer Agent | 生成结构化 Markdown 综述报告 |
| **Fact-Check Agent** | 从报告中抽取关键表述，区分元数据类（结构化字段直接核对）和内容类（向量检索证据核对）分别验证，核查不过则打回重写 |

## 关键设计与真实数据

- **双轨事实核查**：把"作者/发表时间"这类元数据表述和"技术方法/效果数据"这类内容表述分开核查——前者直接比对结构化字段，后者走向量检索+LLM判断。实测将事实核查通过率从 **12% 提升至 28%**。
- **识别"参数化知识泄漏"**：核查机制能识别出模型将训练记忆误当作检索证据的情况（例如报告中提及"Lewis et al. 2020 首次提出 RAG"，但当次检索到的论文中并不包含该文献），这是 RAG 系统可信度问题的一个真实案例。
- **跨语言检索对齐**：解决了中文核查语句检索英文论文原文导致的语义失配问题。

## 技术栈

Python · LangGraph · LangChain · Claude API (claude-sonnet-4-5) · ChromaDB · PyMuPDF · FastAPI

## 快速开始

```bash
uv sync
uv run python -m agents.graph
```

需要在 `.env` 文件中配置 `ANTHROPIC_API_KEY`。

## 项目结构

```
research-agent/
├── agents/
│   ├── search_agent.py      # 检索
│   ├── reader_agent.py      # 解析 + 向量化
│   ├── analyst_agent.py     # 分析
│   ├── writer_agent.py      # 报告生成
│   ├── critic_agent.py      # 覆盖度评估（LLM-as-judge）
│   ├── fact_check_agent.py  # 事实核查（双轨验证）
│   ├── graph.py             # LangGraph 状态机编排
│   └── orchestrator.py      # 原线性版本（保留对比）
├── tools/
│   ├── arxiv_tool.py
│   └── pdf_tool.py
└── utils/
    └── vector_store.py
```

## 已知局限与后续方向

- Fact-Check 通过率仍有提升空间，具体数字类表述（如"提升15%"）对语义检索精度要求较高
- Critic 的覆盖度打分依赖单次 LLM 调用，一致性有待通过多次采样等方式提升
- 尚未引入 cross-encoder rerank 和 Send API 并行检索