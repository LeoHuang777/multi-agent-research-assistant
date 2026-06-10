# 🎓 Multi-Agent 学术研究助手

基于 **LangGraph** 和 **Claude API** 构建的多智能体学术文献调研系统。输入一个研究问题，自动完成论文检索、全文解析、深度分析、综述生成全流程。

## 🏗️ 系统架构

## ✨ 功能特点

- **智能搜索**：Claude 自动扩展搜索词，多角度检索 Arxiv 论文
- **全文解析**：PyMuPDF 解析 PDF，提取结构化文本
- **RAG 架构**：ChromaDB 向量数据库存储论文切块，语义检索精准定位相关内容
- **深度分析**：对比多篇论文的方法、贡献与局限性
- **自动综述**：生成结构化 Markdown 综述报告
- **全程自动**：3-5 分钟完成人工需要数小时的文献调研

## 🛠️ 技术栈

| 模块 | 技术 |
|------|------|
| Agent 框架 | LangGraph, LangChain |
| LLM | Claude API (claude-sonnet-4-5) |
| 向量数据库 | ChromaDB |
| PDF 解析 | PyMuPDF |
| 论文来源 | Arxiv API |
| 后端 | FastAPI |

## 🚀 快速开始

**1. 克隆项目**
```bash
git clone https://github.com/LeoHuang777/multi-agent-research-assistant.git
cd multi-agent-research-assistant
```

**2. 安装依赖**
```bash
uv venv
.venv\Scripts\activate  # Windows
uv add langgraph langchain-anthropic chromadb pymupdf arxiv python-dotenv fastapi uvicorn
```

**3. 配置 API Key**
```bash
# 创建 .env 文件
echo "ANTHROPIC_API_KEY=your_api_key_here" > .env
```

**4. 运行**
```bash
python main.py
```

## 📁 项目结构

## 📄 输出示例

输入：`RAG retrieval augmented generation latest advances`

输出：包含以下章节的 Markdown 综述报告
- 各论文核心贡献分析
- 方法对比表格
- 领域发展趋势
- 存在的挑战与未来方向