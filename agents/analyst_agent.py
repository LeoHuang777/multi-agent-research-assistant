from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from agents.reader_agent import ReaderAgent
from typing import List, Dict
import os
from dotenv import load_dotenv

load_dotenv()


class AnalystAgent:
    """
    分析Agent：从向量数据库检索相关内容，
    调用Claude进行深度对比分析
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=3000
        )
        self.reader = ReaderAgent()

    def analyze(self, research_question: str, papers: List[Dict]) -> str:
        """
        分析流程：
        1. 从向量数据库检索最相关的内容片段
        2. 整理论文基本信息
        3. 让Claude进行深度分析
        """
        print("\n🔬 开始分析论文...")

        # 第一步：语义检索最相关的内容
        relevant_chunks = self.reader.search_relevant_content(
            research_question, n_results=8
        )

        # 第二步：整理检索到的内容
        context = ""
        for chunk in relevant_chunks:
            title = chunk["metadata"].get("title", "Unknown")
            context += f"\n[来自论文: {title}]\n{chunk['text']}\n"

        # 第三步：整理论文列表
        papers_info = ""
        for i, p in enumerate(papers, 1):
            papers_info += f"{i}. {p['title']} ({p['published']})\n"

        # 第四步：让Claude分析
        messages = [
            SystemMessage(content="""你是一位严谨的学术分析专家。
基于提供的论文内容，进行深度分析。
分析要包含：
1. 各论文的核心方法和贡献
2. 不同方法之间的对比（优缺点）
3. 该领域的发展趋势
4. 存在的挑战和未来方向
请用中文输出，结构清晰。"""),
            HumanMessage(content=f"""研究问题：{research_question}

涉及论文：
{papers_info}

相关内容片段：
{context}

请基于以上内容进行深度分析。""")
        ]

        print("🤖 Claude正在分析中...")
        response = self.llm.invoke(messages)
        print("✅ 分析完成")
        return response.content


if __name__ == "__main__":
    from agents.search_agent import SearchAgent

    question = "RAG retrieval augmented generation latest advances"

    search_agent = SearchAgent()
    papers = search_agent.search(question, papers_per_query=2)

    reader_agent = ReaderAgent()
    reader_agent.process_papers(papers, max_papers=2)

    analyst = AnalystAgent()
    analysis = analyst.analyze(question, papers)

    print("\n" + "=" * 60)
    print("📊 分析结果：")
    print("=" * 60)
    print(analysis)