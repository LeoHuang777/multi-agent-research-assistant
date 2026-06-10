from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from tools.arxiv_tool import search_papers
from typing import List, Dict
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()


class SearchAgent:
    """
    搜索Agent：接收用户的研究问题，
    智能生成搜索关键词，调用Arxiv搜索论文
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=1000
        )

    def generate_queries(self, research_question: str) -> List[str]:
        """
        让Claude根据研究问题，生成3个不同角度的搜索关键词
        比用户直接搜索更全面
        """
        messages = [
            SystemMessage(content="""你是一个学术搜索专家。
给定一个研究问题，生成3个不同角度的英文Arxiv搜索关键词。
只返回JSON格式，例如：{"queries": ["query1", "query2", "query3"]}"""),
            HumanMessage(content=f"研究问题：{research_question}")
        ]

        response = self.llm.invoke(messages)

        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return data.get("queries", [research_question])
        return [research_question]

    def search(self, research_question: str, papers_per_query: int = 3) -> List[Dict]:
        """
        完整搜索流程：
        1. 让Claude生成多个搜索词
        2. 对每个搜索词调用Arxiv
        3. 去重合并结果
        """
        print(f"\n🔍 研究问题：{research_question}")

        queries = self.generate_queries(research_question)
        print(f"📝 生成搜索词：{queries}")

        all_papers = {}
        for query in queries:
            papers = search_papers(query, max_results=papers_per_query)
            for p in papers:
                all_papers[p["arxiv_id"]] = p

        papers_list = list(all_papers.values())
        print(f"✅ 共找到 {len(papers_list)} 篇不重复论文")
        return papers_list


if __name__ == "__main__":
    agent = SearchAgent()
    papers = agent.search("RAG retrieval augmented generation latest advances")

    print("\n--- 搜索结果 ---")
    for p in papers:
        print(f"\n📄 {p['title']}")
        print(f"   时间: {p['published']}")
        print(f"   链接: {p['pdf_url']}")