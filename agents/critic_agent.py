from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()


class CriticAgent:
    """
    评估Agent：判断当前检索到的论文是否足够覆盖研究问题，
    如果不够，指出缺了哪些方面，供 SearchAgent 补充检索时参考。
    这是"LLM-as-judge"模式：用一次额外的 LLM 调用，
    对前面 Agent 的产出做结构化质量评估，返回可被程序判断的 JSON。
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=500
        )

    def assess_coverage(
        self, research_question: str, analysis: str, processed_papers: List[Dict]
    ) -> Dict:
        """
        让 Claude 判断当前分析内容对研究问题的覆盖程度。
        返回格式：{"coverage": 0.0~1.0, "missing_aspects": ["..."], "reason": "..."}
        """
        titles = "\n".join(f"- {p['title']}" for p in processed_papers)

        messages = [
            SystemMessage(content="""你是一个严格的学术调研质量评审员。
给定一个研究问题、已检索论文列表、以及基于这些论文生成的分析内容，
判断这些论文和分析是否足够全面地覆盖了研究问题。

只返回 JSON，不要有任何其他文字，格式如下：
{"coverage": 0.75, "missing_aspects": ["缺少关于XX方面的论文", "缺少最新2025年的工作"], "reason": "简短说明打分理由"}

coverage 取值范围 0.0 到 1.0：
- 1.0 = 已有论文完全覆盖了研究问题的主要方面
- 0.5 左右 = 覆盖了部分方面，但明显有遗漏
- 0.0 = 几乎没有覆盖研究问题"""),
            HumanMessage(content=f"""研究问题：{research_question}

已检索到的论文：
{titles}

基于这些论文生成的分析内容：
{analysis}

请评估覆盖程度。""")
        ]

        response = self.llm.invoke(messages)

        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return {
                    "coverage": float(data.get("coverage", 0.5)),
                    "missing_aspects": data.get("missing_aspects", []),
                    "reason": data.get("reason", ""),
                }
            except (json.JSONDecodeError, ValueError):
                pass

        return {"coverage": 0.5, "missing_aspects": [], "reason": "评估结果解析失败，使用默认值"}


if __name__ == "__main__":
    critic = CriticAgent()
    result = critic.assess_coverage(
        research_question="RAG retrieval augmented generation latest advances",
        analysis="本文分析了三种RAG方法，包括Dense retrieval和Hybrid retrieval，但未涉及multi-hop RAG和agentic RAG的最新进展。",
        processed_papers=[
            {"title": "Dense Retrieval for RAG"},
            {"title": "Hybrid Retrieval Methods"},
        ],
    )
    print(result)