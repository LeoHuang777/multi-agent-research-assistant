from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict
import os
from datetime import date
from dotenv import load_dotenv

load_dotenv()


class WriterAgent:
    """
    写作Agent：把分析结果整理成结构化的Markdown综述报告
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=4000
        )

    def write_report(
        self,
        research_question: str,
        papers: List[Dict],
        analysis: str
    ) -> str:
        """生成最终综述报告"""
        print("\n✍️ 正在生成综述报告...")

        papers_info = ""
        for i, p in enumerate(papers, 1):
            authors = ", ".join(p.get("authors", [])[:3])
            if len(p.get("authors", [])) > 3:
                authors += " et al."
            papers_info += f"{i}. **{p['title']}** ({p['published']})\n   {authors}\n   {p['pdf_url']}\n\n"

        messages = [
            SystemMessage(content="""你是一位专业的学术综述写作专家。
根据提供的论文信息和分析内容，生成一份完整的Markdown格式学术综述。

综述结构：
# 标题
## 摘要（3-5句话）
## 1. 引言（研究背景和意义）
## 2. 论文概览（表格形式）
## 3. 核心方法分析
## 4. 对比与讨论
## 5. 发展趋势
## 6. 结论
## 参考文献

要求：内容严谨、逻辑清晰、中文撰写。"""),
            HumanMessage(content=f"""研究问题：{research_question}

参考论文：
{papers_info}

分析内容：
{analysis}

请生成完整的学术综述报告。""")
        ]

        response = self.llm.invoke(messages)
        print("✅ 报告生成完成")
        return response.content

    def save_report(self, content: str, filename: str = None) -> str:
        """保存报告为Markdown文件"""
        if not filename:
            filename = f"report_{date.today().strftime('%Y%m%d')}.md"

        os.makedirs("reports", exist_ok=True)
        filepath = f"reports/{filename}"

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"📄 报告已保存：{filepath}")
        return filepath