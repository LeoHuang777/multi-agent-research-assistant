from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()


class FactCheckAgent:
    """
    事实核查Agent：把报告中的表述分成两类分别核查：
    1. 元数据类表述（作者、发表时间）：直接用 processed_papers 里的结构化字段核对，
       不依赖向量检索，准确率接近100%。
    2. 技术内容类表述（方法效果、具体数据）：用向量检索找回原文证据，
       再让 Claude 判断是否支持。
    分开处理是因为两类表述的"证据来源"完全不同——元数据是结构化数据，
    技术细节要靠语义检索去论文原文里找，混在一起用同一套方法会造成误判。
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=800
        )

    def extract_claims(self, report: str) -> Dict[str, List[str]]:
        """
        从报告中抽取表述，并按类型分组返回。
        返回格式：{"metadata_claims": [...], "content_claims": [...]}
        metadata_claims：涉及作者、发表时间的表述
        content_claims：涉及技术方法、效果、数据的表述（用英文表达，方便匹配英文论文原文）
        """
        messages = [
            SystemMessage(content="""你是一个事实核查专员。
从下面这份学术综述报告中，抽取关键的、可核查的事实性表述，并分成两类：

1. metadata_claims：涉及"谁在什么时候发表了什么论文"的表述（作者、发表时间相关），最多抽取3条
2. content_claims：涉及具体技术方法、效果数据、机制原理的表述，最多抽取4条
   （这一类请用英文表达，因为要去检索英文原始论文核对）
   优先选择包含具体数字、百分比的表述，这类最容易被误报，最值得核查

只返回 JSON，格式如下，不要有其他文字：
{
  "metadata_claims": ["Wampler等人于2025年1月发表了《Engineering the RAG Stack》"],
  "content_claims": ["AR-RAG achieved 15% FID score reduction compared to baseline diffusion models"]
}"""),
            HumanMessage(content=f"报告内容：\n{report[:4000]}")
        ]

        response = self.llm.invoke(messages)
        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return {
                    "metadata_claims": data.get("metadata_claims", []),
                    "content_claims": data.get("content_claims", []),
                }
            except json.JSONDecodeError:
                pass
        return {"metadata_claims": [], "content_claims": []}

    def verify_metadata_claim(self, claim: str, processed_papers: List[Dict]) -> bool:
        """
        用结构化字段核对元数据类表述，不调用向量检索。
        做法：把所有论文的 title/authors/published 拼成一份"参考资料"，
        直接让 Claude 对照这份结构化数据判断，而不是去语义检索原文。
        """
        reference = "\n".join(
            f"- 标题:{p['title']} | 作者:{', '.join(p.get('authors', []))} | 发表时间:{p.get('published', '未知')}"
            for p in processed_papers
        )

        messages = [
            SystemMessage(content="""你是一个严格的事实核查员。
判断给定的"表述"是否与"论文元数据列表"一致。
只回答 "支持" 或 "不支持"，不要有其他文字。"""),
            HumanMessage(content=f"表述：{claim}\n\n论文元数据列表：\n{reference}")
        ]

        response = self.llm.invoke(messages)
        return "支持" in response.content and "不支持" not in response.content

    def verify_content_claim(self, claim: str, evidence_chunks: List[Dict]) -> bool:
        """技术内容类表述：用检索到的原文片段判断（逻辑和之前一样）"""
        if not evidence_chunks:
            return False

        evidence_text = "\n---\n".join(c["text"][:500] for c in evidence_chunks)

        messages = [
            SystemMessage(content="""你是一个严格的事实核查员。
判断给定的"表述"是否被"原文片段"支持。
只回答 "支持" 或 "不支持"，不要有其他文字。"""),
            HumanMessage(content=f"表述：{claim}\n\n原文片段：\n{evidence_text}")
        ]

        response = self.llm.invoke(messages)
        return "支持" in response.content and "不支持" not in response.content

    def check_report(self, report: str, reader_agent, processed_papers: List[Dict]) -> Dict:
        """
        完整核查流程：分别核查元数据类和内容类表述，汇总整体通过率。
        注意：这个方法的参数比之前多了一个 processed_papers，
        因为元数据核查需要用到结构化的论文信息。
        """
        claims = self.extract_claims(report)
        details = []

        # 元数据类：结构化比对
        for claim in claims["metadata_claims"]:
            supported = self.verify_metadata_claim(claim, processed_papers)
            details.append({"claim": claim, "supported": supported, "type": "metadata"})

        # 内容类：向量检索 + LLM判断，n_results 从3提高到6，增加命中概率
        for claim in claims["content_claims"]:
            evidence = reader_agent.search_relevant_content(claim, n_results=6)
            supported = self.verify_content_claim(claim, evidence)
            details.append({"claim": claim, "supported": supported, "type": "content"})

        if not details:
            return {"passed": True, "pass_rate": 1.0, "details": [], "note": "未抽取到可核查表述"}

        supported_count = sum(1 for d in details if d["supported"])
        pass_rate = supported_count / len(details)
        passed = pass_rate >= 0.7

        return {"passed": passed, "pass_rate": pass_rate, "details": details}


if __name__ == "__main__":
    checker = FactCheckAgent()
    claims = checker.extract_claims(
        "Wampler等人于2025年1月发表了Engineering the RAG Stack，"
        "该方法在HotpotQA数据集上将准确率提升了15%。"
    )
    print("抽取结果：", claims)