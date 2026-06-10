from agents.search_agent import SearchAgent
from agents.reader_agent import ReaderAgent
from agents.analyst_agent import AnalystAgent
from agents.writer_agent import WriterAgent


class Orchestrator:
    """
    总指挥：协调所有Agent完成完整的研究任务
    """

    def __init__(self):
        self.search_agent = SearchAgent()
        self.reader_agent = ReaderAgent()
        self.analyst_agent = AnalystAgent()
        self.writer_agent = WriterAgent()

    def run(self, research_question: str, max_papers: int = 5) -> str:
        """
        完整流程：
        1. 搜索论文
        2. 下载阅读
        3. 分析对比
        4. 生成报告
        """
        print("\n" + "=" * 60)
        print(f"🚀 开始研究：{research_question}")
        print("=" * 60)

        # Step 1: 搜索
        papers = self.search_agent.search(research_question, papers_per_query=3)

        # Step 2: 阅读
        processed = self.reader_agent.process_papers(papers, max_papers=max_papers)

        # Step 3: 分析
        analysis = self.analyst_agent.analyze(research_question, processed)

        # Step 4: 写报告
        report = self.writer_agent.write_report(research_question, processed, analysis)

        # 保存
        filepath = self.writer_agent.save_report(report)

        print("\n" + "=" * 60)
        print(f"🎉 研究完成！报告保存至：{filepath}")
        print("=" * 60)

        return report