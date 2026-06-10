from tools.pdf_tool import download_and_extract
from utils.vector_store import PaperVectorStore
from typing import List, Dict


class ReaderAgent:
    """
    阅读Agent：下载论文PDF，提取文本，存入向量数据库
    """

    def __init__(self):
        self.store = PaperVectorStore()

    def process_papers(self, papers: List[Dict], max_papers: int = 5) -> List[Dict]:
        """
        批量处理论文：
        1. 下载PDF
        2. 提取文本
        3. 存入向量数据库
        """
        processed = []
        # 只处理前max_papers篇，避免太慢
        for paper in papers[:max_papers]:
            print(f"\n📥 正在处理：{paper['title'][:50]}...")

            result = download_and_extract(paper["pdf_url"], paper["arxiv_id"])

            if "error" in result and not result.get("full_text"):
                print(f"   ⚠️ 下载失败：{result['error']}")
                continue

            # 切块存入向量数据库
            chunks = self.store.chunk_text(result["full_text"])
            self.store.add_paper(paper, chunks)

            processed.append({
                **paper,
                "full_text": result["full_text"][:500],  # 只保留前500字用于预览
                "total_pages": result.get("total_pages", 0),
                "chunk_count": len(chunks)
            })

            print(f"   ✅ 完成：{result.get('total_pages', 0)}页，{len(chunks)}个文本块")

        print(f"\n📚 共处理 {len(processed)} 篇论文")
        return processed

    def search_relevant_content(self, query: str, n_results: int = 5) -> List[Dict]:
        """从已存储的论文中语义搜索相关内容"""
        return self.store.search(query, n_results=n_results)


if __name__ == "__main__":
    # 配合SearchAgent测试
    from agents.search_agent import SearchAgent

    search_agent = SearchAgent()
    papers = search_agent.search("RAG retrieval augmented generation", papers_per_query=2)

    reader_agent = ReaderAgent()
    processed = reader_agent.process_papers(papers, max_papers=2)

    print("\n--- 语义搜索测试 ---")
    results = reader_agent.search_relevant_content("how does retrieval improve generation")
    for r in results[:2]:
        print(f"\n相关度: {1 - r['distance']:.2f}")
        print(f"来源: {r['metadata']['title']}")
        print(f"内容: {r['text'][:150]}...")