import arxiv
from typing import List, Dict


def search_papers(query: str, max_results: int = 10) -> List[Dict]:
    """搜索Arxiv论文，返回结构化数据"""
    client = arxiv.Client()

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []
    for result in client.results(search):
        papers.append({
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary,
            "pdf_url": result.pdf_url,
            "published": str(result.published.date()),
            "arxiv_id": result.entry_id.split("/")[-1]
        })

    return papers


if __name__ == "__main__":
    results = search_papers("large language model agent", max_results=3)
    for p in results:
        print(f"标题: {p['title']}")
        print(f"时间: {p['published']}")
        print(f"摘要: {p['abstract'][:150]}...")
        print("-" * 60)