import chromadb
from chromadb.utils import embedding_functions
import os
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()


class PaperVectorStore:
    """论文向量数据库：存储和检索论文内容"""

    def __init__(self, collection_name: str = "papers"):
        # 使用本地持久化存储
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # 使用默认embedding函数（本地运行，不需要额外API）
        self.ef = embedding_functions.DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef
        )

    def add_paper(self, paper: Dict, chunks: List[str]) -> None:
        """将论文分块存入向量数据库"""
        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            ids.append(f"{paper['arxiv_id']}_chunk_{i}")
            documents.append(chunk)
            metadatas.append({
                "arxiv_id": paper["arxiv_id"],
                "title": paper.get("title", ""),
                "chunk_index": i
            })

        if ids:
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            print(f"已存入 {len(ids)} 个文本块：{paper.get('title', paper['arxiv_id'])}")

    def search(self, query: str, n_results: int = 5) -> List[Dict]:
        """语义搜索相关内容"""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )

        output = []
        for i, doc in enumerate(results["documents"][0]):
            output.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })
        return output

    def chunk_text(self, text: str, chunk_size: int = 1000) -> List[str]:
        """把长文本切成小块"""
        chunks = []
        for i in range(0, len(text), chunk_size):
            chunks.append(text[i:i + chunk_size])
        return chunks


if __name__ == "__main__":
    store = PaperVectorStore()

    # 测试存入一段文字
    fake_paper = {"arxiv_id": "test_001", "title": "Test Paper"}
    fake_text = "Attention mechanism allows models to focus on relevant parts of input. " * 20
    chunks = store.chunk_text(fake_text)
    store.add_paper(fake_paper, chunks)

    # 测试语义搜索
    results = store.search("how does attention work", n_results=2)
    print(f"\n搜索结果：")
    for r in results:
        print(f"相关度: {1 - r['distance']:.2f}")
        print(f"内容: {r['text'][:100]}...")