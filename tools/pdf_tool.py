import urllib.request
import tempfile
import os
import pymupdf
from typing import Dict


def download_and_extract(pdf_url: str, arxiv_id: str) -> Dict:
    """
    下载PDF并提取文本内容
    返回包含全文和分页内容的字典
    """
    try:
        # 下载PDF到临时文件
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(pdf_url, headers=headers)

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name
            with urllib.request.urlopen(req, timeout=30) as response:
                tmp.write(response.read())

        # 用PyMuPDF提取文本
        doc = pymupdf.open(tmp_path)
        full_text = ""
        pages = []

        for i, page in enumerate(doc):
            text = page.get_text()
            pages.append({"page": i + 1, "text": text})
            full_text += text

        doc.close()
        os.unlink(tmp_path)  # 删除临时文件

        return {
            "arxiv_id": arxiv_id,
            "full_text": full_text,
            "pages": pages,
            "total_pages": len(pages),
            "char_count": len(full_text)
        }

    except Exception as e:
        return {
            "arxiv_id": arxiv_id,
            "error": str(e),
            "full_text": "",
            "pages": []
        }


if __name__ == "__main__":
    # 用一篇真实论文测试
    test_url = "https://arxiv.org/pdf/1706.03762"  # Attention is All You Need
    print("正在下载论文：Attention is All You Need...")
    result = download_and_extract(test_url, "1706.03762")

    if "error" in result:
        print(f"出错了: {result['error']}")
    else:
        print(f"总页数: {result['total_pages']}")
        print(f"总字符数: {result['char_count']}")
        print(f"前500字:\n{result['full_text'][:500]}")