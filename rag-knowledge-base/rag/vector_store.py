import sys
import os
import requests
import uuid
from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# 自动把项目根目录加入Python路径，解决ModuleNotFoundError
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    VOLC_API_KEY_EMBEDDING,
    VOLC_EMBEDDING_MODEL,
    VOLC_BASE_URL,
    CHROMA_PERSIST_DIRECTORY,
    COLLECTION_NAME
)


# 自定义火山方舟嵌入类，兼容LangChain
class VolcEmbeddings(Embeddings):
    def __init__(self, api_key: str, model: str, base_url: str):
        self.api_key = api_key
        self.model = model
        self.embedding_url = f"{base_url}/embeddings/multimodal"

    def _embed(self, text: str):
        """调用火山方舟嵌入接口生成向量"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": self.model,
            "input": [{"type": "text", "text": text}]
        }
        resp = requests.post(self.embedding_url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        resp_json = resp.json()
        
        # 兼容两种API结构
        if "data" not in resp_json:
            raise RuntimeError(f"API响应无data字段，完整响应: {resp_json}")
        data = resp_json["data"]
        if isinstance(data, list):
            return data[0]["embedding"]
        elif isinstance(data, dict):
            return data["embedding"]
        else:
            raise RuntimeError(f"API响应data类型错误，完整响应: {resp_json}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档向量"""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """生成查询向量"""
        return self._embed(text)


class VectorStoreManager:
    def __init__(self):
        # 初始化嵌入模型
        self.embedding_function = VolcEmbeddings(
            api_key=VOLC_API_KEY_EMBEDDING,
            model=VOLC_EMBEDDING_MODEL,
            base_url=VOLC_BASE_URL
        )
        
        # 初始化向量数据库（直接指定嵌入函数，Chroma会自动调用）
        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embedding_function,
            persist_directory=CHROMA_PERSIST_DIRECTORY
        )

    def add_documents(self, documents: List[Document]):
        """添加文档到向量库（使用Chroma原生支持的add_documents方法）"""
        print(f"📊 正在添加 {len(documents)} 个文档到向量库...")
        # 直接调用add_documents，Chroma会自动使用embedding_function生成向量
        self.vector_store.add_documents(documents=documents)
        print(f"✅ 成功添加 {len(documents)} 个文档到向量库")

    def as_retriever(self, search_kwargs=None):
        """获取检索器"""
        if search_kwargs is None:
            search_kwargs = {"k": 4}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)