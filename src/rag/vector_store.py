"""
向量存储模块
支持多种向量存储后端：FAISS、Chroma、内存存储
"""

import os
import json
import pickle
import uuid
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np


@dataclass
class Document:
    """文档对象"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", datetime.now().isoformat())
        )


@dataclass
class SearchResult:
    """搜索结果"""
    document: Document
    score: float
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document": self.document.to_dict(),
            "score": self.score,
            "rank": self.rank
        }


class VectorStore(ABC):
    """向量存储基类"""

    @abstractmethod
    def add(self, documents: List[Document]) -> List[str]:
        """添加文档"""
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[SearchResult]:
        """向量搜索"""
        pass

    @abstractmethod
    def delete(self, doc_ids: List[str]) -> bool:
        """删除文档"""
        pass

    @abstractmethod
    def get(self, doc_id: str) -> Optional[Document]:
        """获取文档"""
        pass

    @abstractmethod
    def count(self) -> int:
        """文档数量"""
        pass

    @abstractmethod
    def save(self, path: str):
        """保存到磁盘"""
        pass

    @abstractmethod
    def load(self, path: str):
        """从磁盘加载"""
        pass


class InMemoryVectorStore(VectorStore):
    """内存向量存储（适合小规模数据）"""

    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        self.documents: Dict[str, Document] = {}
        self.embeddings: Dict[str, np.ndarray] = {}

    def add(self, documents: List[Document]) -> List[str]:
        """添加文档"""
        ids = []
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"文档 {doc.id} 缺少embedding")

            self.documents[doc.id] = doc
            self.embeddings[doc.id] = np.array(doc.embedding)
            ids.append(doc.id)

        return ids

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[SearchResult]:
        """向量搜索（余弦相似度）"""
        if not self.documents:
            return []

        query_vec = np.array(query_embedding)
        query_norm = np.linalg.norm(query_vec)

        if query_norm == 0:
            return []

        query_vec = query_vec / query_norm

        scores = []
        for doc_id, doc_vec in self.embeddings.items():
            doc_norm = np.linalg.norm(doc_vec)
            if doc_norm > 0:
                similarity = np.dot(query_vec, doc_vec / doc_norm)
                scores.append((doc_id, float(similarity)))

        # 按相似度排序
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (doc_id, score) in enumerate(scores[:top_k]):
            results.append(SearchResult(
                document=self.documents[doc_id],
                score=score,
                rank=rank + 1
            ))

        return results

    def delete(self, doc_ids: List[str]) -> bool:
        """删除文档"""
        for doc_id in doc_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
                del self.embeddings[doc_id]
        return True

    def get(self, doc_id: str) -> Optional[Document]:
        """获取文档"""
        return self.documents.get(doc_id)

    def count(self) -> int:
        """文档数量"""
        return len(self.documents)

    def save(self, path: str):
        """保存到磁盘"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        data = {
            "dimension": self.dimension,
            "documents": {
                doc_id: {
                    "doc": doc.to_dict(),
                    "embedding": self.embeddings[doc_id].tolist()
                }
                for doc_id, doc in self.documents.items()
            }
        }

        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str):
        """从磁盘加载"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")

        with open(path, "rb") as f:
            data = pickle.load(f)

        self.dimension = data["dimension"]
        self.documents = {}
        self.embeddings = {}

        for doc_id, item in data["documents"].items():
            doc = Document.from_dict(item["doc"])
            doc.embedding = item["embedding"]
            self.documents[doc_id] = doc
            self.embeddings[doc_id] = np.array(item["embedding"])


class FAISSVectorStore(VectorStore):
    """FAISS向量存储（适合大规模数据）"""

    def __init__(self, dimension: int = 1536, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.documents: Dict[str, Document] = {}
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}
        self.current_idx = 0

        try:
            import faiss
            self.faiss = faiss
            self._init_index()
        except ImportError:
            raise ImportError("请安装faiss: pip install faiss-cpu 或 faiss-gpu")

    def _init_index(self):
        """初始化FAISS索引"""
        if self.index_type == "flat":
            # 精确搜索（L2距离）
            self.index = self.faiss.IndexFlatIP(self.dimension)  # 内积（余弦相似度需要归一化）
        elif self.index_type == "ivf":
            # IVF索引（适合大规模数据）
            quantizer = self.faiss.IndexFlatIP(self.dimension)
            self.index = self.faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        elif self.index_type == "hnsw":
            # HNSW索引（高效近似搜索）
            self.index = self.faiss.IndexHNSWFlat(self.dimension, 32)
        else:
            raise ValueError(f"未知的索引类型: {self.index_type}")

    def add(self, documents: List[Document]) -> List[str]:
        """添加文档"""
        ids = []
        embeddings = []

        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"文档 {doc.id} 缺少embedding")

            # L2归一化（用于余弦相似度）
            vec = np.array(doc.embedding, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm

            embeddings.append(vec)

            self.documents[doc.id] = doc
            self.id_to_idx[doc.id] = self.current_idx
            self.idx_to_id[self.current_idx] = doc.id
            ids.append(doc.id)
            self.current_idx += 1

        # 批量添加到FAISS索引
        embeddings_array = np.array(embeddings, dtype=np.float32)
        self.index.add(embeddings_array)

        return ids

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[SearchResult]:
        """向量搜索"""
        if self.index.ntotal == 0:
            return []

        # L2归一化
        query_vec = np.array([query_embedding], dtype=np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        # FAISS搜索
        scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0:  # FAISS返回-1表示无效结果
                continue

            doc_id = self.idx_to_id.get(int(idx))
            if doc_id and doc_id in self.documents:
                results.append(SearchResult(
                    document=self.documents[doc_id],
                    score=float(score),
                    rank=rank + 1
                ))

        return results

    def delete(self, doc_ids: List[str]) -> bool:
        """删除文档（FAISS不支持直接删除，标记删除）"""
        for doc_id in doc_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
                # 注意：FAISS索引中的向量不会被真正删除，需要重建索引
        return True

    def get(self, doc_id: str) -> Optional[Document]:
        """获取文档"""
        return self.documents.get(doc_id)

    def count(self) -> int:
        """文档数量"""
        return len(self.documents)

    def save(self, path: str):
        """保存到磁盘"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        # 保存FAISS索引
        self.faiss.write_index(self.index, path + ".faiss")

        # 保存元数据
        metadata = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "documents": {doc_id: doc.to_dict() for doc_id, doc in self.documents.items()},
            "id_to_idx": self.id_to_idx,
            "idx_to_id": {str(k): v for k, v in self.idx_to_id.items()},
            "current_idx": self.current_idx
        }

        with open(path + ".meta", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """从磁盘加载"""
        # 加载FAISS索引
        self.index = self.faiss.read_index(path + ".faiss")

        # 加载元数据
        with open(path + ".meta", "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.dimension = metadata["dimension"]
        self.index_type = metadata["index_type"]
        self.documents = {
            doc_id: Document.from_dict(doc_data)
            for doc_id, doc_data in metadata["documents"].items()
        }
        self.id_to_idx = metadata["id_to_idx"]
        self.idx_to_id = {int(k): v for k, v in metadata["idx_to_id"].items()}
        self.current_idx = metadata["current_idx"]


def create_vector_store(
    store_type: str = "memory",
    dimension: int = 1536,
    **kwargs
) -> VectorStore:
    """创建向量存储

    Args:
        store_type: 存储类型 (memory, faiss)
        dimension: 向量维度
        **kwargs: 其他参数

    Returns:
        VectorStore实例
    """
    if store_type == "memory":
        return InMemoryVectorStore(dimension=dimension)
    elif store_type == "faiss":
        return FAISSVectorStore(dimension=dimension, **kwargs)
    else:
        raise ValueError(f"未知的存储类型: {store_type}")
