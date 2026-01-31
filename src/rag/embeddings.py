"""
Embedding模型封装
支持多种Embedding后端：DashScope、OpenAI、本地模型
"""

import os
import hashlib
import json
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class EmbeddingResult:
    """Embedding结果"""
    text: str
    embedding: List[float]
    model: str
    dimension: int


class EmbeddingModel(ABC):
    """Embedding模型基类"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度"""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """模型名称"""
        pass

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """单文本Embedding"""
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量Embedding"""
        pass

    def embed_with_cache(self, text: str, cache: Dict[str, List[float]] = None) -> List[float]:
        """带缓存的Embedding"""
        if cache is None:
            return self.embed(text)

        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in cache:
            return cache[cache_key]

        embedding = self.embed(text)
        cache[cache_key] = embedding
        return embedding


class DashScopeEmbedding(EmbeddingModel):
    """通义千问Embedding模型"""

    def __init__(self, model: str = "text-embedding-v2"):
        self.model = model
        self._dimension = 1536  # text-embedding-v2的维度

        try:
            import dashscope
            self.dashscope = dashscope
        except ImportError:
            raise ImportError("请安装dashscope: pip install dashscope")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"dashscope/{self.model}"

    def embed(self, text: str) -> List[float]:
        """单文本Embedding"""
        from dashscope import TextEmbedding

        response = TextEmbedding.call(
            model=self.model,
            input=text
        )

        if response.status_code == 200:
            return response.output['embeddings'][0]['embedding']
        else:
            raise Exception(f"Embedding失败: {response.message}")

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量Embedding"""
        from dashscope import TextEmbedding

        # DashScope支持批量处理，但有数量限制
        batch_size = 25
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = TextEmbedding.call(
                model=self.model,
                input=batch
            )

            if response.status_code == 200:
                embeddings = [e['embedding'] for e in response.output['embeddings']]
                all_embeddings.extend(embeddings)
            else:
                raise Exception(f"Embedding失败: {response.message}")

        return all_embeddings


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI Embedding模型"""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self._dimension = 1536 if "small" in model else 3072

        try:
            from openai import OpenAI
            self.client = OpenAI()
        except ImportError:
            raise ImportError("请安装openai: pip install openai")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"openai/{self.model}"

    def embed(self, text: str) -> List[float]:
        """单文本Embedding"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量Embedding"""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [e.embedding for e in response.data]


class LocalEmbedding(EmbeddingModel):
    """本地Embedding模型（使用sentence-transformers）"""

    def __init__(self, model: str = "shibing624/text2vec-base-chinese"):
        self.model_path = model

        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model)
            self._dimension = self.model.get_sentence_embedding_dimension()
        except ImportError:
            raise ImportError("请安装sentence-transformers: pip install sentence-transformers")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"local/{self.model_path}"

    def embed(self, text: str) -> List[float]:
        """单文本Embedding"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量Embedding"""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


class SimpleEmbedding(EmbeddingModel):
    """简单的TF-IDF风格Embedding（无需外部依赖，用于演示）"""

    def __init__(self, dimension: int = 768):
        self._dimension = dimension
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return "simple/tfidf-like"

    def _tokenize(self, text: str) -> List[str]:
        """简单分词"""
        try:
            import jieba
            return list(jieba.cut(text))
        except ImportError:
            # 如果没有jieba，使用简单的字符级分词
            return list(text)

    def _text_to_hash_vector(self, text: str) -> List[float]:
        """将文本转换为哈希向量"""
        tokens = self._tokenize(text)
        vector = np.zeros(self._dimension)

        for token in tokens:
            # 使用哈希函数将token映射到向量维度
            hash_val = int(hashlib.md5(token.encode()).hexdigest(), 16)
            idx = hash_val % self._dimension
            vector[idx] += 1

        # L2归一化
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector.tolist()

    def embed(self, text: str) -> List[float]:
        """单文本Embedding"""
        return self._text_to_hash_vector(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量Embedding"""
        return [self._text_to_hash_vector(text) for text in texts]


def create_embedding_model(
    provider: str = "dashscope",
    model: str = None,
    **kwargs
) -> EmbeddingModel:
    """创建Embedding模型

    Args:
        provider: 提供商 (dashscope, openai, local, simple)
        model: 模型名称
        **kwargs: 其他参数

    Returns:
        EmbeddingModel实例
    """
    if provider == "dashscope":
        return DashScopeEmbedding(model=model or "text-embedding-v2")
    elif provider == "openai":
        return OpenAIEmbedding(model=model or "text-embedding-3-small")
    elif provider == "local":
        return LocalEmbedding(model=model or "shibing624/text2vec-base-chinese")
    elif provider == "simple":
        return SimpleEmbedding(dimension=kwargs.get("dimension", 768))
    else:
        raise ValueError(f"未知的Embedding提供商: {provider}")
