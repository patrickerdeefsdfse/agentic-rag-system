"""
检索器模块
支持向量检索、BM25检索、混合检索
"""

import re
import math
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
from collections import Counter

from .vector_store import VectorStore, Document, SearchResult
from .embeddings import EmbeddingModel


class Retriever(ABC):
    """检索器基类"""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """检索文档"""
        pass

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> List[str]:
        """添加文档"""
        pass


class VectorRetriever(Retriever):
    """向量检索器"""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """向量检索"""
        query_embedding = self.embedding_model.embed(query)
        return self.vector_store.search(query_embedding, top_k=top_k)

    def add_documents(self, documents: List[Document]) -> List[str]:
        """添加文档（自动计算embedding）"""
        # 提取文档内容
        texts = [doc.content for doc in documents]

        # 批量计算embedding
        embeddings = self.embedding_model.embed_batch(texts)

        # 设置embedding
        for doc, embedding in zip(documents, embeddings):
            doc.embedding = embedding

        # 添加到向量存储
        return self.vector_store.add(documents)


class BM25Retriever(Retriever):
    """BM25检索器"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: Dict[str, Document] = {}
        self.doc_freqs: Dict[str, int] = {}  # 词文档频率
        self.doc_lengths: Dict[str, int] = {}  # 文档长度
        self.avg_doc_length: float = 0
        self.corpus_size: int = 0
        self.inverted_index: Dict[str, List[Tuple[str, int]]] = {}  # 倒排索引

    def _tokenize(self, text: str) -> List[str]:
        """分词"""
        try:
            import jieba
            tokens = list(jieba.cut(text))
        except ImportError:
            # 简单的中英文分词
            tokens = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', text.lower())

        # 过滤停用词和短词
        stopwords = {'的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'under', 'again', 'further', 'then', 'once'}
        return [t for t in tokens if t not in stopwords and len(t) > 1]

    def add_documents(self, documents: List[Document]) -> List[str]:
        """添加文档"""
        ids = []

        for doc in documents:
            self.documents[doc.id] = doc
            tokens = self._tokenize(doc.content)
            self.doc_lengths[doc.id] = len(tokens)

            # 统计词频
            token_counts = Counter(tokens)

            # 更新倒排索引
            for token, count in token_counts.items():
                if token not in self.inverted_index:
                    self.inverted_index[token] = []
                    self.doc_freqs[token] = 0
                self.inverted_index[token].append((doc.id, count))
                self.doc_freqs[token] += 1

            ids.append(doc.id)

        # 更新统计信息
        self.corpus_size = len(self.documents)
        if self.corpus_size > 0:
            self.avg_doc_length = sum(self.doc_lengths.values()) / self.corpus_size

        return ids

    def _calculate_bm25(self, query_tokens: List[str], doc_id: str) -> float:
        """计算BM25分数"""
        score = 0.0
        doc_length = self.doc_lengths.get(doc_id, 0)

        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            # 查找文档中的词频
            tf = 0
            for did, count in self.inverted_index[token]:
                if did == doc_id:
                    tf = count
                    break

            if tf == 0:
                continue

            # IDF
            df = self.doc_freqs.get(token, 0)
            idf = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1)

            # BM25公式
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
            score += idf * numerator / denominator

        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """BM25检索"""
        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # 找出包含查询词的候选文档
        candidate_docs = set()
        for token in query_tokens:
            if token in self.inverted_index:
                for doc_id, _ in self.inverted_index[token]:
                    candidate_docs.add(doc_id)

        # 计算BM25分数
        scores = []
        for doc_id in candidate_docs:
            score = self._calculate_bm25(query_tokens, doc_id)
            if score > 0:
                scores.append((doc_id, score))

        # 排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 构建结果
        results = []
        for rank, (doc_id, score) in enumerate(scores[:top_k]):
            results.append(SearchResult(
                document=self.documents[doc_id],
                score=score,
                rank=rank + 1
            ))

        return results


class HybridRetriever(Retriever):
    """混合检索器（向量检索 + BM25）"""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def add_documents(self, documents: List[Document]) -> List[str]:
        """添加文档到两个检索器"""
        vector_ids = self.vector_retriever.add_documents(documents)
        self.bm25_retriever.add_documents(documents)
        return vector_ids

    def retrieve(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """混合检索"""
        # 获取更多候选结果用于融合
        k = top_k * 3

        vector_results = self.vector_retriever.retrieve(query, top_k=k)
        bm25_results = self.bm25_retriever.retrieve(query, top_k=k)

        # 归一化分数
        vector_scores = self._normalize_scores(vector_results)
        bm25_scores = self._normalize_scores(bm25_results)

        # 融合分数
        combined_scores: Dict[str, Tuple[Document, float]] = {}

        for doc_id, (doc, score) in vector_scores.items():
            combined_scores[doc_id] = (doc, score * self.vector_weight)

        for doc_id, (doc, score) in bm25_scores.items():
            if doc_id in combined_scores:
                existing_doc, existing_score = combined_scores[doc_id]
                combined_scores[doc_id] = (existing_doc, existing_score + score * self.bm25_weight)
            else:
                combined_scores[doc_id] = (doc, score * self.bm25_weight)

        # 排序并返回
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1][1],
            reverse=True
        )

        results = []
        for rank, (doc_id, (doc, score)) in enumerate(sorted_results[:top_k]):
            results.append(SearchResult(
                document=doc,
                score=score,
                rank=rank + 1
            ))

        return results

    def _normalize_scores(self, results: List[SearchResult]) -> Dict[str, Tuple[Document, float]]:
        """归一化分数到[0,1]"""
        if not results:
            return {}

        max_score = max(r.score for r in results)
        min_score = min(r.score for r in results)
        score_range = max_score - min_score

        normalized = {}
        for r in results:
            if score_range > 0:
                norm_score = (r.score - min_score) / score_range
            else:
                norm_score = 1.0
            normalized[r.document.id] = (r.document, norm_score)

        return normalized


class ReRanker:
    """重排序器（使用交叉编码器）"""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
        except ImportError:
            self.model = None
            print("警告: 未安装sentence-transformers，重排序功能不可用")

    def rerank(self, query: str, results: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        """重排序"""
        if self.model is None or not results:
            return results[:top_k]

        # 构建查询-文档对
        pairs = [(query, r.document.content) for r in results]

        # 计算交叉编码器分数
        scores = self.model.predict(pairs)

        # 按新分数排序
        scored_results = list(zip(results, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # 返回重排序后的结果
        reranked = []
        for rank, (result, score) in enumerate(scored_results[:top_k]):
            reranked.append(SearchResult(
                document=result.document,
                score=float(score),
                rank=rank + 1
            ))

        return reranked
