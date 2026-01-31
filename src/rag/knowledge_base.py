"""
知识库管理模块
支持文档加载、分块、索引和检索
"""

import os
import re
import json
import hashlib
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass
from pathlib import Path

from .vector_store import Document, SearchResult, VectorStore, create_vector_store
from .embeddings import EmbeddingModel, create_embedding_model
from .retriever import VectorRetriever, BM25Retriever, HybridRetriever


@dataclass
class ChunkConfig:
    """分块配置"""
    chunk_size: int = 500  # 块大小（字符数）
    chunk_overlap: int = 100  # 块重叠（字符数）
    separator: str = "\n"  # 分隔符


class TextSplitter:
    """文本分块器"""

    def __init__(self, config: ChunkConfig = None):
        self.config = config or ChunkConfig()

    def split(self, text: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """将文本分割成多个文档块"""
        if not text.strip():
            return []

        chunks = self._split_text(text)
        documents = []

        for i, chunk in enumerate(chunks):
            chunk_metadata = (metadata or {}).copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)

            doc = Document(
                content=chunk.strip(),
                metadata=chunk_metadata
            )
            documents.append(doc)

        return documents

    def _split_text(self, text: str) -> List[str]:
        """实际的文本分割逻辑"""
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.config.chunk_size

            # 如果不是最后一块，尝试在分隔符处切分
            if end < text_len:
                # 在chunk_size范围内找最后一个分隔符
                separator_pos = text.rfind(self.config.separator, start, end)
                if separator_pos > start:
                    end = separator_pos + len(self.config.separator)

            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)

            # 下一块的起始位置（考虑重叠）
            start = end - self.config.chunk_overlap if end < text_len else text_len

        return chunks


class RecursiveTextSplitter(TextSplitter):
    """递归文本分块器（按语义边界分割）"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] = None
    ):
        super().__init__(ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap))
        self.separators = separators or ["\n\n", "\n", "。", ".", " ", ""]

    def _split_text(self, text: str) -> List[str]:
        """递归分割文本"""
        return self._recursive_split(text, self.separators)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """递归分割逻辑"""
        if not text:
            return []

        if len(text) <= self.config.chunk_size:
            return [text]

        # 尝试使用当前分隔符
        if not separators:
            # 没有分隔符了，直接按长度切分
            return self._split_by_length(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        chunks = []
        current_chunk = ""

        for split in splits:
            if separator:
                candidate = current_chunk + (separator if current_chunk else "") + split
            else:
                candidate = current_chunk + split

            if len(candidate) <= self.config.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk)

                # 如果单个split太大，递归处理
                if len(split) > self.config.chunk_size:
                    sub_chunks = self._recursive_split(split, remaining_separators)
                    chunks.extend(sub_chunks[:-1])
                    current_chunk = sub_chunks[-1] if sub_chunks else ""
                else:
                    current_chunk = split

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _split_by_length(self, text: str) -> List[str]:
        """按长度切分"""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.config.chunk_size, len(text))
            chunks.append(text[start:end])
            start = end - self.config.chunk_overlap if end < len(text) else len(text)
        return chunks


class DocumentLoader:
    """文档加载器"""

    @staticmethod
    def load_file(file_path: str, encoding: str = "utf-8") -> str:
        """加载单个文件"""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = path.suffix.lower()

        # 根据文件类型选择加载方式
        if suffix in [".txt", ".md", ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h"]:
            return DocumentLoader._load_text(file_path, encoding)
        elif suffix == ".json":
            return DocumentLoader._load_json(file_path, encoding)
        elif suffix == ".pdf":
            return DocumentLoader._load_pdf(file_path)
        elif suffix in [".doc", ".docx"]:
            return DocumentLoader._load_docx(file_path)
        else:
            # 默认作为文本文件处理
            return DocumentLoader._load_text(file_path, encoding)

    @staticmethod
    def _load_text(file_path: str, encoding: str = "utf-8") -> str:
        """加载文本文件"""
        encodings = [encoding, "utf-8", "gbk", "gb2312", "latin-1"]
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError(f"无法解码文件: {file_path}")

    @staticmethod
    def _load_json(file_path: str, encoding: str = "utf-8") -> str:
        """加载JSON文件"""
        with open(file_path, "r", encoding=encoding) as f:
            data = json.load(f)
        return json.dumps(data, ensure_ascii=False, indent=2)

    @staticmethod
    def _load_pdf(file_path: str) -> str:
        """加载PDF文件"""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            text_parts = []
            for page in reader.pages:
                text_parts.append(page.extract_text())
            return "\n".join(text_parts)
        except ImportError:
            raise ImportError("请安装pypdf: pip install pypdf")

    @staticmethod
    def _load_docx(file_path: str) -> str:
        """加载Word文档"""
        try:
            import docx
            doc = docx.Document(file_path)
            text_parts = []
            for para in doc.paragraphs:
                text_parts.append(para.text)
            return "\n".join(text_parts)
        except ImportError:
            raise ImportError("请安装python-docx: pip install python-docx")

    @staticmethod
    def load_directory(
        dir_path: str,
        extensions: List[str] = None,
        recursive: bool = True
    ) -> List[Dict[str, Any]]:
        """加载目录下的所有文件"""
        extensions = extensions or [".txt", ".md", ".pdf", ".docx", ".json"]
        dir_path = Path(dir_path)

        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {dir_path}")

        files = []
        pattern = "**/*" if recursive else "*"

        for ext in extensions:
            for file_path in dir_path.glob(f"{pattern}{ext}"):
                try:
                    content = DocumentLoader.load_file(str(file_path))
                    files.append({
                        "path": str(file_path),
                        "name": file_path.name,
                        "content": content,
                        "extension": ext
                    })
                except Exception as e:
                    print(f"警告: 无法加载文件 {file_path}: {e}")

        return files


class KnowledgeBase:
    """知识库"""

    def __init__(
        self,
        name: str = "default",
        embedding_model: EmbeddingModel = None,
        vector_store: VectorStore = None,
        retriever_type: str = "hybrid",  # vector, bm25, hybrid
        persist_dir: str = None
    ):
        self.name = name
        self.persist_dir = persist_dir or f"./data/knowledge_base/{name}"

        # 初始化Embedding模型
        self.embedding_model = embedding_model or create_embedding_model(provider="simple")

        # 初始化向量存储
        self.vector_store = vector_store or create_vector_store(
            store_type="memory",
            dimension=self.embedding_model.dimension
        )

        # 初始化检索器
        self.retriever_type = retriever_type
        self._init_retriever()

        # 文本分块器
        self.text_splitter = RecursiveTextSplitter(chunk_size=500, chunk_overlap=100)

        # 统计信息
        self.stats = {
            "total_documents": 0,
            "total_chunks": 0
        }

        print(f"✅ 知识库 '{name}' 初始化完成")
        print(f"   - Embedding模型: {self.embedding_model.model_name}")
        print(f"   - 向量维度: {self.embedding_model.dimension}")
        print(f"   - 检索类型: {retriever_type}")

    def _init_retriever(self):
        """初始化检索器"""
        self.vector_retriever = VectorRetriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model
        )
        self.bm25_retriever = BM25Retriever()

        if self.retriever_type == "hybrid":
            self.retriever = HybridRetriever(
                vector_retriever=self.vector_retriever,
                bm25_retriever=self.bm25_retriever,
                vector_weight=0.7,
                bm25_weight=0.3
            )
        elif self.retriever_type == "bm25":
            self.retriever = self.bm25_retriever
        else:
            self.retriever = self.vector_retriever

    def add_text(
        self,
        text: str,
        metadata: Dict[str, Any] = None,
        chunk: bool = True
    ) -> List[str]:
        """添加文本到知识库"""
        if chunk:
            documents = self.text_splitter.split(text, metadata)
        else:
            documents = [Document(content=text, metadata=metadata or {})]

        ids = self.retriever.add_documents(documents)

        self.stats["total_documents"] += 1
        self.stats["total_chunks"] += len(documents)

        return ids

    def add_file(
        self,
        file_path: str,
        metadata: Dict[str, Any] = None,
        chunk: bool = True
    ) -> List[str]:
        """添加文件到知识库"""
        content = DocumentLoader.load_file(file_path)

        file_metadata = (metadata or {}).copy()
        file_metadata["source"] = file_path
        file_metadata["filename"] = Path(file_path).name

        return self.add_text(content, file_metadata, chunk)

    def add_directory(
        self,
        dir_path: str,
        extensions: List[str] = None,
        recursive: bool = True,
        chunk: bool = True
    ) -> Dict[str, List[str]]:
        """添加目录下的所有文件"""
        files = DocumentLoader.load_directory(dir_path, extensions, recursive)

        results = {}
        for file_info in files:
            try:
                ids = self.add_text(
                    file_info["content"],
                    metadata={
                        "source": file_info["path"],
                        "filename": file_info["name"]
                    },
                    chunk=chunk
                )
                results[file_info["path"]] = ids
                print(f"  ✅ 已添加: {file_info['name']} ({len(ids)} chunks)")
            except Exception as e:
                print(f"  ❌ 添加失败: {file_info['name']}: {e}")
                results[file_info["path"]] = []

        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_func: Callable[[Document], bool] = None
    ) -> List[SearchResult]:
        """搜索知识库"""
        results = self.retriever.retrieve(query, top_k=top_k * 2 if filter_func else top_k)

        if filter_func:
            results = [r for r in results if filter_func(r.document)][:top_k]

        return results

    def search_with_context(
        self,
        query: str,
        top_k: int = 5,
        context_window: int = 1
    ) -> List[Dict[str, Any]]:
        """搜索并返回上下文"""
        results = self.search(query, top_k=top_k)

        enriched_results = []
        for result in results:
            context = {
                "content": result.document.content,
                "score": result.score,
                "metadata": result.document.metadata,
                "context_before": [],
                "context_after": []
            }

            # 如果有chunk_index，尝试获取上下文
            chunk_index = result.document.metadata.get("chunk_index")
            if chunk_index is not None and context_window > 0:
                # 这里需要实现获取相邻chunk的逻辑
                pass

            enriched_results.append(context)

        return enriched_results

    def get_relevant_context(self, query: str, max_tokens: int = 2000) -> str:
        """获取相关上下文（用于RAG）"""
        results = self.search(query, top_k=10)

        context_parts = []
        current_tokens = 0

        for result in results:
            # 估算token数量（粗略估计：中文1字符约1.5token，英文1词约1token）
            estimated_tokens = len(result.document.content) * 1.5

            if current_tokens + estimated_tokens > max_tokens:
                break

            context_parts.append(result.document.content)
            current_tokens += estimated_tokens

        return "\n\n---\n\n".join(context_parts)

    def save(self, path: str = None):
        """保存知识库"""
        save_path = path or os.path.join(self.persist_dir, "vector_store")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        self.vector_store.save(save_path)

        # 保存元数据
        metadata = {
            "name": self.name,
            "stats": self.stats,
            "retriever_type": self.retriever_type
        }

        with open(os.path.join(self.persist_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"✅ 知识库已保存到: {self.persist_dir}")

    def load(self, path: str = None):
        """加载知识库"""
        load_path = path or os.path.join(self.persist_dir, "vector_store")

        self.vector_store.load(load_path)

        # 加载元数据
        metadata_path = os.path.join(self.persist_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.stats = metadata.get("stats", self.stats)

        print(f"✅ 知识库已从 {self.persist_dir} 加载")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "name": self.name,
            "total_documents": self.stats["total_documents"],
            "total_chunks": self.stats["total_chunks"],
            "vector_count": self.vector_store.count(),
            "embedding_model": self.embedding_model.model_name,
            "retriever_type": self.retriever_type
        }
