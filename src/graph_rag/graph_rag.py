"""
GraphRAG核心模块
整合实体抽取、知识图谱、社区检测和检索
参考: Microsoft GraphRAG - From Local to Global
"""

import os
import json
from typing import List, Optional, Dict, Any, Tuple

from .entity_extractor import EntityExtractor, Entity, Relationship
from .knowledge_graph import KnowledgeGraph
from .community_detector import CommunityDetector, Community
from .graph_retriever import GraphRetriever, GraphSearchResult


class GraphRAG:
    """GraphRAG - 知识图谱增强的RAG系统

    核心优势:
    1. 全局理解：通过社区检测实现对知识的全局把握
    2. 多跳推理：通过图结构实现实体间的关联推理
    3. 结构化知识：实体-关系表示比纯向量更精确

    工作流程:
    1. Indexing Phase: 文本 → 实体抽取 → 知识图谱 → 社区检测 → 摘要生成
    2. Query Phase: 查询 → 路由(Local/Global) → 检索 → 生成答案
    """

    def __init__(
        self,
        llm=None,
        persist_dir: str = None,
        auto_community_detection: bool = True
    ):
        """
        Args:
            llm: LLM模型（用于实体抽取和摘要生成）
            persist_dir: 持久化目录
            auto_community_detection: 是否自动进行社区检测
        """
        self.llm = llm
        self.persist_dir = persist_dir or "./data/graph_rag"
        self.auto_community = auto_community_detection

        # 核心组件
        self.entity_extractor = EntityExtractor(llm=llm)
        self.knowledge_graph = KnowledgeGraph()
        self.community_detector = CommunityDetector(llm=llm)
        self.communities: Dict[int, List[Community]] = {}

        # 检索器（在索引完成后初始化）
        self.retriever: Optional[GraphRetriever] = None

        # 统计信息
        self.stats = {
            "total_documents": 0,
            "total_entities": 0,
            "total_relationships": 0,
            "total_communities": 0
        }

        print("✅ GraphRAG初始化完成")

    def index_text(self, text: str, metadata: Dict[str, Any] = None) -> Dict[str, int]:
        """索引单个文本

        Args:
            text: 输入文本
            metadata: 元数据

        Returns:
            抽取统计信息
        """
        # 1. 实体和关系抽取
        entities, relationships = self.entity_extractor.extract(text)

        # 2. 添加到知识图谱
        self.knowledge_graph.add_entities_and_relationships(entities, relationships)

        # 更新统计
        self.stats["total_documents"] += 1
        self.stats["total_entities"] += len(entities)
        self.stats["total_relationships"] += len(relationships)

        return {
            "entities": len(entities),
            "relationships": len(relationships)
        }

    def index_texts(self, texts: List[str]) -> Dict[str, int]:
        """批量索引文本"""
        total_entities = 0
        total_relationships = 0

        for i, text in enumerate(texts):
            result = self.index_text(text)
            total_entities += result["entities"]
            total_relationships += result["relationships"]

            if (i + 1) % 10 == 0:
                print(f"  已处理 {i + 1}/{len(texts)} 个文档...")

        return {
            "documents": len(texts),
            "entities": total_entities,
            "relationships": total_relationships
        }

    def build_communities(self, max_levels: int = 3) -> Dict[int, int]:
        """构建社区结构

        Returns:
            每个层级的社区数量
        """
        print("🔍 开始社区检测...")

        # 检测社区
        self.communities = self.community_detector.detect_communities(
            self.knowledge_graph,
            max_levels=max_levels
        )

        # 生成社区摘要
        for level, level_communities in self.communities.items():
            self.community_detector.generate_community_summaries(
                self.knowledge_graph,
                level_communities
            )

        # 更新统计
        total_communities = sum(len(c) for c in self.communities.values())
        self.stats["total_communities"] = total_communities

        # 初始化检索器
        self._init_retriever()

        result = {level: len(comms) for level, comms in self.communities.items()}
        print(f"✅ 社区检测完成: {result}")

        return result

    def _init_retriever(self):
        """初始化检索器"""
        self.retriever = GraphRetriever(
            knowledge_graph=self.knowledge_graph,
            communities=self.communities,
            llm=self.llm
        )

    def query(
        self,
        question: str,
        search_type: str = "auto",  # auto, local, global
        top_k: int = 5
    ) -> Tuple[str, GraphSearchResult]:
        """查询知识图谱

        Args:
            question: 问题
            search_type: 搜索类型
            top_k: 返回数量

        Returns:
            (答案, 搜索结果)
        """
        if self.retriever is None:
            self._init_retriever()

        # 1. 检索相关内容
        if search_type == "auto":
            search_result = self.retriever.hybrid_search(question, top_k=top_k)
        elif search_type == "local":
            search_result = self.retriever.local_search(question, top_k=top_k)
        elif search_type == "global":
            search_result = self.retriever.global_search(question, top_k=top_k)
        else:
            search_result = self.retriever.hybrid_search(question, top_k=top_k)

        # 2. 生成答案
        context = search_result.to_context_string()

        if self.llm is not None:
            answer = self._generate_answer(question, context, search_result.search_type)
        else:
            answer = f"基于知识图谱检索到以下信息:\n\n{context}"

        return answer, search_result

    def _generate_answer(
        self,
        question: str,
        context: str,
        search_type: str
    ) -> str:
        """生成答案"""
        from src.llm import Message

        if search_type == "global":
            prompt = f"""请根据以下知识图谱的全局信息回答问题。

【知识图谱信息】
{context}

【问题】
{question}

请基于上述信息给出全面、综合的回答。如果信息不足，请明确指出。"""
        else:
            prompt = f"""请根据以下知识图谱中的实体和关系回答问题。

【相关知识】
{context}

【问题】
{question}

请基于上述实体和关系给出准确的回答。如果需要推理，请说明推理过程。"""

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content.strip()

    def get_entity_info(self, entity_name: str, hop: int = 1) -> Dict[str, Any]:
        """获取实体详细信息"""
        entity = self.knowledge_graph.get_entity_by_name(entity_name)
        if not entity:
            return {"error": f"实体 '{entity_name}' 不存在"}

        node_id = self.knowledge_graph.name_to_id.get(entity_name.lower())
        if not node_id:
            return {"error": "无法找到节点"}

        # 获取子图
        entities, relationships = self.knowledge_graph.get_subgraph(node_id, hop=hop)

        return {
            "entity": entity.to_dict(),
            "neighbors": [e.to_dict() for e in entities if e.id != entity.id],
            "relationships": [r.to_dict() for r in relationships]
        }

    def get_path(self, entity1: str, entity2: str) -> Dict[str, Any]:
        """获取两个实体之间的路径"""
        id1 = self.knowledge_graph.name_to_id.get(entity1.lower())
        id2 = self.knowledge_graph.name_to_id.get(entity2.lower())

        if not id1 or not id2:
            return {"error": "实体不存在"}

        path = self.knowledge_graph.get_shortest_path(id1, id2)

        if not path:
            return {"error": "实体之间没有连接路径"}

        path_entities = []
        for node_id in path:
            node = self.knowledge_graph.get_node(node_id)
            if node:
                path_entities.append(node.entity.to_dict())

        return {
            "path": path,
            "path_entities": path_entities,
            "length": len(path)
        }

    def save(self, path: str = None):
        """保存GraphRAG"""
        save_dir = path or self.persist_dir
        os.makedirs(save_dir, exist_ok=True)

        # 保存知识图谱
        self.knowledge_graph.save(os.path.join(save_dir, "knowledge_graph.json"))

        # 保存社区
        communities_data = {}
        for level, comms in self.communities.items():
            communities_data[str(level)] = [c.to_dict() for c in comms]

        with open(os.path.join(save_dir, "communities.json"), "w", encoding="utf-8") as f:
            json.dump(communities_data, f, ensure_ascii=False, indent=2)

        # 保存元数据
        metadata = {
            "stats": self.stats
        }
        with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"✅ GraphRAG已保存到: {save_dir}")

    def load(self, path: str = None):
        """加载GraphRAG"""
        load_dir = path or self.persist_dir

        # 加载知识图谱
        self.knowledge_graph.load(os.path.join(load_dir, "knowledge_graph.json"))

        # 加载社区
        communities_path = os.path.join(load_dir, "communities.json")
        if os.path.exists(communities_path):
            with open(communities_path, "r", encoding="utf-8") as f:
                communities_data = json.load(f)

            self.communities = {}
            for level_str, comms_data in communities_data.items():
                level = int(level_str)
                self.communities[level] = [
                    Community(
                        id=c["id"],
                        level=c["level"],
                        member_ids=set(c["member_ids"]),
                        summary=c.get("summary", ""),
                        title=c.get("title", ""),
                        parent_id=c.get("parent_id"),
                        child_ids=c.get("child_ids", [])
                    )
                    for c in comms_data
                ]

        # 加载元数据
        metadata_path = os.path.join(load_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            self.stats = metadata.get("stats", self.stats)

        # 初始化检索器
        self._init_retriever()

        print(f"✅ GraphRAG已从 {load_dir} 加载")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        graph_stats = self.knowledge_graph.get_stats()
        return {
            **self.stats,
            **graph_stats
        }

    def visualize(self, output_path: str = None):
        """可视化知识图谱"""
        self.knowledge_graph.visualize(output_path)


class HybridRAG:
    """混合RAG - 结合向量检索和图检索

    融合Native RAG和GraphRAG的优势：
    - Native RAG: 语义相似度匹配，适合开放域问题
    - GraphRAG: 结构化知识，适合需要推理的问题
    """

    def __init__(
        self,
        knowledge_base=None,  # Native RAG的知识库
        graph_rag: GraphRAG = None,
        llm=None,
        vector_weight: float = 0.5,
        graph_weight: float = 0.5
    ):
        self.knowledge_base = knowledge_base
        self.graph_rag = graph_rag
        self.llm = llm
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight

    def query(self, question: str, top_k: int = 5) -> Tuple[str, Dict[str, Any]]:
        """混合查询"""
        contexts = []
        sources = {}

        # 1. 向量检索
        if self.knowledge_base:
            vector_context = self.knowledge_base.get_relevant_context(question)
            if vector_context:
                contexts.append(f"【向量检索结果】\n{vector_context}")
                sources["vector"] = vector_context

        # 2. 图检索
        if self.graph_rag:
            _, graph_result = self.graph_rag.query(question, top_k=top_k)
            graph_context = graph_result.to_context_string()
            if graph_context:
                contexts.append(f"【知识图谱检索结果】\n{graph_context}")
                sources["graph"] = graph_context

        # 3. 融合生成答案
        if self.llm and contexts:
            combined_context = "\n\n".join(contexts)
            answer = self._generate_answer(question, combined_context)
        else:
            answer = "\n\n".join(contexts) if contexts else "未找到相关信息"

        return answer, sources

    def _generate_answer(self, question: str, context: str) -> str:
        """生成答案"""
        from src.llm import Message

        prompt = f"""请根据以下多源信息回答问题。

{context}

【问题】
{question}

请综合以上信息给出准确、全面的回答。"""

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content.strip()
