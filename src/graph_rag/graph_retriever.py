"""
图检索器
支持Local Search和Global Search两种模式
参考: Microsoft GraphRAG
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from .knowledge_graph import KnowledgeGraph
from .entity_extractor import Entity, Relationship
from .community_detector import Community


@dataclass
class GraphSearchResult:
    """图搜索结果"""
    entities: List[Entity]
    relationships: List[Relationship]
    communities: List[Community] = field(default_factory=list)
    context: str = ""
    score: float = 0.0
    search_type: str = "local"  # local or global

    def to_context_string(self) -> str:
        """转换为上下文字符串（用于RAG）"""
        parts = []

        if self.entities:
            parts.append("【相关实体】")
            for e in self.entities[:10]:
                parts.append(f"- {e.name} ({e.type.value}): {e.description}")

        if self.relationships:
            parts.append("\n【实体关系】")
            for r in self.relationships[:10]:
                parts.append(f"- {r.source_id} --[{r.type.value}]--> {r.target_id}: {r.description}")

        if self.communities:
            parts.append("\n【相关主题】")
            for c in self.communities[:5]:
                parts.append(f"- {c.title}: {c.summary}")

        return "\n".join(parts)


class GraphRetriever:
    """图检索器

    支持两种检索模式：
    1. Local Search: 从实体出发，扩展邻居，适合精确查询
    2. Global Search: 使用社区摘要，适合综合性问题
    """

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        communities: Dict[int, List[Community]] = None,
        llm=None
    ):
        self.graph = knowledge_graph
        self.communities = communities or {}
        self.llm = llm

        # 构建社区索引
        self.community_index: Dict[str, Community] = {}
        for level_communities in self.communities.values():
            for c in level_communities:
                self.community_index[c.id] = c

    def local_search(
        self,
        query: str,
        top_k: int = 5,
        hop: int = 2
    ) -> GraphSearchResult:
        """本地搜索

        1. 从查询中提取实体
        2. 在图中匹配实体
        3. 扩展邻居节点
        4. 返回子图
        """
        # 1. 从查询中提取关键实体
        query_entities = self._extract_query_entities(query)

        if not query_entities:
            return GraphSearchResult(
                entities=[],
                relationships=[],
                search_type="local"
            )

        # 2. 在图中匹配实体
        matched_node_ids = set()
        for entity_name in query_entities:
            entity = self.graph.get_entity_by_name(entity_name)
            if entity:
                matched_node_ids.add(self.graph.name_to_id.get(entity_name.lower()))

        # 如果没有精确匹配，尝试模糊匹配
        if not matched_node_ids:
            matched_node_ids = self._fuzzy_match(query_entities)

        if not matched_node_ids:
            return GraphSearchResult(
                entities=[],
                relationships=[],
                search_type="local"
            )

        # 3. 扩展邻居
        all_node_ids = set()
        for node_id in matched_node_ids:
            neighbors = self.graph.get_neighbors(node_id, hop=hop)
            all_node_ids.update(neighbors)
            all_node_ids.add(node_id)

        # 限制结果数量
        if len(all_node_ids) > top_k * 3:
            # 按与查询实体的距离排序
            scored_nodes = self._score_by_distance(matched_node_ids, all_node_ids)
            all_node_ids = set([n[0] for n in scored_nodes[:top_k * 3]])

        # 4. 获取实体和关系
        entities = []
        for node_id in all_node_ids:
            node = self.graph.get_node(node_id)
            if node:
                entities.append(node.entity)

        # 获取这些节点之间的关系
        relationships = []
        for edge in self.graph.edges.values():
            if edge.source_node in all_node_ids and edge.target_node in all_node_ids:
                relationships.append(edge.relationship)

        # 计算相关性分数
        score = len(matched_node_ids) / max(len(query_entities), 1)

        return GraphSearchResult(
            entities=entities[:top_k],
            relationships=relationships[:top_k * 2],
            score=score,
            search_type="local"
        )

    def global_search(
        self,
        query: str,
        level: int = 0,
        top_k: int = 5
    ) -> GraphSearchResult:
        """全局搜索

        使用社区摘要回答综合性问题
        适合"概述"、"总结"、"有哪些"类型的问题
        """
        if level not in self.communities:
            return GraphSearchResult(
                entities=[],
                relationships=[],
                communities=[],
                search_type="global"
            )

        level_communities = self.communities[level]

        if not level_communities:
            return GraphSearchResult(
                entities=[],
                relationships=[],
                communities=[],
                search_type="global"
            )

        # 计算每个社区与查询的相关性
        scored_communities = []
        for community in level_communities:
            score = self._compute_community_relevance(query, community)
            scored_communities.append((community, score))

        # 排序并选取top_k
        scored_communities.sort(key=lambda x: x[1], reverse=True)
        top_communities = [c for c, s in scored_communities[:top_k]]

        # 收集相关实体
        all_entities = []
        for community in top_communities:
            for node_id in list(community.member_ids)[:5]:
                node = self.graph.get_node(node_id)
                if node:
                    all_entities.append(node.entity)

        # 收集关系
        all_relationships = []
        community_node_ids = set()
        for c in top_communities:
            community_node_ids.update(c.member_ids)

        for edge in self.graph.edges.values():
            if edge.source_node in community_node_ids and edge.target_node in community_node_ids:
                all_relationships.append(edge.relationship)
                if len(all_relationships) >= top_k * 2:
                    break

        return GraphSearchResult(
            entities=all_entities[:top_k],
            relationships=all_relationships[:top_k * 2],
            communities=top_communities,
            score=scored_communities[0][1] if scored_communities else 0,
            search_type="global"
        )

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5
    ) -> GraphSearchResult:
        """混合搜索

        自动判断使用Local还是Global搜索
        """
        # 判断查询类型
        is_global_query = self._is_global_query(query)

        if is_global_query:
            return self.global_search(query, level=0, top_k=top_k)
        else:
            return self.local_search(query, top_k=top_k)

    def _extract_query_entities(self, query: str) -> List[str]:
        """从查询中提取实体"""
        entities = []

        # 使用jieba提取名词
        try:
            import jieba.posseg as pseg
            words = pseg.cut(query)
            for word, flag in words:
                if flag.startswith('n') and len(word) > 1:
                    entities.append(word)
        except ImportError:
            # 简单分词
            entities = [w for w in query.split() if len(w) > 1]

        # 检查是否在图中存在
        existing_entities = []
        for e in entities:
            if self.graph.get_entity_by_name(e):
                existing_entities.append(e)

        return existing_entities if existing_entities else entities

    def _fuzzy_match(self, query_entities: List[str]) -> set:
        """模糊匹配"""
        matched = set()

        for query_entity in query_entities:
            query_lower = query_entity.lower()

            for name, node_id in self.graph.name_to_id.items():
                # 包含匹配
                if query_lower in name or name in query_lower:
                    matched.add(node_id)
                # 编辑距离匹配（简化版）
                elif self._levenshtein_ratio(query_lower, name) > 0.7:
                    matched.add(node_id)

        return matched

    def _levenshtein_ratio(self, s1: str, s2: str) -> float:
        """计算编辑距离相似度"""
        if not s1 or not s2:
            return 0.0

        # 简化的相似度计算
        common = set(s1) & set(s2)
        return len(common) / max(len(set(s1)), len(set(s2)))

    def _score_by_distance(
        self,
        source_ids: set,
        all_ids: set
    ) -> List[Tuple[str, float]]:
        """按距离评分"""
        scores = []

        for node_id in all_ids:
            if node_id in source_ids:
                scores.append((node_id, 1.0))
            else:
                # 计算到最近源节点的距离
                min_dist = float('inf')
                for source_id in source_ids:
                    path = self.graph.get_shortest_path(source_id, node_id)
                    if path:
                        min_dist = min(min_dist, len(path))

                if min_dist < float('inf'):
                    scores.append((node_id, 1.0 / min_dist))
                else:
                    scores.append((node_id, 0))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def _compute_community_relevance(self, query: str, community: Community) -> float:
        """计算社区与查询的相关性"""
        # 基于关键词重叠
        query_words = set(query.lower())
        summary_words = set(community.summary.lower())
        title_words = set(community.title.lower())

        overlap = len(query_words & (summary_words | title_words))
        score = overlap / max(len(query_words), 1)

        # 如果有LLM，可以使用更精确的语义相似度
        return score

    def _is_global_query(self, query: str) -> bool:
        """判断是否为全局查询"""
        global_patterns = [
            "概述", "总结", "有哪些", "列举", "所有", "主要",
            "overview", "summary", "list all", "what are",
            "全面", "整体", "综述", "介绍"
        ]

        query_lower = query.lower()
        return any(pattern in query_lower for pattern in global_patterns)
