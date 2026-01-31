"""
社区检测模块
使用Leiden算法进行图社区检测
参考: Microsoft GraphRAG使用的社区检测方法
"""

from typing import List, Optional, Dict, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict

from .knowledge_graph import KnowledgeGraph, GraphNode


@dataclass
class Community:
    """社区"""
    id: str
    level: int  # 层级（层次聚类）
    member_ids: Set[str]  # 成员节点ID
    summary: str = ""  # 社区摘要
    title: str = ""
    parent_id: Optional[str] = None  # 父社区ID
    child_ids: List[str] = field(default_factory=list)  # 子社区ID

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level,
            "member_ids": list(self.member_ids),
            "summary": self.summary,
            "title": self.title,
            "parent_id": self.parent_id,
            "child_ids": self.child_ids
        }


class CommunityDetector:
    """社区检测器

    实现层次化社区检测，用于GraphRAG的Global Search
    """

    def __init__(self, llm=None):
        self.llm = llm
        self._community_counter = 0

    def detect_communities(
        self,
        graph: KnowledgeGraph,
        resolution: float = 1.0,
        max_levels: int = 3
    ) -> Dict[int, List[Community]]:
        """检测社区

        Args:
            graph: 知识图谱
            resolution: 分辨率参数（越大社区越小）
            max_levels: 最大层级数

        Returns:
            按层级组织的社区字典
        """
        # 尝试使用Leiden算法
        try:
            return self._leiden_detection(graph, resolution, max_levels)
        except ImportError:
            # 退回到简单的连通分量方法
            return self._simple_detection(graph, max_levels)

    def _leiden_detection(
        self,
        graph: KnowledgeGraph,
        resolution: float,
        max_levels: int
    ) -> Dict[int, List[Community]]:
        """使用Leiden算法检测社区"""
        import networkx as nx

        try:
            import leidenalg
            import igraph as ig
        except ImportError:
            raise ImportError("请安装leidenalg: pip install leidenalg python-igraph")

        # 转换为igraph
        nx_graph = graph.to_networkx().to_undirected()
        ig_graph = ig.Graph.from_networkx(nx_graph)

        communities_by_level = {}

        for level in range(max_levels):
            # 调整分辨率
            current_resolution = resolution * (2 ** level)

            # 运行Leiden算法
            partition = leidenalg.find_partition(
                ig_graph,
                leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=current_resolution
            )

            # 转换为Community对象
            level_communities = []
            for i, community_nodes in enumerate(partition):
                node_ids = set()
                for node_idx in community_nodes:
                    node_name = ig_graph.vs[node_idx]["_nx_name"]
                    node_ids.add(node_name)

                if node_ids:
                    community = Community(
                        id=self._gen_community_id(),
                        level=level,
                        member_ids=node_ids
                    )
                    level_communities.append(community)

            communities_by_level[level] = level_communities

            # 如果只剩一个社区，停止
            if len(level_communities) <= 1:
                break

        # 建立层次关系
        self._build_hierarchy(communities_by_level)

        return communities_by_level

    def _simple_detection(
        self,
        graph: KnowledgeGraph,
        max_levels: int
    ) -> Dict[int, List[Community]]:
        """简单的社区检测（基于连通分量和度中心性）"""
        communities_by_level = {}

        # Level 0: 每个连通分量作为一个社区
        components = graph.get_connected_components()
        level_0_communities = []

        for i, component in enumerate(components):
            community = Community(
                id=self._gen_community_id(),
                level=0,
                member_ids=component
            )
            level_0_communities.append(community)

        communities_by_level[0] = level_0_communities

        # Level 1: 在大社区内部进一步划分
        if max_levels > 1:
            level_1_communities = []

            for parent_community in level_0_communities:
                if len(parent_community.member_ids) > 5:
                    # 基于度中心性划分
                    sub_communities = self._split_by_centrality(
                        graph, parent_community.member_ids
                    )
                    for sub_members in sub_communities:
                        child = Community(
                            id=self._gen_community_id(),
                            level=1,
                            member_ids=sub_members,
                            parent_id=parent_community.id
                        )
                        parent_community.child_ids.append(child.id)
                        level_1_communities.append(child)
                else:
                    # 小社区不再划分
                    child = Community(
                        id=self._gen_community_id(),
                        level=1,
                        member_ids=parent_community.member_ids,
                        parent_id=parent_community.id
                    )
                    parent_community.child_ids.append(child.id)
                    level_1_communities.append(child)

            communities_by_level[1] = level_1_communities

        return communities_by_level

    def _split_by_centrality(
        self,
        graph: KnowledgeGraph,
        node_ids: Set[str]
    ) -> List[Set[str]]:
        """基于度中心性划分社区"""
        # 计算度中心性
        centrality = []
        for node_id in node_ids:
            node = graph.get_node(node_id)
            if node:
                # 只考虑社区内的邻居
                internal_degree = len(node.neighbors & node_ids)
                centrality.append((node_id, internal_degree))

        # 按中心性排序
        centrality.sort(key=lambda x: x[1], reverse=True)

        # 选择中心节点作为种子
        num_clusters = min(3, len(node_ids) // 3)
        if num_clusters < 2:
            return [node_ids]

        seeds = [c[0] for c in centrality[:num_clusters]]

        # 将其他节点分配到最近的种子
        clusters = {seed: {seed} for seed in seeds}
        remaining = node_ids - set(seeds)

        for node_id in remaining:
            # 找最近的种子（最短路径）
            min_dist = float('inf')
            best_seed = seeds[0]

            for seed in seeds:
                path = graph.get_shortest_path(node_id, seed)
                if path and len(path) < min_dist:
                    min_dist = len(path)
                    best_seed = seed

            clusters[best_seed].add(node_id)

        return list(clusters.values())

    def _build_hierarchy(self, communities_by_level: Dict[int, List[Community]]):
        """建立社区层次关系"""
        levels = sorted(communities_by_level.keys())

        for i in range(len(levels) - 1):
            current_level = levels[i]
            next_level = levels[i + 1]

            for parent in communities_by_level[current_level]:
                for child in communities_by_level[next_level]:
                    # 如果子社区的成员是父社区成员的子集
                    if child.member_ids.issubset(parent.member_ids):
                        child.parent_id = parent.id
                        if child.id not in parent.child_ids:
                            parent.child_ids.append(child.id)

    def generate_community_summaries(
        self,
        graph: KnowledgeGraph,
        communities: List[Community]
    ) -> List[Community]:
        """为社区生成摘要"""
        for community in communities:
            summary = self._generate_summary(graph, community)
            community.summary = summary
            community.title = self._generate_title(graph, community)

        return communities

    def _generate_summary(self, graph: KnowledgeGraph, community: Community) -> str:
        """生成单个社区的摘要"""
        # 收集社区成员信息
        entities = []
        for node_id in community.member_ids:
            node = graph.get_node(node_id)
            if node:
                entities.append(node.entity)

        if not entities:
            return "空社区"

        # 如果有LLM，使用LLM生成摘要
        if self.llm is not None:
            return self._llm_summarize(entities)

        # 否则使用规则生成
        entity_names = [e.name for e in entities[:10]]
        entity_types = set(e.type.value for e in entities)

        return f"该社区包含 {len(entities)} 个实体，主要类型包括 {', '.join(entity_types)}。代表实体：{', '.join(entity_names)}。"

    def _generate_title(self, graph: KnowledgeGraph, community: Community) -> str:
        """生成社区标题"""
        # 找出度最高的实体作为代表
        max_degree = 0
        representative = None

        for node_id in community.member_ids:
            node = graph.get_node(node_id)
            if node and node.degree() > max_degree:
                max_degree = node.degree()
                representative = node.entity

        if representative:
            return f"{representative.name}及相关概念"
        return f"社区{community.id}"

    def _llm_summarize(self, entities: List) -> str:
        """使用LLM生成摘要"""
        from src.llm import Message

        entity_info = "\n".join([
            f"- {e.name} ({e.type.value}): {e.description}"
            for e in entities[:20]
        ])

        prompt = f"""请为以下一组相关实体生成一个简洁的摘要（50-100字）：

{entity_info}

摘要应该概括这些实体的共同主题和关系。"""

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])
            return response.content.strip()
        except Exception:
            return f"包含 {len(entities)} 个相关实体"

    def _gen_community_id(self) -> str:
        """生成社区ID"""
        self._community_counter += 1
        return f"c{self._community_counter}"
