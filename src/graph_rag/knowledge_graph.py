"""
知识图谱模块
存储和管理实体、关系的图结构
"""

import json
import os
from typing import List, Optional, Dict, Any, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .entity_extractor import Entity, Relationship, EntityType, RelationType


@dataclass
class GraphNode:
    """图节点"""
    id: str
    entity: Entity
    neighbors: Set[str] = field(default_factory=set)  # 邻居节点ID
    in_edges: List[str] = field(default_factory=list)   # 入边ID
    out_edges: List[str] = field(default_factory=list)  # 出边ID

    def degree(self) -> int:
        """节点度数"""
        return len(self.neighbors)


@dataclass
class GraphEdge:
    """图边"""
    id: str
    relationship: Relationship
    source_node: str
    target_node: str


class KnowledgeGraph:
    """知识图谱"""

    def __init__(self):
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[str, GraphEdge] = {}

        # 索引
        self.name_to_id: Dict[str, str] = {}  # 实体名称到ID的映射
        self.type_index: Dict[EntityType, Set[str]] = defaultdict(set)  # 按类型索引
        self.relation_index: Dict[RelationType, Set[str]] = defaultdict(set)  # 按关系类型索引

    def add_entity(self, entity: Entity) -> str:
        """添加实体"""
        if entity.id in self.nodes:
            return entity.id

        node = GraphNode(id=entity.id, entity=entity)
        self.nodes[entity.id] = node

        # 更新索引
        self.name_to_id[entity.name.lower()] = entity.id
        self.type_index[entity.type].add(entity.id)

        return entity.id

    def add_relationship(self, relationship: Relationship) -> str:
        """添加关系"""
        if relationship.id in self.edges:
            return relationship.id

        # 确保源和目标节点存在
        if relationship.source_id not in self.nodes:
            print(f"警告: 源节点 {relationship.source_id} 不存在")
            return ""
        if relationship.target_id not in self.nodes:
            print(f"警告: 目标节点 {relationship.target_id} 不存在")
            return ""

        edge = GraphEdge(
            id=relationship.id,
            relationship=relationship,
            source_node=relationship.source_id,
            target_node=relationship.target_id
        )
        self.edges[relationship.id] = edge

        # 更新节点的邻居关系
        self.nodes[relationship.source_id].neighbors.add(relationship.target_id)
        self.nodes[relationship.target_id].neighbors.add(relationship.source_id)
        self.nodes[relationship.source_id].out_edges.append(relationship.id)
        self.nodes[relationship.target_id].in_edges.append(relationship.id)

        # 更新关系索引
        self.relation_index[relationship.type].add(relationship.id)

        return relationship.id

    def add_entities_and_relationships(
        self,
        entities: List[Entity],
        relationships: List[Relationship]
    ):
        """批量添加实体和关系"""
        for entity in entities:
            self.add_entity(entity)

        for rel in relationships:
            self.add_relationship(rel)

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """获取节点"""
        return self.nodes.get(node_id)

    def get_entity_by_name(self, name: str) -> Optional[Entity]:
        """通过名称获取实体"""
        node_id = self.name_to_id.get(name.lower())
        if node_id:
            node = self.nodes.get(node_id)
            return node.entity if node else None
        return None

    def get_neighbors(self, node_id: str, hop: int = 1) -> Set[str]:
        """获取邻居节点（支持多跳）"""
        if node_id not in self.nodes:
            return set()

        visited = {node_id}
        current_layer = {node_id}

        for _ in range(hop):
            next_layer = set()
            for nid in current_layer:
                node = self.nodes.get(nid)
                if node:
                    next_layer.update(node.neighbors - visited)
            visited.update(next_layer)
            current_layer = next_layer

        visited.remove(node_id)  # 移除起始节点
        return visited

    def get_subgraph(
        self,
        center_node_id: str,
        hop: int = 2
    ) -> Tuple[List[Entity], List[Relationship]]:
        """获取以某节点为中心的子图"""
        neighbor_ids = self.get_neighbors(center_node_id, hop)
        neighbor_ids.add(center_node_id)

        entities = []
        relationships = []

        for node_id in neighbor_ids:
            node = self.nodes.get(node_id)
            if node:
                entities.append(node.entity)

        # 获取这些节点之间的边
        for edge_id, edge in self.edges.items():
            if edge.source_node in neighbor_ids and edge.target_node in neighbor_ids:
                relationships.append(edge.relationship)

        return entities, relationships

    def get_shortest_path(
        self,
        source_id: str,
        target_id: str
    ) -> List[str]:
        """获取最短路径（BFS）"""
        if source_id not in self.nodes or target_id not in self.nodes:
            return []

        if source_id == target_id:
            return [source_id]

        visited = {source_id}
        queue = [(source_id, [source_id])]

        while queue:
            current, path = queue.pop(0)
            node = self.nodes.get(current)

            if node:
                for neighbor in node.neighbors:
                    if neighbor == target_id:
                        return path + [neighbor]
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor]))

        return []  # 无路径

    def get_entities_by_type(self, entity_type: EntityType) -> List[Entity]:
        """按类型获取实体"""
        entities = []
        for node_id in self.type_index.get(entity_type, set()):
            node = self.nodes.get(node_id)
            if node:
                entities.append(node.entity)
        return entities

    def get_relationships_by_type(self, rel_type: RelationType) -> List[Relationship]:
        """按类型获取关系"""
        relationships = []
        for edge_id in self.relation_index.get(rel_type, set()):
            edge = self.edges.get(edge_id)
            if edge:
                relationships.append(edge.relationship)
        return relationships

    def get_connected_components(self) -> List[Set[str]]:
        """获取连通分量"""
        visited = set()
        components = []

        for node_id in self.nodes:
            if node_id not in visited:
                component = set()
                self._dfs(node_id, visited, component)
                components.append(component)

        return components

    def _dfs(self, node_id: str, visited: Set[str], component: Set[str]):
        """DFS遍历"""
        visited.add(node_id)
        component.add(node_id)

        node = self.nodes.get(node_id)
        if node:
            for neighbor in node.neighbors:
                if neighbor not in visited:
                    self._dfs(neighbor, visited, component)

    def get_important_nodes(self, top_k: int = 10) -> List[Tuple[str, float]]:
        """获取重要节点（基于度中心性）"""
        centrality = []
        for node_id, node in self.nodes.items():
            centrality.append((node_id, node.degree()))

        centrality.sort(key=lambda x: x[1], reverse=True)
        return centrality[:top_k]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "nodes": [
                {
                    "id": node.id,
                    "entity": node.entity.to_dict()
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "id": edge.id,
                    "relationship": edge.relationship.to_dict()
                }
                for edge in self.edges.values()
            ]
        }

    def save(self, path: str):
        """保存图谱"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """加载图谱"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.nodes.clear()
        self.edges.clear()
        self.name_to_id.clear()
        self.type_index.clear()
        self.relation_index.clear()

        for node_data in data.get("nodes", []):
            entity = Entity.from_dict(node_data["entity"])
            self.add_entity(entity)

        for edge_data in data.get("edges", []):
            rel_data = edge_data["relationship"]
            relationship = Relationship(
                id=rel_data["id"],
                source_id=rel_data["source_id"],
                target_id=rel_data["target_id"],
                type=RelationType(rel_data.get("type", "related_to")),
                description=rel_data.get("description", ""),
                weight=rel_data.get("weight", 1.0)
            )
            self.add_relationship(relationship)

    def get_stats(self) -> Dict[str, Any]:
        """获取图谱统计信息"""
        return {
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "num_components": len(self.get_connected_components()),
            "entity_types": {
                t.value: len(ids) for t, ids in self.type_index.items()
            },
            "relation_types": {
                t.value: len(ids) for t, ids in self.relation_index.items()
            }
        }

    def to_networkx(self):
        """转换为NetworkX图（用于可视化和高级分析）"""
        try:
            import networkx as nx

            G = nx.DiGraph()

            for node_id, node in self.nodes.items():
                G.add_node(
                    node_id,
                    name=node.entity.name,
                    type=node.entity.type.value,
                    description=node.entity.description
                )

            for edge_id, edge in self.edges.items():
                G.add_edge(
                    edge.source_node,
                    edge.target_node,
                    id=edge_id,
                    type=edge.relationship.type.value,
                    description=edge.relationship.description,
                    weight=edge.relationship.weight
                )

            return G

        except ImportError:
            raise ImportError("请安装networkx: pip install networkx")

    def visualize(self, output_path: str = None, figsize: Tuple[int, int] = (12, 8)):
        """可视化图谱"""
        try:
            import networkx as nx
            import matplotlib.pyplot as plt

            G = self.to_networkx()

            plt.figure(figsize=figsize)

            # 布局
            pos = nx.spring_layout(G, k=2, iterations=50)

            # 按类型着色
            color_map = {
                "person": "#FF6B6B",
                "organization": "#4ECDC4",
                "location": "#45B7D1",
                "concept": "#96CEB4",
                "technology": "#FFEAA7",
                "product": "#DDA0DD",
                "event": "#98D8C8",
                "other": "#C0C0C0"
            }

            node_colors = [
                color_map.get(G.nodes[n].get("type", "other"), "#C0C0C0")
                for n in G.nodes()
            ]

            # 绘制
            nx.draw(
                G, pos,
                node_color=node_colors,
                node_size=1000,
                font_size=8,
                font_weight="bold",
                with_labels=True,
                labels={n: G.nodes[n].get("name", n)[:10] for n in G.nodes()},
                arrows=True,
                edge_color="#888888",
                alpha=0.9
            )

            plt.title(f"Knowledge Graph ({len(self.nodes)} nodes, {len(self.edges)} edges)")

            if output_path:
                plt.savefig(output_path, dpi=150, bbox_inches="tight")
                print(f"图谱已保存到: {output_path}")
            else:
                plt.show()

            plt.close()

        except ImportError as e:
            print(f"可视化需要安装额外依赖: {e}")
