"""
实体抽取器
从文本中抽取实体和关系
"""

import re
import json
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum


class EntityType(Enum):
    """实体类型"""
    PERSON = "person"           # 人物
    ORGANIZATION = "organization"  # 组织
    LOCATION = "location"       # 地点
    CONCEPT = "concept"         # 概念
    EVENT = "event"             # 事件
    TECHNOLOGY = "technology"   # 技术
    PRODUCT = "product"         # 产品
    OTHER = "other"             # 其他


class RelationType(Enum):
    """关系类型"""
    IS_A = "is_a"               # 是一种
    PART_OF = "part_of"         # 属于/是...的一部分
    RELATED_TO = "related_to"   # 相关
    USES = "uses"               # 使用
    CREATED_BY = "created_by"   # 由...创建
    LOCATED_IN = "located_in"   # 位于
    WORKS_FOR = "works_for"     # 为...工作
    CAUSES = "causes"           # 导致
    ENABLES = "enables"         # 使能
    CONTRASTS = "contrasts"     # 对比


@dataclass
class Entity:
    """实体"""
    id: str
    name: str
    type: EntityType
    description: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)
    source_text: str = ""  # 来源文本

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type.value,
            "description": self.description,
            "attributes": self.attributes
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Entity":
        return cls(
            id=data["id"],
            name=data["name"],
            type=EntityType(data.get("type", "other")),
            description=data.get("description", ""),
            attributes=data.get("attributes", {})
        )


@dataclass
class Relationship:
    """关系"""
    id: str
    source_id: str
    target_id: str
    type: RelationType
    description: str = ""
    weight: float = 1.0
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "type": self.type.value,
            "description": self.description,
            "weight": self.weight
        }


class EntityExtractor:
    """实体抽取器"""

    EXTRACTION_PROMPT = """请从以下文本中抽取实体和关系。

## 文本
{text}

## 抽取要求
1. 抽取所有重要的实体（人物、组织、地点、概念、技术等）
2. 抽取实体之间的关系
3. 为每个实体提供简短描述

## 实体类型
- person: 人物
- organization: 组织机构
- location: 地点
- concept: 抽象概念
- event: 事件
- technology: 技术/工具
- product: 产品
- other: 其他

## 关系类型
- is_a: A是一种B
- part_of: A是B的一部分
- related_to: A与B相关
- uses: A使用B
- created_by: A由B创建
- located_in: A位于B
- causes: A导致B
- enables: A使能B

请以JSON格式输出：
```json
{{
    "entities": [
        {{
            "id": "e1",
            "name": "实体名称",
            "type": "实体类型",
            "description": "实体描述"
        }}
    ],
    "relationships": [
        {{
            "id": "r1",
            "source_id": "e1",
            "target_id": "e2",
            "type": "关系类型",
            "description": "关系描述"
        }}
    ]
}}
```"""

    def __init__(self, llm=None, use_rules: bool = True):
        """
        Args:
            llm: LLM模型
            use_rules: 是否同时使用规则抽取
        """
        self.llm = llm
        self.use_rules = use_rules
        self._entity_counter = 0
        self._rel_counter = 0

    def extract(self, text: str) -> Tuple[List[Entity], List[Relationship]]:
        """抽取实体和关系"""
        entities = []
        relationships = []

        # 1. 使用LLM抽取（如果可用）
        if self.llm is not None:
            llm_entities, llm_rels = self._llm_extract(text)
            entities.extend(llm_entities)
            relationships.extend(llm_rels)

        # 2. 使用规则抽取（补充）
        if self.use_rules or not entities:
            rule_entities, rule_rels = self._rule_based_extract(text)
            # 去重合并
            existing_names = {e.name.lower() for e in entities}
            for e in rule_entities:
                if e.name.lower() not in existing_names:
                    entities.append(e)
                    existing_names.add(e.name.lower())
            relationships.extend(rule_rels)

        return entities, relationships

    def _llm_extract(self, text: str) -> Tuple[List[Entity], List[Relationship]]:
        """使用LLM抽取"""
        from src.llm import Message

        prompt = self.EXTRACTION_PROMPT.format(text=text[:3000])

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            # 提取JSON
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                result_json = json.loads(json_match.group(1))
            else:
                result_json = json.loads(response.content)

            return self._parse_extraction_result(result_json)

        except Exception as e:
            print(f"LLM抽取失败: {e}")
            return [], []

    def _parse_extraction_result(
        self,
        result: Dict
    ) -> Tuple[List[Entity], List[Relationship]]:
        """解析抽取结果"""
        entities = []
        relationships = []

        for e_data in result.get("entities", []):
            try:
                entity = Entity(
                    id=e_data.get("id", self._gen_entity_id()),
                    name=e_data["name"],
                    type=EntityType(e_data.get("type", "other")),
                    description=e_data.get("description", "")
                )
                entities.append(entity)
            except Exception:
                continue

        for r_data in result.get("relationships", []):
            try:
                rel = Relationship(
                    id=r_data.get("id", self._gen_rel_id()),
                    source_id=r_data["source_id"],
                    target_id=r_data["target_id"],
                    type=RelationType(r_data.get("type", "related_to")),
                    description=r_data.get("description", "")
                )
                relationships.append(rel)
            except Exception:
                continue

        return entities, relationships

    def _rule_based_extract(self, text: str) -> Tuple[List[Entity], List[Relationship]]:
        """基于规则的抽取"""
        entities = []
        relationships = []

        # 1. 使用jieba进行命名实体识别（简化版）
        try:
            import jieba.posseg as pseg
            words = pseg.cut(text)

            for word, flag in words:
                if len(word) < 2:
                    continue

                entity_type = None

                # 根据词性判断实体类型
                if flag in ['nr', 'nrt']:  # 人名
                    entity_type = EntityType.PERSON
                elif flag in ['ns', 'nsf']:  # 地名
                    entity_type = EntityType.LOCATION
                elif flag in ['nt', 'nto', 'nts', 'nth']:  # 机构
                    entity_type = EntityType.ORGANIZATION
                elif flag == 'nz':  # 其他专名
                    entity_type = EntityType.OTHER

                if entity_type:
                    entities.append(Entity(
                        id=self._gen_entity_id(),
                        name=word,
                        type=entity_type,
                        source_text=text[:100]
                    ))

        except ImportError:
            pass

        # 2. 基于模式匹配抽取技术实体
        tech_patterns = [
            r'(Python|Java|JavaScript|TypeScript|C\+\+|Go|Rust)',
            r'(React|Vue|Angular|Django|Flask|Spring)',
            r'(TensorFlow|PyTorch|LangChain|LangGraph)',
            r'(GPT|BERT|Transformer|LLM|RAG)',
            r'(MySQL|PostgreSQL|MongoDB|Redis|Neo4j)',
            r'(Docker|Kubernetes|AWS|Azure|GCP)'
        ]

        for pattern in tech_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                entities.append(Entity(
                    id=self._gen_entity_id(),
                    name=match,
                    type=EntityType.TECHNOLOGY,
                    source_text=text[:100]
                ))

        # 3. 基于模式抽取关系
        relation_patterns = [
            (r'(.+)是(.+)的一种', RelationType.IS_A),
            (r'(.+)属于(.+)', RelationType.PART_OF),
            (r'(.+)使用(.+)', RelationType.USES),
            (r'(.+)位于(.+)', RelationType.LOCATED_IN),
            (r'(.+)由(.+)开发', RelationType.CREATED_BY),
        ]

        for pattern, rel_type in relation_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) >= 2:
                    # 查找或创建实体
                    source_name = match[0].strip()
                    target_name = match[1].strip()

                    source_id = self._find_or_create_entity(
                        entities, source_name, EntityType.OTHER
                    )
                    target_id = self._find_or_create_entity(
                        entities, target_name, EntityType.OTHER
                    )

                    relationships.append(Relationship(
                        id=self._gen_rel_id(),
                        source_id=source_id,
                        target_id=target_id,
                        type=rel_type
                    ))

        # 去重
        seen_names = set()
        unique_entities = []
        for e in entities:
            if e.name.lower() not in seen_names:
                unique_entities.append(e)
                seen_names.add(e.name.lower())

        return unique_entities, relationships

    def _gen_entity_id(self) -> str:
        """生成实体ID"""
        self._entity_counter += 1
        return f"e{self._entity_counter}"

    def _gen_rel_id(self) -> str:
        """生成关系ID"""
        self._rel_counter += 1
        return f"r{self._rel_counter}"

    def _find_or_create_entity(
        self,
        entities: List[Entity],
        name: str,
        entity_type: EntityType
    ) -> str:
        """查找或创建实体"""
        for e in entities:
            if e.name.lower() == name.lower():
                return e.id

        new_entity = Entity(
            id=self._gen_entity_id(),
            name=name,
            type=entity_type
        )
        entities.append(new_entity)
        return new_entity.id

    def extract_batch(
        self,
        texts: List[str]
    ) -> Tuple[List[Entity], List[Relationship]]:
        """批量抽取"""
        all_entities = []
        all_relationships = []

        for text in texts:
            entities, relationships = self.extract(text)
            all_entities.extend(entities)
            all_relationships.extend(relationships)

        return all_entities, all_relationships
