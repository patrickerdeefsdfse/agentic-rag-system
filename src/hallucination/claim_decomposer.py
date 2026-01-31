"""
声明分解器
将复杂陈述分解为原子声明，便于逐一验证
参考: HaluCheck的AutoFactNLI方法
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import re


@dataclass
class AtomicClaim:
    """原子声明"""
    id: str
    text: str  # 声明内容
    source_sentence: str  # 来源句子
    claim_type: str = "factual"  # factual, opinion, uncertain
    entities: List[str] = field(default_factory=list)  # 涉及的实体
    is_verifiable: bool = True  # 是否可验证

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_sentence": self.source_sentence,
            "claim_type": self.claim_type,
            "entities": self.entities,
            "is_verifiable": self.is_verifiable
        }


class ClaimDecomposer:
    """声明分解器

    将答案分解为可验证的原子声明
    """

    DECOMPOSITION_PROMPT = """请将以下文本分解为独立的原子声明（atomic claims）。

## 文本
{text}

## 分解要求
1. 每个声明应该是独立的、可验证的事实陈述
2. 去除观点性和主观性陈述
3. 保持声明的完整性，避免信息丢失

## 输出格式
请逐行输出每个原子声明，每行一个：
1. 声明1
2. 声明2
...
"""

    def __init__(self, llm=None):
        self.llm = llm
        self._claim_counter = 0

    def decompose(self, text: str) -> List[AtomicClaim]:
        """分解文本为原子声明"""
        if self.llm is not None:
            return self._llm_decompose(text)
        return self._rule_based_decompose(text)

    def _llm_decompose(self, text: str) -> List[AtomicClaim]:
        """使用LLM分解"""
        from src.llm import Message

        prompt = self.DECOMPOSITION_PROMPT.format(text=text)

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            claims = self._parse_claims(response.content, text)
            return claims

        except Exception as e:
            print(f"LLM分解失败: {e}")
            return self._rule_based_decompose(text)

    def _rule_based_decompose(self, text: str) -> List[AtomicClaim]:
        """基于规则的分解"""
        claims = []

        # 1. 按句子分割
        sentences = re.split(r'[。！？.!?]', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        for sentence in sentences:
            # 跳过太短的句子
            if len(sentence) < 10:
                continue

            # 检查是否为观点性陈述
            opinion_markers = ['我认为', '我觉得', '可能', '也许', '大概', '似乎', 'I think', 'maybe', 'perhaps']
            is_opinion = any(marker in sentence for marker in opinion_markers)

            # 检查是否为不确定性陈述
            uncertain_markers = ['可能', '也许', '大概', '似乎', '据说', 'might', 'may', 'could', 'probably']
            is_uncertain = any(marker in sentence for marker in uncertain_markers)

            claim_type = "factual"
            if is_opinion:
                claim_type = "opinion"
            elif is_uncertain:
                claim_type = "uncertain"

            # 提取实体（简化版）
            entities = self._extract_entities(sentence)

            claim = AtomicClaim(
                id=self._gen_claim_id(),
                text=sentence,
                source_sentence=sentence,
                claim_type=claim_type,
                entities=entities,
                is_verifiable=not is_opinion
            )
            claims.append(claim)

        return claims

    def _parse_claims(self, response: str, original_text: str) -> List[AtomicClaim]:
        """解析LLM返回的声明"""
        claims = []
        lines = response.strip().split('\n')

        for line in lines:
            # 提取声明文本
            match = re.match(r'^[\d]+\.\s*(.+)$', line.strip())
            if match:
                claim_text = match.group(1).strip()

                # 跳过空声明
                if not claim_text or len(claim_text) < 5:
                    continue

                entities = self._extract_entities(claim_text)

                claim = AtomicClaim(
                    id=self._gen_claim_id(),
                    text=claim_text,
                    source_sentence=claim_text,
                    claim_type="factual",
                    entities=entities,
                    is_verifiable=True
                )
                claims.append(claim)

        return claims

    def _extract_entities(self, text: str) -> List[str]:
        """提取实体"""
        entities = []

        try:
            import jieba.posseg as pseg
            words = pseg.cut(text)
            for word, flag in words:
                if flag.startswith('n') and len(word) > 1:
                    entities.append(word)
        except ImportError:
            # 简单的模式匹配
            # 提取引号内的内容
            quoted = re.findall(r'[\"\'](.*?)[\"\']', text)
            entities.extend(quoted)

            # 提取大写开头的词（英文实体）
            caps = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
            entities.extend(caps)

        return list(set(entities))

    def _gen_claim_id(self) -> str:
        """生成声明ID"""
        self._claim_counter += 1
        return f"claim_{self._claim_counter}"
