"""
幻觉检测器
检测答案中的幻觉内容
参考: HaluCheck, SUScore, DrHall
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re

from .claim_decomposer import ClaimDecomposer, AtomicClaim


class VerificationStatus(Enum):
    """验证状态"""
    SUPPORTED = "supported"           # 有证据支持
    CONTRADICTED = "contradicted"     # 与证据矛盾
    NOT_FOUND = "not_found"           # 找不到证据
    UNVERIFIABLE = "unverifiable"     # 无法验证


@dataclass
class ClaimVerification:
    """声明验证结果"""
    claim: AtomicClaim
    status: VerificationStatus
    confidence: float  # 置信度 0-1
    evidence: str = ""  # 支持/反对的证据
    explanation: str = ""  # 解释

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "status": self.status.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "explanation": self.explanation
        }


@dataclass
class DetectionResult:
    """检测结果"""
    has_hallucination: bool
    hallucination_rate: float  # 幻觉比例
    verified_claims: List[ClaimVerification]
    summary: str
    severity: str = "none"  # none, low, medium, high

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_hallucination": self.has_hallucination,
            "hallucination_rate": self.hallucination_rate,
            "severity": self.severity,
            "summary": self.summary,
            "verified_claims": [vc.to_dict() for vc in self.verified_claims]
        }

    def get_hallucinated_claims(self) -> List[ClaimVerification]:
        """获取幻觉声明"""
        return [
            vc for vc in self.verified_claims
            if vc.status in [VerificationStatus.CONTRADICTED, VerificationStatus.NOT_FOUND]
        ]


class HallucinationDetector:
    """幻觉检测器

    检测流程:
    1. 分解答案为原子声明
    2. 对每个声明检索证据
    3. 验证声明是否有支持
    4. 汇总检测结果
    """

    NLI_PROMPT = """请判断以下声明是否被参考文本支持。

## 参考文本
{context}

## 待验证声明
{claim}

## 判断要求
请判断该声明与参考文本的关系：
- SUPPORTED: 声明被参考文本明确支持
- CONTRADICTED: 声明与参考文本矛盾
- NOT_FOUND: 参考文本中找不到相关信息

请以JSON格式输出：
```json
{{
    "status": "SUPPORTED/CONTRADICTED/NOT_FOUND",
    "confidence": 0.0-1.0,
    "evidence": "相关证据引用",
    "explanation": "判断理由"
}}
```"""

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        threshold: float = 0.7
    ):
        """
        Args:
            llm: LLM模型
            knowledge_base: 知识库（用于检索证据）
            threshold: 置信度阈值
        """
        self.llm = llm
        self.knowledge_base = knowledge_base
        self.threshold = threshold
        self.claim_decomposer = ClaimDecomposer(llm=llm)

    def detect(
        self,
        answer: str,
        context: str = "",
        question: str = ""
    ) -> DetectionResult:
        """检测幻觉

        Args:
            answer: 待检测的答案
            context: 参考上下文
            question: 原始问题

        Returns:
            DetectionResult
        """
        # 1. 分解答案为原子声明
        claims = self.claim_decomposer.decompose(answer)

        if not claims:
            return DetectionResult(
                has_hallucination=False,
                hallucination_rate=0.0,
                verified_claims=[],
                summary="无法分解出可验证的声明",
                severity="none"
            )

        # 2. 验证每个声明
        verified_claims = []
        for claim in claims:
            if not claim.is_verifiable:
                verification = ClaimVerification(
                    claim=claim,
                    status=VerificationStatus.UNVERIFIABLE,
                    confidence=1.0,
                    explanation="该声明为主观观点，无法验证"
                )
            else:
                verification = self._verify_claim(claim, context)

            verified_claims.append(verification)

        # 3. 计算幻觉率
        verifiable_claims = [vc for vc in verified_claims if vc.status != VerificationStatus.UNVERIFIABLE]

        if not verifiable_claims:
            hallucination_rate = 0.0
        else:
            hallucinated = [
                vc for vc in verifiable_claims
                if vc.status in [VerificationStatus.CONTRADICTED, VerificationStatus.NOT_FOUND]
            ]
            hallucination_rate = len(hallucinated) / len(verifiable_claims)

        # 4. 确定严重程度
        if hallucination_rate == 0:
            severity = "none"
        elif hallucination_rate < 0.3:
            severity = "low"
        elif hallucination_rate < 0.6:
            severity = "medium"
        else:
            severity = "high"

        # 5. 生成摘要
        summary = self._generate_summary(verified_claims, hallucination_rate)

        return DetectionResult(
            has_hallucination=hallucination_rate > 0,
            hallucination_rate=hallucination_rate,
            verified_claims=verified_claims,
            summary=summary,
            severity=severity
        )

    def _verify_claim(self, claim: AtomicClaim, context: str) -> ClaimVerification:
        """验证单个声明"""
        # 如果有知识库，先检索相关证据
        if self.knowledge_base and not context:
            context = self.knowledge_base.get_relevant_context(claim.text, max_tokens=500)

        if not context:
            return ClaimVerification(
                claim=claim,
                status=VerificationStatus.NOT_FOUND,
                confidence=0.5,
                explanation="无可用参考信息"
            )

        if self.llm is not None:
            return self._llm_verify(claim, context)
        return self._rule_based_verify(claim, context)

    def _llm_verify(self, claim: AtomicClaim, context: str) -> ClaimVerification:
        """使用LLM验证"""
        from src.llm import Message
        import json

        prompt = self.NLI_PROMPT.format(
            context=context[:2000],
            claim=claim.text
        )

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            # 解析结果
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                result = json.loads(response.content)

            status_map = {
                "SUPPORTED": VerificationStatus.SUPPORTED,
                "CONTRADICTED": VerificationStatus.CONTRADICTED,
                "NOT_FOUND": VerificationStatus.NOT_FOUND
            }

            return ClaimVerification(
                claim=claim,
                status=status_map.get(result.get("status", "NOT_FOUND"), VerificationStatus.NOT_FOUND),
                confidence=float(result.get("confidence", 0.5)),
                evidence=result.get("evidence", ""),
                explanation=result.get("explanation", "")
            )

        except Exception as e:
            print(f"LLM验证失败: {e}")
            return self._rule_based_verify(claim, context)

    def _rule_based_verify(self, claim: AtomicClaim, context: str) -> ClaimVerification:
        """基于规则的验证"""
        claim_text = claim.text.lower()
        context_lower = context.lower()

        # 1. 检查实体是否在上下文中出现
        entity_found = False
        for entity in claim.entities:
            if entity.lower() in context_lower:
                entity_found = True
                break

        # 2. 检查关键词重叠
        claim_words = set(re.findall(r'\w+', claim_text))
        context_words = set(re.findall(r'\w+', context_lower))

        overlap = len(claim_words & context_words)
        overlap_ratio = overlap / max(len(claim_words), 1)

        # 3. 检查矛盾标志
        negation_pairs = [
            ('不是', '是'), ('没有', '有'), ('不能', '能'),
            ('false', 'true'), ('no', 'yes'), ('not', '')
        ]

        has_contradiction = False
        for neg, pos in negation_pairs:
            if neg in claim_text and pos in context_lower:
                has_contradiction = True
                break

        # 4. 确定状态
        if has_contradiction:
            status = VerificationStatus.CONTRADICTED
            confidence = 0.7
            explanation = "检测到可能的矛盾表述"
        elif overlap_ratio > 0.5 or entity_found:
            status = VerificationStatus.SUPPORTED
            confidence = overlap_ratio
            explanation = f"关键词重叠率: {overlap_ratio:.2f}"
        elif overlap_ratio > 0.2:
            status = VerificationStatus.NOT_FOUND
            confidence = 0.5
            explanation = "部分信息可以在上下文中找到"
        else:
            status = VerificationStatus.NOT_FOUND
            confidence = 0.6
            explanation = "上下文中缺少相关信息"

        return ClaimVerification(
            claim=claim,
            status=status,
            confidence=confidence,
            explanation=explanation
        )

    def _generate_summary(
        self,
        verified_claims: List[ClaimVerification],
        hallucination_rate: float
    ) -> str:
        """生成检测摘要"""
        total = len(verified_claims)
        supported = len([vc for vc in verified_claims if vc.status == VerificationStatus.SUPPORTED])
        contradicted = len([vc for vc in verified_claims if vc.status == VerificationStatus.CONTRADICTED])
        not_found = len([vc for vc in verified_claims if vc.status == VerificationStatus.NOT_FOUND])
        unverifiable = len([vc for vc in verified_claims if vc.status == VerificationStatus.UNVERIFIABLE])

        parts = [
            f"共分析 {total} 个声明:",
            f"- 有证据支持: {supported}",
            f"- 与证据矛盾: {contradicted}",
            f"- 缺少证据: {not_found}",
            f"- 无法验证: {unverifiable}",
            f"幻觉率: {hallucination_rate:.1%}"
        ]

        return "\n".join(parts)


class SUScoreDetector:
    """基于不确定性的幻觉检测器

    参考: Substantive-word Uncertainty Score (SUScore)
    核心思想: 幻觉往往伴随着模型的高不确定性
    """

    def __init__(self, llm=None):
        self.llm = llm

    def detect(self, answer: str, question: str = "") -> Dict[str, Any]:
        """基于不确定性检测幻觉"""
        # 这里简化实现，实际需要访问模型的logits
        # 完整实现需要：
        # 1. 获取每个token的概率
        # 2. 识别实质性词汇（名词、动词、数词等）
        # 3. 计算实质性词汇的不确定性

        # 简化版：基于表述分析
        uncertainty_markers = {
            'high': ['确实', '必然', '一定', '肯定', 'definitely', 'certainly', 'absolutely'],
            'medium': ['可能', '大概', '也许', 'probably', 'likely', 'perhaps'],
            'low': ['不确定', '可能不', '也许不', 'uncertain', 'possibly not']
        }

        # 检查不确定性标记
        answer_lower = answer.lower()
        detected_level = "medium"

        for level, markers in uncertainty_markers.items():
            if any(m in answer_lower for m in markers):
                detected_level = level
                break

        return {
            "uncertainty_level": detected_level,
            "potential_hallucination": detected_level == "high",  # 过度自信可能是幻觉
            "explanation": "过度自信的表述可能暗示幻觉" if detected_level == "high" else "表述不确定性适中"
        }
