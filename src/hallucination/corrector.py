"""
幻觉修正器
修正检测到的幻觉内容
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from .detector import DetectionResult, ClaimVerification, VerificationStatus


@dataclass
class CorrectionResult:
    """修正结果"""
    original_answer: str
    corrected_answer: str
    corrections_made: List[Dict[str, str]]  # 修正记录
    correction_count: int
    success: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_answer": self.original_answer,
            "corrected_answer": self.corrected_answer,
            "corrections_made": self.corrections_made,
            "correction_count": self.correction_count,
            "success": self.success
        }


class HallucinationCorrector:
    """幻觉修正器

    修正策略:
    1. 删除无支持的声明
    2. 修正矛盾的声明
    3. 添加不确定性标记
    4. 重新生成
    """

    CORRECTION_PROMPT = """请修正以下答案中的不准确内容。

## 原始答案
{answer}

## 检测到的问题
{issues}

## 参考信息
{context}

## 修正要求
1. 删除或修正与参考信息矛盾的内容
2. 对于缺少证据的声明，添加不确定性标记或删除
3. 保持答案的连贯性和完整性
4. 不要添加新的未经验证的信息

请输出修正后的答案："""

    def __init__(self, llm=None, strategy: str = "conservative"):
        """
        Args:
            llm: LLM模型
            strategy: 修正策略
                - conservative: 保守策略，只删除明显错误
                - aggressive: 激进策略，删除所有不确定内容
                - regenerate: 重新生成
        """
        self.llm = llm
        self.strategy = strategy

    def correct(
        self,
        answer: str,
        detection_result: DetectionResult,
        context: str = ""
    ) -> CorrectionResult:
        """修正幻觉"""
        if not detection_result.has_hallucination:
            return CorrectionResult(
                original_answer=answer,
                corrected_answer=answer,
                corrections_made=[],
                correction_count=0,
                success=True
            )

        hallucinated_claims = detection_result.get_hallucinated_claims()

        if self.llm is not None:
            return self._llm_correct(answer, hallucinated_claims, context)
        return self._rule_based_correct(answer, hallucinated_claims)

    def _llm_correct(
        self,
        answer: str,
        hallucinated_claims: List[ClaimVerification],
        context: str
    ) -> CorrectionResult:
        """使用LLM修正"""
        from src.llm import Message

        # 构建问题描述
        issues = []
        for vc in hallucinated_claims:
            if vc.status == VerificationStatus.CONTRADICTED:
                issues.append(f"- 矛盾: \"{vc.claim.text}\" - {vc.explanation}")
            elif vc.status == VerificationStatus.NOT_FOUND:
                issues.append(f"- 无证据: \"{vc.claim.text}\" - {vc.explanation}")

        prompt = self.CORRECTION_PROMPT.format(
            answer=answer,
            issues="\n".join(issues),
            context=context or "（无参考信息）"
        )

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            corrected = response.content.strip()

            corrections_made = [
                {
                    "original": vc.claim.text,
                    "issue": vc.status.value,
                    "action": "corrected"
                }
                for vc in hallucinated_claims
            ]

            return CorrectionResult(
                original_answer=answer,
                corrected_answer=corrected,
                corrections_made=corrections_made,
                correction_count=len(corrections_made),
                success=True
            )

        except Exception as e:
            print(f"LLM修正失败: {e}")
            return self._rule_based_correct(answer, hallucinated_claims)

    def _rule_based_correct(
        self,
        answer: str,
        hallucinated_claims: List[ClaimVerification]
    ) -> CorrectionResult:
        """基于规则的修正"""
        corrected = answer
        corrections_made = []

        for vc in hallucinated_claims:
            claim_text = vc.claim.text

            if self.strategy == "conservative":
                # 保守策略：只处理矛盾声明
                if vc.status == VerificationStatus.CONTRADICTED:
                    # 添加警告标记
                    if claim_text in corrected:
                        corrected = corrected.replace(
                            claim_text,
                            f"[待验证] {claim_text}"
                        )
                        corrections_made.append({
                            "original": claim_text,
                            "action": "marked_uncertain",
                            "issue": "contradicted"
                        })

            elif self.strategy == "aggressive":
                # 激进策略：删除所有问题声明
                if claim_text in corrected:
                    corrected = corrected.replace(claim_text, "")
                    corrections_made.append({
                        "original": claim_text,
                        "action": "removed",
                        "issue": vc.status.value
                    })

            else:
                # 默认：添加不确定性标记
                if vc.status == VerificationStatus.NOT_FOUND:
                    if claim_text in corrected:
                        corrected = corrected.replace(
                            claim_text,
                            f"{claim_text}（此信息需要进一步验证）"
                        )
                        corrections_made.append({
                            "original": claim_text,
                            "action": "added_disclaimer",
                            "issue": "not_found"
                        })

        # 清理多余空白
        corrected = " ".join(corrected.split())

        return CorrectionResult(
            original_answer=answer,
            corrected_answer=corrected,
            corrections_made=corrections_made,
            correction_count=len(corrections_made),
            success=True
        )


class IterativeCorrector:
    """迭代式修正器

    通过多轮修正逐步消除幻觉
    """

    def __init__(
        self,
        detector,
        corrector: HallucinationCorrector,
        max_iterations: int = 3
    ):
        self.detector = detector
        self.corrector = corrector
        self.max_iterations = max_iterations

    def correct(
        self,
        answer: str,
        context: str = ""
    ) -> CorrectionResult:
        """迭代修正"""
        current_answer = answer
        all_corrections = []

        for i in range(self.max_iterations):
            # 检测
            detection = self.detector.detect(current_answer, context)

            if not detection.has_hallucination:
                break

            # 修正
            correction = self.corrector.correct(
                current_answer,
                detection,
                context
            )

            if correction.correction_count == 0:
                break

            current_answer = correction.corrected_answer
            all_corrections.extend(correction.corrections_made)

        return CorrectionResult(
            original_answer=answer,
            corrected_answer=current_answer,
            corrections_made=all_corrections,
            correction_count=len(all_corrections),
            success=True
        )
