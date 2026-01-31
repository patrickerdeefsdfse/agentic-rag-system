"""
答案评估器
对生成的答案进行多维度质量评估
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
import re


class EvaluationDimension(Enum):
    """评估维度"""
    RELEVANCE = "relevance"          # 相关性：答案是否与问题相关
    COMPLETENESS = "completeness"    # 完整性：答案是否完整回答了问题
    ACCURACY = "accuracy"            # 准确性：答案是否与检索内容一致
    COHERENCE = "coherence"          # 连贯性：答案是否逻辑清晰
    FAITHFULNESS = "faithfulness"    # 忠实性：答案是否忠于原文，无幻觉


@dataclass
class DimensionScore:
    """单维度评分"""
    dimension: EvaluationDimension
    score: float  # 0-1
    reason: str = ""
    suggestions: List[str] = field(default_factory=list)


@dataclass
class EvaluationResult:
    """评估结果"""
    overall_score: float  # 0-1
    dimension_scores: List[DimensionScore]
    is_acceptable: bool
    issues: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "is_acceptable": self.is_acceptable,
            "dimension_scores": [
                {
                    "dimension": ds.dimension.value,
                    "score": ds.score,
                    "reason": ds.reason,
                    "suggestions": ds.suggestions
                }
                for ds in self.dimension_scores
            ],
            "issues": self.issues,
            "improvements": self.improvements
        }

    def get_feedback(self) -> str:
        """生成人类可读的反馈"""
        feedback_parts = []

        feedback_parts.append(f"总体评分: {self.overall_score:.2f}/1.0")
        feedback_parts.append(f"是否可接受: {'是' if self.is_acceptable else '否'}")

        feedback_parts.append("\n各维度评分:")
        for ds in self.dimension_scores:
            feedback_parts.append(f"  - {ds.dimension.value}: {ds.score:.2f} - {ds.reason}")

        if self.issues:
            feedback_parts.append("\n发现的问题:")
            for issue in self.issues:
                feedback_parts.append(f"  ⚠️ {issue}")

        if self.improvements:
            feedback_parts.append("\n改进建议:")
            for improvement in self.improvements:
                feedback_parts.append(f"  💡 {improvement}")

        return "\n".join(feedback_parts)


class AnswerEvaluator:
    """答案评估器"""

    EVALUATION_PROMPT = """你是一个严格的答案质量评估专家。请评估以下答案的质量。

## 问题
{question}

## 参考上下文（检索到的内容）
{context}

## 待评估答案
{answer}

## 评估要求
请从以下5个维度进行评估，每个维度给出0-1的分数：

1. **相关性 (relevance)**: 答案是否直接回答了问题
2. **完整性 (completeness)**: 答案是否完整，没有遗漏重要信息
3. **准确性 (accuracy)**: 答案中的事实是否正确
4. **连贯性 (coherence)**: 答案是否逻辑清晰、表达流畅
5. **忠实性 (faithfulness)**: 答案是否忠于参考上下文，没有编造信息

请以JSON格式输出评估结果：
```json
{{
    "relevance": {{"score": 0.8, "reason": "..."}},
    "completeness": {{"score": 0.7, "reason": "..."}},
    "accuracy": {{"score": 0.9, "reason": "..."}},
    "coherence": {{"score": 0.85, "reason": "..."}},
    "faithfulness": {{"score": 0.75, "reason": "..."}},
    "issues": ["问题1", "问题2"],
    "improvements": ["改进建议1", "改进建议2"]
}}
```"""

    def __init__(
        self,
        llm=None,
        threshold: float = 0.7,
        weights: Dict[str, float] = None
    ):
        """
        Args:
            llm: LLM模型
            threshold: 可接受分数阈值
            weights: 各维度权重
        """
        self.llm = llm
        self.threshold = threshold
        self.weights = weights or {
            "relevance": 0.25,
            "completeness": 0.2,
            "accuracy": 0.25,
            "coherence": 0.1,
            "faithfulness": 0.2
        }

    def evaluate(
        self,
        question: str,
        answer: str,
        context: str = ""
    ) -> EvaluationResult:
        """评估答案质量"""
        if self.llm is None:
            # 如果没有LLM，使用规则评估
            return self._rule_based_evaluate(question, answer, context)

        return self._llm_evaluate(question, answer, context)

    def _llm_evaluate(
        self,
        question: str,
        answer: str,
        context: str
    ) -> EvaluationResult:
        """使用LLM评估"""
        from src.llm import Message

        prompt = self.EVALUATION_PROMPT.format(
            question=question,
            context=context or "（无参考上下文）",
            answer=answer
        )

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            # 解析JSON结果
            result_json = self._extract_json(response.content)
            return self._parse_evaluation_result(result_json)

        except Exception as e:
            print(f"LLM评估失败: {e}")
            return self._rule_based_evaluate(question, answer, context)

    def _rule_based_evaluate(
        self,
        question: str,
        answer: str,
        context: str
    ) -> EvaluationResult:
        """基于规则的评估（备选方案）"""
        dimension_scores = []

        # 1. 相关性：检查答案中是否包含问题的关键词
        question_keywords = set(self._extract_keywords(question))
        answer_keywords = set(self._extract_keywords(answer))
        relevance_overlap = len(question_keywords & answer_keywords) / max(len(question_keywords), 1)
        dimension_scores.append(DimensionScore(
            dimension=EvaluationDimension.RELEVANCE,
            score=min(relevance_overlap * 1.5, 1.0),
            reason=f"关键词覆盖率: {relevance_overlap:.2f}"
        ))

        # 2. 完整性：检查答案长度
        min_length = len(question) * 2
        completeness_score = min(len(answer) / max(min_length, 1), 1.0)
        dimension_scores.append(DimensionScore(
            dimension=EvaluationDimension.COMPLETENESS,
            score=completeness_score,
            reason=f"答案长度: {len(answer)} 字符"
        ))

        # 3. 准确性：如果有context，检查答案与context的重叠
        if context:
            context_keywords = set(self._extract_keywords(context))
            accuracy_overlap = len(answer_keywords & context_keywords) / max(len(answer_keywords), 1)
            accuracy_score = accuracy_overlap
        else:
            accuracy_score = 0.5  # 无法验证
        dimension_scores.append(DimensionScore(
            dimension=EvaluationDimension.ACCURACY,
            score=accuracy_score,
            reason="基于上下文重叠度估计" if context else "无上下文，无法验证"
        ))

        # 4. 连贯性：检查句子结构
        sentences = re.split(r'[。！？.!?]', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        coherence_score = min(len(sentences) / 3, 1.0) if sentences else 0.5
        dimension_scores.append(DimensionScore(
            dimension=EvaluationDimension.COHERENCE,
            score=coherence_score,
            reason=f"包含 {len(sentences)} 个句子"
        ))

        # 5. 忠实性：检查是否有可能的幻觉标志
        hallucination_markers = ["我认为", "可能", "大概", "也许", "似乎"]
        has_markers = any(marker in answer for marker in hallucination_markers)
        faithfulness_score = 0.6 if has_markers else 0.8
        dimension_scores.append(DimensionScore(
            dimension=EvaluationDimension.FAITHFULNESS,
            score=faithfulness_score,
            reason="检测到不确定性表述" if has_markers else "无明显幻觉标志"
        ))

        # 计算总分
        overall_score = sum(
            ds.score * self.weights.get(ds.dimension.value, 0.2)
            for ds in dimension_scores
        )

        issues = []
        improvements = []

        for ds in dimension_scores:
            if ds.score < 0.6:
                issues.append(f"{ds.dimension.value}评分较低: {ds.reason}")

        if overall_score < self.threshold:
            improvements.append("建议重新检索相关信息")
            improvements.append("建议更详细地回答问题")

        return EvaluationResult(
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            is_acceptable=overall_score >= self.threshold,
            issues=issues,
            improvements=improvements
        )

    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        try:
            import jieba
            words = list(jieba.cut(text))
        except ImportError:
            words = text.split()

        # 过滤停用词
        stopwords = {'的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '这', '那', '什么', '怎么', '如何'}
        return [w for w in words if w not in stopwords and len(w) > 1]

    def _extract_json(self, text: str) -> Dict:
        """从文本中提取JSON"""
        # 尝试找到JSON块
        json_match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接解析
            json_str = text

        return json.loads(json_str)

    def _parse_evaluation_result(self, result_json: Dict) -> EvaluationResult:
        """解析评估结果JSON"""
        dimension_scores = []

        for dim in EvaluationDimension:
            if dim.value in result_json:
                dim_data = result_json[dim.value]
                dimension_scores.append(DimensionScore(
                    dimension=dim,
                    score=float(dim_data.get("score", 0.5)),
                    reason=dim_data.get("reason", "")
                ))

        # 计算总分
        overall_score = sum(
            ds.score * self.weights.get(ds.dimension.value, 0.2)
            for ds in dimension_scores
        )

        return EvaluationResult(
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            is_acceptable=overall_score >= self.threshold,
            issues=result_json.get("issues", []),
            improvements=result_json.get("improvements", [])
        )


class ChainOfVerification:
    """链式验证 (Chain-of-Verification, CoVe)

    参考: Chain-of-Verification Reduces Hallucination in Large Language Models
    流程: 生成答案 → 生成验证问题 → 独立回答验证问题 → 根据验证修正答案
    """

    VERIFICATION_PROMPT = """基于以下问题和初步答案，请生成3-5个用于验证答案正确性的验证问题。

原问题: {question}
初步答案: {answer}

请生成验证问题（每行一个问题）："""

    VERIFY_PROMPT = """请独立回答以下问题（不要参考之前的答案）：

问题: {verification_question}
参考上下文: {context}

请简洁回答："""

    REFINEMENT_PROMPT = """请根据验证结果修正初步答案。

原问题: {question}
初步答案: {answer}

验证结果:
{verification_results}

如果验证结果与初步答案有冲突，请修正答案。如果没有冲突，保持原答案。
请输出修正后的答案："""

    def __init__(self, llm=None):
        self.llm = llm

    def verify_and_refine(
        self,
        question: str,
        answer: str,
        context: str = ""
    ) -> Tuple[str, Dict[str, Any]]:
        """验证并修正答案"""
        if self.llm is None:
            return answer, {"verified": False, "reason": "No LLM available"}

        from src.llm import Message

        # Step 1: 生成验证问题
        verification_response = self.llm.chat([
            Message(role="user", content=self.VERIFICATION_PROMPT.format(
                question=question,
                answer=answer
            ))
        ])

        verification_questions = [
            q.strip() for q in verification_response.content.strip().split("\n")
            if q.strip() and not q.strip().startswith("#")
        ][:5]

        # Step 2: 独立回答验证问题
        verification_results = []
        for vq in verification_questions:
            verify_response = self.llm.chat([
                Message(role="user", content=self.VERIFY_PROMPT.format(
                    verification_question=vq,
                    context=context or "（无上下文）"
                ))
            ])
            verification_results.append({
                "question": vq,
                "answer": verify_response.content.strip()
            })

        # Step 3: 根据验证结果修正答案
        verification_text = "\n".join([
            f"Q: {vr['question']}\nA: {vr['answer']}"
            for vr in verification_results
        ])

        refinement_response = self.llm.chat([
            Message(role="user", content=self.REFINEMENT_PROMPT.format(
                question=question,
                answer=answer,
                verification_results=verification_text
            ))
        ])

        refined_answer = refinement_response.content.strip()

        return refined_answer, {
            "verified": True,
            "verification_questions": verification_questions,
            "verification_results": verification_results,
            "original_answer": answer,
            "refined_answer": refined_answer
        }
