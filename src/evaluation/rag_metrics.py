"""
RAG评估框架
参考RAGAS (Retrieval Augmented Generation Assessment) 论文实现
论文: https://arxiv.org/abs/2309.15217

核心指标:
1. Faithfulness (忠实度): 答案是否忠于检索到的上下文
2. Answer Relevancy (答案相关性): 答案是否回答了问题
3. Context Precision (上下文精确度): 检索内容是否精确相关
4. Context Recall (上下文召回率): 是否检索到了所需信息
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import re
import json


@dataclass
class EvalSample:
    """评估样本"""
    question: str
    answer: str
    contexts: List[str]  # 检索到的上下文
    ground_truth: str = ""  # 参考答案（可选）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "contexts": self.contexts,
            "ground_truth": self.ground_truth
        }


@dataclass
class MetricResult:
    """指标结果"""
    name: str
    score: float  # 0-1
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "details": self.details
        }


@dataclass
class EvalResult:
    """评估结果"""
    sample: EvalSample
    metrics: List[MetricResult]
    overall_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample": self.sample.to_dict(),
            "metrics": [m.to_dict() for m in self.metrics],
            "overall_score": self.overall_score
        }

    def get_metric(self, name: str) -> Optional[MetricResult]:
        for m in self.metrics:
            if m.name == name:
                return m
        return None


class BaseMetric(ABC):
    """评估指标基类"""

    name: str = "base_metric"

    def __init__(self, llm=None):
        self.llm = llm

    @abstractmethod
    def compute(self, sample: EvalSample) -> MetricResult:
        """计算指标"""
        pass


class FaithfulnessMetric(BaseMetric):
    """忠实度指标

    评估答案中的声明是否被检索到的上下文支持
    参考RAGAS的实现思路
    """

    name = "faithfulness"

    CLAIM_EXTRACTION_PROMPT = """请从以下答案中提取所有事实性声明。
每个声明应该是一个独立的、可验证的陈述。

答案:
{answer}

请以JSON数组格式输出声明列表:
```json
["声明1", "声明2", "声明3"]
```"""

    NLI_PROMPT = """判断以下声明是否被上下文支持。

上下文:
{context}

声明: {claim}

请判断:
- "supported": 上下文明确支持该声明
- "not_supported": 上下文不支持或与声明矛盾
- "no_info": 上下文中没有相关信息

只输出一个词: supported / not_supported / no_info"""

    def compute(self, sample: EvalSample) -> MetricResult:
        """计算忠实度"""
        if not sample.answer or not sample.contexts:
            return MetricResult(name=self.name, score=0.0, details={"error": "空答案或上下文"})

        # 1. 提取声明
        claims = self._extract_claims(sample.answer)

        if not claims:
            return MetricResult(name=self.name, score=1.0, details={"claims": 0})

        # 2. 验证每个声明
        context = "\n\n".join(sample.contexts)
        supported_count = 0
        verification_results = []

        for claim in claims:
            result = self._verify_claim(claim, context)
            verification_results.append({"claim": claim, "result": result})
            if result == "supported":
                supported_count += 1

        # 3. 计算分数
        score = supported_count / len(claims) if claims else 1.0

        return MetricResult(
            name=self.name,
            score=score,
            details={
                "total_claims": len(claims),
                "supported_claims": supported_count,
                "verifications": verification_results
            }
        )

    def _extract_claims(self, answer: str) -> List[str]:
        """提取声明"""
        if self.llm is None:
            # 规则方法：按句子分割
            sentences = re.split(r'[。！？.!?]', answer)
            return [s.strip() for s in sentences if len(s.strip()) > 10]

        from src.llm import Message

        prompt = self.CLAIM_EXTRACTION_PROMPT.format(answer=answer)

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])

            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                claims = json.loads(json_match.group(1))
            else:
                claims = json.loads(response.content)

            return claims if isinstance(claims, list) else []
        except Exception:
            # 降级到规则方法
            sentences = re.split(r'[。！？.!?]', answer)
            return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _verify_claim(self, claim: str, context: str) -> str:
        """验证声明"""
        if self.llm is None:
            # 规则方法：关键词匹配
            claim_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', claim.lower()))
            context_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', context.lower()))
            overlap = len(claim_words & context_words) / len(claim_words) if claim_words else 0
            return "supported" if overlap > 0.5 else "not_supported"

        from src.llm import Message

        prompt = self.NLI_PROMPT.format(context=context[:3000], claim=claim)

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])
            result = response.content.strip().lower()

            if "supported" in result and "not" not in result:
                return "supported"
            elif "not_supported" in result or "not supported" in result:
                return "not_supported"
            else:
                return "no_info"
        except Exception:
            return "no_info"


class AnswerRelevancyMetric(BaseMetric):
    """答案相关性指标

    评估答案是否真正回答了问题
    """

    name = "answer_relevancy"

    RELEVANCY_PROMPT = """请评估以下答案与问题的相关程度。

问题: {question}

答案: {answer}

评分标准 (0-10):
- 10: 完全回答了问题，信息准确完整
- 7-9: 基本回答了问题，可能缺少部分信息
- 4-6: 部分相关，但没有直接回答问题
- 1-3: 基本不相关
- 0: 完全不相关

请输出JSON格式:
```json
{{"score": 分数, "reason": "评分理由"}}
```"""

    def compute(self, sample: EvalSample) -> MetricResult:
        """计算答案相关性"""
        if not sample.answer:
            return MetricResult(name=self.name, score=0.0, details={"error": "空答案"})

        if self.llm is None:
            return self._rule_based_relevancy(sample)

        from src.llm import Message

        prompt = self.RELEVANCY_PROMPT.format(
            question=sample.question,
            answer=sample.answer
        )

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])

            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                result = json.loads(response.content)

            score = float(result.get("score", 5)) / 10

            return MetricResult(
                name=self.name,
                score=min(1.0, max(0.0, score)),
                details={"reason": result.get("reason", "")}
            )
        except Exception as e:
            return self._rule_based_relevancy(sample)

    def _rule_based_relevancy(self, sample: EvalSample) -> MetricResult:
        """规则方法计算相关性"""
        question_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', sample.question.lower()))
        answer_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', sample.answer.lower()))

        # 去除停用词
        stopwords = {'的', '是', '在', '有', '和', '了', '我', '你', '他', 'the', 'a', 'is', 'are'}
        question_words -= stopwords
        answer_words -= stopwords

        if not question_words:
            return MetricResult(name=self.name, score=0.5, details={"method": "rule_based"})

        overlap = len(question_words & answer_words) / len(question_words)

        # 答案长度因子
        length_factor = min(1.0, len(sample.answer) / 50)

        score = overlap * 0.7 + length_factor * 0.3

        return MetricResult(
            name=self.name,
            score=min(1.0, score),
            details={"method": "rule_based", "overlap": overlap}
        )


class ContextPrecisionMetric(BaseMetric):
    """上下文精确度指标

    评估检索到的上下文是否精确相关
    """

    name = "context_precision"

    PRECISION_PROMPT = """评估以下检索到的文档与问题的相关程度。

问题: {question}

文档: {context}

这个文档对回答问题有多大帮助？
- "highly_relevant": 直接相关，包含答案所需的核心信息
- "relevant": 相关，包含有用的背景信息
- "partially_relevant": 部分相关，只有少量有用信息
- "not_relevant": 不相关

只输出一个选项:"""

    def compute(self, sample: EvalSample) -> MetricResult:
        """计算上下文精确度"""
        if not sample.contexts:
            return MetricResult(name=self.name, score=0.0, details={"error": "无上下文"})

        relevance_scores = []
        relevance_map = {
            "highly_relevant": 1.0,
            "relevant": 0.7,
            "partially_relevant": 0.3,
            "not_relevant": 0.0
        }

        for i, context in enumerate(sample.contexts):
            relevance = self._assess_relevance(sample.question, context)
            score = relevance_map.get(relevance, 0.3)
            relevance_scores.append({
                "context_id": i,
                "relevance": relevance,
                "score": score
            })

        # 加权平均（排名靠前的权重更高）
        weights = [1 / (i + 1) for i in range(len(relevance_scores))]
        total_weight = sum(weights)
        weighted_score = sum(
            rs["score"] * w for rs, w in zip(relevance_scores, weights)
        ) / total_weight

        return MetricResult(
            name=self.name,
            score=weighted_score,
            details={"context_relevances": relevance_scores}
        )

    def _assess_relevance(self, question: str, context: str) -> str:
        """评估单个文档的相关性"""
        if self.llm is None:
            # 规则方法
            q_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', question.lower()))
            c_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', context.lower()))
            overlap = len(q_words & c_words) / len(q_words) if q_words else 0

            if overlap > 0.6:
                return "highly_relevant"
            elif overlap > 0.4:
                return "relevant"
            elif overlap > 0.2:
                return "partially_relevant"
            return "not_relevant"

        from src.llm import Message

        prompt = self.PRECISION_PROMPT.format(
            question=question,
            context=context[:1000]
        )

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])
            result = response.content.strip().lower().replace(" ", "_")

            for key in ["highly_relevant", "relevant", "partially_relevant", "not_relevant"]:
                if key in result:
                    return key
            return "partially_relevant"
        except Exception:
            return "partially_relevant"


class ContextRecallMetric(BaseMetric):
    """上下文召回率指标

    评估参考答案中的信息是否被检索到的上下文覆盖
    需要ground_truth
    """

    name = "context_recall"

    def compute(self, sample: EvalSample) -> MetricResult:
        """计算上下文召回率"""
        if not sample.ground_truth:
            return MetricResult(
                name=self.name,
                score=0.5,
                details={"error": "无参考答案，无法计算召回率"}
            )

        if not sample.contexts:
            return MetricResult(name=self.name, score=0.0, details={"error": "无上下文"})

        # 提取参考答案中的关键信息
        gt_sentences = re.split(r'[。！？.!?]', sample.ground_truth)
        gt_sentences = [s.strip() for s in gt_sentences if len(s.strip()) > 5]

        if not gt_sentences:
            return MetricResult(name=self.name, score=1.0, details={"sentences": 0})

        context_text = " ".join(sample.contexts).lower()
        covered_count = 0
        coverage_details = []

        for sentence in gt_sentences:
            # 检查句子中的关键词是否在上下文中
            words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', sentence.lower()))
            words = {w for w in words if len(w) > 1}  # 过滤单字符

            if not words:
                covered_count += 1
                continue

            found_words = sum(1 for w in words if w in context_text)
            coverage = found_words / len(words)

            is_covered = coverage > 0.5
            if is_covered:
                covered_count += 1

            coverage_details.append({
                "sentence": sentence[:50],
                "coverage": coverage,
                "is_covered": is_covered
            })

        score = covered_count / len(gt_sentences)

        return MetricResult(
            name=self.name,
            score=score,
            details={
                "total_sentences": len(gt_sentences),
                "covered_sentences": covered_count,
                "details": coverage_details
            }
        )


class AnswerCorrectnessMetric(BaseMetric):
    """答案正确性指标

    评估答案与参考答案的匹配程度
    需要ground_truth
    """

    name = "answer_correctness"

    CORRECTNESS_PROMPT = """比较生成的答案与参考答案的一致性。

问题: {question}

生成的答案: {answer}

参考答案: {ground_truth}

评估生成答案的正确性 (0-10分):
- 10: 与参考答案完全一致
- 7-9: 核心信息正确，可能有细节差异
- 4-6: 部分正确，有明显遗漏或错误
- 1-3: 大部分不正确
- 0: 完全错误

输出JSON:
```json
{{"score": 分数, "correct_parts": "正确的部分", "incorrect_parts": "错误的部分"}}
```"""

    def compute(self, sample: EvalSample) -> MetricResult:
        """计算答案正确性"""
        if not sample.ground_truth:
            return MetricResult(
                name=self.name,
                score=0.5,
                details={"error": "无参考答案"}
            )

        if self.llm is None:
            return self._rule_based_correctness(sample)

        from src.llm import Message

        prompt = self.CORRECTNESS_PROMPT.format(
            question=sample.question,
            answer=sample.answer,
            ground_truth=sample.ground_truth
        )

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])

            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                result = json.loads(response.content)

            score = float(result.get("score", 5)) / 10

            return MetricResult(
                name=self.name,
                score=min(1.0, max(0.0, score)),
                details={
                    "correct_parts": result.get("correct_parts", ""),
                    "incorrect_parts": result.get("incorrect_parts", "")
                }
            )
        except Exception:
            return self._rule_based_correctness(sample)

    def _rule_based_correctness(self, sample: EvalSample) -> MetricResult:
        """规则方法计算正确性"""
        gt_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', sample.ground_truth.lower()))
        ans_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', sample.answer.lower()))

        if not gt_words:
            return MetricResult(name=self.name, score=0.5, details={"method": "rule_based"})

        # F1 score
        precision = len(gt_words & ans_words) / len(ans_words) if ans_words else 0
        recall = len(gt_words & ans_words) / len(gt_words)

        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return MetricResult(
            name=self.name,
            score=f1,
            details={"method": "rule_based", "precision": precision, "recall": recall}
        )


class RAGEvaluator:
    """RAG评估器

    整合多个指标进行综合评估
    """

    def __init__(
        self,
        llm=None,
        metrics: List[str] = None
    ):
        self.llm = llm

        # 默认指标
        default_metrics = ["faithfulness", "answer_relevancy", "context_precision"]
        metric_names = metrics or default_metrics

        # 初始化指标
        self.metrics: List[BaseMetric] = []
        metric_classes = {
            "faithfulness": FaithfulnessMetric,
            "answer_relevancy": AnswerRelevancyMetric,
            "context_precision": ContextPrecisionMetric,
            "context_recall": ContextRecallMetric,
            "answer_correctness": AnswerCorrectnessMetric
        }

        for name in metric_names:
            if name in metric_classes:
                self.metrics.append(metric_classes[name](llm=llm))

    def evaluate(self, sample: EvalSample) -> EvalResult:
        """评估单个样本"""
        metric_results = []

        for metric in self.metrics:
            result = metric.compute(sample)
            metric_results.append(result)

        # 计算综合分数（加权平均）
        if metric_results:
            overall_score = sum(r.score for r in metric_results) / len(metric_results)
        else:
            overall_score = 0.0

        return EvalResult(
            sample=sample,
            metrics=metric_results,
            overall_score=overall_score
        )

    def evaluate_batch(self, samples: List[EvalSample]) -> Dict[str, Any]:
        """批量评估"""
        results = []

        for sample in samples:
            result = self.evaluate(sample)
            results.append(result)

        # 汇总统计
        summary = {
            "total_samples": len(samples),
            "overall_score": sum(r.overall_score for r in results) / len(results) if results else 0,
            "metric_averages": {}
        }

        for metric in self.metrics:
            scores = [r.get_metric(metric.name).score for r in results if r.get_metric(metric.name)]
            summary["metric_averages"][metric.name] = sum(scores) / len(scores) if scores else 0

        return {
            "results": [r.to_dict() for r in results],
            "summary": summary
        }


def create_evaluator(llm=None, metrics: List[str] = None) -> RAGEvaluator:
    """创建评估器"""
    return RAGEvaluator(llm=llm, metrics=metrics)
