"""
反思器模块 (Reflector)
实现自我反思和改进策略生成
参考: Reflexion: Language Agents with Verbal Reinforcement Learning (NeurIPS 2023)
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .evaluator import EvaluationResult
from .critic import CriticResult


class ReflectionStrategy(Enum):
    """反思策略"""
    RETRY_WITH_FEEDBACK = "retry_with_feedback"      # 带反馈重试
    REFINE_QUERY = "refine_query"                    # 优化检索查询
    EXPAND_CONTEXT = "expand_context"                # 扩展上下文
    DECOMPOSE_QUESTION = "decompose_question"        # 分解问题
    CHANGE_APPROACH = "change_approach"              # 更换方法


@dataclass
class ReflectionResult:
    """反思结果"""
    should_retry: bool
    strategy: Optional[ReflectionStrategy]
    verbal_feedback: str  # 语义梯度信号
    refined_query: Optional[str] = None
    sub_questions: List[str] = field(default_factory=list)
    action_plan: List[str] = field(default_factory=list)
    memory_update: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_retry": self.should_retry,
            "strategy": self.strategy.value if self.strategy else None,
            "verbal_feedback": self.verbal_feedback,
            "refined_query": self.refined_query,
            "sub_questions": self.sub_questions,
            "action_plan": self.action_plan
        }


class Reflector:
    """反思器

    核心思想：将评估结果转换为"语义梯度信号"，指导Agent改进
    """

    REFLECTION_PROMPT = """你是一个智能助手的自我反思模块。根据之前的执行情况，请进行深度反思。

## 原始问题
{question}

## 之前的答案
{answer}

## 评估反馈
{feedback}

## 已尝试次数
{attempt_count}

## 反思要求
1. 分析失败原因
2. 思考如何改进
3. 决定下一步策略

## 可选策略
- retry_with_feedback: 根据反馈重新生成答案
- refine_query: 优化检索查询词
- expand_context: 检索更多相关信息
- decompose_question: 将问题分解为子问题
- change_approach: 尝试完全不同的方法

请以JSON格式输出反思结果：
```json
{{
    "should_retry": true/false,
    "strategy": "策略名称",
    "analysis": "失败原因分析",
    "verbal_feedback": "给自己的改进建议（这是关键的语义梯度信号）",
    "refined_query": "优化后的检索查询（如果选择refine_query策略）",
    "sub_questions": ["子问题1", "子问题2"],
    "action_plan": ["步骤1", "步骤2"]
}}
```"""

    def __init__(
        self,
        llm=None,
        max_retries: int = 3,
        min_score_threshold: float = 0.7
    ):
        self.llm = llm
        self.max_retries = max_retries
        self.min_score_threshold = min_score_threshold

        # 反思记忆：存储历次尝试的教训
        self.reflection_memory: List[Dict[str, Any]] = []

    def reflect(
        self,
        question: str,
        answer: str,
        evaluation: EvaluationResult,
        critic_result: CriticResult = None,
        attempt_count: int = 1
    ) -> ReflectionResult:
        """进行反思"""
        # 如果分数已达标，无需重试
        if evaluation.is_acceptable:
            return ReflectionResult(
                should_retry=False,
                strategy=None,
                verbal_feedback="答案质量已达标，无需改进。"
            )

        # 如果已达最大重试次数
        if attempt_count >= self.max_retries:
            return ReflectionResult(
                should_retry=False,
                strategy=None,
                verbal_feedback=f"已达最大重试次数({self.max_retries})，接受当前答案。"
            )

        # 构建反馈信息
        feedback = self._build_feedback(evaluation, critic_result)

        if self.llm is None:
            return self._rule_based_reflect(question, answer, evaluation, attempt_count)

        return self._llm_reflect(question, answer, feedback, attempt_count)

    def _build_feedback(
        self,
        evaluation: EvaluationResult,
        critic_result: CriticResult = None
    ) -> str:
        """构建反馈信息"""
        parts = []

        # 评估反馈
        parts.append("【评估结果】")
        parts.append(evaluation.get_feedback())

        # 批评反馈
        if critic_result and critic_result.feedbacks:
            parts.append("\n【批评反馈】")
            parts.append(critic_result.to_verbal_feedback())

        return "\n".join(parts)

    def _llm_reflect(
        self,
        question: str,
        answer: str,
        feedback: str,
        attempt_count: int
    ) -> ReflectionResult:
        """使用LLM进行反思"""
        from src.llm import Message
        import json
        import re

        prompt = self.REFLECTION_PROMPT.format(
            question=question,
            answer=answer,
            feedback=feedback,
            attempt_count=attempt_count
        )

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

            return self._parse_reflection_result(result_json)

        except Exception as e:
            print(f"LLM反思失败: {e}")
            return self._rule_based_reflect(question, answer, None, attempt_count)

    def _rule_based_reflect(
        self,
        question: str,
        answer: str,
        evaluation: EvaluationResult,
        attempt_count: int
    ) -> ReflectionResult:
        """基于规则的反思"""
        # 根据评估结果选择策略
        if evaluation:
            low_dimensions = [
                ds for ds in evaluation.dimension_scores
                if ds.score < 0.6
            ]

            if any(ds.dimension.value == "faithfulness" for ds in low_dimensions):
                strategy = ReflectionStrategy.EXPAND_CONTEXT
                verbal_feedback = "答案可能包含不准确信息，需要检索更多上下文来验证。"
            elif any(ds.dimension.value == "completeness" for ds in low_dimensions):
                strategy = ReflectionStrategy.DECOMPOSE_QUESTION
                verbal_feedback = "答案不够完整，需要将问题分解为多个子问题逐一回答。"
            elif any(ds.dimension.value == "relevance" for ds in low_dimensions):
                strategy = ReflectionStrategy.REFINE_QUERY
                verbal_feedback = "答案与问题不够相关，需要优化检索查询。"
            else:
                strategy = ReflectionStrategy.RETRY_WITH_FEEDBACK
                verbal_feedback = "根据反馈重新生成答案，注意之前的问题。"
        else:
            strategy = ReflectionStrategy.RETRY_WITH_FEEDBACK
            verbal_feedback = "重新尝试生成答案。"

        # 生成优化后的查询
        refined_query = None
        if strategy == ReflectionStrategy.REFINE_QUERY:
            # 简单的查询扩展
            refined_query = f"{question} 详细解释 具体例子"

        # 生成子问题
        sub_questions = []
        if strategy == ReflectionStrategy.DECOMPOSE_QUESTION:
            # 简单的问题分解
            sub_questions = [
                f"{question} 的定义是什么？",
                f"{question} 的关键点有哪些？",
                f"{question} 的具体例子是什么？"
            ]

        return ReflectionResult(
            should_retry=True,
            strategy=strategy,
            verbal_feedback=verbal_feedback,
            refined_query=refined_query,
            sub_questions=sub_questions,
            action_plan=[
                f"使用策略: {strategy.value}",
                "重新生成答案",
                "进行质量评估"
            ]
        )

    def _parse_reflection_result(self, result_json: Dict) -> ReflectionResult:
        """解析反思结果JSON"""
        try:
            strategy = ReflectionStrategy(result_json.get("strategy", "retry_with_feedback"))
        except ValueError:
            strategy = ReflectionStrategy.RETRY_WITH_FEEDBACK

        return ReflectionResult(
            should_retry=result_json.get("should_retry", True),
            strategy=strategy,
            verbal_feedback=result_json.get("verbal_feedback", ""),
            refined_query=result_json.get("refined_query"),
            sub_questions=result_json.get("sub_questions", []),
            action_plan=result_json.get("action_plan", [])
        )

    def update_memory(self, reflection: ReflectionResult, outcome: str):
        """更新反思记忆"""
        self.reflection_memory.append({
            "verbal_feedback": reflection.verbal_feedback,
            "strategy": reflection.strategy.value if reflection.strategy else None,
            "outcome": outcome
        })

        # 保持记忆大小
        if len(self.reflection_memory) > 10:
            self.reflection_memory = self.reflection_memory[-10:]

    def get_memory_context(self) -> str:
        """获取记忆上下文（用于指导后续反思）"""
        if not self.reflection_memory:
            return ""

        parts = ["【历史反思记忆】"]
        for i, mem in enumerate(self.reflection_memory[-5:], 1):
            parts.append(f"{i}. 策略: {mem['strategy']}, 结果: {mem['outcome']}")

        return "\n".join(parts)


class ReflexionAgent:
    """Reflexion Agent

    完整实现Reflexion论文的Agent
    包含: Actor (行动者) + Evaluator (评估者) + Self-Reflection (反思)
    """

    def __init__(
        self,
        actor_llm=None,
        evaluator_llm=None,
        max_trials: int = 3
    ):
        from .evaluator import AnswerEvaluator
        from .critic import Critic

        self.actor_llm = actor_llm
        self.evaluator = AnswerEvaluator(llm=evaluator_llm)
        self.critic = Critic(llm=evaluator_llm)
        self.reflector = Reflector(llm=evaluator_llm, max_retries=max_trials)
        self.max_trials = max_trials

    def run(
        self,
        question: str,
        context: str = "",
        initial_answer: str = None
    ) -> Tuple[str, Dict[str, Any]]:
        """运行Reflexion循环"""
        trajectory = {
            "trials": [],
            "final_answer": None,
            "total_trials": 0
        }

        # 初始答案
        if initial_answer:
            answer = initial_answer
        else:
            answer = self._generate_answer(question, context)

        for trial in range(self.max_trials):
            trial_info = {
                "trial_num": trial + 1,
                "answer": answer
            }

            # 评估
            evaluation = self.evaluator.evaluate(question, answer, context)
            trial_info["evaluation"] = evaluation.to_dict()

            # 批评
            critic_result = self.critic.critique(question, answer, context)
            trial_info["critic"] = critic_result.to_verbal_feedback()

            # 反思
            reflection = self.reflector.reflect(
                question, answer, evaluation, critic_result,
                attempt_count=trial + 1
            )
            trial_info["reflection"] = reflection.to_dict()

            trajectory["trials"].append(trial_info)

            # 检查是否需要继续
            if not reflection.should_retry:
                break

            # 根据反思结果改进答案
            answer = self._improve_answer(
                question, answer, context, reflection
            )

        trajectory["final_answer"] = answer
        trajectory["total_trials"] = len(trajectory["trials"])

        return answer, trajectory

    def _generate_answer(self, question: str, context: str) -> str:
        """生成初始答案"""
        if self.actor_llm is None:
            return f"关于'{question}'的回答..."

        from src.llm import Message

        prompt = f"""请回答以下问题。

参考信息:
{context if context else '（无参考信息）'}

问题: {question}

请给出详细、准确的回答："""

        response = self.actor_llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content

    def _improve_answer(
        self,
        question: str,
        previous_answer: str,
        context: str,
        reflection: ReflectionResult
    ) -> str:
        """根据反思改进答案"""
        if self.actor_llm is None:
            return previous_answer

        from src.llm import Message

        prompt = f"""请根据反馈改进之前的回答。

问题: {question}

参考信息:
{context if context else '（无参考信息）'}

之前的回答:
{previous_answer}

反馈与改进建议:
{reflection.verbal_feedback}

请生成改进后的回答："""

        response = self.actor_llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content
