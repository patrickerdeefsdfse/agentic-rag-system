"""
自反思Agent
集成RAG + ReAct + Self-Reflection的完整Agent
"""

import time
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from .evaluator import AnswerEvaluator, EvaluationResult, ChainOfVerification
from .critic import Critic, CriticResult
from .reflector import Reflector, ReflectionResult, ReflectionStrategy


@dataclass
class SelfReflectionStep:
    """自反思步骤记录"""
    step_num: int
    answer: str
    evaluation: Optional[EvaluationResult] = None
    critic_result: Optional[CriticResult] = None
    reflection: Optional[ReflectionResult] = None
    refined_answer: Optional[str] = None
    time_taken: float = 0


@dataclass
class SelfReflectionResult:
    """自反思结果"""
    success: bool
    final_answer: str
    steps: List[SelfReflectionStep]
    total_iterations: int
    total_time: float
    improvement_trajectory: List[float]  # 分数变化轨迹
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_summary(self) -> str:
        """获取摘要"""
        parts = [
            f"✅ 自反思完成" if self.success else "⚠️ 自反思未完全成功",
            f"总迭代次数: {self.total_iterations}",
            f"总耗时: {self.total_time:.2f}秒",
            f"分数变化: {' → '.join([f'{s:.2f}' for s in self.improvement_trajectory])}"
        ]
        return "\n".join(parts)


class SelfReflectionAgent:
    """自反思Agent

    核心流程:
    1. 生成初始答案（使用RAG检索+LLM生成）
    2. 评估答案质量
    3. 如果不达标，进行反思
    4. 根据反思结果改进答案
    5. 重复2-4直到达标或达到最大次数

    参考论文:
    - Reflexion (NeurIPS 2023): 语义梯度信号
    - Self-Refine (NeurIPS 2023): 迭代式自我改进
    - Chain-of-Verification (2023): 验证链
    """

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        max_iterations: int = 3,
        quality_threshold: float = 0.7,
        use_chain_of_verification: bool = True,
        verbose: bool = True
    ):
        """
        Args:
            llm: LLM模型
            knowledge_base: 知识库（用于RAG）
            max_iterations: 最大迭代次数
            quality_threshold: 质量阈值
            use_chain_of_verification: 是否使用链式验证
            verbose: 详细输出
        """
        self.llm = llm
        self.knowledge_base = knowledge_base
        self.max_iterations = max_iterations
        self.quality_threshold = quality_threshold
        self.use_cov = use_chain_of_verification
        self.verbose = verbose

        # 初始化组件
        self.evaluator = AnswerEvaluator(llm=llm, threshold=quality_threshold)
        self.critic = Critic(llm=llm)
        self.reflector = Reflector(llm=llm, max_retries=max_iterations)

        if use_chain_of_verification:
            self.cov = ChainOfVerification(llm=llm)
        else:
            self.cov = None

    def run(self, question: str, context: str = None) -> SelfReflectionResult:
        """运行自反思Agent"""
        start_time = time.time()
        steps: List[SelfReflectionStep] = []
        improvement_trajectory: List[float] = []

        # 1. 获取上下文（如果有知识库）
        if context is None and self.knowledge_base is not None:
            context = self.knowledge_base.get_relevant_context(question)
            if self.verbose:
                print(f"📚 从知识库检索到 {len(context)} 字符的上下文")

        # 2. 生成初始答案
        if self.verbose:
            print(f"\n{'='*50}")
            print(f"🤔 自反思Agent开始处理")
            print(f"{'='*50}")
            print(f"问题: {question[:100]}...")

        answer = self._generate_initial_answer(question, context)

        if self.verbose:
            print(f"\n📝 初始答案: {answer[:200]}...")

        # 3. 迭代改进
        for i in range(self.max_iterations):
            step_start = time.time()
            step = SelfReflectionStep(step_num=i + 1, answer=answer)

            if self.verbose:
                print(f"\n--- 迭代 {i + 1}/{self.max_iterations} ---")

            # 3.1 评估答案质量
            evaluation = self.evaluator.evaluate(question, answer, context or "")
            step.evaluation = evaluation
            improvement_trajectory.append(evaluation.overall_score)

            if self.verbose:
                print(f"📊 评分: {evaluation.overall_score:.2f} (阈值: {self.quality_threshold})")

            # 3.2 如果达标，结束
            if evaluation.is_acceptable:
                if self.verbose:
                    print(f"✅ 答案质量达标!")

                # 可选：使用Chain-of-Verification进行最终验证
                if self.cov and context:
                    verified_answer, cov_info = self.cov.verify_and_refine(
                        question, answer, context
                    )
                    if verified_answer != answer:
                        if self.verbose:
                            print(f"🔍 CoV验证后修正答案")
                        answer = verified_answer
                        step.refined_answer = verified_answer

                step.time_taken = time.time() - step_start
                steps.append(step)
                break

            # 3.3 生成批评
            critic_result = self.critic.critique(question, answer, context or "")
            step.critic_result = critic_result

            if self.verbose:
                print(f"💭 批评: {critic_result.summary}")

            # 3.4 反思
            reflection = self.reflector.reflect(
                question, answer, evaluation, critic_result,
                attempt_count=i + 1
            )
            step.reflection = reflection

            if self.verbose:
                print(f"🔄 反思策略: {reflection.strategy.value if reflection.strategy else 'None'}")
                print(f"💡 反馈: {reflection.verbal_feedback[:100]}...")

            # 3.5 根据反思改进答案
            if reflection.should_retry:
                answer = self._improve_answer(
                    question, answer, context, reflection
                )
                step.refined_answer = answer

                if self.verbose:
                    print(f"📝 改进后答案: {answer[:200]}...")
            else:
                if self.verbose:
                    print(f"⏹️ 停止迭代: {reflection.verbal_feedback}")

            step.time_taken = time.time() - step_start
            steps.append(step)

            if not reflection.should_retry:
                break

        total_time = time.time() - start_time

        # 构建结果
        final_evaluation = self.evaluator.evaluate(question, answer, context or "")
        success = final_evaluation.is_acceptable

        result = SelfReflectionResult(
            success=success,
            final_answer=answer,
            steps=steps,
            total_iterations=len(steps),
            total_time=total_time,
            improvement_trajectory=improvement_trajectory,
            metadata={
                "question": question,
                "has_context": context is not None,
                "final_score": final_evaluation.overall_score
            }
        )

        if self.verbose:
            print(f"\n{'='*50}")
            print(result.get_summary())
            print(f"{'='*50}")

        return result

    def _generate_initial_answer(self, question: str, context: str = None) -> str:
        """生成初始答案"""
        if self.llm is None:
            return f"关于'{question}'的初步回答..."

        from src.llm import Message

        if context:
            prompt = f"""请根据以下参考信息回答问题。

参考信息:
{context}

问题: {question}

请给出准确、完整的回答。如果参考信息不足以回答问题，请明确指出。"""
        else:
            prompt = f"""请回答以下问题:

{question}

请给出准确、完整的回答。"""

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content.strip()

    def _improve_answer(
        self,
        question: str,
        previous_answer: str,
        context: str,
        reflection: ReflectionResult
    ) -> str:
        """根据反思改进答案"""
        if self.llm is None:
            return previous_answer

        from src.llm import Message

        # 根据不同策略构建prompt
        if reflection.strategy == ReflectionStrategy.DECOMPOSE_QUESTION:
            # 问题分解策略
            sub_answers = []
            for sq in reflection.sub_questions[:3]:
                sub_response = self.llm.chat([
                    Message(role="user", content=f"请简洁回答: {sq}\n\n参考信息: {context or '无'}")
                ])
                sub_answers.append(f"- {sq}: {sub_response.content.strip()}")

            prompt = f"""请综合以下子问题的答案，给出完整回答。

原问题: {question}

子问题答案:
{chr(10).join(sub_answers)}

请综合以上信息，给出完整的回答："""

        elif reflection.strategy == ReflectionStrategy.REFINE_QUERY:
            # 如果有知识库，使用优化后的查询重新检索
            if self.knowledge_base and reflection.refined_query:
                new_context = self.knowledge_base.get_relevant_context(
                    reflection.refined_query
                )
                context = f"{context or ''}\n\n【补充检索】\n{new_context}"

            prompt = f"""请根据以下参考信息重新回答问题。

参考信息:
{context or '无'}

问题: {question}

之前的回答存在以下问题:
{reflection.verbal_feedback}

请给出改进后的回答："""

        else:
            # 默认：带反馈重试
            prompt = f"""请根据反馈改进之前的回答。

问题: {question}

参考信息:
{context or '无'}

之前的回答:
{previous_answer}

反馈:
{reflection.verbal_feedback}

请生成改进后的回答（注意解决上述问题）："""

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content.strip()

    def chat(self, question: str) -> str:
        """简单聊天接口"""
        result = self.run(question)
        return result.final_answer


class AdaptiveSelfReflectionAgent(SelfReflectionAgent):
    """自适应自反思Agent

    根据问题复杂度动态调整策略:
    - 简单问题：少量迭代，快速返回
    - 复杂问题：更多迭代，深度反思
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.complexity_threshold = 0.7

    def _estimate_complexity(self, question: str) -> float:
        """估计问题复杂度"""
        # 简单的复杂度估计
        complexity = 0.5

        # 长问题通常更复杂
        if len(question) > 100:
            complexity += 0.2

        # 包含多个疑问词
        question_words = ['什么', '为什么', '如何', '怎样', '哪些', '多少', 'what', 'why', 'how', 'which']
        question_count = sum(1 for w in question_words if w in question.lower())
        if question_count > 1:
            complexity += 0.1 * question_count

        # 包含专业术语标志
        technical_markers = ['算法', '架构', '原理', '机制', '优化', 'algorithm', 'architecture']
        if any(m in question for m in technical_markers):
            complexity += 0.1

        return min(complexity, 1.0)

    def run(self, question: str, context: str = None) -> SelfReflectionResult:
        """自适应运行"""
        complexity = self._estimate_complexity(question)

        # 根据复杂度调整参数
        if complexity < 0.4:
            self.max_iterations = 1
            self.quality_threshold = 0.6
        elif complexity < 0.7:
            self.max_iterations = 2
            self.quality_threshold = 0.7
        else:
            self.max_iterations = 3
            self.quality_threshold = 0.75

        if self.verbose:
            print(f"📊 问题复杂度估计: {complexity:.2f}")
            print(f"   调整参数: max_iterations={self.max_iterations}, threshold={self.quality_threshold}")

        return super().run(question, context)
