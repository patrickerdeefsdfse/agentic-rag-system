"""
Agentic RAG Agent - 融合多模块的智能代理
整合: RAG检索 + GraphRAG + Self-Reflection + Multi-Agent协作

参考论文:
- Agentic RAG Survey (arXiv 2025.01)
- Reflexion (NeurIPS 2023)
- GraphRAG (Microsoft 2024)
- COPPER Multi-Agent (NeurIPS 2024)
"""

import json
import time
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass, field
from enum import Enum

from src.llm import BaseLLM, Message, create_llm
from src.tools import ToolRegistry, create_default_registry
from config import Config


class AgenticRAGMode(Enum):
    """Agentic RAG工作模式"""
    SIMPLE = "simple"           # 简单RAG
    REFLEXIVE = "reflexive"     # 反思式RAG
    GRAPH = "graph"             # 图增强RAG
    MULTI_AGENT = "multi_agent"  # 多智能体RAG
    FULL = "full"               # 完整模式


@dataclass
class RAGContext:
    """RAG上下文"""
    query: str
    retrieved_docs: List[Dict[str, Any]] = field(default_factory=list)
    graph_context: str = ""
    community_summaries: List[str] = field(default_factory=list)


@dataclass
class ReflectionTrace:
    """反思轨迹"""
    iteration: int
    answer: str
    evaluation_score: float
    issues: List[str]
    suggestions: List[str]
    refined: bool


@dataclass
class AgenticRAGResult:
    """Agentic RAG结果"""
    success: bool
    answer: str
    confidence: float
    mode_used: AgenticRAGMode
    rag_context: Optional[RAGContext]
    reflection_traces: List[ReflectionTrace]
    hallucination_check: Dict[str, Any]
    total_time: float
    iterations: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "answer": self.answer,
            "confidence": self.confidence,
            "mode_used": self.mode_used.value,
            "total_time": self.total_time,
            "iterations": self.iterations,
            "hallucination_check": self.hallucination_check,
            "reflection_count": len(self.reflection_traces)
        }


class AgenticRAGAgent:
    """Agentic RAG智能代理

    核心特性:
    1. 混合检索: 向量检索 + BM25 + 图谱检索
    2. 自主反思: 答案质量评估与自修正
    3. 幻觉检测: 声明级事实验证
    4. 多智能体: 协作式问答
    """

    SYSTEM_PROMPT = """你是一个智能问答助手，具备以下能力：

1. **知识检索**: 从知识库中检索相关信息
2. **推理分析**: 基于检索结果进行深度推理
3. **自我反思**: 评估答案质量并持续改进
4. **工具使用**: 必要时调用外部工具

## 回答原则
- 基于检索到的信息回答，不要编造
- 如果信息不足，明确说明
- 引用来源信息
- 保持准确、简洁、有条理

## 当前检索到的信息
{context}

请根据以上信息回答用户问题。"""

    def __init__(
        self,
        llm: BaseLLM = None,
        knowledge_base=None,
        graph_rag=None,
        tool_registry: ToolRegistry = None,
        mode: AgenticRAGMode = AgenticRAGMode.REFLEXIVE,
        max_iterations: int = 3,
        quality_threshold: float = 0.7,
        verbose: bool = True
    ):
        self.llm = llm or create_llm()
        self.knowledge_base = knowledge_base
        self.graph_rag = graph_rag
        self.tool_registry = tool_registry or create_default_registry()
        self.mode = mode
        self.max_iterations = max_iterations
        self.quality_threshold = quality_threshold
        self.verbose = verbose

        # 初始化组件
        self._init_components()

        if self.verbose:
            print(f"✅ Agentic RAG Agent 初始化完成")
            print(f"   - 模式: {mode.value}")
            print(f"   - 最大迭代: {max_iterations}")
            print(f"   - 质量阈值: {quality_threshold}")
            print(f"   - 知识库: {'已配置' if knowledge_base else '未配置'}")
            print(f"   - GraphRAG: {'已配置' if graph_rag else '未配置'}")

    def _init_components(self):
        """初始化组件"""
        # 评估器
        self.evaluator = None
        self.critic = None
        self.reflector = None
        self.hallucination_detector = None
        self.agent_team = None

        try:
            from src.reflection import AnswerEvaluator, Critic, Reflector
            self.evaluator = AnswerEvaluator(llm=self.llm)
            self.critic = Critic(llm=self.llm)
            self.reflector = Reflector(llm=self.llm, max_retries=self.max_iterations)
        except ImportError as e:
            if self.verbose:
                print(f"   ⚠️ 反思模块未完全加载: {e}")

        try:
            from src.hallucination import HallucinationDetector
            self.hallucination_detector = HallucinationDetector(
                llm=self.llm,
                knowledge_base=self.knowledge_base
            )
        except ImportError as e:
            if self.verbose:
                print(f"   ⚠️ 幻觉检测模块未完全加载: {e}")

        try:
            from src.multi_agent import create_agent_team
            if self.mode == AgenticRAGMode.MULTI_AGENT or self.mode == AgenticRAGMode.FULL:
                self.agent_team = create_agent_team(
                    llm=self.llm,
                    knowledge_base=self.knowledge_base,
                    mode="reflexive",
                    verbose=self.verbose
                )
        except ImportError as e:
            if self.verbose:
                print(f"   ⚠️ 多智能体模块未完全加载: {e}")

    def run(self, query: str, context: str = "") -> AgenticRAGResult:
        """运行Agentic RAG"""
        start_time = time.time()

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"🚀 Agentic RAG 开始处理")
            print(f"   问题: {query[:50]}...")
            print(f"   模式: {self.mode.value}")
            print(f"{'='*60}")

        # 根据模式选择执行路径
        if self.mode == AgenticRAGMode.SIMPLE:
            result = self._simple_rag(query, context)
        elif self.mode == AgenticRAGMode.REFLEXIVE:
            result = self._reflexive_rag(query, context)
        elif self.mode == AgenticRAGMode.GRAPH:
            result = self._graph_rag(query, context)
        elif self.mode == AgenticRAGMode.MULTI_AGENT:
            result = self._multi_agent_rag(query, context)
        else:  # FULL
            result = self._full_rag(query, context)

        result.total_time = time.time() - start_time

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"✅ 处理完成")
            print(f"   耗时: {result.total_time:.2f}秒")
            print(f"   迭代: {result.iterations}次")
            print(f"   置信度: {result.confidence:.1%}")
            print(f"{'='*60}")

        return result

    def _simple_rag(self, query: str, context: str) -> AgenticRAGResult:
        """简单RAG模式"""
        # 1. 检索
        rag_context = self._retrieve(query)

        # 2. 生成答案
        full_context = self._build_context(rag_context, context)
        answer = self._generate_answer(query, full_context)

        return AgenticRAGResult(
            success=True,
            answer=answer,
            confidence=0.7,
            mode_used=AgenticRAGMode.SIMPLE,
            rag_context=rag_context,
            reflection_traces=[],
            hallucination_check={},
            total_time=0,
            iterations=1
        )

    def _reflexive_rag(self, query: str, context: str) -> AgenticRAGResult:
        """反思式RAG模式"""
        reflection_traces = []
        iteration = 0

        # 1. 检索
        rag_context = self._retrieve(query)
        full_context = self._build_context(rag_context, context)

        # 2. 初次生成
        answer = self._generate_answer(query, full_context)
        current_score = 0.0

        # 3. 反思循环
        while iteration < self.max_iterations:
            iteration += 1

            if self.verbose:
                print(f"\n--- 反思迭代 {iteration} ---")

            # 评估
            evaluation = self._evaluate_answer(query, answer, full_context)
            current_score = evaluation.get("overall_score", 5) / 10

            trace = ReflectionTrace(
                iteration=iteration,
                answer=answer,
                evaluation_score=current_score,
                issues=evaluation.get("issues", []),
                suggestions=evaluation.get("suggestions", []),
                refined=False
            )

            if self.verbose:
                print(f"   评分: {current_score:.1%}")
                print(f"   问题: {len(trace.issues)}个")

            # 检查是否达标
            if current_score >= self.quality_threshold:
                if self.verbose:
                    print(f"   ✅ 质量达标，结束反思")
                reflection_traces.append(trace)
                break

            # 反思并改进
            refined_answer = self._refine_answer(
                query, answer, full_context, evaluation
            )

            if refined_answer and refined_answer != answer:
                answer = refined_answer
                trace.refined = True
                if self.verbose:
                    print(f"   🔄 答案已优化")
            else:
                if self.verbose:
                    print(f"   ⚠️ 无法进一步优化")
                reflection_traces.append(trace)
                break

            reflection_traces.append(trace)

        # 4. 幻觉检测
        hallucination_check = self._check_hallucination(answer, full_context)

        return AgenticRAGResult(
            success=True,
            answer=answer,
            confidence=current_score,
            mode_used=AgenticRAGMode.REFLEXIVE,
            rag_context=rag_context,
            reflection_traces=reflection_traces,
            hallucination_check=hallucination_check,
            total_time=0,
            iterations=iteration
        )

    def _graph_rag(self, query: str, context: str) -> AgenticRAGResult:
        """图增强RAG模式"""
        rag_context = RAGContext(query=query)

        # 1. 向量检索
        if self.knowledge_base:
            try:
                results = self.knowledge_base.search(query, top_k=5)
                rag_context.retrieved_docs = [
                    {"content": r.document.content, "score": r.score}
                    for r in results
                ]
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️ 向量检索失败: {e}")

        # 2. 图谱检索
        if self.graph_rag:
            try:
                graph_result = self.graph_rag.query(query)
                rag_context.graph_context = graph_result.get("context", "")
                rag_context.community_summaries = graph_result.get("community_summaries", [])

                if self.verbose:
                    print(f"   📊 图谱检索完成")
                    print(f"      实体数: {graph_result.get('entity_count', 0)}")
                    print(f"      社区数: {len(rag_context.community_summaries)}")
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️ 图谱检索失败: {e}")

        # 3. 融合上下文
        full_context = self._build_context(rag_context, context)

        # 4. 生成答案
        answer = self._generate_answer(query, full_context)

        return AgenticRAGResult(
            success=True,
            answer=answer,
            confidence=0.8,
            mode_used=AgenticRAGMode.GRAPH,
            rag_context=rag_context,
            reflection_traces=[],
            hallucination_check={},
            total_time=0,
            iterations=1
        )

    def _multi_agent_rag(self, query: str, context: str) -> AgenticRAGResult:
        """多智能体RAG模式"""
        if self.agent_team is None:
            # 退回到反思模式
            if self.verbose:
                print("   ⚠️ 多智能体未配置，使用反思模式")
            return self._reflexive_rag(query, context)

        # 使用智能体团队
        team_result = self.agent_team.run(query, context)

        return AgenticRAGResult(
            success=team_result.success,
            answer=team_result.final_answer,
            confidence=team_result.quality_score,
            mode_used=AgenticRAGMode.MULTI_AGENT,
            rag_context=None,
            reflection_traces=[],
            hallucination_check={},
            total_time=team_result.total_time,
            iterations=team_result.iterations
        )

    def _full_rag(self, query: str, context: str) -> AgenticRAGResult:
        """完整模式：融合所有能力"""
        reflection_traces = []

        # 1. 多策略检索
        if self.verbose:
            print("\n📚 [阶段1] 多策略检索")

        rag_context = self._retrieve(query)

        # 图谱检索
        if self.graph_rag:
            try:
                graph_result = self.graph_rag.query(query)
                rag_context.graph_context = graph_result.get("context", "")
                rag_context.community_summaries = graph_result.get("community_summaries", [])
            except Exception:
                pass

        full_context = self._build_context(rag_context, context)

        # 2. 多智能体协作生成
        if self.verbose:
            print("\n🤖 [阶段2] 多智能体协作")

        if self.agent_team:
            team_result = self.agent_team.run(query, full_context)
            answer = team_result.final_answer
            current_score = team_result.quality_score
        else:
            answer = self._generate_answer(query, full_context)
            current_score = 0.5

        # 3. 反思优化
        if self.verbose:
            print("\n🔄 [阶段3] 反思优化")

        iteration = 0
        while iteration < self.max_iterations and current_score < self.quality_threshold:
            iteration += 1

            evaluation = self._evaluate_answer(query, answer, full_context)
            current_score = evaluation.get("overall_score", 5) / 10

            trace = ReflectionTrace(
                iteration=iteration,
                answer=answer,
                evaluation_score=current_score,
                issues=evaluation.get("issues", []),
                suggestions=evaluation.get("suggestions", []),
                refined=False
            )

            if current_score >= self.quality_threshold:
                reflection_traces.append(trace)
                break

            refined_answer = self._refine_answer(query, answer, full_context, evaluation)
            if refined_answer and refined_answer != answer:
                answer = refined_answer
                trace.refined = True

            reflection_traces.append(trace)

        # 4. 幻觉检测与修正
        if self.verbose:
            print("\n🔍 [阶段4] 幻觉检测")

        hallucination_check = self._check_hallucination(answer, full_context)

        if hallucination_check.get("has_hallucination"):
            if self.verbose:
                print(f"   ⚠️ 检测到幻觉，尝试修正")
            answer = self._correct_hallucination(answer, hallucination_check, full_context)

        return AgenticRAGResult(
            success=True,
            answer=answer,
            confidence=current_score,
            mode_used=AgenticRAGMode.FULL,
            rag_context=rag_context,
            reflection_traces=reflection_traces,
            hallucination_check=hallucination_check,
            total_time=0,
            iterations=iteration
        )

    def _retrieve(self, query: str) -> RAGContext:
        """检索相关信息"""
        rag_context = RAGContext(query=query)

        if self.knowledge_base is None:
            return rag_context

        try:
            results = self.knowledge_base.search(query, top_k=5)
            rag_context.retrieved_docs = [
                {
                    "content": r.document.content,
                    "score": r.score,
                    "metadata": r.document.metadata
                }
                for r in results
            ]

            if self.verbose:
                print(f"   📄 检索到 {len(results)} 条相关文档")

        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ 检索失败: {e}")

        return rag_context

    def _build_context(self, rag_context: RAGContext, additional_context: str = "") -> str:
        """构建完整上下文"""
        parts = []

        # 向量检索结果
        if rag_context.retrieved_docs:
            parts.append("【检索到的文档】")
            for i, doc in enumerate(rag_context.retrieved_docs[:5], 1):
                parts.append(f"[文档{i}] {doc['content'][:500]}")

        # 图谱上下文
        if rag_context.graph_context:
            parts.append("\n【知识图谱上下文】")
            parts.append(rag_context.graph_context[:1000])

        # 社区摘要
        if rag_context.community_summaries:
            parts.append("\n【相关主题摘要】")
            for summary in rag_context.community_summaries[:3]:
                parts.append(f"- {summary}")

        # 额外上下文
        if additional_context:
            parts.append("\n【补充信息】")
            parts.append(additional_context)

        return "\n\n".join(parts)

    def _generate_answer(self, query: str, context: str) -> str:
        """生成答案"""
        prompt = self.SYSTEM_PROMPT.format(context=context[:3000] if context else "（无检索结果）")

        response = self.llm.chat([
            Message(role="system", content=prompt),
            Message(role="user", content=query)
        ])

        return response.content

    def _evaluate_answer(self, query: str, answer: str, context: str) -> Dict[str, Any]:
        """评估答案质量"""
        if self.evaluator is None:
            return {"overall_score": 7, "issues": [], "suggestions": []}

        try:
            result = self.evaluator.evaluate(query, answer, context)
            return {
                "overall_score": result.overall_score * 10,
                "is_acceptable": result.is_acceptable,
                "issues": [ds.feedback for ds in result.dimension_scores if ds.score < 0.7],
                "suggestions": [ds.feedback for ds in result.dimension_scores if ds.score < 0.7]
            }
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ 评估失败: {e}")
            return {"overall_score": 5, "issues": [], "suggestions": []}

    def _refine_answer(
        self,
        query: str,
        answer: str,
        context: str,
        evaluation: Dict[str, Any]
    ) -> str:
        """优化答案"""
        issues = evaluation.get("issues", [])
        suggestions = evaluation.get("suggestions", [])

        if not issues and not suggestions:
            return answer

        feedback = "\n".join([
            "需要改进的问题:",
            *[f"- {issue}" for issue in issues],
            "\n改进建议:",
            *[f"- {sug}" for sug in suggestions]
        ])

        prompt = f"""请根据反馈改进以下答案。

问题: {query}

原答案:
{answer}

反馈:
{feedback}

参考信息:
{context[:2000] if context else "（无）"}

请输出改进后的答案："""

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        return response.content

    def _check_hallucination(self, answer: str, context: str) -> Dict[str, Any]:
        """检测幻觉"""
        if self.hallucination_detector is None:
            return {"has_hallucination": False}

        try:
            result = self.hallucination_detector.detect(answer, context)
            return {
                "has_hallucination": result.has_hallucination,
                "hallucination_rate": result.hallucination_rate,
                "severity": result.severity,
                "summary": result.summary
            }
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ 幻觉检测失败: {e}")
            return {"has_hallucination": False}

    def _correct_hallucination(
        self,
        answer: str,
        detection: Dict[str, Any],
        context: str
    ) -> str:
        """修正幻觉"""
        try:
            from src.hallucination import HallucinationCorrector
            corrector = HallucinationCorrector(llm=self.llm)

            # 简单修正策略：重新生成
            prompt = f"""以下答案可能包含不准确的信息。请根据参考信息重新生成准确的答案。

原答案:
{answer}

问题摘要:
{detection.get('summary', '')}

参考信息:
{context[:2000]}

请输出修正后的答案："""

            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            return response.content

        except Exception:
            return answer

    def chat(self, query: str) -> str:
        """简单聊天接口"""
        result = self.run(query)
        return result.answer


def create_agentic_rag_agent(
    mode: str = "reflexive",
    llm=None,
    knowledge_base=None,
    graph_rag=None,
    **kwargs
) -> AgenticRAGAgent:
    """创建Agentic RAG Agent

    Args:
        mode: 工作模式 (simple, reflexive, graph, multi_agent, full)
        llm: LLM模型
        knowledge_base: 知识库
        graph_rag: GraphRAG实例
        **kwargs: 其他参数

    Returns:
        AgenticRAGAgent实例
    """
    mode_map = {
        "simple": AgenticRAGMode.SIMPLE,
        "reflexive": AgenticRAGMode.REFLEXIVE,
        "graph": AgenticRAGMode.GRAPH,
        "multi_agent": AgenticRAGMode.MULTI_AGENT,
        "full": AgenticRAGMode.FULL
    }

    return AgenticRAGAgent(
        llm=llm,
        knowledge_base=knowledge_base,
        graph_rag=graph_rag,
        mode=mode_map.get(mode, AgenticRAGMode.REFLEXIVE),
        **kwargs
    )
