"""
智能体团队
管理多个智能体的协作
参考: COPPER (NeurIPS 2024) - Collaborative Reflective Multi-Agent
"""

from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import time

from .base_agent import BaseAgent, AgentRole, AgentMessage, MessageType
from .specialized_agents import (
    RetrieverAgent,
    ReasonerAgent,
    CriticAgent,
    RefinerAgent,
    PlannerAgent
)


class CollaborationMode(Enum):
    """协作模式"""
    SEQUENTIAL = "sequential"      # 顺序执行
    PARALLEL = "parallel"          # 并行执行
    DEBATE = "debate"              # 辩论模式
    HIERARCHICAL = "hierarchical"  # 层次结构
    REFLEXIVE = "reflexive"        # 反思模式


@dataclass
class TeamConfig:
    """团队配置"""
    max_iterations: int = 5
    collaboration_mode: CollaborationMode = CollaborationMode.REFLEXIVE
    enable_reflection: bool = True
    quality_threshold: float = 0.7
    verbose: bool = True


@dataclass
class TeamResult:
    """团队执行结果"""
    success: bool
    final_answer: str
    iterations: int
    agent_contributions: Dict[str, List[str]]  # 每个智能体的贡献
    quality_score: float
    execution_trace: List[Dict[str, Any]]
    total_time: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "final_answer": self.final_answer,
            "iterations": self.iterations,
            "agent_contributions": self.agent_contributions,
            "quality_score": self.quality_score,
            "execution_trace": self.execution_trace,
            "total_time": self.total_time
        }


class AgentTeam:
    """智能体团队

    实现多智能体协作，支持多种协作模式
    """

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        config: TeamConfig = None
    ):
        self.llm = llm
        self.knowledge_base = knowledge_base
        self.config = config or TeamConfig()

        # 创建团队成员
        self.agents: Dict[str, BaseAgent] = {}
        self._init_team()

        # 执行记录
        self.execution_trace: List[Dict[str, Any]] = []

    def _init_team(self):
        """初始化团队"""
        # 创建各种智能体
        self.agents["planner"] = PlannerAgent(llm=self.llm)
        self.agents["retriever"] = RetrieverAgent(
            llm=self.llm,
            knowledge_base=self.knowledge_base
        )
        self.agents["reasoner"] = ReasonerAgent(llm=self.llm)
        self.agents["critic"] = CriticAgent(llm=self.llm)
        self.agents["refiner"] = RefinerAgent(llm=self.llm)

        if self.config.verbose:
            print(f"✅ 智能体团队初始化完成，共 {len(self.agents)} 个成员")
            for name, agent in self.agents.items():
                print(f"   - {name}: {agent.role.value}")

    def add_agent(self, name: str, agent: BaseAgent):
        """添加智能体"""
        self.agents[name] = agent

    def remove_agent(self, name: str):
        """移除智能体"""
        if name in self.agents:
            del self.agents[name]

    def run(self, task: str, context: str = "") -> TeamResult:
        """执行任务"""
        start_time = time.time()
        self.execution_trace = []

        if self.config.collaboration_mode == CollaborationMode.REFLEXIVE:
            result = self._reflexive_collaboration(task, context)
        elif self.config.collaboration_mode == CollaborationMode.SEQUENTIAL:
            result = self._sequential_collaboration(task, context)
        elif self.config.collaboration_mode == CollaborationMode.DEBATE:
            result = self._debate_collaboration(task, context)
        else:
            result = self._reflexive_collaboration(task, context)

        result.total_time = time.time() - start_time
        return result

    def _reflexive_collaboration(self, task: str, context: str) -> TeamResult:
        """反思式协作

        流程:
        1. Planner 制定计划
        2. Retriever 检索信息
        3. Reasoner 生成答案
        4. Critic 评估质量
        5. 如果质量不达标，Refiner 优化，然后回到步骤4
        """
        contributions = {name: [] for name in self.agents}
        iteration = 0
        current_answer = ""
        quality_score = 0.0

        # 1. 规划
        self._log("Planner", "制定执行计划")
        plan_result = self.agents["planner"].process({"task": task})
        contributions["planner"].append(plan_result.get("response", ""))

        # 2. 检索
        self._log("Retriever", "检索相关信息")
        retrieve_result = self.agents["retriever"].process({"query": task})
        documents = retrieve_result.get("documents", [])
        contributions["retriever"].append(f"检索到 {len(documents)} 条信息")

        # 构建上下文
        if documents:
            context = "\n\n".join([
                doc.get("content", "") for doc in documents[:5]
            ])

        # 3. 初次推理
        self._log("Reasoner", "生成初始答案")
        reason_result = self.agents["reasoner"].process({
            "query": task,
            "context": context,
            "documents": documents
        })
        current_answer = reason_result.get("answer", reason_result.get("response", ""))
        contributions["reasoner"].append("生成初始答案")

        # 4. 反思循环
        while iteration < self.config.max_iterations:
            iteration += 1

            # 批评
            self._log("Critic", f"评估答案 (迭代 {iteration})")
            critic_result = self.agents["critic"].process({
                "question": task,
                "answer": current_answer,
                "context": context
            })

            quality_score = critic_result.get("overall_score", 5) / 10
            should_refine = critic_result.get("should_refine", False)
            contributions["critic"].append(
                f"评分: {quality_score:.1%}, 问题: {len(critic_result.get('issues', []))}"
            )

            # 检查是否达标
            if quality_score >= self.config.quality_threshold or not should_refine:
                self._log("System", f"质量达标 ({quality_score:.1%})，结束迭代")
                break

            # 优化
            self._log("Refiner", "优化答案")
            refine_result = self.agents["refiner"].process({
                "question": task,
                "answer": current_answer,
                "critique": critic_result,
                "context": context
            })

            refined_answer = refine_result.get("refined_answer", "")
            if refined_answer and refined_answer != current_answer:
                current_answer = refined_answer
                contributions["refiner"].append(f"优化答案 (迭代 {iteration})")
            else:
                self._log("System", "无法进一步优化，结束迭代")
                break

        return TeamResult(
            success=True,
            final_answer=current_answer,
            iterations=iteration,
            agent_contributions=contributions,
            quality_score=quality_score,
            execution_trace=self.execution_trace,
            total_time=0.0
        )

    def _sequential_collaboration(self, task: str, context: str) -> TeamResult:
        """顺序协作"""
        contributions = {name: [] for name in self.agents}

        # 检索
        retrieve_result = self.agents["retriever"].process({"query": task})
        documents = retrieve_result.get("documents", [])

        if documents:
            context = "\n\n".join([doc.get("content", "") for doc in documents[:5]])

        # 推理
        reason_result = self.agents["reasoner"].process({
            "query": task,
            "context": context
        })
        answer = reason_result.get("answer", "")

        # 批评
        critic_result = self.agents["critic"].process({
            "question": task,
            "answer": answer,
            "context": context
        })
        quality_score = critic_result.get("overall_score", 5) / 10

        return TeamResult(
            success=True,
            final_answer=answer,
            iterations=1,
            agent_contributions=contributions,
            quality_score=quality_score,
            execution_trace=self.execution_trace,
            total_time=0.0
        )

    def _debate_collaboration(self, task: str, context: str) -> TeamResult:
        """辩论式协作

        多个Reasoner生成不同答案，Critic评判，选择最佳
        """
        contributions = {name: [] for name in self.agents}

        # 检索
        retrieve_result = self.agents["retriever"].process({"query": task})
        documents = retrieve_result.get("documents", [])

        if documents:
            context = "\n\n".join([doc.get("content", "") for doc in documents[:5]])

        # 生成多个答案（使用不同温度）
        answers = []
        for i in range(3):
            reason_result = self.agents["reasoner"].process({
                "query": task,
                "context": context
            })
            answers.append(reason_result.get("answer", ""))

        # 评估每个答案
        best_answer = ""
        best_score = 0.0

        for answer in answers:
            critic_result = self.agents["critic"].process({
                "question": task,
                "answer": answer,
                "context": context
            })
            score = critic_result.get("overall_score", 0) / 10

            if score > best_score:
                best_score = score
                best_answer = answer

        return TeamResult(
            success=True,
            final_answer=best_answer,
            iterations=len(answers),
            agent_contributions=contributions,
            quality_score=best_score,
            execution_trace=self.execution_trace,
            total_time=0.0
        )

    def _log(self, agent: str, action: str):
        """记录执行日志"""
        entry = {
            "agent": agent,
            "action": action,
            "timestamp": time.time()
        }
        self.execution_trace.append(entry)

        if self.config.verbose:
            print(f"  [{agent}] {action}")


def create_agent_team(
    llm=None,
    knowledge_base=None,
    mode: str = "reflexive",
    **kwargs
) -> AgentTeam:
    """创建智能体团队

    Args:
        llm: LLM模型
        knowledge_base: 知识库
        mode: 协作模式 (reflexive, sequential, debate)
        **kwargs: 其他配置

    Returns:
        AgentTeam实例
    """
    mode_map = {
        "reflexive": CollaborationMode.REFLEXIVE,
        "sequential": CollaborationMode.SEQUENTIAL,
        "debate": CollaborationMode.DEBATE,
        "parallel": CollaborationMode.PARALLEL,
        "hierarchical": CollaborationMode.HIERARCHICAL
    }

    config = TeamConfig(
        collaboration_mode=mode_map.get(mode, CollaborationMode.REFLEXIVE),
        max_iterations=kwargs.get("max_iterations", 5),
        quality_threshold=kwargs.get("quality_threshold", 0.7),
        verbose=kwargs.get("verbose", True)
    )

    return AgentTeam(
        llm=llm,
        knowledge_base=knowledge_base,
        config=config
    )
