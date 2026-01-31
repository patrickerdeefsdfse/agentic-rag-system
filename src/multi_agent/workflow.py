"""
工作流定义
支持多种工作流模式
参考: LangGraph工作流设计
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import time

from .base_agent import BaseAgent, AgentMessage


class WorkflowState(Enum):
    """工作流状态"""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowStep:
    """工作流步骤"""
    name: str
    agent: Union[str, BaseAgent]  # 智能体名称或实例
    action: str  # 执行的动作
    input_mapping: Dict[str, str] = field(default_factory=dict)  # 输入映射
    output_key: str = ""  # 输出保存的键
    condition: Optional[Callable[[Dict], bool]] = None  # 执行条件


@dataclass
class WorkflowResult:
    """工作流结果"""
    success: bool
    final_output: Dict[str, Any]
    step_results: List[Dict[str, Any]]
    total_time: float
    state: WorkflowState


class AgentWorkflow(ABC):
    """工作流基类"""

    def __init__(self, name: str = "workflow"):
        self.name = name
        self.steps: List[WorkflowStep] = []
        self.agents: Dict[str, BaseAgent] = {}
        self.state = WorkflowState.PENDING
        self.context: Dict[str, Any] = {}

    def add_step(self, step: WorkflowStep):
        """添加步骤"""
        self.steps.append(step)

    def register_agent(self, name: str, agent: BaseAgent):
        """注册智能体"""
        self.agents[name] = agent

    @abstractmethod
    def execute(self, input_data: Dict[str, Any]) -> WorkflowResult:
        """执行工作流"""
        pass

    def _get_agent(self, agent_ref: Union[str, BaseAgent]) -> Optional[BaseAgent]:
        """获取智能体"""
        if isinstance(agent_ref, BaseAgent):
            return agent_ref
        return self.agents.get(agent_ref)

    def _prepare_input(
        self,
        step: WorkflowStep,
        input_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """准备步骤输入"""
        step_input = {}

        # 应用输入映射
        for target_key, source_key in step.input_mapping.items():
            if source_key.startswith("$context."):
                # 从上下文获取
                ctx_key = source_key[9:]
                step_input[target_key] = self.context.get(ctx_key)
            elif source_key.startswith("$input."):
                # 从输入获取
                inp_key = source_key[7:]
                step_input[target_key] = input_data.get(inp_key)
            else:
                # 直接从输入获取
                step_input[target_key] = input_data.get(source_key)

        # 补充未映射的输入
        for key, value in input_data.items():
            if key not in step_input:
                step_input[key] = value

        return step_input


class SequentialWorkflow(AgentWorkflow):
    """顺序工作流

    步骤按顺序执行，前一步的输出可作为后一步的输入
    """

    def execute(self, input_data: Dict[str, Any]) -> WorkflowResult:
        """执行顺序工作流"""
        start_time = time.time()
        self.state = WorkflowState.RUNNING
        self.context = {"input": input_data}

        step_results = []

        for i, step in enumerate(self.steps):
            # 检查条件
            if step.condition and not step.condition(self.context):
                step_results.append({
                    "step": step.name,
                    "skipped": True,
                    "reason": "condition not met"
                })
                continue

            # 获取智能体
            agent = self._get_agent(step.agent)
            if not agent:
                step_results.append({
                    "step": step.name,
                    "error": f"Agent not found: {step.agent}"
                })
                continue

            # 准备输入
            step_input = self._prepare_input(step, input_data)

            # 执行
            try:
                result = agent.process(step_input)

                # 保存到上下文
                if step.output_key:
                    self.context[step.output_key] = result
                self.context[f"step_{i}_result"] = result

                step_results.append({
                    "step": step.name,
                    "agent": agent.name,
                    "result": result,
                    "success": True
                })

                # 更新输入数据（级联）
                input_data = {**input_data, **result}

            except Exception as e:
                step_results.append({
                    "step": step.name,
                    "error": str(e),
                    "success": False
                })
                self.state = WorkflowState.FAILED
                break

        # 完成
        if self.state != WorkflowState.FAILED:
            self.state = WorkflowState.COMPLETED

        return WorkflowResult(
            success=self.state == WorkflowState.COMPLETED,
            final_output=self.context,
            step_results=step_results,
            total_time=time.time() - start_time,
            state=self.state
        )


class ParallelWorkflow(AgentWorkflow):
    """并行工作流

    多个步骤同时执行，结果汇总
    """

    def execute(self, input_data: Dict[str, Any]) -> WorkflowResult:
        """执行并行工作流"""
        import concurrent.futures

        start_time = time.time()
        self.state = WorkflowState.RUNNING
        self.context = {"input": input_data}

        step_results = []

        def execute_step(step: WorkflowStep) -> Dict[str, Any]:
            """执行单个步骤"""
            agent = self._get_agent(step.agent)
            if not agent:
                return {"step": step.name, "error": "Agent not found"}

            step_input = self._prepare_input(step, input_data)

            try:
                result = agent.process(step_input)
                return {
                    "step": step.name,
                    "agent": agent.name,
                    "result": result,
                    "success": True
                }
            except Exception as e:
                return {
                    "step": step.name,
                    "error": str(e),
                    "success": False
                }

        # 并行执行
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {
                executor.submit(execute_step, step): step
                for step in self.steps
            }

            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                step_results.append(result)

                # 保存到上下文
                step = futures[future]
                if step.output_key and result.get("success"):
                    self.context[step.output_key] = result.get("result")

        self.state = WorkflowState.COMPLETED

        return WorkflowResult(
            success=True,
            final_output=self.context,
            step_results=step_results,
            total_time=time.time() - start_time,
            state=self.state
        )


class ConditionalWorkflow(AgentWorkflow):
    """条件工作流

    根据条件选择不同的执行路径
    """

    def __init__(self, name: str = "conditional_workflow"):
        super().__init__(name)
        self.branches: Dict[str, List[WorkflowStep]] = {}
        self.default_branch: str = "default"

    def add_branch(self, name: str, steps: List[WorkflowStep]):
        """添加分支"""
        self.branches[name] = steps

    def set_condition(self, evaluator: Callable[[Dict], str]):
        """设置条件评估器

        evaluator: 接受上下文，返回分支名称
        """
        self.condition_evaluator = evaluator

    def execute(self, input_data: Dict[str, Any]) -> WorkflowResult:
        """执行条件工作流"""
        start_time = time.time()
        self.state = WorkflowState.RUNNING
        self.context = {"input": input_data}

        # 评估条件，选择分支
        branch_name = self.default_branch
        if hasattr(self, 'condition_evaluator'):
            branch_name = self.condition_evaluator(self.context)

        # 获取分支步骤
        steps = self.branches.get(branch_name, self.branches.get(self.default_branch, []))

        step_results = []

        for step in steps:
            agent = self._get_agent(step.agent)
            if not agent:
                continue

            step_input = self._prepare_input(step, input_data)

            try:
                result = agent.process(step_input)

                if step.output_key:
                    self.context[step.output_key] = result

                step_results.append({
                    "step": step.name,
                    "branch": branch_name,
                    "result": result,
                    "success": True
                })

                input_data = {**input_data, **result}

            except Exception as e:
                step_results.append({
                    "step": step.name,
                    "error": str(e),
                    "success": False
                })

        self.state = WorkflowState.COMPLETED

        return WorkflowResult(
            success=True,
            final_output=self.context,
            step_results=step_results,
            total_time=time.time() - start_time,
            state=self.state
        )


class ReflexiveWorkflow(AgentWorkflow):
    """反思工作流

    支持循环执行和自我修正
    """

    def __init__(
        self,
        name: str = "reflexive_workflow",
        max_iterations: int = 5,
        quality_threshold: float = 0.7
    ):
        super().__init__(name)
        self.max_iterations = max_iterations
        self.quality_threshold = quality_threshold

        # 核心步骤
        self.generate_step: Optional[WorkflowStep] = None
        self.evaluate_step: Optional[WorkflowStep] = None
        self.refine_step: Optional[WorkflowStep] = None

    def set_generate_step(self, step: WorkflowStep):
        """设置生成步骤"""
        self.generate_step = step

    def set_evaluate_step(self, step: WorkflowStep):
        """设置评估步骤"""
        self.evaluate_step = step

    def set_refine_step(self, step: WorkflowStep):
        """设置优化步骤"""
        self.refine_step = step

    def execute(self, input_data: Dict[str, Any]) -> WorkflowResult:
        """执行反思工作流"""
        start_time = time.time()
        self.state = WorkflowState.RUNNING
        self.context = {"input": input_data}

        step_results = []
        iteration = 0
        current_output = None

        # 初次生成
        if self.generate_step:
            agent = self._get_agent(self.generate_step.agent)
            if agent:
                result = agent.process(input_data)
                current_output = result
                self.context["current_output"] = result
                step_results.append({
                    "iteration": 0,
                    "step": "generate",
                    "result": result
                })

        # 反思循环
        while iteration < self.max_iterations:
            iteration += 1

            # 评估
            quality_score = 0.0
            if self.evaluate_step:
                agent = self._get_agent(self.evaluate_step.agent)
                if agent:
                    eval_input = {
                        **input_data,
                        "answer": current_output.get("response", current_output.get("answer", ""))
                    }
                    eval_result = agent.process(eval_input)
                    quality_score = eval_result.get("overall_score", 5) / 10

                    step_results.append({
                        "iteration": iteration,
                        "step": "evaluate",
                        "quality_score": quality_score,
                        "result": eval_result
                    })

                    # 检查是否达标
                    if quality_score >= self.quality_threshold:
                        break

                    # 检查是否需要优化
                    if not eval_result.get("should_refine", True):
                        break

            # 优化
            if self.refine_step:
                agent = self._get_agent(self.refine_step.agent)
                if agent:
                    refine_input = {
                        **input_data,
                        "answer": current_output.get("response", current_output.get("answer", "")),
                        "critique": step_results[-1].get("result", {})
                    }
                    refine_result = agent.process(refine_input)

                    # 更新当前输出
                    if refine_result.get("refined_answer"):
                        current_output = {
                            "response": refine_result["refined_answer"],
                            "answer": refine_result["refined_answer"]
                        }
                        self.context["current_output"] = current_output

                    step_results.append({
                        "iteration": iteration,
                        "step": "refine",
                        "result": refine_result
                    })

        self.state = WorkflowState.COMPLETED
        self.context["final_output"] = current_output
        self.context["iterations"] = iteration

        return WorkflowResult(
            success=True,
            final_output=self.context,
            step_results=step_results,
            total_time=time.time() - start_time,
            state=self.state
        )
