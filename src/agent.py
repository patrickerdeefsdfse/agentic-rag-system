"""
Agent核心模块 - ReAct Agent实现
"""
import json
import time
import re
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass
from enum import Enum

from src.llm import BaseLLM, Message, create_llm
from src.tools import ToolRegistry, create_default_registry
from config import Config


class AgentState(Enum):
    """Agent状态"""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    ERROR = "error"


@dataclass
class AgentStep:
    """Agent执行步骤"""
    step_num: int
    thought: str = ""
    action: Optional[str] = None
    action_input: Optional[Dict] = None
    observation: Optional[str] = None
    state: AgentState = AgentState.THINKING


@dataclass
class AgentResult:
    """Agent执行结果"""
    success: bool
    answer: str
    steps: List[AgentStep]
    total_time: float
    error: Optional[str] = None


class ReActAgent:
    """ReAct Agent - 推理+行动的智能代理"""
    
    SYSTEM_PROMPT = """你是一个智能助手，可以使用工具来帮助用户解决问题。

## 工作流程
你需要按照以下思考-行动-观察的循环来工作：

1. **思考(Thought)**: 分析用户的问题，思考下一步应该做什么
2. **行动(Action)**: 如果需要使用工具，调用相应的工具
3. **观察(Observation)**: 查看工具返回的结果
4. 重复上述过程，直到能够给出最终答案

## 重要规则
- 每次只执行一个工具调用
- 仔细分析工具返回的结果
- 如果工具执行失败，尝试其他方法
- 当你有足够信息回答问题时，直接给出答案，不要继续调用工具
- 回答要准确、有条理

## 可用工具
{tools_description}

现在，请帮助用户解决问题。"""
    
    def __init__(
        self,
        llm: BaseLLM = None,
        tool_registry: ToolRegistry = None,
        max_iterations: int = None,
        verbose: bool = None
    ):
        self.llm = llm or create_llm()
        self.tool_registry = tool_registry or create_default_registry()
        self.max_iterations = max_iterations or Config.MAX_ITERATIONS
        self.verbose = verbose if verbose is not None else Config.VERBOSE
        
        self.system_prompt = self._build_system_prompt()
        self.messages: List[Message] = []
        
        print(f"✅ ReAct Agent初始化完成")
        print(f"   - 已加载 {len(self.tool_registry)} 个工具")
        print(f"   - 最大迭代次数: {self.max_iterations}")
    
    def _build_system_prompt(self) -> str:
        """构建系统提示词"""
        tools_desc = []
        for tool in self.tool_registry.get_all():
            tools_desc.append(f"- **{tool.name}**: {tool.description}")
        
        return self.SYSTEM_PROMPT.format(
            tools_description='\n'.join(tools_desc)
        )
    
    def run(self, user_input: str) -> AgentResult:
        """运行Agent"""
        start_time = time.time()
        steps: List[AgentStep] = []
        
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_input)
        ]
        
        tools = self.tool_registry.get_schemas()
        
        if self.verbose:
            print(f"\n{'='*50}")
            print(f"🤖 Agent开始处理: {user_input[:50]}...")
            print(f"{'='*50}")
        
        try:
            for i in range(self.max_iterations):
                step = AgentStep(step_num=i + 1)
                
                if self.verbose:
                    print(f"\n--- 步骤 {i + 1} ---")
                
                step.state = AgentState.THINKING
                response = self.llm.chat(messages, tools=tools)
                
                if response.tool_calls:
                    step.state = AgentState.ACTING
                    
                    for tool_call in response.tool_calls:
                        step.action = tool_call.name
                        step.action_input = tool_call.arguments
                        
                        if self.verbose:
                            print(f"🔧 调用工具: {tool_call.name}")
                            print(f"   参数: {json.dumps(tool_call.arguments, ensure_ascii=False)}")
                        
                        result = self.tool_registry.execute(
                            tool_call.name,
                            **tool_call.arguments
                        )
                        
                        step.observation = result.output if result.success else f"错误: {result.error}"
                        step.state = AgentState.OBSERVING
                        
                        if self.verbose:
                            print(f"📋 结果: {step.observation[:200]}...")
                        
                        messages.append(Message(
                            role="assistant",
                            content=response.content,
                            tool_calls=response.tool_calls
                        ))
                        messages.append(Message(
                            role="tool",
                            content=step.observation,
                            tool_call_id=tool_call.id,
                            name=tool_call.name
                        ))
                
                else:
                    step.thought = response.content
                    step.state = AgentState.FINISHED
                    
                    if self.verbose:
                        print(f"💡 最终答案: {response.content[:200]}...")
                    
                    steps.append(step)
                    
                    return AgentResult(
                        success=True,
                        answer=response.content,
                        steps=steps,
                        total_time=time.time() - start_time
                    )
                
                steps.append(step)
            
            return AgentResult(
                success=False,
                answer="达到最大迭代次数，未能得出结论。",
                steps=steps,
                total_time=time.time() - start_time,
                error="MAX_ITERATIONS_REACHED"
            )
            
        except Exception as e:
            import traceback
            return AgentResult(
                success=False,
                answer=f"执行出错: {str(e)}",
                steps=steps,
                total_time=time.time() - start_time,
                error=traceback.format_exc()
            )
    
    def run_stream(self, user_input: str) -> Generator[Dict[str, Any], None, None]:
        """流式运行Agent"""
        start_time = time.time()
        
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_input)
        ]
        
        tools = self.tool_registry.get_schemas()
        
        yield {"type": "start", "content": f"开始处理: {user_input}"}
        
        try:
            for i in range(self.max_iterations):
                yield {"type": "step", "content": f"步骤 {i + 1}"}
                
                response = self.llm.chat(messages, tools=tools)
                
                if response.tool_calls:
                    for tool_call in response.tool_calls:
                        yield {
                            "type": "tool_call",
                            "content": f"调用工具: {tool_call.name}",
                            "tool": tool_call.name,
                            "args": tool_call.arguments
                        }
                        
                        result = self.tool_registry.execute(
                            tool_call.name,
                            **tool_call.arguments
                        )
                        
                        yield {
                            "type": "tool_result",
                            "content": result.output if result.success else f"错误: {result.error}",
                            "success": result.success
                        }
                        
                        messages.append(Message(
                            role="assistant",
                            content=response.content,
                            tool_calls=response.tool_calls
                        ))
                        messages.append(Message(
                            role="tool",
                            content=result.output if result.success else result.error,
                            tool_call_id=tool_call.id,
                            name=tool_call.name
                        ))
                else:
                    yield {"type": "answer", "content": response.content}
                    yield {"type": "done", "content": f"完成，耗时 {time.time() - start_time:.2f}秒"}
                    return
            
            yield {"type": "error", "content": "达到最大迭代次数"}
            
        except Exception as e:
            yield {"type": "error", "content": str(e)}
    
    def chat(self, user_input: str) -> str:
        """简单聊天接口"""
        result = self.run(user_input)
        return result.answer
    
    def reset(self):
        """重置Agent状态"""
        self.messages = []


class PlanAndExecuteAgent:
    """计划执行Agent - 先制定计划，再逐步执行"""
    
    PLANNER_PROMPT = """你是一个任务规划专家。用户会给你一个任务，你需要将它分解成可执行的步骤。

请按以下格式输出计划：
1. 步骤1描述
2. 步骤2描述
...

注意：
- 每个步骤应该是具体、可执行的
- 步骤之间应该有逻辑顺序
- 步骤数量适中，通常3-7步"""

    EXECUTOR_PROMPT = """你是一个任务执行专家，可以使用工具来完成任务。

当前任务计划：
{plan}

当前需要执行的步骤：
{current_step}

已完成的步骤和结果：
{completed_steps}

请执行当前步骤，如果需要使用工具，请调用相应工具。"""
    
    def __init__(
        self,
        llm: BaseLLM = None,
        tool_registry: ToolRegistry = None,
        verbose: bool = True
    ):
        self.llm = llm or create_llm()
        self.tool_registry = tool_registry or create_default_registry()
        self.verbose = verbose
    
    def run(self, task: str) -> AgentResult:
        """执行任务"""
        start_time = time.time()
        steps = []
        
        if self.verbose:
            print(f"\n{'='*50}")
            print(f"📋 计划执行Agent开始处理任务")
            print(f"{'='*50}")
        
        try:
            # 1. 制定计划
            if self.verbose:
                print(f"\n📝 正在制定计划...")
            
            plan_response = self.llm.chat([
                Message(role="system", content=self.PLANNER_PROMPT),
                Message(role="user", content=task)
            ])
            
            plan = plan_response.content
            plan_steps = self._parse_plan(plan)
            
            if self.verbose:
                print(f"计划包含 {len(plan_steps)} 个步骤:")
                for i, step in enumerate(plan_steps, 1):
                    print(f"  {i}. {step}")
            
            # 2. 逐步执行
            completed_results = []
            tools = self.tool_registry.get_schemas()
            
            for i, plan_step in enumerate(plan_steps):
                if self.verbose:
                    print(f"\n--- 执行步骤 {i + 1}: {plan_step} ---")
                
                agent_step = AgentStep(step_num=i + 1, thought=plan_step)
                
                executor_prompt = self.EXECUTOR_PROMPT.format(
                    plan=plan,
                    current_step=f"步骤{i+1}: {plan_step}",
                    completed_steps="\n".join([
                        f"步骤{j+1}: {r}" for j, r in enumerate(completed_results)
                    ]) or "无"
                )
                
                messages = [
                    Message(role="system", content=executor_prompt),
                    Message(role="user", content=f"请执行: {plan_step}")
                ]
                
                response = self.llm.chat(messages, tools=tools)
                
                if response.tool_calls:
                    for tool_call in response.tool_calls:
                        agent_step.action = tool_call.name
                        agent_step.action_input = tool_call.arguments
                        
                        if self.verbose:
                            print(f"  🔧 调用工具: {tool_call.name}")
                        
                        result = self.tool_registry.execute(
                            tool_call.name,
                            **tool_call.arguments
                        )
                        
                        agent_step.observation = result.output if result.success else f"错误: {result.error}"
                        completed_results.append(f"{plan_step} - 结果: {agent_step.observation[:100]}...")
                        
                        if self.verbose:
                            print(f"  📋 结果: {agent_step.observation[:100]}...")
                else:
                    completed_results.append(f"{plan_step} - 完成: {response.content[:100]}...")
                    agent_step.observation = response.content
                
                steps.append(agent_step)
            
            # 3. 总结结果
            if self.verbose:
                print(f"\n📊 正在总结结果...")
            
            summary_response = self.llm.chat([
                Message(role="system", content="你是一个任务总结专家。请根据任务执行的结果，给出简洁清晰的总结。"),
                Message(role="user", content=f"任务: {task}\n\n执行结果:\n" + "\n".join(completed_results))
            ])
            
            return AgentResult(
                success=True,
                answer=summary_response.content,
                steps=steps,
                total_time=time.time() - start_time
            )
            
        except Exception as e:
            import traceback
            return AgentResult(
                success=False,
                answer=f"执行出错: {str(e)}",
                steps=steps,
                total_time=time.time() - start_time,
                error=traceback.format_exc()
            )
    
    def _parse_plan(self, plan: str) -> List[str]:
        """解析计划为步骤列表"""
        lines = plan.strip().split('\n')
        steps = []
        
        for line in lines:
            match = re.match(r'^[\d]+\.\s*(.+)$|^[-*]\s*(.+)$', line.strip())
            if match:
                step = match.group(1) or match.group(2)
                if step:
                    steps.append(step.strip())
        
        return steps if steps else [plan]


def create_agent(
    agent_type: str = "react",
    llm: BaseLLM = None,
    tool_registry: ToolRegistry = None,
    **kwargs
):
    """创建Agent"""
    if agent_type == "react":
        return ReActAgent(llm=llm, tool_registry=tool_registry, **kwargs)
    elif agent_type == "plan_execute":
        return PlanAndExecuteAgent(llm=llm, tool_registry=tool_registry, **kwargs)
    else:
        raise ValueError(f"未知的Agent类型: {agent_type}")
