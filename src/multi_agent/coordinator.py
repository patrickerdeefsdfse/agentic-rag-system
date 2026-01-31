"""
协调器
负责协调多个智能体的交互
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from .base_agent import BaseAgent, AgentRole, AgentMessage, MessageType


class Coordinator(BaseAgent):
    """协调器智能体

    负责:
    1. 任务分配
    2. 消息路由
    3. 结果汇总
    4. 冲突解决
    """

    def __init__(self, llm=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Coordinator"),
            role=AgentRole.COORDINATOR,
            llm=llm,
            description="负责协调多个智能体的协作"
        )

        # 注册的智能体
        self.registered_agents: Dict[str, BaseAgent] = {}

        # 消息队列
        self.message_queue: List[AgentMessage] = []

    def register_agent(self, agent: BaseAgent):
        """注册智能体"""
        self.registered_agents[agent.name] = agent
        agent.add_observer(self)

    def unregister_agent(self, agent_name: str):
        """取消注册"""
        if agent_name in self.registered_agents:
            del self.registered_agents[agent_name]

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理协调请求"""
        task = input_data.get("task", input_data.get("query", ""))

        if not task:
            return {"response": "未提供任务", "success": False}

        # 分析任务，决定分配策略
        assignment = self._analyze_and_assign(task)

        # 执行分配
        results = self._execute_assignment(assignment, input_data)

        # 汇总结果
        final_result = self._aggregate_results(results)

        return final_result

    def _analyze_and_assign(self, task: str) -> Dict[str, Any]:
        """分析任务并分配"""
        # 简单的关键词匹配分配策略
        assignment = {
            "primary_agent": None,
            "support_agents": [],
            "workflow": "sequential"
        }

        task_lower = task.lower()

        # 检索相关
        if any(kw in task_lower for kw in ["查找", "搜索", "检索", "search", "find"]):
            assignment["primary_agent"] = "retriever"

        # 推理相关
        elif any(kw in task_lower for kw in ["分析", "解释", "推理", "为什么", "analyze", "explain"]):
            assignment["primary_agent"] = "reasoner"
            assignment["support_agents"].append("retriever")

        # 默认使用完整流程
        else:
            assignment["primary_agent"] = "reasoner"
            assignment["support_agents"] = ["retriever", "critic"]
            assignment["workflow"] = "reflexive"

        return assignment

    def _execute_assignment(
        self,
        assignment: Dict[str, Any],
        input_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """执行任务分配"""
        results = []

        # 执行支持智能体
        support_data = {}
        for agent_name in assignment.get("support_agents", []):
            if agent_name in self.registered_agents:
                agent = self.registered_agents[agent_name]
                result = agent.process(input_data)
                results.append({
                    "agent": agent_name,
                    "result": result
                })
                # 收集支持数据
                if "documents" in result:
                    support_data["documents"] = result["documents"]
                if "context" in result:
                    support_data["context"] = result["context"]

        # 执行主智能体
        primary_agent_name = assignment.get("primary_agent")
        if primary_agent_name and primary_agent_name in self.registered_agents:
            agent = self.registered_agents[primary_agent_name]

            # 合并输入数据
            merged_input = {**input_data, **support_data}
            result = agent.process(merged_input)

            results.append({
                "agent": primary_agent_name,
                "result": result,
                "is_primary": True
            })

        return results

    def _aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """汇总结果"""
        final_response = ""
        all_data = {}

        for item in results:
            result = item.get("result", {})

            # 主智能体的响应作为最终响应
            if item.get("is_primary"):
                final_response = result.get("response", result.get("answer", ""))

            # 收集所有数据
            all_data[item["agent"]] = result

        return {
            "response": final_response,
            "success": bool(final_response),
            "agent_results": all_data
        }

    def route_message(self, message: AgentMessage):
        """路由消息"""
        receiver = message.receiver

        if receiver == "broadcast":
            # 广播给所有智能体
            for agent in self.registered_agents.values():
                agent.receive_message(message)
        elif receiver in self.registered_agents:
            # 发送给特定智能体
            self.registered_agents[receiver].receive_message(message)
        else:
            # 未知接收者，加入队列
            self.message_queue.append(message)

    def get_agent_status(self) -> Dict[str, Dict]:
        """获取所有智能体状态"""
        status = {}
        for name, agent in self.registered_agents.items():
            status[name] = {
                "role": agent.role.value,
                "status": agent.state.status,
                "current_task": agent.state.current_task,
                "history_length": len(agent.state.history)
            }
        return status
