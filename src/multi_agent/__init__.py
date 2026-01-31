"""
Multi-Agent 多智能体协作模块

参考:
- MDPI 2025 Multi-Agent RAG Framework
- COPPER: Reflective Multi-Agent (NeurIPS 2024)
- LangGraph Multi-Agent Workflows
"""

from .base_agent import BaseAgent, AgentRole, AgentMessage
from .agent_team import AgentTeam
from .coordinator import Coordinator
from .specialized_agents import (
    RetrieverAgent,
    ReasonerAgent,
    CriticAgent,
    RefinerAgent,
    PlannerAgent
)
from .workflow import (
    AgentWorkflow,
    SequentialWorkflow,
    ParallelWorkflow,
    ConditionalWorkflow
)

__all__ = [
    "BaseAgent",
    "AgentRole",
    "AgentMessage",
    "AgentTeam",
    "Coordinator",
    "RetrieverAgent",
    "ReasonerAgent",
    "CriticAgent",
    "RefinerAgent",
    "PlannerAgent",
    "AgentWorkflow",
    "SequentialWorkflow",
    "ParallelWorkflow",
    "ConditionalWorkflow"
]
