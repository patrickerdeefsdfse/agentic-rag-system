"""
自反思模块 - Self-Reflection
实现答案质量评估和自修正机制
参考论文: Reflexion (NeurIPS 2023), Self-Refine (NeurIPS 2023)
"""

from .evaluator import AnswerEvaluator, EvaluationResult, EvaluationDimension
from .critic import Critic, CriticFeedback
from .reflector import Reflector, ReflectionResult
from .self_reflection_agent import SelfReflectionAgent

__all__ = [
    "AnswerEvaluator",
    "EvaluationResult",
    "EvaluationDimension",
    "Critic",
    "CriticFeedback",
    "Reflector",
    "ReflectionResult",
    "SelfReflectionAgent"
]
