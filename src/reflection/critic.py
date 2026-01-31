"""
批评者模块 (Critic)
生成对答案的批评和改进建议
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class CriticType(Enum):
    """批评类型"""
    FACTUAL = "factual"          # 事实性错误
    LOGICAL = "logical"          # 逻辑错误
    INCOMPLETE = "incomplete"    # 不完整
    IRRELEVANT = "irrelevant"    # 不相关
    UNCLEAR = "unclear"          # 不清晰
    HALLUCINATION = "hallucination"  # 幻觉


@dataclass
class CriticFeedback:
    """批评反馈"""
    critic_type: CriticType
    severity: str  # low, medium, high
    description: str
    suggestion: str
    evidence: str = ""  # 支持该批评的证据


@dataclass
class CriticResult:
    """批评结果"""
    feedbacks: List[CriticFeedback]
    has_critical_issues: bool  # 是否有严重问题
    summary: str

    def to_verbal_feedback(self) -> str:
        """转换为verbal feedback（用于Reflexion）"""
        if not self.feedbacks:
            return "答案质量良好，无需修改。"

        parts = ["发现以下问题需要改进："]
        for i, fb in enumerate(self.feedbacks, 1):
            parts.append(f"\n{i}. [{fb.severity}] {fb.critic_type.value}: {fb.description}")
            parts.append(f"   建议: {fb.suggestion}")
            if fb.evidence:
                parts.append(f"   证据: {fb.evidence}")

        return "\n".join(parts)


class Critic:
    """批评者

    参考: Self-Refine (NeurIPS 2023)
    实现迭代式的自我批评和改进
    """

    CRITIC_PROMPT = """你是一个严格的答案审核专家。请仔细审查以下问答对，找出所有问题。

## 问题
{question}

## 参考信息
{context}

## 待审查的答案
{answer}

## 审查要点
请检查以下方面：
1. **事实性 (factual)**: 答案中的事实是否与参考信息一致？
2. **逻辑性 (logical)**: 推理过程是否正确？
3. **完整性 (incomplete)**: 是否遗漏了重要信息？
4. **相关性 (irrelevant)**: 是否包含无关内容？
5. **清晰性 (unclear)**: 表达是否清晰易懂？
6. **幻觉 (hallucination)**: 是否包含参考信息中不存在的内容？

## 输出格式
请以JSON格式输出审查结果：
```json
{{
    "feedbacks": [
        {{
            "type": "factual/logical/incomplete/irrelevant/unclear/hallucination",
            "severity": "low/medium/high",
            "description": "问题描述",
            "suggestion": "改进建议",
            "evidence": "支持该批评的证据（引用原文）"
        }}
    ],
    "has_critical_issues": true/false,
    "summary": "总结"
}}
```

如果答案没有问题，返回空的feedbacks数组。"""

    def __init__(self, llm=None, strict_mode: bool = False):
        """
        Args:
            llm: LLM模型
            strict_mode: 严格模式，更敏感地检测问题
        """
        self.llm = llm
        self.strict_mode = strict_mode

    def critique(
        self,
        question: str,
        answer: str,
        context: str = ""
    ) -> CriticResult:
        """生成批评"""
        if self.llm is None:
            return self._rule_based_critique(question, answer, context)

        return self._llm_critique(question, answer, context)

    def _llm_critique(
        self,
        question: str,
        answer: str,
        context: str
    ) -> CriticResult:
        """使用LLM生成批评"""
        from src.llm import Message
        import json
        import re

        prompt = self.CRITIC_PROMPT.format(
            question=question,
            context=context or "（无参考信息）",
            answer=answer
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

            return self._parse_critic_result(result_json)

        except Exception as e:
            print(f"LLM批评失败: {e}")
            return self._rule_based_critique(question, answer, context)

    def _rule_based_critique(
        self,
        question: str,
        answer: str,
        context: str
    ) -> CriticResult:
        """基于规则的批评"""
        feedbacks = []

        # 检查答案长度
        if len(answer) < 20:
            feedbacks.append(CriticFeedback(
                critic_type=CriticType.INCOMPLETE,
                severity="high",
                description="答案过于简短",
                suggestion="请提供更详细的回答"
            ))

        # 检查是否包含问题关键词
        question_words = set(question)
        answer_words = set(answer)
        if len(question_words & answer_words) < 3:
            feedbacks.append(CriticFeedback(
                critic_type=CriticType.IRRELEVANT,
                severity="medium",
                description="答案可能与问题不相关",
                suggestion="请确保答案直接回答问题"
            ))

        # 检查幻觉标志（如果有context）
        if context:
            hallucination_markers = ["据我所知", "我认为", "可能是", "大概"]
            for marker in hallucination_markers:
                if marker in answer:
                    feedbacks.append(CriticFeedback(
                        critic_type=CriticType.HALLUCINATION,
                        severity="medium",
                        description=f"包含不确定性表述：'{marker}'",
                        suggestion="请基于参考信息给出确定性答案",
                        evidence=marker
                    ))
                    break

        # 检查逻辑连接词
        logic_words = ["因此", "所以", "但是", "然而", "首先", "其次"]
        has_logic = any(word in answer for word in logic_words)
        if not has_logic and len(answer) > 100:
            feedbacks.append(CriticFeedback(
                critic_type=CriticType.UNCLEAR,
                severity="low",
                description="答案缺少逻辑连接词",
                suggestion="使用'首先'、'其次'、'因此'等词使答案更有条理"
            ))

        has_critical = any(fb.severity == "high" for fb in feedbacks)

        return CriticResult(
            feedbacks=feedbacks,
            has_critical_issues=has_critical,
            summary=f"发现 {len(feedbacks)} 个问题" if feedbacks else "答案质量良好"
        )

    def _parse_critic_result(self, result_json: Dict) -> CriticResult:
        """解析批评结果JSON"""
        feedbacks = []

        for fb_data in result_json.get("feedbacks", []):
            try:
                critic_type = CriticType(fb_data.get("type", "unclear"))
            except ValueError:
                critic_type = CriticType.UNCLEAR

            feedbacks.append(CriticFeedback(
                critic_type=critic_type,
                severity=fb_data.get("severity", "medium"),
                description=fb_data.get("description", ""),
                suggestion=fb_data.get("suggestion", ""),
                evidence=fb_data.get("evidence", "")
            ))

        return CriticResult(
            feedbacks=feedbacks,
            has_critical_issues=result_json.get("has_critical_issues", False),
            summary=result_json.get("summary", "")
        )


class MultiAgentCritic:
    """多智能体批评（多个Critic角色协作）

    参考: COPPER (NeurIPS 2024)
    通过多个专门化的Critic提供更全面的反馈
    """

    def __init__(self, llm=None):
        self.llm = llm

        # 专门化的Critic
        self.critics = {
            "factual_expert": self._create_factual_critic(),
            "logic_expert": self._create_logic_critic(),
            "completeness_expert": self._create_completeness_critic()
        }

    def _create_factual_critic(self) -> Dict[str, str]:
        return {
            "role": "事实核查专家",
            "focus": "专注于检查答案中的事实是否与参考信息一致",
            "prompt": """作为事实核查专家，请检查答案中的每个事实陈述是否有参考依据。
标记所有无法在参考信息中找到支持的陈述。"""
        }

    def _create_logic_critic(self) -> Dict[str, str]:
        return {
            "role": "逻辑分析专家",
            "focus": "专注于检查答案的推理过程是否正确",
            "prompt": """作为逻辑分析专家，请检查答案的推理链是否完整、是否存在逻辑跳跃或谬误。"""
        }

    def _create_completeness_critic(self) -> Dict[str, str]:
        return {
            "role": "完整性检查专家",
            "focus": "专注于检查答案是否完整回答了问题的所有方面",
            "prompt": """作为完整性检查专家，请检查答案是否遗漏了问题的任何方面。"""
        }

    def multi_critique(
        self,
        question: str,
        answer: str,
        context: str = ""
    ) -> Dict[str, CriticResult]:
        """多专家批评"""
        results = {}

        for expert_name, expert_config in self.critics.items():
            critic = Critic(llm=self.llm)
            # 这里可以自定义每个专家的prompt
            result = critic.critique(question, answer, context)
            results[expert_name] = result

        return results

    def aggregate_feedback(self, results: Dict[str, CriticResult]) -> str:
        """聚合多专家反馈"""
        all_feedbacks = []

        for expert_name, result in results.items():
            if result.feedbacks:
                all_feedbacks.append(f"\n【{expert_name}】")
                all_feedbacks.append(result.to_verbal_feedback())

        if not all_feedbacks:
            return "所有专家一致认为答案质量良好。"

        return "\n".join(all_feedbacks)
