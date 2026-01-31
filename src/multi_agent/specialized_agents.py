"""
专用智能体
实现特定功能的智能体
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from .base_agent import BaseAgent, AgentRole, AgentMessage, MessageType


class RetrieverAgent(BaseAgent):
    """检索智能体

    负责从知识库中检索相关信息
    """

    def __init__(self, llm=None, knowledge_base=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Retriever"),
            role=AgentRole.RETRIEVER,
            llm=llm,
            description="负责从知识库中检索相关信息"
        )
        self.knowledge_base = knowledge_base

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """检索处理"""
        query = input_data.get("query", "")

        if not query:
            return {"response": "未提供查询", "documents": []}

        # 多策略检索
        results = self._multi_strategy_retrieve(query)

        return {
            "response": f"找到 {len(results)} 条相关信息",
            "documents": results,
            "query": query
        }

    def _multi_strategy_retrieve(self, query: str) -> List[Dict]:
        """多策略检索"""
        results = []

        if self.knowledge_base is None:
            return results

        # 1. 向量检索
        try:
            vector_results = self.knowledge_base.search(query, top_k=5)
            for r in vector_results:
                results.append({
                    "content": r.document.content,
                    "score": r.score,
                    "source": "vector",
                    "metadata": r.document.metadata
                })
        except Exception as e:
            print(f"向量检索失败: {e}")

        # 2. 如果有LLM，进行查询扩展
        if self.llm and len(results) < 3:
            expanded_query = self._expand_query(query)
            if expanded_query != query:
                try:
                    expanded_results = self.knowledge_base.search(expanded_query, top_k=3)
                    for r in expanded_results:
                        results.append({
                            "content": r.document.content,
                            "score": r.score * 0.9,  # 扩展查询结果权重略低
                            "source": "expanded_vector",
                            "metadata": r.document.metadata
                        })
                except Exception:
                    pass

        # 去重
        seen = set()
        unique_results = []
        for r in results:
            content_key = r["content"][:100]
            if content_key not in seen:
                seen.add(content_key)
                unique_results.append(r)

        # 按分数排序
        unique_results.sort(key=lambda x: x["score"], reverse=True)

        return unique_results[:10]

    def _expand_query(self, query: str) -> str:
        """查询扩展"""
        if self.llm is None:
            return query

        from src.llm import Message

        prompt = f"""请将以下查询扩展为更全面的搜索查询，添加相关的同义词和关键词。

原始查询: {query}

直接输出扩展后的查询，不要解释："""

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])
            return response.content.strip()
        except Exception:
            return query


class ReasonerAgent(BaseAgent):
    """推理智能体

    负责基于检索结果进行推理和回答
    """

    REASONING_PROMPT = """你是一个推理智能体，需要基于提供的信息回答问题。

## 检索到的信息
{context}

## 问题
{question}

## 要求
1. 仅基于提供的信息回答
2. 如果信息不足，明确说明
3. 给出推理过程
4. 回答要准确、完整

请按以下格式回答：
【推理过程】
<你的推理步骤>

【答案】
<最终答案>"""

    def __init__(self, llm=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Reasoner"),
            role=AgentRole.REASONER,
            llm=llm,
            description="负责基于检索结果进行推理和生成答案"
        )

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """推理处理"""
        question = input_data.get("query", input_data.get("question", ""))
        context = input_data.get("context", "")
        documents = input_data.get("documents", [])

        # 构建上下文
        if documents and not context:
            context = "\n\n".join([
                f"[文档{i+1}] {doc.get('content', '')}"
                for i, doc in enumerate(documents[:5])
            ])

        if not context:
            return {
                "response": "缺少上下文信息，无法进行推理",
                "reasoning": "",
                "answer": ""
            }

        # 调用LLM进行推理
        if self.llm is None:
            return {
                "response": "LLM未配置",
                "reasoning": "",
                "answer": context[:500]
            }

        from src.llm import Message
        import re

        prompt = self.REASONING_PROMPT.format(
            context=context[:3000],
            question=question
        )

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        content = response.content

        # 解析推理过程和答案
        reasoning = ""
        answer = content

        reasoning_match = re.search(r'【推理过程】\s*([\s\S]*?)(?=【答案】|$)', content)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        answer_match = re.search(r'【答案】\s*([\s\S]*?)$', content)
        if answer_match:
            answer = answer_match.group(1).strip()

        return {
            "response": answer,
            "reasoning": reasoning,
            "answer": answer,
            "context_used": context[:500]
        }


class CriticAgent(BaseAgent):
    """批评智能体

    负责评估答案质量，提供改进建议
    参考: RAG-Critic (ACL 2025)
    """

    CRITIC_PROMPT = """你是一个批评智能体，负责评估答案的质量。

## 问题
{question}

## 答案
{answer}

## 参考信息（如有）
{context}

## 评估维度
1. 相关性：答案是否切题
2. 准确性：答案是否准确
3. 完整性：答案是否完整
4. 逻辑性：推理是否合理

请以JSON格式输出评估结果：
```json
{{
    "relevance": {{"score": 0-10, "comment": "评价"}},
    "accuracy": {{"score": 0-10, "comment": "评价"}},
    "completeness": {{"score": 0-10, "comment": "评价"}},
    "logic": {{"score": 0-10, "comment": "评价"}},
    "overall_score": 0-10,
    "issues": ["问题1", "问题2"],
    "suggestions": ["建议1", "建议2"],
    "should_refine": true/false
}}
```"""

    def __init__(self, llm=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Critic"),
            role=AgentRole.CRITIC,
            llm=llm,
            description="负责评估答案质量并提供改进建议"
        )

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """批评处理"""
        question = input_data.get("question", input_data.get("query", ""))
        answer = input_data.get("answer", "")
        context = input_data.get("context", "")

        if not answer:
            return {
                "response": "未提供答案",
                "should_refine": False,
                "overall_score": 0
            }

        if self.llm is None:
            return self._rule_based_critique(question, answer, context)

        from src.llm import Message
        import json
        import re

        prompt = self.CRITIC_PROMPT.format(
            question=question,
            answer=answer,
            context=context[:2000] if context else "（无参考信息）"
        )

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            # 解析JSON
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                result = json.loads(response.content)

            result["response"] = self._format_critique(result)
            return result

        except Exception as e:
            print(f"批评失败: {e}")
            return self._rule_based_critique(question, answer, context)

    def _rule_based_critique(
        self,
        question: str,
        answer: str,
        context: str
    ) -> Dict[str, Any]:
        """基于规则的批评"""
        issues = []
        suggestions = []

        # 检查长度
        if len(answer) < 20:
            issues.append("答案过短")
            suggestions.append("提供更详细的回答")

        # 检查相关性（简单关键词匹配）
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        overlap = len(question_words & answer_words)

        if overlap < 2:
            issues.append("答案与问题相关性不足")
            suggestions.append("确保答案直接回应问题")

        # 计算分数
        score = 7  # 基础分
        score -= len(issues) * 1.5

        return {
            "response": f"发现 {len(issues)} 个问题",
            "overall_score": max(1, min(10, score)),
            "issues": issues,
            "suggestions": suggestions,
            "should_refine": len(issues) > 0
        }

    def _format_critique(self, result: Dict) -> str:
        """格式化批评结果"""
        parts = [f"整体评分: {result.get('overall_score', 0)}/10"]

        if result.get("issues"):
            parts.append("\n问题:")
            for issue in result["issues"]:
                parts.append(f"  - {issue}")

        if result.get("suggestions"):
            parts.append("\n建议:")
            for suggestion in result["suggestions"]:
                parts.append(f"  - {suggestion}")

        return "\n".join(parts)


class RefinerAgent(BaseAgent):
    """优化智能体

    负责根据批评意见优化答案
    """

    REFINE_PROMPT = """你是一个优化智能体，需要根据批评意见改进答案。

## 问题
{question}

## 原始答案
{original_answer}

## 批评意见
{critique}

## 参考信息
{context}

## 要求
1. 针对每个问题进行改进
2. 保留原答案的正确部分
3. 补充遗漏的信息
4. 确保逻辑连贯

请直接输出优化后的答案："""

    def __init__(self, llm=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Refiner"),
            role=AgentRole.REFINER,
            llm=llm,
            description="负责根据批评意见优化答案"
        )

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """优化处理"""
        question = input_data.get("question", input_data.get("query", ""))
        original_answer = input_data.get("answer", input_data.get("original_answer", ""))
        critique = input_data.get("critique", "")
        context = input_data.get("context", "")

        if not original_answer:
            return {
                "response": "未提供原始答案",
                "refined_answer": ""
            }

        if self.llm is None:
            return {
                "response": "LLM未配置，无法优化",
                "refined_answer": original_answer
            }

        from src.llm import Message

        # 构建批评意见
        if isinstance(critique, dict):
            critique_text = []
            if critique.get("issues"):
                critique_text.append("问题: " + ", ".join(critique["issues"]))
            if critique.get("suggestions"):
                critique_text.append("建议: " + ", ".join(critique["suggestions"]))
            critique = "\n".join(critique_text)

        prompt = self.REFINE_PROMPT.format(
            question=question,
            original_answer=original_answer,
            critique=critique or "无特定批评意见",
            context=context[:2000] if context else "（无额外参考信息）"
        )

        response = self.llm.chat([
            Message(role="user", content=prompt)
        ])

        refined = response.content.strip()

        return {
            "response": "答案已优化",
            "refined_answer": refined,
            "original_answer": original_answer,
            "changes_made": True
        }


class PlannerAgent(BaseAgent):
    """规划智能体

    负责任务分解和执行计划制定
    """

    PLANNING_PROMPT = """你是一个规划智能体，负责将复杂任务分解为可执行的步骤。

## 任务描述
{task}

## 可用的智能体
- Retriever: 检索相关信息
- Reasoner: 基于信息进行推理
- Critic: 评估答案质量
- Refiner: 优化改进答案

## 要求
1. 将任务分解为3-7个步骤
2. 每个步骤指定执行的智能体
3. 考虑步骤间的依赖关系

请以JSON格式输出执行计划：
```json
{{
    "task_analysis": "任务分析",
    "steps": [
        {{"step": 1, "agent": "Retriever", "action": "检索相关信息", "input": "搜索内容"}},
        {{"step": 2, "agent": "Reasoner", "action": "生成答案", "depends_on": [1]}}
    ],
    "expected_outcome": "预期结果"
}}
```"""

    def __init__(self, llm=None, **kwargs):
        super().__init__(
            name=kwargs.get("name", "Planner"),
            role=AgentRole.PLANNER,
            llm=llm,
            description="负责任务分解和执行计划制定"
        )

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """规划处理"""
        task = input_data.get("task", input_data.get("query", ""))

        if not task:
            return {
                "response": "未提供任务",
                "plan": None
            }

        if self.llm is None:
            return self._default_plan(task)

        from src.llm import Message
        import json
        import re

        prompt = self.PLANNING_PROMPT.format(task=task)

        try:
            response = self.llm.chat([
                Message(role="user", content=prompt)
            ])

            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                plan = json.loads(json_match.group(1))
            else:
                plan = json.loads(response.content)

            return {
                "response": f"已生成 {len(plan.get('steps', []))} 步执行计划",
                "plan": plan
            }

        except Exception as e:
            print(f"规划失败: {e}")
            return self._default_plan(task)

    def _default_plan(self, task: str) -> Dict[str, Any]:
        """默认执行计划"""
        plan = {
            "task_analysis": f"处理任务: {task}",
            "steps": [
                {"step": 1, "agent": "Retriever", "action": "检索相关信息", "input": task},
                {"step": 2, "agent": "Reasoner", "action": "基于检索结果生成答案", "depends_on": [1]},
                {"step": 3, "agent": "Critic", "action": "评估答案质量", "depends_on": [2]},
                {"step": 4, "agent": "Refiner", "action": "根据批评优化答案", "depends_on": [2, 3]}
            ],
            "expected_outcome": "生成准确完整的答案"
        }

        return {
            "response": "已生成默认执行计划",
            "plan": plan
        }
