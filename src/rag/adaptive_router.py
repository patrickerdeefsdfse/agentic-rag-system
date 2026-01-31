"""
自适应查询路由器 (Adaptive Query Router)
参考论文:
- SymRAG: Neuro-Symbolic Adaptive Query Routing (arXiv 2025)
- Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models
- RAGRouter: Query Routing for Retrieval-Augmented Language Models

核心创新:
1. 查询复杂度分析: 判断查询是简单事实型还是复杂推理型
2. 动态路由决策: 根据复杂度选择最优检索策略
3. 自适应迭代: 根据首次检索质量决定是否需要迭代
"""

from typing import List, Optional, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import re
import time


class QueryComplexity(Enum):
    """查询复杂度级别"""
    SIMPLE = "simple"           # 简单事实查询
    MODERATE = "moderate"       # 中等复杂度
    COMPLEX = "complex"         # 复杂多跳推理
    ANALYTICAL = "analytical"   # 分析综合型


class RetrievalStrategy(Enum):
    """检索策略"""
    NO_RETRIEVAL = "no_retrieval"       # 无需检索（常识问题）
    SINGLE_HOP = "single_hop"           # 单跳检索
    MULTI_HOP = "multi_hop"             # 多跳迭代检索
    GRAPH_BASED = "graph_based"         # 图谱检索
    HYBRID = "hybrid"                   # 混合检索
    DECOMPOSE = "decompose"             # 分解后检索


@dataclass
class QueryAnalysis:
    """查询分析结果"""
    query: str
    complexity: QueryComplexity
    query_type: str  # factual, comparative, causal, procedural, opinion
    entities: List[str]
    requires_reasoning: bool
    estimated_hops: int  # 预估需要的推理跳数
    confidence: float
    features: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "complexity": self.complexity.value,
            "query_type": self.query_type,
            "entities": self.entities,
            "requires_reasoning": self.requires_reasoning,
            "estimated_hops": self.estimated_hops,
            "confidence": self.confidence
        }


@dataclass
class RoutingDecision:
    """路由决策"""
    strategy: RetrievalStrategy
    sub_queries: List[str] = field(default_factory=list)  # 分解后的子查询
    retrieval_params: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "sub_queries": self.sub_queries,
            "retrieval_params": self.retrieval_params,
            "reasoning": self.reasoning
        }


class QueryAnalyzer:
    """查询分析器

    分析查询的复杂度和类型
    """

    # 复杂度指示词
    COMPLEXITY_INDICATORS = {
        "simple": [
            r"是什么", r"什么是", r"定义", r"who is", r"what is", r"define",
            r"哪个", r"哪一个", r"which", r"when", r"何时", r"where", r"哪里"
        ],
        "moderate": [
            r"怎么", r"如何", r"how to", r"how does", r"为什么", r"why",
            r"区别", r"difference", r"比较", r"compare"
        ],
        "complex": [
            r"分析", r"analyze", r"评估", r"evaluate", r"影响.*什么",
            r"关系.*什么", r"什么.*导致", r"如果.*会", r"假设"
        ],
        "analytical": [
            r"综合", r"总结", r"概括", r"趋势", r"预测", r"explain.*relationship",
            r"多.*因素", r"多方面", r"系统性"
        ]
    }

    # 查询类型指示词
    QUERY_TYPE_PATTERNS = {
        "factual": [r"是什么", r"what is", r"定义", r"哪个", r"何时", r"where"],
        "comparative": [r"比较", r"区别", r"不同", r"相同", r"compare", r"difference", r"vs"],
        "causal": [r"为什么", r"原因", r"导致", r"影响", r"why", r"cause", r"effect"],
        "procedural": [r"怎么", r"如何", r"步骤", r"方法", r"how to", r"process"],
        "opinion": [r"认为", r"看法", r"观点", r"应该", r"best", r"recommend"]
    }

    def __init__(self, llm=None):
        self.llm = llm

    def analyze(self, query: str) -> QueryAnalysis:
        """分析查询"""
        # 提取实体
        entities = self._extract_entities(query)

        # 判断复杂度
        complexity = self._assess_complexity(query)

        # 判断类型
        query_type = self._classify_type(query)

        # 估计推理跳数
        estimated_hops = self._estimate_hops(query, complexity)

        # 是否需要推理
        requires_reasoning = complexity in [QueryComplexity.COMPLEX, QueryComplexity.ANALYTICAL]

        # 特征提取
        features = self._extract_features(query)

        return QueryAnalysis(
            query=query,
            complexity=complexity,
            query_type=query_type,
            entities=entities,
            requires_reasoning=requires_reasoning,
            estimated_hops=estimated_hops,
            confidence=0.8,
            features=features
        )

    def _extract_entities(self, query: str) -> List[str]:
        """提取实体"""
        # 简单规则：提取引号内容、专有名词
        entities = []

        # 引号内容
        quoted = re.findall(r'[「『""]([^」』""]+)[」』""]', query)
        entities.extend(quoted)

        # 书名号内容
        book_names = re.findall(r'《([^》]+)》', query)
        entities.extend(book_names)

        # 英文专有名词（首字母大写）
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query)
        entities.extend(proper_nouns)

        return list(set(entities))

    def _assess_complexity(self, query: str) -> QueryComplexity:
        """评估复杂度"""
        query_lower = query.lower()

        # 检查各级别指示词
        scores = {level: 0 for level in QueryComplexity}

        for level, patterns in self.COMPLEXITY_INDICATORS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    scores[QueryComplexity(level)] += 1

        # 额外特征
        # 长度因子
        if len(query) > 100:
            scores[QueryComplexity.COMPLEX] += 1
        if len(query) > 200:
            scores[QueryComplexity.ANALYTICAL] += 1

        # 多个问号
        if query.count("?") > 1 or query.count("？") > 1:
            scores[QueryComplexity.COMPLEX] += 1

        # 连接词
        connectors = ["并且", "而且", "同时", "另外", "and", "also", "moreover"]
        if any(c in query_lower for c in connectors):
            scores[QueryComplexity.MODERATE] += 1

        # 返回得分最高的复杂度
        max_level = max(scores, key=scores.get)

        # 如果所有得分都是0，默认为SIMPLE
        if scores[max_level] == 0:
            return QueryComplexity.SIMPLE

        return max_level

    def _classify_type(self, query: str) -> str:
        """分类查询类型"""
        query_lower = query.lower()

        for query_type, patterns in self.QUERY_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return query_type

        return "factual"  # 默认

    def _estimate_hops(self, query: str, complexity: QueryComplexity) -> int:
        """估计推理跳数"""
        hop_map = {
            QueryComplexity.SIMPLE: 1,
            QueryComplexity.MODERATE: 2,
            QueryComplexity.COMPLEX: 3,
            QueryComplexity.ANALYTICAL: 4
        }
        return hop_map.get(complexity, 1)

    def _extract_features(self, query: str) -> Dict[str, Any]:
        """提取特征"""
        return {
            "length": len(query),
            "word_count": len(query.split()),
            "has_comparison": bool(re.search(r"比较|区别|vs|compare", query.lower())),
            "has_temporal": bool(re.search(r"何时|when|时间|年|月|日", query)),
            "has_location": bool(re.search(r"哪里|where|地点|位置", query)),
            "has_quantity": bool(re.search(r"多少|几个|how many|how much", query)),
            "question_count": query.count("?") + query.count("？")
        }


class AdaptiveQueryRouter:
    """自适应查询路由器

    根据查询复杂度动态选择最优检索策略
    """

    # 路由规则
    ROUTING_RULES = {
        # (复杂度, 查询类型) -> 策略
        (QueryComplexity.SIMPLE, "factual"): RetrievalStrategy.SINGLE_HOP,
        (QueryComplexity.SIMPLE, "procedural"): RetrievalStrategy.SINGLE_HOP,
        (QueryComplexity.MODERATE, "comparative"): RetrievalStrategy.HYBRID,
        (QueryComplexity.MODERATE, "causal"): RetrievalStrategy.MULTI_HOP,
        (QueryComplexity.COMPLEX, "causal"): RetrievalStrategy.GRAPH_BASED,
        (QueryComplexity.COMPLEX, "analytical"): RetrievalStrategy.DECOMPOSE,
        (QueryComplexity.ANALYTICAL, "factual"): RetrievalStrategy.GRAPH_BASED,
        (QueryComplexity.ANALYTICAL, "comparative"): RetrievalStrategy.DECOMPOSE,
    }

    DECOMPOSE_PROMPT = """请将以下复杂问题分解为多个简单的子问题。

问题: {query}

要求:
1. 每个子问题应该是独立的、可单独回答的
2. 子问题的答案组合起来能回答原问题
3. 子问题数量控制在2-5个

请以JSON数组格式输出:
```json
["子问题1", "子问题2", "子问题3"]
```"""

    def __init__(self, llm=None, verbose: bool = True):
        self.llm = llm
        self.verbose = verbose
        self.analyzer = QueryAnalyzer(llm=llm)

        # 性能统计
        self.routing_stats = {
            strategy.value: 0 for strategy in RetrievalStrategy
        }

    def route(self, query: str) -> Tuple[QueryAnalysis, RoutingDecision]:
        """路由查询到最优策略"""
        # 1. 分析查询
        analysis = self.analyzer.analyze(query)

        if self.verbose:
            print(f"📊 查询分析:")
            print(f"   复杂度: {analysis.complexity.value}")
            print(f"   类型: {analysis.query_type}")
            print(f"   预估跳数: {analysis.estimated_hops}")

        # 2. 决策路由
        decision = self._make_decision(analysis)

        # 3. 如果需要分解，生成子查询
        if decision.strategy == RetrievalStrategy.DECOMPOSE:
            decision.sub_queries = self._decompose_query(query)

        # 4. 设置检索参数
        decision.retrieval_params = self._get_retrieval_params(analysis, decision)

        # 更新统计
        self.routing_stats[decision.strategy.value] += 1

        if self.verbose:
            print(f"🎯 路由决策: {decision.strategy.value}")
            if decision.sub_queries:
                print(f"   子查询: {len(decision.sub_queries)}个")

        return analysis, decision

    def _make_decision(self, analysis: QueryAnalysis) -> RoutingDecision:
        """做出路由决策"""
        # 1. 检查规则表
        key = (analysis.complexity, analysis.query_type)
        if key in self.ROUTING_RULES:
            strategy = self.ROUTING_RULES[key]
            return RoutingDecision(
                strategy=strategy,
                reasoning=f"规则匹配: {analysis.complexity.value} + {analysis.query_type}"
            )

        # 2. 基于复杂度的默认策略
        if analysis.complexity == QueryComplexity.SIMPLE:
            strategy = RetrievalStrategy.SINGLE_HOP
        elif analysis.complexity == QueryComplexity.MODERATE:
            strategy = RetrievalStrategy.HYBRID
        elif analysis.complexity == QueryComplexity.COMPLEX:
            strategy = RetrievalStrategy.MULTI_HOP
        else:
            strategy = RetrievalStrategy.GRAPH_BASED

        return RoutingDecision(
            strategy=strategy,
            reasoning=f"基于复杂度: {analysis.complexity.value}"
        )

    def _decompose_query(self, query: str) -> List[str]:
        """分解复杂查询"""
        if self.llm is None:
            # 规则方法：按连接词分割
            connectors = ["并且", "而且", "同时", "另外", "and", "also", ";", "；"]
            sub_queries = [query]
            for conn in connectors:
                new_queries = []
                for q in sub_queries:
                    parts = q.split(conn)
                    new_queries.extend([p.strip() for p in parts if p.strip()])
                sub_queries = new_queries
            return sub_queries[:5]

        from src.llm import Message
        import json

        prompt = self.DECOMPOSE_PROMPT.format(query=query)

        try:
            response = self.llm.chat([Message(role="user", content=prompt)])

            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response.content)
            if json_match:
                sub_queries = json.loads(json_match.group(1))
            else:
                sub_queries = json.loads(response.content)

            return sub_queries if isinstance(sub_queries, list) else [query]
        except Exception:
            return [query]

    def _get_retrieval_params(
        self,
        analysis: QueryAnalysis,
        decision: RoutingDecision
    ) -> Dict[str, Any]:
        """获取检索参数"""
        params = {
            "top_k": 5,
            "min_score": 0.5
        }

        # 根据策略调整参数
        if decision.strategy == RetrievalStrategy.SINGLE_HOP:
            params["top_k"] = 3
            params["min_score"] = 0.7

        elif decision.strategy == RetrievalStrategy.MULTI_HOP:
            params["top_k"] = 5
            params["max_iterations"] = analysis.estimated_hops
            params["min_score"] = 0.5

        elif decision.strategy == RetrievalStrategy.GRAPH_BASED:
            params["top_k"] = 10
            params["use_graph"] = True
            params["include_neighbors"] = True

        elif decision.strategy == RetrievalStrategy.HYBRID:
            params["top_k"] = 7
            params["vector_weight"] = 0.6
            params["bm25_weight"] = 0.4

        elif decision.strategy == RetrievalStrategy.DECOMPOSE:
            params["top_k_per_query"] = 3

        return params

    def get_stats(self) -> Dict[str, Any]:
        """获取路由统计"""
        total = sum(self.routing_stats.values())
        return {
            "total_queries": total,
            "distribution": {
                k: {"count": v, "ratio": v / total if total > 0 else 0}
                for k, v in self.routing_stats.items()
            }
        }


class AdaptiveRAGPipeline:
    """自适应RAG管道

    根据路由决策执行相应的检索策略
    """

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        graph_rag=None,
        verbose: bool = True
    ):
        self.llm = llm
        self.knowledge_base = knowledge_base
        self.graph_rag = graph_rag
        self.verbose = verbose

        self.router = AdaptiveQueryRouter(llm=llm, verbose=verbose)

        # 执行统计
        self.execution_stats = {
            "total_queries": 0,
            "avg_retrieval_time": 0,
            "strategy_performance": {}
        }

    def run(self, query: str) -> Dict[str, Any]:
        """运行自适应RAG"""
        start_time = time.time()

        # 1. 路由
        analysis, decision = self.router.route(query)

        # 2. 执行检索
        retrieval_result = self._execute_retrieval(query, decision)

        # 3. 生成答案
        answer = self._generate_answer(query, retrieval_result, analysis)

        # 4. 质量评估（可选的自适应迭代）
        quality_score = self._assess_quality(query, answer, retrieval_result)

        # 如果质量不达标，可能需要更换策略重试
        if quality_score < 0.5 and decision.strategy != RetrievalStrategy.GRAPH_BASED:
            if self.verbose:
                print(f"⚠️ 质量不达标 ({quality_score:.2f})，尝试升级策略...")

            # 升级策略
            decision.strategy = RetrievalStrategy.GRAPH_BASED
            retrieval_result = self._execute_retrieval(query, decision)
            answer = self._generate_answer(query, retrieval_result, analysis)

        total_time = time.time() - start_time

        # 更新统计
        self._update_stats(decision, total_time)

        return {
            "query": query,
            "answer": answer,
            "analysis": analysis.to_dict(),
            "decision": decision.to_dict(),
            "contexts": retrieval_result.get("contexts", []),
            "quality_score": quality_score,
            "total_time": total_time
        }

    def _execute_retrieval(
        self,
        query: str,
        decision: RoutingDecision
    ) -> Dict[str, Any]:
        """执行检索"""
        contexts = []
        params = decision.retrieval_params

        if decision.strategy == RetrievalStrategy.NO_RETRIEVAL:
            return {"contexts": [], "source": "no_retrieval"}

        elif decision.strategy == RetrievalStrategy.SINGLE_HOP:
            if self.knowledge_base:
                results = self.knowledge_base.search(query, top_k=params.get("top_k", 3))
                contexts = [r.document.content for r in results]

        elif decision.strategy == RetrievalStrategy.MULTI_HOP:
            # 迭代检索
            current_query = query
            all_contexts = []

            for i in range(params.get("max_iterations", 3)):
                if self.knowledge_base:
                    results = self.knowledge_base.search(current_query, top_k=3)
                    new_contexts = [r.document.content for r in results]
                    all_contexts.extend(new_contexts)

                    # 生成下一步查询（可选）
                    # current_query = self._generate_follow_up(query, new_contexts)

            contexts = all_contexts

        elif decision.strategy == RetrievalStrategy.GRAPH_BASED:
            if self.graph_rag:
                result = self.graph_rag.query(query)
                contexts = result.get("contexts", [])

            # 补充向量检索
            if self.knowledge_base:
                results = self.knowledge_base.search(query, top_k=3)
                contexts.extend([r.document.content for r in results])

        elif decision.strategy == RetrievalStrategy.HYBRID:
            if self.knowledge_base:
                results = self.knowledge_base.search(query, top_k=params.get("top_k", 7))
                contexts = [r.document.content for r in results]

        elif decision.strategy == RetrievalStrategy.DECOMPOSE:
            # 对每个子查询检索
            for sub_query in decision.sub_queries:
                if self.knowledge_base:
                    results = self.knowledge_base.search(
                        sub_query,
                        top_k=params.get("top_k_per_query", 3)
                    )
                    contexts.extend([r.document.content for r in results])

        return {"contexts": contexts, "source": decision.strategy.value}

    def _generate_answer(
        self,
        query: str,
        retrieval_result: Dict[str, Any],
        analysis: QueryAnalysis
    ) -> str:
        """生成答案"""
        if self.llm is None:
            contexts = retrieval_result.get("contexts", [])
            if contexts:
                return f"基于检索结果: {contexts[0][:200]}..."
            return "无法生成答案"

        from src.llm import Message

        contexts = retrieval_result.get("contexts", [])
        context_text = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts[:5])])

        prompt = f"""基于以下参考信息回答问题。

参考信息:
{context_text if context_text else "（无参考信息）"}

问题: {query}

要求:
- 基于参考信息回答，不要编造
- 如果信息不足，说明局限性
- 回答要准确、完整

答案:"""

        response = self.llm.chat([Message(role="user", content=prompt)])
        return response.content

    def _assess_quality(
        self,
        query: str,
        answer: str,
        retrieval_result: Dict[str, Any]
    ) -> float:
        """评估质量"""
        # 简单的质量评估
        if not answer or len(answer) < 10:
            return 0.0

        contexts = retrieval_result.get("contexts", [])
        if not contexts:
            return 0.3

        # 检查答案与上下文的重叠
        answer_words = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', answer.lower()))
        context_words = set()
        for ctx in contexts:
            context_words.update(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', ctx.lower()))

        if not answer_words:
            return 0.5

        overlap = len(answer_words & context_words) / len(answer_words)
        return min(1.0, overlap + 0.3)  # 基础分0.3

    def _update_stats(self, decision: RoutingDecision, time_taken: float):
        """更新统计"""
        self.execution_stats["total_queries"] += 1

        # 更新平均时间
        n = self.execution_stats["total_queries"]
        old_avg = self.execution_stats["avg_retrieval_time"]
        self.execution_stats["avg_retrieval_time"] = (old_avg * (n - 1) + time_taken) / n

        # 策略统计
        strategy = decision.strategy.value
        if strategy not in self.execution_stats["strategy_performance"]:
            self.execution_stats["strategy_performance"][strategy] = {
                "count": 0,
                "avg_time": 0
            }

        stats = self.execution_stats["strategy_performance"][strategy]
        stats["count"] += 1
        stats["avg_time"] = (stats["avg_time"] * (stats["count"] - 1) + time_taken) / stats["count"]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "pipeline_stats": self.execution_stats,
            "router_stats": self.router.get_stats()
        }


def create_adaptive_rag_pipeline(
    llm=None,
    knowledge_base=None,
    graph_rag=None,
    **kwargs
) -> AdaptiveRAGPipeline:
    """创建自适应RAG管道"""
    return AdaptiveRAGPipeline(
        llm=llm,
        knowledge_base=knowledge_base,
        graph_rag=graph_rag,
        **kwargs
    )
