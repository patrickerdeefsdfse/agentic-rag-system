"""
RAG模块单元测试
"""

import pytest
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestVectorStore:
    """向量存储测试"""

    def test_in_memory_store_add_and_search(self):
        """测试内存存储的添加和搜索"""
        from src.rag.vector_store import InMemoryVectorStore, Document
        import numpy as np

        store = InMemoryVectorStore(dimension=128)

        # 创建测试文档
        docs = []
        for i in range(5):
            embedding = np.random.rand(128).tolist()
            doc = Document(
                id=f"doc_{i}",
                content=f"This is document {i}",
                embedding=embedding
            )
            docs.append(doc)

        # 添加文档
        ids = store.add(docs)
        assert len(ids) == 5
        assert store.count() == 5

        # 搜索
        query_embedding = docs[0].embedding
        results = store.search(query_embedding, top_k=3)

        assert len(results) == 3
        assert results[0].document.id == "doc_0"  # 最相似的应该是自己
        assert results[0].score > 0.99  # 余弦相似度应该接近1

    def test_document_serialization(self):
        """测试文档序列化"""
        from src.rag.vector_store import Document

        doc = Document(
            id="test_doc",
            content="Test content",
            metadata={"source": "test"}
        )

        doc_dict = doc.to_dict()
        assert doc_dict["id"] == "test_doc"
        assert doc_dict["content"] == "Test content"

        restored = Document.from_dict(doc_dict)
        assert restored.id == doc.id
        assert restored.content == doc.content


class TestEmbedding:
    """Embedding模型测试"""

    def test_simple_embedding(self):
        """测试简单Embedding"""
        from src.rag.embeddings import SimpleEmbedding

        model = SimpleEmbedding(dimension=256)

        text = "这是一个测试文本"
        embedding = model.embed(text)

        assert len(embedding) == 256
        assert all(isinstance(x, float) for x in embedding)

    def test_batch_embedding(self):
        """测试批量Embedding"""
        from src.rag.embeddings import SimpleEmbedding

        model = SimpleEmbedding(dimension=128)

        texts = ["文本1", "文本2", "文本3"]
        embeddings = model.embed_batch(texts)

        assert len(embeddings) == 3
        assert all(len(e) == 128 for e in embeddings)


class TestQueryAnalyzer:
    """查询分析器测试"""

    def test_complexity_assessment(self):
        """测试复杂度评估"""
        from src.rag.adaptive_router import QueryAnalyzer, QueryComplexity

        analyzer = QueryAnalyzer()

        # 简单查询
        result = analyzer.analyze("什么是Python？")
        assert result.complexity == QueryComplexity.SIMPLE

        # 中等复杂度
        result = analyzer.analyze("Python和Java有什么区别？")
        assert result.complexity in [QueryComplexity.SIMPLE, QueryComplexity.MODERATE]

        # 复杂查询
        result = analyzer.analyze("分析深度学习在医疗领域的应用前景，以及可能面临的伦理和技术挑战")
        assert result.complexity in [QueryComplexity.COMPLEX, QueryComplexity.ANALYTICAL]

    def test_entity_extraction(self):
        """测试实体提取"""
        from src.rag.adaptive_router import QueryAnalyzer

        analyzer = QueryAnalyzer()

        result = analyzer.analyze('《人工智能》这本书的作者是谁？')
        assert "人工智能" in result.entities

        result = analyzer.analyze("Google和Microsoft哪个公司更大？")
        assert "Google" in result.entities or "Microsoft" in result.entities


class TestEvaluationMetrics:
    """评估指标测试"""

    def test_answer_relevancy(self):
        """测试答案相关性"""
        from src.evaluation.rag_metrics import AnswerRelevancyMetric, EvalSample

        metric = AnswerRelevancyMetric()

        # 相关答案
        sample = EvalSample(
            question="什么是机器学习？",
            answer="机器学习是人工智能的一个分支，让计算机能够从数据中学习。",
            contexts=[]
        )
        result = metric.compute(sample)
        assert result.score > 0.5

        # 不相关答案
        sample = EvalSample(
            question="什么是机器学习？",
            answer="今天天气很好，适合出去玩。",
            contexts=[]
        )
        result = metric.compute(sample)
        assert result.score < 0.5

    def test_context_precision(self):
        """测试上下文精确度"""
        from src.evaluation.rag_metrics import ContextPrecisionMetric, EvalSample

        metric = ContextPrecisionMetric()

        sample = EvalSample(
            question="什么是深度学习？",
            answer="",
            contexts=[
                "深度学习是机器学习的子领域，使用多层神经网络。",
                "今天的股市表现良好。",  # 不相关
                "深度学习在图像识别方面有很大进展。"
            ]
        )

        result = metric.compute(sample)
        # 应该能识别出第二个上下文不相关
        assert 0 < result.score < 1


class TestReflection:
    """反思模块测试"""

    def test_evaluator(self):
        """测试评估器"""
        from src.reflection.evaluator import AnswerEvaluator

        evaluator = AnswerEvaluator()

        result = evaluator.evaluate(
            question="什么是Python？",
            answer="Python是一种编程语言。",
            context="Python是一种高级编程语言，以简洁易读著称。"
        )

        assert result.overall_score > 0
        assert len(result.dimension_scores) > 0


class TestHallucinationDetection:
    """幻觉检测测试"""

    def test_claim_decomposition(self):
        """测试声明分解"""
        from src.hallucination.claim_decomposer import ClaimDecomposer

        decomposer = ClaimDecomposer()

        text = "Python是一种编程语言。它由Guido van Rossum创建。Python以简洁著称。"
        claims = decomposer.decompose(text)

        assert len(claims) >= 2  # 至少应该分解出2个声明

    def test_detector_basic(self):
        """测试基础幻觉检测"""
        from src.hallucination.detector import HallucinationDetector

        detector = HallucinationDetector()

        # 有上下文支持的答案
        result = detector.detect(
            answer="Python是一种编程语言",
            context="Python是一种高级编程语言，由Guido van Rossum创建。"
        )

        # 应该没有幻觉（或低幻觉率）
        assert result.hallucination_rate < 0.5


class TestMultiAgent:
    """多智能体测试"""

    def test_base_agent_creation(self):
        """测试基础智能体创建"""
        from src.multi_agent.base_agent import BaseAgent, AgentRole

        class TestAgent(BaseAgent):
            def process(self, input_data):
                return {"response": f"处理: {input_data.get('query', '')}"}

        agent = TestAgent(
            name="TestAgent",
            role=AgentRole.REASONER,
            description="测试智能体"
        )

        assert agent.name == "TestAgent"
        assert agent.role == AgentRole.REASONER

    def test_specialized_agents(self):
        """测试专用智能体"""
        from src.multi_agent.specialized_agents import ReasonerAgent, CriticAgent

        reasoner = ReasonerAgent()
        assert reasoner.role.value == "reasoner"

        critic = CriticAgent()
        assert critic.role.value == "critic"


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
