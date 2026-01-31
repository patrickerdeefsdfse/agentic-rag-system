"""
Agentic RAG 系统演示脚本
展示所有核心功能
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def demo_adaptive_routing():
    """演示自适应查询路由"""
    print("\n" + "=" * 60)
    print("演示1: 自适应查询路由 (Adaptive Query Routing)")
    print("=" * 60)

    from src.rag.adaptive_router import AdaptiveQueryRouter

    router = AdaptiveQueryRouter(verbose=False)

    test_queries = [
        "什么是Python？",
        "Python和Java有什么区别？",
        "如何使用Python进行数据分析？",
        "分析深度学习在医疗领域的应用前景和挑战，并提出未来发展建议"
    ]

    print("\n查询复杂度分析结果:")
    print("-" * 60)

    for query in test_queries:
        analysis, decision = router.route(query)
        print(f"\n📝 查询: {query[:40]}...")
        print(f"   复杂度: {analysis.complexity.value}")
        print(f"   类型: {analysis.query_type}")
        print(f"   路由策略: {decision.strategy.value}")
        if decision.sub_queries:
            print(f"   子查询: {len(decision.sub_queries)}个")

    # 显示统计
    stats = router.get_stats()
    print("\n📊 路由统计:")
    for strategy, data in stats["distribution"].items():
        if data["count"] > 0:
            print(f"   {strategy}: {data['count']}次 ({data['ratio']:.1%})")


def demo_rag_evaluation():
    """演示RAG评估"""
    print("\n" + "=" * 60)
    print("演示2: RAGAS风格RAG评估")
    print("=" * 60)

    from src.evaluation import EvalSample, create_evaluator

    evaluator = create_evaluator(metrics=["faithfulness", "answer_relevancy", "context_precision"])

    # 测试样本
    sample = EvalSample(
        question="什么是机器学习？",
        answer="机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进，而无需进行明确的编程。机器学习算法使用统计技术从数据中发现模式。",
        contexts=[
            "机器学习（Machine Learning）是人工智能的一个重要分支。它使用算法分析数据，从中学习，然后对新数据做出预测或决策。",
            "与传统编程不同，机器学习系统通过经验自动改进，不需要人工编写具体规则。"
        ],
        ground_truth="机器学习是人工智能的一个分支，使计算机能够从数据中学习。"
    )

    result = evaluator.evaluate(sample)

    print(f"\n📊 评估结果:")
    print(f"   综合得分: {result.overall_score:.3f}")
    print("\n   各指标得分:")
    for metric in result.metrics:
        print(f"   - {metric.name}: {metric.score:.3f}")


def demo_hallucination_detection():
    """演示幻觉检测"""
    print("\n" + "=" * 60)
    print("演示3: 幻觉检测与修正")
    print("=" * 60)

    from src.hallucination import HallucinationDetector

    detector = HallucinationDetector()

    # 含幻觉的答案
    answer_with_halluc = """
    Python是由Guido van Rossum在1989年开始开发的编程语言。
    Python 4.0已于2024年发布，带来了重大更新。
    Python是世界上最流行的编程语言。
    """

    context = """
    Python是由Guido van Rossum于1989年开始设计的编程语言。
    截至2024年，Python的最新稳定版本是3.12。
    Python因其简洁易读的语法而广受欢迎。
    """

    result = detector.detect(answer_with_halluc, context)

    print(f"\n🔍 幻觉检测结果:")
    print(f"   检测到幻觉: {'是' if result.has_hallucination else '否'}")
    print(f"   幻觉率: {result.hallucination_rate:.1%}")
    print(f"   严重程度: {result.severity}")

    print(f"\n   详细分析:")
    for vc in result.verified_claims:
        status_icon = "✅" if vc.status.value == "supported" else "❌"
        print(f"   {status_icon} {vc.claim.text[:40]}... -> {vc.status.value}")


def demo_reflection():
    """演示自反思机制"""
    print("\n" + "=" * 60)
    print("演示4: 自反思机制 (Reflexion)")
    print("=" * 60)

    from src.reflection import AnswerEvaluator, Critic, Reflector

    evaluator = AnswerEvaluator()
    critic = Critic()
    reflector = Reflector()

    question = "什么是深度学习？"
    answer = "深度学习是一种技术。"  # 故意给一个不完整的答案
    context = "深度学习是机器学习的子领域，使用多层神经网络学习数据的层次化表示。"

    print(f"\n📝 问题: {question}")
    print(f"📝 初始答案: {answer}")

    # 评估
    evaluation = evaluator.evaluate(question, answer, context)
    print(f"\n📊 评估结果:")
    print(f"   综合得分: {evaluation.overall_score:.3f}")
    print(f"   是否达标: {'是' if evaluation.is_acceptable else '否'}")

    # 批评
    critique = critic.critique(question, answer, context)
    print(f"\n💬 批评反馈:")
    for fb in critique.feedbacks[:3]:
        print(f"   - {fb.feedback}")

    # 反思
    reflection = reflector.reflect(question, answer, evaluation, critique)
    print(f"\n🔄 反思结果:")
    print(f"   需要重试: {'是' if reflection.should_retry else '否'}")
    print(f"   策略: {reflection.strategy.value if reflection.strategy else '无'}")
    print(f"   语义反馈: {reflection.verbal_feedback[:100]}...")


def demo_multi_agent():
    """演示多智能体协作"""
    print("\n" + "=" * 60)
    print("演示5: 多智能体协作")
    print("=" * 60)

    from src.multi_agent import AgentTeam, TeamConfig, CollaborationMode

    # 创建团队配置（无LLM，使用规则方法）
    config = TeamConfig(
        collaboration_mode=CollaborationMode.REFLEXIVE,
        max_iterations=3,
        verbose=False
    )

    team = AgentTeam(config=config)

    print("\n🤖 智能体团队成员:")
    for name, agent in team.agents.items():
        print(f"   - {name}: {agent.role.value}")

    print("\n📋 协作模式: 反思式 (Reflexive)")
    print("   流程: Planner → Retriever → Reasoner → Critic → Refiner")


def demo_benchmark():
    """演示Benchmark评估"""
    print("\n" + "=" * 60)
    print("演示6: Benchmark评估")
    print("=" * 60)

    from benchmarks.rag_benchmark import FACTUAL_QA_DATASET, HALLUCINATION_TEST_DATASET

    print("\n📚 可用测试数据集:")
    print(f"   - 事实型QA: {len(FACTUAL_QA_DATASET)} 个样本")
    print(f"   - 幻觉检测: {len(HALLUCINATION_TEST_DATASET)} 个样本")

    print("\n📊 评估指标:")
    print("   - Faithfulness (忠实度)")
    print("   - Answer Relevancy (答案相关性)")
    print("   - Context Precision (上下文精确度)")
    print("   - Context Recall (上下文召回率)")
    print("   - Hallucination F1 (幻觉检测F1)")


def main():
    """运行所有演示"""
    print("=" * 60)
    print("  Agentic RAG 智能问答系统 - 功能演示")
    print("=" * 60)
    print("\n本演示展示系统的核心功能（无需LLM API）")

    try:
        demo_adaptive_routing()
    except Exception as e:
        print(f"⚠️ 自适应路由演示失败: {e}")

    try:
        demo_rag_evaluation()
    except Exception as e:
        print(f"⚠️ RAG评估演示失败: {e}")

    try:
        demo_hallucination_detection()
    except Exception as e:
        print(f"⚠️ 幻觉检测演示失败: {e}")

    try:
        demo_reflection()
    except Exception as e:
        print(f"⚠️ 反思机制演示失败: {e}")

    try:
        demo_multi_agent()
    except Exception as e:
        print(f"⚠️ 多智能体演示失败: {e}")

    try:
        demo_benchmark()
    except Exception as e:
        print(f"⚠️ Benchmark演示失败: {e}")

    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)
    print("\n💡 提示: 配置LLM API后可获得更好的效果")
    print("   export DASHSCOPE_API_KEY='your-api-key'")
    print("   或")
    print("   export OPENAI_API_KEY='your-api-key'")


if __name__ == "__main__":
    main()
