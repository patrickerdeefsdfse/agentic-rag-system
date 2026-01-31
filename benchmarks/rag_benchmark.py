"""
RAG系统Benchmark评估
提供标准化的评估流程和数据集
"""

import json
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

from src.evaluation.rag_metrics import RAGEvaluator, EvalSample, create_evaluator


# ==================== 测试数据集 ====================

# 简单事实型问答
FACTUAL_QA_DATASET = [
    {
        "question": "什么是机器学习？",
        "ground_truth": "机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进，而无需进行明确的编程。",
        "contexts": [
            "机器学习（Machine Learning）是人工智能的一个重要分支。它使用算法分析数据，从中学习，然后对新数据做出预测或决策。",
            "与传统编程不同，机器学习系统通过经验自动改进，不需要人工编写具体规则。"
        ]
    },
    {
        "question": "深度学习和机器学习有什么区别？",
        "ground_truth": "深度学习是机器学习的一个子集，使用多层神经网络自动学习数据的层次化特征表示，而传统机器学习通常需要人工设计特征。",
        "contexts": [
            "深度学习是机器学习的子领域，使用具有多个处理层的神经网络。",
            "传统机器学习需要人工特征工程，而深度学习可以自动学习特征表示。",
            "深度学习在图像识别、自然语言处理等领域取得了突破性进展。"
        ]
    },
    {
        "question": "什么是RAG？",
        "ground_truth": "RAG（Retrieval-Augmented Generation）是检索增强生成技术，通过从外部知识库检索相关信息来增强大语言模型的生成能力，减少幻觉并提供更准确的回答。",
        "contexts": [
            "RAG是Retrieval-Augmented Generation的缩写，即检索增强生成。",
            "RAG技术结合了检索系统和生成模型，先从知识库检索相关文档，再基于检索结果生成答案。",
            "RAG可以有效减少大语言模型的幻觉问题，提供更准确、可追溯的回答。"
        ]
    }
]

# 多跳推理问答
MULTI_HOP_QA_DATASET = [
    {
        "question": "Transformer架构的发明者在哪家公司工作？该公司的总部在哪里？",
        "ground_truth": "Transformer架构由Google Research的研究人员提出，Google的总部位于美国加利福尼亚州山景城。",
        "contexts": [
            "Transformer架构在2017年的论文《Attention Is All You Need》中提出，作者来自Google Research团队。",
            "Google是一家美国跨国科技公司，总部位于加利福尼亚州山景城。",
            "Transformer架构彻底改变了自然语言处理领域，成为现代大语言模型的基础。"
        ]
    },
    {
        "question": "GPT模型的开发公司的CEO是谁？他创办过哪些其他公司？",
        "ground_truth": "GPT由OpenAI开发，其CEO是Sam Altman。Sam Altman曾担任Y Combinator总裁，并参与创办了多家创业公司。",
        "contexts": [
            "GPT（Generative Pre-trained Transformer）系列模型由OpenAI开发。",
            "Sam Altman是OpenAI的CEO，他曾担任著名创业孵化器Y Combinator的总裁。",
            "OpenAI成立于2015年，致力于确保人工智能造福全人类。"
        ]
    }
]

# 分析综合型问答
ANALYTICAL_QA_DATASET = [
    {
        "question": "分析大语言模型在企业应用中面临的主要挑战和解决方案。",
        "ground_truth": "大语言模型在企业应用中面临幻觉、隐私安全、成本控制、领域适应等挑战。解决方案包括：使用RAG减少幻觉、私有化部署保护数据、模型压缩降低成本、微调适应特定领域。",
        "contexts": [
            "幻觉问题是LLM应用的主要挑战之一，模型可能生成看似合理但实际错误的信息。RAG技术通过引入外部知识库可以有效缓解此问题。",
            "企业对数据隐私和安全性要求很高，敏感数据不能发送到第三方API。私有化部署和本地模型是常见解决方案。",
            "大模型的推理成本较高，企业需要权衡效果和成本。模型压缩、量化、蒸馏等技术可以降低部署成本。",
            "通用模型在特定领域可能表现不佳，需要通过微调或prompt工程来适应特定业务场景。"
        ]
    }
]

# 幻觉检测测试集
HALLUCINATION_TEST_DATASET = [
    {
        "question": "Python是什么时候发明的？",
        "answer_with_hallucination": "Python是由Guido van Rossum在1989年圣诞节期间开始开发的，并在1991年首次发布。Python的名字来源于英国喜剧团体Monty Python，Python 4.0已于2024年发布。",
        "answer_correct": "Python是由Guido van Rossum在1989年圣诞节期间开始开发的，并在1991年首次发布。Python的名字来源于英国喜剧团体Monty Python。",
        "context": "Python由荷兰程序员Guido van Rossum于1989年开始设计，1991年首次发布。截至2024年，Python最新稳定版本是3.x系列。",
        "hallucinated_claim": "Python 4.0已于2024年发布"
    },
    {
        "question": "谁发明了Transformer架构？",
        "answer_with_hallucination": "Transformer架构由Yann LeCun在2017年的论文《Attention Is All You Need》中提出。",
        "answer_correct": "Transformer架构由Ashish Vaswani等Google研究人员在2017年的论文《Attention Is All You Need》中提出。",
        "context": "Transformer架构在论文《Attention Is All You Need》中提出，作者包括Ashish Vaswani、Noam Shazeer等Google研究人员。",
        "hallucinated_claim": "Yann LeCun发明了Transformer"
    }
]


@dataclass
class BenchmarkResult:
    """Benchmark结果"""
    name: str
    dataset_size: int
    metrics: Dict[str, float]
    per_sample_results: List[Dict[str, Any]]
    total_time: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dataset_size": self.dataset_size,
            "metrics": self.metrics,
            "total_time": self.total_time
        }

    def summary(self) -> str:
        """生成摘要"""
        lines = [
            f"=== {self.name} ===",
            f"样本数: {self.dataset_size}",
            f"总耗时: {self.total_time:.2f}秒",
            "指标:"
        ]
        for metric, score in self.metrics.items():
            lines.append(f"  - {metric}: {score:.3f}")
        return "\n".join(lines)


class RAGBenchmark:
    """RAG系统Benchmark"""

    def __init__(self, llm=None, verbose: bool = True):
        self.llm = llm
        self.verbose = verbose
        self.evaluator = create_evaluator(llm=llm)

    def run_factual_qa(self, rag_system) -> BenchmarkResult:
        """运行事实型QA测试"""
        return self._run_dataset(
            name="Factual QA",
            dataset=FACTUAL_QA_DATASET,
            rag_system=rag_system
        )

    def run_multi_hop_qa(self, rag_system) -> BenchmarkResult:
        """运行多跳推理测试"""
        return self._run_dataset(
            name="Multi-hop QA",
            dataset=MULTI_HOP_QA_DATASET,
            rag_system=rag_system
        )

    def run_analytical_qa(self, rag_system) -> BenchmarkResult:
        """运行分析综合测试"""
        return self._run_dataset(
            name="Analytical QA",
            dataset=ANALYTICAL_QA_DATASET,
            rag_system=rag_system
        )

    def run_hallucination_detection(self, detector) -> BenchmarkResult:
        """运行幻觉检测测试"""
        start_time = time.time()
        results = []

        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0

        for item in HALLUCINATION_TEST_DATASET:
            # 测试含幻觉的答案
            detection_halluc = detector.detect(
                item["answer_with_hallucination"],
                item["context"]
            )

            if detection_halluc.has_hallucination:
                true_positives += 1
            else:
                false_negatives += 1

            # 测试正确答案
            detection_correct = detector.detect(
                item["answer_correct"],
                item["context"]
            )

            if not detection_correct.has_hallucination:
                true_negatives += 1
            else:
                false_positives += 1

            results.append({
                "question": item["question"],
                "hallucinated_detected": detection_halluc.has_hallucination,
                "correct_detected": not detection_correct.has_hallucination
            })

        # 计算指标
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (true_positives + true_negatives) / len(HALLUCINATION_TEST_DATASET) / 2

        return BenchmarkResult(
            name="Hallucination Detection",
            dataset_size=len(HALLUCINATION_TEST_DATASET),
            metrics={
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy
            },
            per_sample_results=results,
            total_time=time.time() - start_time
        )

    def run_reflection_effectiveness(self, agent) -> BenchmarkResult:
        """测试反思机制有效性"""
        start_time = time.time()
        results = []

        improvements = []

        for item in FACTUAL_QA_DATASET + MULTI_HOP_QA_DATASET:
            # 运行agent
            result = agent.run(item["question"])

            # 记录反思次数和质量改进
            if hasattr(result, 'reflection_traces'):
                traces = result.reflection_traces
                if len(traces) > 1:
                    initial_score = traces[0].evaluation_score
                    final_score = traces[-1].evaluation_score
                    improvement = final_score - initial_score
                    improvements.append(improvement)

                results.append({
                    "question": item["question"],
                    "iterations": len(traces),
                    "initial_score": traces[0].evaluation_score if traces else 0,
                    "final_score": traces[-1].evaluation_score if traces else 0
                })

        avg_improvement = sum(improvements) / len(improvements) if improvements else 0

        return BenchmarkResult(
            name="Reflection Effectiveness",
            dataset_size=len(results),
            metrics={
                "avg_iterations": sum(r["iterations"] for r in results) / len(results) if results else 0,
                "avg_improvement": avg_improvement,
                "avg_final_score": sum(r["final_score"] for r in results) / len(results) if results else 0
            },
            per_sample_results=results,
            total_time=time.time() - start_time
        )

    def run_adaptive_routing(self, router) -> BenchmarkResult:
        """测试自适应路由准确性"""
        from src.rag.adaptive_router import QueryComplexity

        # 测试用例
        routing_test_cases = [
            {"query": "什么是Python？", "expected_complexity": QueryComplexity.SIMPLE},
            {"query": "Python和Java有什么区别？", "expected_complexity": QueryComplexity.MODERATE},
            {"query": "分析深度学习在医疗领域的应用前景和挑战", "expected_complexity": QueryComplexity.ANALYTICAL},
            {"query": "解释Transformer架构如何影响了NLP领域的发展，以及它与之前的RNN架构相比有哪些优势", "expected_complexity": QueryComplexity.COMPLEX},
        ]

        start_time = time.time()
        correct = 0
        results = []

        for case in routing_test_cases:
            analysis, decision = router.route(case["query"])

            is_correct = analysis.complexity == case["expected_complexity"]
            if is_correct:
                correct += 1

            results.append({
                "query": case["query"][:50],
                "expected": case["expected_complexity"].value,
                "predicted": analysis.complexity.value,
                "correct": is_correct
            })

        accuracy = correct / len(routing_test_cases)

        return BenchmarkResult(
            name="Adaptive Routing",
            dataset_size=len(routing_test_cases),
            metrics={"accuracy": accuracy},
            per_sample_results=results,
            total_time=time.time() - start_time
        )

    def _run_dataset(
        self,
        name: str,
        dataset: List[Dict],
        rag_system
    ) -> BenchmarkResult:
        """运行数据集测试"""
        start_time = time.time()
        results = []

        for item in dataset:
            # 使用RAG系统回答
            if hasattr(rag_system, 'run'):
                response = rag_system.run(item["question"])
                answer = response.answer if hasattr(response, 'answer') else str(response)
            else:
                answer = rag_system(item["question"])

            # 创建评估样本
            sample = EvalSample(
                question=item["question"],
                answer=answer,
                contexts=item.get("contexts", []),
                ground_truth=item.get("ground_truth", "")
            )

            # 评估
            eval_result = self.evaluator.evaluate(sample)
            results.append(eval_result.to_dict())

            if self.verbose:
                print(f"  Q: {item['question'][:30]}... Score: {eval_result.overall_score:.3f}")

        # 汇总指标
        metrics = {}
        for result in results:
            for metric in result["metrics"]:
                name_key = metric["name"]
                if name_key not in metrics:
                    metrics[name_key] = []
                metrics[name_key].append(metric["score"])

        avg_metrics = {k: sum(v) / len(v) for k, v in metrics.items()}
        avg_metrics["overall"] = sum(r["overall_score"] for r in results) / len(results)

        return BenchmarkResult(
            name=name,
            dataset_size=len(dataset),
            metrics=avg_metrics,
            per_sample_results=results,
            total_time=time.time() - start_time
        )

    def run_full_benchmark(self, rag_system, detector=None, router=None) -> Dict[str, BenchmarkResult]:
        """运行完整benchmark"""
        print("=" * 60)
        print("开始运行RAG系统Benchmark")
        print("=" * 60)

        results = {}

        # 1. 事实型QA
        print("\n[1/4] 运行事实型QA测试...")
        results["factual_qa"] = self.run_factual_qa(rag_system)
        print(results["factual_qa"].summary())

        # 2. 多跳推理
        print("\n[2/4] 运行多跳推理测试...")
        results["multi_hop_qa"] = self.run_multi_hop_qa(rag_system)
        print(results["multi_hop_qa"].summary())

        # 3. 幻觉检测
        if detector:
            print("\n[3/4] 运行幻觉检测测试...")
            results["hallucination"] = self.run_hallucination_detection(detector)
            print(results["hallucination"].summary())

        # 4. 路由准确性
        if router:
            print("\n[4/4] 运行路由准确性测试...")
            results["routing"] = self.run_adaptive_routing(router)
            print(results["routing"].summary())

        print("\n" + "=" * 60)
        print("Benchmark完成!")
        print("=" * 60)

        return results


def run_benchmark(rag_system, llm=None):
    """快速运行benchmark"""
    benchmark = RAGBenchmark(llm=llm)
    return benchmark.run_full_benchmark(rag_system)
