# Agentic RAG 智能问答系统

基于前沿研究的自反思多智能体RAG系统，融合向量检索、知识图谱、自主反思和多智能体协作。

## 核心特性

- **Agentic RAG**: 融合Native RAG + GraphRAG的混合检索架构
- **自适应查询路由**: 基于SymRAG/Adaptive-RAG，动态选择最优检索策略
- **自主反思机制**: 基于Reflexion论文，实现"生成→评估→批评→修正"闭环
- **幻觉检测与修正**: 声明级事实验证，自动识别和修正不准确内容
- **多智能体协作**: Retriever + Reasoner + Critic + Refiner协作问答
- **RAGAS评估体系**: Faithfulness、Relevancy、Precision等标准化指标
- **知识图谱增强**: 社区检测、多跳推理、全局综合理解

## 技术架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Agentic RAG 系统                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐     │
│  │                    多智能体协作层                            │     │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │     │
│  │  │Retriever │ │Reasoner  │ │ Critic   │ │ Refiner  │       │     │
│  │  │检索智能体 │ │推理智能体 │ │批评智能体 │ │优化智能体 │       │     │
│  │  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘       │     │
│  │       └────────────┴────────────┴────────────┘              │     │
│  └────────────────────────────┬───────────────────────────────┘     │
│                               │                                      │
│  ┌────────────────────────────▼───────────────────────────────┐     │
│  │                    混合检索层                                │     │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │     │
│  │  │  Native RAG  │  │   GraphRAG   │  │    BM25      │      │     │
│  │  │  向量检索     │  │  知识图谱     │  │   关键词      │      │     │
│  │  └──────────────┘  └──────────────┘  └──────────────┘      │     │
│  └────────────────────────────┬───────────────────────────────┘     │
│                               │                                      │
│  ┌────────────────────────────▼───────────────────────────────┐     │
│  │                    自反思层 (Reflexion)                      │     │
│  │                                                              │     │
│  │   生成答案 ──→ 质量评估 ──→ 批评反馈 ──→ 优化改进            │     │
│  │       ▲                                      │               │     │
│  │       └──────────── 循环迭代 ◀───────────────┘               │     │
│  └────────────────────────────┬───────────────────────────────┘     │
│                               │                                      │
│  ┌────────────────────────────▼───────────────────────────────┐     │
│  │                    幻觉检测与修正层                          │     │
│  │                                                              │     │
│  │   声明分解 ──→ 证据检索 ──→ NLI验证 ──→ 幻觉修正            │     │
│  └────────────────────────────────────────────────────────────┘     │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 项目结构

```
ai-agent-assistant/
├── app.py                        # Gradio Web界面
├── config.py                     # 配置文件
├── demo.py                       # 功能演示脚本
├── requirements.txt              # 依赖列表
├── src/
│   ├── agent.py                  # 基础Agent (ReAct/Plan&Execute)
│   ├── agentic_rag_agent.py      # Agentic RAG Agent核心
│   ├── llm.py                    # LLM封装
│   │
│   ├── rag/                      # RAG模块
│   │   ├── vector_store.py       # 向量存储 (FAISS/内存)
│   │   ├── embeddings.py         # Embedding模型
│   │   ├── retriever.py          # 检索器 (向量/BM25/混合)
│   │   ├── knowledge_base.py     # 知识库管理
│   │   └── adaptive_router.py    # 自适应查询路由 (创新点)
│   │
│   ├── evaluation/               # 评估模块 (RAGAS风格)
│   │   └── rag_metrics.py        # 评估指标
│   │
│   ├── graph_rag/                # GraphRAG模块
│   │   ├── knowledge_graph.py    # 知识图谱
│   │   ├── entity_extractor.py   # 实体抽取
│   │   ├── community_detector.py # 社区检测 (Leiden算法)
│   │   ├── graph_retriever.py    # 图检索器
│   │   └── graph_rag.py          # GraphRAG主类
│   │
│   ├── reflection/               # 自反思模块
│   │   ├── evaluator.py          # 答案评估器
│   │   ├── critic.py             # 批评器
│   │   ├── reflector.py          # 反思器
│   │   └── self_reflection_agent.py # Reflexion Agent
│   │
│   ├── hallucination/            # 幻觉检测模块
│   │   ├── claim_decomposer.py   # 声明分解
│   │   ├── detector.py           # 幻觉检测器
│   │   └── corrector.py          # 幻觉修正器
│   │
│   ├── multi_agent/              # 多智能体模块
│   │   ├── base_agent.py         # 智能体基类
│   │   ├── specialized_agents.py # 专用智能体
│   │   ├── agent_team.py         # 智能体团队
│   │   ├── coordinator.py        # 协调器
│   │   └── workflow.py           # 工作流
│   │
│   └── tools/                    # 工具模块
│       ├── calculator.py         # 计算器
│       ├── code_executor.py      # 代码执行
│       ├── file_tools.py         # 文件操作
│       └── web_tools.py          # 网络工具
│
└── data/knowledge_base/          # 知识库数据
```

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置API Key

```bash
# 通义千问
export DASHSCOPE_API_KEY="your-api-key"

# 或 OpenAI
export OPENAI_API_KEY="your-api-key"
```

### 3. 基础使用

```python
from src.agentic_rag_agent import create_agentic_rag_agent
from src.rag import KnowledgeBase

# 创建知识库
kb = KnowledgeBase(name="my_kb")
kb.add_file("documents/guide.pdf")
kb.add_directory("documents/", extensions=[".txt", ".md"])

# 创建Agentic RAG Agent
agent = create_agentic_rag_agent(
    mode="reflexive",      # simple/reflexive/graph/multi_agent/full
    knowledge_base=kb,
    max_iterations=3,
    quality_threshold=0.7
)

# 问答
result = agent.run("什么是机器学习？")
print(f"答案: {result.answer}")
print(f"置信度: {result.confidence:.1%}")
print(f"反思次数: {len(result.reflection_traces)}")
```

### 4. 完整模式

```python
from src.agentic_rag_agent import create_agentic_rag_agent
from src.rag import KnowledgeBase
from src.graph_rag import GraphRAG

# 创建知识库
kb = KnowledgeBase(name="my_kb")
kb.add_directory("documents/")

# 创建GraphRAG
graph_rag = GraphRAG(llm=llm)
graph_rag.build_from_texts(documents)

# 完整模式Agent
agent = create_agentic_rag_agent(
    mode="full",  # 融合所有能力
    knowledge_base=kb,
    graph_rag=graph_rag,
    max_iterations=5
)

result = agent.run("解释深度学习与机器学习的关系")
```

## 核心模块详解

### 1. 自反思机制 (Self-Reflection)

基于Reflexion论文实现的自我改进循环：

```python
from src.reflection import AnswerEvaluator, Critic, Reflector

evaluator = AnswerEvaluator(llm=llm)
critic = Critic(llm=llm)
reflector = Reflector(llm=llm)

# 评估答案
evaluation = evaluator.evaluate(question, answer, context)
print(f"评分: {evaluation.overall_score}")
print(f"各维度: {evaluation.dimension_scores}")

# 批评
critique = critic.critique(question, answer, context)
print(f"问题: {critique.feedbacks}")

# 反思
reflection = reflector.reflect(question, answer, evaluation, critique)
print(f"策略: {reflection.strategy}")
print(f"语义反馈: {reflection.verbal_feedback}")
```

**评估维度**:
- 相关性 (Relevance): 答案是否切题
- 忠实性 (Faithfulness): 是否基于检索内容
- 完整性 (Completeness): 是否覆盖关键点
- 连贯性 (Coherence): 逻辑是否清晰

### 2. GraphRAG

基于Microsoft GraphRAG论文的知识图谱增强检索：

```python
from src.graph_rag import GraphRAG

# 构建知识图谱
graph_rag = GraphRAG(llm=llm)
graph_rag.build_from_texts(documents)

# 查询
result = graph_rag.query(
    "人工智能的发展历史",
    mode="hybrid"  # local/global/hybrid
)

print(f"局部上下文: {result['local_context']}")
print(f"全局摘要: {result['global_summary']}")
print(f"相关实体: {result['entities']}")
```

**检索模式**:
- Local Search: 基于实体的精确检索
- Global Search: 基于社区摘要的综合理解
- Hybrid Search: 融合两种模式

### 3. 幻觉检测

基于HaluCheck和SUScore的幻觉检测：

```python
from src.hallucination import HallucinationDetector, HallucinationCorrector

detector = HallucinationDetector(llm=llm, knowledge_base=kb)
corrector = HallucinationCorrector(llm=llm)

# 检测
result = detector.detect(answer, context)
print(f"幻觉率: {result.hallucination_rate:.1%}")
print(f"严重程度: {result.severity}")

for vc in result.get_hallucinated_claims():
    print(f"  - {vc.claim.text}: {vc.status.value}")

# 修正
if result.has_hallucination:
    corrected = corrector.correct(answer, result, context)
    print(f"修正后: {corrected.corrected_answer}")
```

### 4. 多智能体协作

基于COPPER论文的反思式多智能体：

```python
from src.multi_agent import create_agent_team

team = create_agent_team(
    llm=llm,
    knowledge_base=kb,
    mode="reflexive"  # sequential/reflexive/debate
)

result = team.run("分析2024年AI发展趋势")

print(f"答案: {result.final_answer}")
print(f"质量分: {result.quality_score:.1%}")
print(f"迭代次数: {result.iterations}")

# 查看各智能体贡献
for agent, contributions in result.agent_contributions.items():
    print(f"{agent}: {contributions}")
```

## 工作模式

| 模式 | 特点 | 适用场景 |
|------|------|----------|
| `simple` | 基础RAG，一次检索+生成 | 简单问答 |
| `reflexive` | 带自反思循环 | 需要高质量答案 |
| `graph` | GraphRAG增强 | 复杂关联问题 |
| `multi_agent` | 多智能体协作 | 综合分析任务 |
| `full` | 融合所有能力 | 复杂问答场景 |

## 创新点：自适应查询路由

参考SymRAG和Adaptive-RAG论文，实现查询复杂度分析和动态路由：

```python
from src.rag.adaptive_router import AdaptiveQueryRouter

router = AdaptiveQueryRouter()

# 分析查询复杂度，选择最优策略
analysis, decision = router.route("分析深度学习在医疗领域的应用前景")

print(f"复杂度: {analysis.complexity.value}")  # analytical
print(f"策略: {decision.strategy.value}")       # graph_based
```

**路由策略**:
| 查询复杂度 | 路由策略 | 说明 |
|-----------|---------|------|
| Simple | single_hop | 单次向量检索 |
| Moderate | hybrid | 向量+BM25混合 |
| Complex | multi_hop | 迭代检索 |
| Analytical | graph_based | 知识图谱检索 |

## RAGAS评估体系

基于RAGAS论文实现标准化RAG评估：

```python
from src.evaluation import create_evaluator, EvalSample

evaluator = create_evaluator()

sample = EvalSample(
    question="什么是机器学习？",
    answer="机器学习是AI的分支...",
    contexts=["机器学习使用算法从数据中学习..."],
    ground_truth="机器学习是人工智能的分支..."
)

result = evaluator.evaluate(sample)
print(f"Faithfulness: {result.get_metric('faithfulness').score:.2f}")
print(f"Relevancy: {result.get_metric('answer_relevancy').score:.2f}")
```

**评估指标**:
- Faithfulness (忠实度): 答案是否基于检索内容
- Answer Relevancy (相关性): 答案是否回答问题
- Context Precision (精确度): 检索内容是否相关
- Context Recall (召回率): 是否检索到关键信息

## Benchmark测试

运行标准化评估：

```bash
python demo.py  # 运行功能演示
python -m pytest tests/  # 运行单元测试
```

## 参考论文

| 论文 | 来源 | 核心贡献 |
|------|------|----------|
| Reflexion | NeurIPS 2023 | 语义梯度的自我反思 |
| GraphRAG | Microsoft 2024 | 知识图谱增强RAG |
| RAGAS | arXiv 2023 | RAG评估框架 |
| SymRAG | arXiv 2025 | 自适应查询路由 |
| Adaptive-RAG | arXiv 2024 | 动态检索策略 |
| Agentic RAG Survey | arXiv 2025 | Agentic设计范式 |
| COPPER | NeurIPS 2024 | 反思式多智能体 |
| HaluCheck | Expert Systems 2025 | 声明级幻觉检测 |
| RAG-Critic | ACL 2025 | 批评引导的RAG |

## 面试要点

### 1. 什么是Agentic RAG？

Agentic RAG是一种将Agent能力融入RAG系统的范式，主要特点：
- **自主决策**: Agent自主决定何时检索、如何检索
- **多步推理**: 支持复杂的多跳推理
- **自我修正**: 通过反思机制持续改进答案
- **工具使用**: 可调用外部工具增强能力

### 2. 自反思机制如何工作？

```
┌─────────────────────────────────────────────────┐
│                  Reflexion循环                   │
│                                                 │
│  ┌──────┐    ┌──────┐    ┌──────┐    ┌──────┐ │
│  │ 生成 │───→│ 评估 │───→│ 批评 │───→│ 反思 │ │
│  └──────┘    └──────┘    └──────┘    └──────┘ │
│      ▲                                   │     │
│      │          语义梯度反馈              │     │
│      └───────────────────────────────────┘     │
└─────────────────────────────────────────────────┘
```

核心思想：将评估反馈转换为"语义梯度"，指导Agent改进。

### 3. GraphRAG vs Native RAG？

| 特性 | Native RAG | GraphRAG |
|------|------------|----------|
| 索引方式 | 向量索引 | 图结构+向量 |
| 检索范围 | 局部相似 | 局部+全局 |
| 关联推理 | 弱 | 强 |
| 适用问题 | 事实查询 | 综合分析 |

### 4. 幻觉检测原理？

1. **声明分解**: 将答案分解为原子声明
2. **证据检索**: 为每个声明检索支持证据
3. **NLI验证**: 判断声明与证据的关系
4. **结果汇总**: 计算幻觉率和严重程度

## 依赖版本

```
dashscope>=1.14.0
openai>=1.0.0
gradio>=4.0.0
faiss-cpu>=1.7.4
networkx>=3.0
numpy>=1.24.0
pandas>=2.0.0
```

## License

MIT License
