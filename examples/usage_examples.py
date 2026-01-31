"""
AI Agent智能助手 - 使用示例
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def example_basic_agent():
    """基础Agent使用示例"""
    print("=" * 50)
    print("示例1: 基础Agent使用")
    print("=" * 50)
    
    from src.agent import ReActAgent
    from src.tools import create_default_registry
    
    # 创建Agent
    agent = ReActAgent(
        tool_registry=create_default_registry(),
        verbose=True
    )
    
    # 执行任务
    tasks = [
        "计算 123 * 456 + 789",
        "把 100 摄氏度转换成华氏度",
    ]
    
    for task in tasks:
        print(f"\n任务: {task}")
        result = agent.run(task)
        print(f"答案: {result.answer}")
        print(f"耗时: {result.total_time:.2f}秒")


def example_code_execution():
    """代码执行示例"""
    print("\n" + "=" * 50)
    print("示例2: 代码执行")
    print("=" * 50)
    
    from src.tools.code_executor import code_executor_tool
    
    # 执行Python代码
    code = """
# 斐波那契数列
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# 生成前10项
fib_sequence = [fibonacci(i) for i in range(10)]
print(f"斐波那契数列前10项: {fib_sequence}")

# 使用pandas进行数据分析（如果可用）
try:
    import pandas as pd
    import numpy as np
    
    data = {'name': ['Alice', 'Bob', 'Charlie'], 'score': [85, 92, 78]}
    df = pd.DataFrame(data)
    print(f"\\n数据统计:")
    print(df.describe())
except ImportError:
    print("pandas不可用")
"""
    
    result = code_executor_tool.execute(code=code)
    print(f"\n执行结果:\n{result.output}")


def example_custom_tool():
    """自定义工具示例"""
    print("\n" + "=" * 50)
    print("示例3: 自定义工具")
    print("=" * 50)
    
    from src.tools.base import BaseTool, ToolResult, ToolRegistry
    
    # 自定义一个翻译工具（模拟）
    class TranslatorTool(BaseTool):
        name = "translator"
        description = "翻译文本（中英互译）"
        parameters = {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要翻译的文本"},
                "target_lang": {"type": "string", "description": "目标语言: zh或en"}
            },
            "required": ["text", "target_lang"]
        }
        
        def execute(self, text: str, target_lang: str) -> ToolResult:
            # 这里是模拟翻译，实际使用时可以调用翻译API
            translations = {
                "hello": "你好",
                "world": "世界",
                "你好": "hello",
                "世界": "world",
            }
            
            result = translations.get(text.lower(), f"[翻译: {text}]")
            return ToolResult(
                success=True,
                output=f"翻译结果: {text} → {result}",
                data={"translation": result}
            )
    
    # 注册并使用
    registry = ToolRegistry()
    registry.register(TranslatorTool())
    
    result = registry.execute("translator", text="Hello", target_lang="zh")
    print(f"\n{result.output}")


def example_plan_execute():
    """Plan & Execute Agent示例"""
    print("\n" + "=" * 50)
    print("示例4: Plan & Execute Agent")
    print("=" * 50)
    
    if not os.getenv("DASHSCOPE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("⚠️ 需要配置LLM API Key")
        return
    
    from src.agent import PlanAndExecuteAgent
    from src.tools import create_default_registry
    
    agent = PlanAndExecuteAgent(
        tool_registry=create_default_registry(),
        verbose=True
    )
    
    # 复杂任务
    task = "计算1到10的平方和，然后把结果转换成十六进制"
    
    print(f"\n任务: {task}")
    result = agent.run(task)
    
    print(f"\n最终答案: {result.answer}")


def example_stream():
    """流式输出示例"""
    print("\n" + "=" * 50)
    print("示例5: 流式输出")
    print("=" * 50)
    
    if not os.getenv("DASHSCOPE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("⚠️ 需要配置LLM API Key")
        return
    
    from src.agent import ReActAgent
    from src.tools import create_default_registry
    
    agent = ReActAgent(
        tool_registry=create_default_registry(),
        verbose=False
    )
    
    print("\n流式执行: 计算100的阶乘有多少位数")
    
    for event in agent.run_stream("计算100的阶乘有多少位数"):
        event_type = event["type"]
        content = event["content"]
        
        if event_type == "start":
            print(f"🚀 {content}")
        elif event_type == "step":
            print(f"\n📍 {content}")
        elif event_type == "tool_call":
            print(f"  🔧 {content}")
        elif event_type == "tool_result":
            print(f"  📋 {content[:80]}...")
        elif event_type == "answer":
            print(f"\n💡 答案: {content}")
        elif event_type == "done":
            print(f"\n✅ {content}")


def main():
    """运行所有示例"""
    print("AI Agent智能助手 - 使用示例")
    print("=" * 50)
    
    # 基础示例（不需要LLM）
    # example_basic_agent()  # 需要LLM
    example_code_execution()
    example_custom_tool()
    
    # 需要LLM的示例
    if os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY"):
        example_basic_agent()
        example_plan_execute()
        example_stream()
    else:
        print("\n⚠️ 部分示例需要配置LLM API Key")
        print("   export DASHSCOPE_API_KEY='your-key'")


if __name__ == "__main__":
    main()
