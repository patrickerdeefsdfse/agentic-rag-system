#!/usr/bin/env python
"""
AI Agent智能助手 - 快速测试脚本
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_tools():
    """测试工具模块"""
    print("\n" + "=" * 50)
    print("测试1: 工具模块")
    print("=" * 50)
    
    from src.tools import create_default_registry
    
    registry = create_default_registry()
    print(f"\n✅ 已加载 {len(registry)} 个工具:")
    
    for tool in registry.get_all():
        print(f"  - {tool.name}: {tool.description[:50]}...")
    
    # 测试计算器
    print("\n测试计算器...")
    result = registry.execute("calculator", expression="sqrt(16) + 2**3")
    print(f"  sqrt(16) + 2^3 = {result.output}")
    
    # 测试单位转换
    print("\n测试单位转换...")
    result = registry.execute("unit_converter", value=100, from_unit="km", to_unit="mile")
    print(f"  {result.output}")
    
    # 测试代码执行
    print("\n测试代码执行...")
    code = """
import math
numbers = [1, 2, 3, 4, 5]
print(f"Sum: {sum(numbers)}")
print(f"Mean: {sum(numbers)/len(numbers)}")
print(f"Pi: {math.pi:.4f}")
"""
    result = registry.execute("python_executor", code=code)
    print(f"  {result.output}")


def test_llm():
    """测试LLM模块"""
    print("\n" + "=" * 50)
    print("测试2: LLM模块")
    print("=" * 50)
    
    has_dashscope = bool(os.getenv("DASHSCOPE_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    
    print(f"\n环境变量检查:")
    print(f"  DASHSCOPE_API_KEY: {'✅' if has_dashscope else '❌'}")
    print(f"  OPENAI_API_KEY: {'✅' if has_openai else '❌'}")
    
    if not has_dashscope and not has_openai:
        print("\n⚠️ 未配置LLM API Key，跳过LLM测试")
        return False
    
    try:
        from src.llm import create_llm, Message
        
        print("\n正在创建LLM...")
        llm = create_llm()
        
        # 简单对话测试
        print("\n测试简单对话...")
        response = llm.chat([
            Message(role="user", content="你好，请用一句话介绍自己")
        ])
        print(f"  回复: {response.content[:100]}...")
        
        # Function Calling测试
        print("\n测试Function Calling...")
        tools = [{
            "name": "get_weather",
            "description": "获取天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"}
                },
                "required": ["city"]
            }
        }]
        
        response = llm.chat([
            Message(role="user", content="北京今天天气怎么样？")
        ], tools=tools)
        
        if response.tool_calls:
            print(f"  ✅ Function Calling成功!")
            for tc in response.tool_calls:
                print(f"     调用: {tc.name}({tc.arguments})")
        else:
            print(f"  回复: {response.content[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"\n❌ LLM测试失败: {e}")
        return False


def test_agent():
    """测试Agent模块"""
    print("\n" + "=" * 50)
    print("测试3: Agent模块")
    print("=" * 50)
    
    if not os.getenv("DASHSCOPE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️ 未配置LLM，跳过Agent测试")
        return
    
    try:
        from src.agent import create_agent
        from src.tools import create_default_registry
        
        # 只启用计算器工具进行测试
        from src.tools import ToolRegistry
        from src.tools.calculator import calculator_tool, unit_converter_tool
        
        registry = ToolRegistry()
        registry.register(calculator_tool)
        registry.register(unit_converter_tool)
        
        print("\n创建ReAct Agent...")
        agent = create_agent(
            agent_type="react",
            tool_registry=registry,
            max_iterations=5,
            verbose=True
        )
        
        # 测试任务
        print("\n执行测试任务: 计算 (15 + 27) * 3")
        result = agent.run("计算 (15 + 27) * 3 的结果")
        
        print(f"\n结果:")
        print(f"  成功: {result.success}")
        print(f"  答案: {result.answer[:200]}...")
        print(f"  步骤数: {len(result.steps)}")
        print(f"  耗时: {result.total_time:.2f}秒")
        
    except Exception as e:
        import traceback
        print(f"\n❌ Agent测试失败: {e}")
        traceback.print_exc()


def main():
    """主函数"""
    print("=" * 50)
    print("AI Agent智能助手 - 功能测试")
    print("=" * 50)
    
    # 测试工具
    test_tools()
    
    # 测试LLM
    llm_ok = test_llm()
    
    # 测试Agent
    if llm_ok:
        test_agent()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
    print("\n运行以下命令启动Web界面:")
    print("  python app.py")


if __name__ == "__main__":
    main()
