"""
AI Agent智能助手 - Gradio Web界面
"""
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional
import json

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr

from config import Config
from src.agent import ReActAgent, PlanAndExecuteAgent, create_agent
from src.tools import create_default_registry

# 全局变量
agent: Optional[ReActAgent] = None
chat_history: List[Tuple[str, str]] = []


def initialize_agent(
    llm_backend: str,
    agent_type: str,
    max_iterations: int,
    enable_calculator: bool,
    enable_code: bool,
    enable_file: bool,
    enable_web: bool
) -> str:
    """初始化Agent"""
    global agent
    
    try:
        # 创建工具注册器
        from src.tools import ToolRegistry
        from src.tools.calculator import calculator_tool, unit_converter_tool
        from src.tools.code_executor import code_executor_tool
        from src.tools.file_tools import file_reader_tool, file_writer_tool, directory_tool
        from src.tools.web_tools import web_search_tool, wikipedia_tool
        
        registry = ToolRegistry()
        
        print("正在注册工具...")
        
        if enable_calculator:
            registry.register(calculator_tool)
            registry.register(unit_converter_tool)
        
        if enable_code:
            registry.register(code_executor_tool)
        
        if enable_file:
            registry.register(file_reader_tool)
            registry.register(file_writer_tool)
            registry.register(directory_tool)
        
        if enable_web:
            registry.register(web_search_tool)
            registry.register(wikipedia_tool)
        
        if len(registry) == 0:
            return "❌ 请至少选择一个工具"
        
        # 更新配置
        Config.LLM_BACKEND = llm_backend
        Config.MAX_ITERATIONS = max_iterations
        
        # 创建Agent
        agent = create_agent(
            agent_type=agent_type,
            tool_registry=registry,
            verbose=True
        )
        
        tools_list = [t.name for t in registry.get_all()]
        return f"""✅ Agent初始化成功！

📊 配置信息:
- LLM后端: {llm_backend}
- Agent类型: {agent_type}
- 最大迭代: {max_iterations}
- 已加载工具: {', '.join(tools_list)}

现在可以开始对话了！"""
        
    except Exception as e:
        import traceback
        return f"❌ 初始化失败: {str(e)}\n\n{traceback.format_exc()}"


def chat(
    message: str,
    history: List[Tuple[str, str]]
) -> Tuple[str, List[Tuple[str, str]]]:
    """处理用户消息"""
    global agent
    
    if agent is None:
        return "❌ 请先初始化Agent", history
    
    if not message.strip():
        return "", history
    
    try:
        # 运行Agent
        result = agent.run(message)
        
        # 构建响应
        response_parts = [result.answer]
        
        # 添加执行步骤（可选）
        if result.steps and len(result.steps) > 1:
            response_parts.append("\n\n---\n📋 **执行过程:**")
            for step in result.steps:
                if step.action:
                    response_parts.append(f"- 工具: `{step.action}` → {step.observation[:100]}...")
        
        response_parts.append(f"\n\n⏱️ *耗时: {result.total_time:.2f}秒*")
        
        response = "\n".join(response_parts)
        history.append((message, response))
        
        return "", history
        
    except Exception as e:
        error_msg = f"❌ 执行失败: {str(e)}"
        history.append((message, error_msg))
        return "", history


def chat_stream(
    message: str,
    history: List[Tuple[str, str]]
):
    """流式处理用户消息"""
    global agent
    
    if agent is None:
        history.append((message, "❌ 请先初始化Agent"))
        yield "", history
        return
    
    if not message.strip():
        yield "", history
        return
    
    try:
        response_text = ""
        history.append((message, ""))
        
        for event in agent.run_stream(message):
            if event["type"] == "start":
                response_text = f"🚀 {event['content']}\n\n"
            elif event["type"] == "step":
                response_text += f"**{event['content']}**\n"
            elif event["type"] == "tool_call":
                response_text += f"  🔧 {event['content']}\n"
            elif event["type"] == "tool_result":
                status = "✅" if event.get("success", True) else "❌"
                response_text += f"  {status} 结果: {event['content'][:100]}...\n\n"
            elif event["type"] == "answer":
                response_text += f"\n💡 **回答:**\n{event['content']}"
            elif event["type"] == "done":
                response_text += f"\n\n⏱️ *{event['content']}*"
            elif event["type"] == "error":
                response_text += f"\n❌ 错误: {event['content']}"
            
            history[-1] = (message, response_text)
            yield "", history
        
    except Exception as e:
        history[-1] = (message, f"❌ 执行失败: {str(e)}")
        yield "", history


def clear_chat():
    """清空对话"""
    global chat_history
    chat_history = []
    if agent:
        agent.reset()
    return []


def test_tool(tool_name: str, params_json: str) -> str:
    """测试单个工具"""
    from src.tools import create_default_registry
    
    registry = create_default_registry()
    tool = registry.get(tool_name)
    
    if not tool:
        return f"❌ 未找到工具: {tool_name}"
    
    try:
        params = json.loads(params_json) if params_json.strip() else {}
        result = tool.execute(**params)
        
        if result.success:
            return f"✅ 执行成功\n\n{result.output}"
        else:
            return f"❌ 执行失败: {result.error}"
            
    except json.JSONDecodeError:
        return "❌ 参数JSON格式错误"
    except Exception as e:
        return f"❌ 错误: {str(e)}"


def create_app():
    """创建Gradio应用"""
    
    with gr.Blocks(
        title="AI Agent智能助手",
        theme=gr.themes.Soft()
    ) as app:
        
        gr.Markdown("""
        # 🤖 AI Agent智能助手
        
        基于ReAct架构的智能代理，可以使用工具来完成各种任务。
        
        **功能特点:**
        - 🧮 数学计算和单位转换
        - 💻 Python代码执行
        - 📁 文件读写操作
        - 🔍 网络搜索和Wikipedia查询
        - 📊 数据分析
        """)
        
        with gr.Tabs():
            # Tab 1: Agent配置
            with gr.TabItem("⚙️ 配置"):
                with gr.Row():
                    with gr.Column():
                        llm_backend = gr.Dropdown(
                            choices=["dashscope", "openai", "ollama"],
                            value="dashscope",
                            label="LLM后端"
                        )
                        agent_type = gr.Dropdown(
                            choices=["react", "plan_execute"],
                            value="react",
                            label="Agent类型",
                            info="react: 即时推理; plan_execute: 先计划后执行"
                        )
                        max_iterations = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=10,
                            step=1,
                            label="最大迭代次数"
                        )
                    
                    with gr.Column():
                        gr.Markdown("**启用的工具:**")
                        enable_calculator = gr.Checkbox(label="🧮 计算器", value=True)
                        enable_code = gr.Checkbox(label="💻 代码执行", value=True)
                        enable_file = gr.Checkbox(label="📁 文件操作", value=True)
                        enable_web = gr.Checkbox(label="🔍 网络搜索", value=True)
                
                init_btn = gr.Button("🚀 初始化Agent", variant="primary")
                init_output = gr.Textbox(label="初始化状态", lines=8)
                
                init_btn.click(
                    fn=initialize_agent,
                    inputs=[llm_backend, agent_type, max_iterations,
                           enable_calculator, enable_code, enable_file, enable_web],
                    outputs=[init_output]
                )
            
            # Tab 2: 对话
            with gr.TabItem("💬 对话"):
                chatbot = gr.Chatbot(height=500, label="对话")
                
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="输入",
                        placeholder="输入您的问题或任务...",
                        scale=4,
                        show_label=False
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1)
                
                with gr.Row():
                    stream_mode = gr.Checkbox(label="流式输出", value=True)
                    clear_btn = gr.Button("🗑️ 清空对话")
                
                def handle_submit(message, history, stream):
                    if stream:
                        return chat_stream(message, history)
                    else:
                        return chat(message, history)
                
                submit_btn.click(
                    fn=lambda m, h, s: chat_stream(m, h) if s else chat(m, h),
                    inputs=[msg_input, chatbot, stream_mode],
                    outputs=[msg_input, chatbot]
                )
                
                msg_input.submit(
                    fn=lambda m, h, s: chat_stream(m, h) if s else chat(m, h),
                    inputs=[msg_input, chatbot, stream_mode],
                    outputs=[msg_input, chatbot]
                )
                
                clear_btn.click(fn=clear_chat, outputs=[chatbot])
            
            # Tab 3: 工具测试
            with gr.TabItem("🔧 工具测试"):
                gr.Markdown("测试单个工具的功能")
                
                tool_name = gr.Dropdown(
                    choices=[
                        "calculator", "unit_converter",
                        "python_executor", "data_analyzer",
                        "file_reader", "file_writer", "directory_tool",
                        "web_search", "wikipedia"
                    ],
                    value="calculator",
                    label="选择工具"
                )
                
                params_input = gr.Textbox(
                    label="参数 (JSON格式)",
                    placeholder='{"expression": "2 + 3 * 4"}',
                    lines=3
                )
                
                test_btn = gr.Button("执行", variant="primary")
                test_output = gr.Textbox(label="执行结果", lines=10)
                
                test_btn.click(
                    fn=test_tool,
                    inputs=[tool_name, params_input],
                    outputs=[test_output]
                )
                
                # 示例参数
                gr.Markdown("""
                **参数示例:**
                - calculator: `{"expression": "sqrt(16) + 2^3"}`
                - unit_converter: `{"value": 100, "from_unit": "km", "to_unit": "mile"}`
                - python_executor: `{"code": "import math\\nprint(math.pi)"}`
                - file_reader: `{"file_path": "./README.md"}`
                - wikipedia: `{"query": "人工智能", "language": "zh"}`
                """)
            
            # Tab 4: 使用说明
            with gr.TabItem("📖 说明"):
                gr.Markdown("""
                ## 使用指南
                
                ### 1. 配置API Key
                
                **通义千问（推荐）:**
                ```bash
                export DASHSCOPE_API_KEY="your-api-key"
                ```
                
                **OpenAI:**
                ```bash
                export OPENAI_API_KEY="your-api-key"
                ```
                
                **Ollama（本地）:**
                ```bash
                ollama serve
                ollama pull qwen2.5:7b
                ```
                
                ### 2. Agent类型说明
                
                | 类型 | 说明 | 适用场景 |
                |------|------|----------|
                | ReAct | 即时推理，边想边做 | 简单任务、即时问答 |
                | Plan & Execute | 先制定计划，再逐步执行 | 复杂任务、多步骤流程 |
                
                ### 3. 可用工具
                
                | 工具 | 功能 |
                |------|------|
                | calculator | 数学计算 |
                | unit_converter | 单位转换 |
                | python_executor | 执行Python代码 |
                | file_reader | 读取文件 |
                | file_writer | 写入文件 |
                | directory_tool | 目录操作 |
                | web_search | 网络搜索（模拟） |
                | wikipedia | Wikipedia查询 |
                
                ### 4. 示例任务
                
                - "计算 (15 + 27) * 3 - 50 / 2"
                - "把100公里转换成英里"
                - "用Python生成斐波那契数列前20项"
                - "读取当前目录下的文件列表"
                - "搜索一下什么是机器学习"
                - "查询Wikipedia上关于深度学习的介绍"
                """)
        
        gr.Markdown("""
        ---
        💡 **提示:** 首次运行需要配置LLM API Key
        """)
    
    return app


if __name__ == "__main__":
    print("=" * 50)
    print("AI Agent智能助手")
    print("=" * 50)
    
    print("\n📋 环境检查:")
    if os.getenv("DASHSCOPE_API_KEY"):
        print("  ✅ DASHSCOPE_API_KEY 已设置")
    else:
        print("  ⚠️  DASHSCOPE_API_KEY 未设置")
    
    if os.getenv("OPENAI_API_KEY"):
        print("  ✅ OPENAI_API_KEY 已设置")
    else:
        print("  ⚠️  OPENAI_API_KEY 未设置")
    
    print("\n🚀 启动Web界面...")
    print("   访问地址: http://localhost:7861")
    print("=" * 50)
    
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False
    )
