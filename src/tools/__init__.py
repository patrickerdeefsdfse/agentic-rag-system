"""
工具模块
"""
from src.tools.base import (
    BaseTool, 
    ToolResult, 
    ToolRegistry, 
    tool,
    default_registry,
    register_tool,
    get_tool
)

from src.tools.calculator import (
    CalculatorTool,
    UnitConverterTool,
    calculator_tool,
    unit_converter_tool
)

from src.tools.code_executor import (
    CodeExecutorTool,
    DataAnalysisTool,
    code_executor_tool,
    data_analysis_tool
)

from src.tools.file_tools import (
    FileReaderTool,
    FileWriterTool,
    DirectoryTool,
    file_reader_tool,
    file_writer_tool,
    directory_tool
)

from src.tools.web_tools import (
    WebSearchTool,
    WebFetchTool,
    WikipediaTool,
    web_search_tool,
    web_fetch_tool,
    wikipedia_tool
)


def get_all_tools():
    """获取所有工具实例"""
    return [
        calculator_tool,
        unit_converter_tool,
        code_executor_tool,
        data_analysis_tool,
        file_reader_tool,
        file_writer_tool,
        directory_tool,
        web_search_tool,
        web_fetch_tool,
        wikipedia_tool
    ]


def create_default_registry():
    """创建包含所有工具的注册器"""
    registry = ToolRegistry()
    for tool in get_all_tools():
        registry.register(tool)
    return registry


__all__ = [
    # 基类
    'BaseTool',
    'ToolResult',
    'ToolRegistry',
    'tool',
    'default_registry',
    'register_tool',
    'get_tool',
    
    # 工具类
    'CalculatorTool',
    'UnitConverterTool',
    'CodeExecutorTool',
    'DataAnalysisTool',
    'FileReaderTool',
    'FileWriterTool',
    'DirectoryTool',
    'WebSearchTool',
    'WebFetchTool',
    'WikipediaTool',
    
    # 工具实例
    'calculator_tool',
    'unit_converter_tool',
    'code_executor_tool',
    'data_analysis_tool',
    'file_reader_tool',
    'file_writer_tool',
    'directory_tool',
    'web_search_tool',
    'web_fetch_tool',
    'wikipedia_tool',
    
    # 辅助函数
    'get_all_tools',
    'create_default_registry',
]
