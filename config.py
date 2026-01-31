"""
AI Agent智能助手 - 配置文件
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """系统配置类"""
    
    # ==================== LLM配置 ====================
    # 方式1：通义千问API（推荐，有免费额度）
    DASHSCOPE_API_KEY: Optional[str] = os.getenv("DASHSCOPE_API_KEY")
    DASHSCOPE_MODEL: str = "qwen-plus"
    
    # 方式2：OpenAI兼容API（如DeepSeek、智谱等）
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_BASE_URL: Optional[str] = os.getenv("OPENAI_BASE_URL")
    OPENAI_MODEL: str = "gpt-4o-mini"
    
    # 方式3：本地Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    
    # 当前使用的LLM后端: "dashscope", "openai", "ollama"
    LLM_BACKEND: str = "dashscope"
    
    # ==================== Agent配置 ====================
    MAX_ITERATIONS: int = 10          # 最大迭代次数
    MAX_EXECUTION_TIME: int = 120     # 最大执行时间（秒）
    VERBOSE: bool = True              # 是否输出详细日志
    
    # ==================== 工具配置 ====================
    ENABLE_WEB_SEARCH: bool = True    # 启用网络搜索
    ENABLE_CALCULATOR: bool = True    # 启用计算器
    ENABLE_CODE_EXECUTOR: bool = True # 启用代码执行
    ENABLE_FILE_TOOLS: bool = True    # 启用文件操作
    
    # 代码执行安全配置
    CODE_EXECUTION_TIMEOUT: int = 30  # 代码执行超时（秒）
    ALLOWED_MODULES: list = None      # 允许导入的模块
    
    # ==================== 数据分析配置 ====================
    MAX_FILE_SIZE_MB: int = 50        # 最大文件大小
    SUPPORTED_FILE_TYPES: list = None # 支持的文件类型
    
    def __post_init__(self):
        if self.ALLOWED_MODULES is None:
            self.ALLOWED_MODULES = [
                'math', 'statistics', 'datetime', 'json', 're',
                'pandas', 'numpy', 'matplotlib', 'seaborn'
            ]
        
        if self.SUPPORTED_FILE_TYPES is None:
            self.SUPPORTED_FILE_TYPES = [
                '.csv', '.xlsx', '.xls', '.json', '.txt', '.md'
            ]


# 创建默认配置实例
config = Config()
