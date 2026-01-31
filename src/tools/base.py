"""
工具系统 - 工具基类和注册器
"""
import json
import inspect
from typing import Dict, Any, List, Callable, Optional, Type
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    output: str
    error: Optional[str] = None
    data: Optional[Any] = None


class BaseTool(ABC):
    """工具基类"""
    
    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """执行工具"""
        pass
    
    def get_schema(self) -> Dict[str, Any]:
        """获取工具的JSON Schema"""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters
        }
    
    def __repr__(self):
        return f"Tool({self.name})"


class ToolRegistry:
    """工具注册器"""
    
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool) -> None:
        """注册工具"""
        if not tool.name:
            raise ValueError("工具必须有名称")
        self._tools[tool.name] = tool
        print(f"  📦 已注册工具: {tool.name}")
    
    def unregister(self, name: str) -> None:
        """注销工具"""
        if name in self._tools:
            del self._tools[name]
    
    def get(self, name: str) -> Optional[BaseTool]:
        """获取工具"""
        return self._tools.get(name)
    
    def get_all(self) -> List[BaseTool]:
        """获取所有工具"""
        return list(self._tools.values())
    
    def get_schemas(self) -> List[Dict[str, Any]]:
        """获取所有工具的Schema"""
        return [tool.get_schema() for tool in self._tools.values()]
    
    def execute(self, name: str, **kwargs) -> ToolResult:
        """执行工具"""
        tool = self.get(name)
        if not tool:
            return ToolResult(
                success=False,
                output="",
                error=f"未找到工具: {name}"
            )
        
        try:
            return tool.execute(**kwargs)
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"工具执行错误: {str(e)}"
            )
    
    def __len__(self):
        return len(self._tools)
    
    def __contains__(self, name: str):
        return name in self._tools


def tool(
    name: str = None,
    description: str = None
):
    """
    工具装饰器 - 将函数转换为工具
    
    Usage:
        @tool(name="calculator", description="计算数学表达式")
        def calculate(expression: str) -> str:
            return str(eval(expression))
    """
    def decorator(func: Callable) -> BaseTool:
        tool_name = name or func.__name__
        tool_desc = description or func.__doc__ or ""
        
        # 从函数签名生成参数schema
        sig = inspect.signature(func)
        params = {
            "type": "object",
            "properties": {},
            "required": []
        }
        
        for param_name, param in sig.parameters.items():
            param_type = "string"  # 默认类型
            param_desc = ""
            
            # 从类型注解获取类型
            if param.annotation != inspect.Parameter.empty:
                if param.annotation == int:
                    param_type = "integer"
                elif param.annotation == float:
                    param_type = "number"
                elif param.annotation == bool:
                    param_type = "boolean"
                elif param.annotation == list:
                    param_type = "array"
                elif param.annotation == dict:
                    param_type = "object"
            
            params["properties"][param_name] = {
                "type": param_type,
                "description": param_desc
            }
            
            # 没有默认值的参数为必需参数
            if param.default == inspect.Parameter.empty:
                params["required"].append(param_name)
        
        # 创建工具类
        class FunctionTool(BaseTool):
            def __init__(self):
                self.name = tool_name
                self.description = tool_desc
                self.parameters = params
                self._func = func
            
            def execute(self, **kwargs) -> ToolResult:
                try:
                    result = self._func(**kwargs)
                    return ToolResult(
                        success=True,
                        output=str(result) if result is not None else "执行成功",
                        data=result
                    )
                except Exception as e:
                    return ToolResult(
                        success=False,
                        output="",
                        error=str(e)
                    )
        
        return FunctionTool()
    
    return decorator


# 全局工具注册器
default_registry = ToolRegistry()


def register_tool(tool: BaseTool, registry: ToolRegistry = None) -> None:
    """注册工具到全局注册器"""
    reg = registry or default_registry
    reg.register(tool)


def get_tool(name: str, registry: ToolRegistry = None) -> Optional[BaseTool]:
    """从全局注册器获取工具"""
    reg = registry or default_registry
    return reg.get(name)
