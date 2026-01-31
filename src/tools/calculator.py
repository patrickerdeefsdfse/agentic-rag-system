"""
计算器工具 - 支持数学计算和表达式求值
"""
import math
import statistics
from typing import Union, List
from src.tools.base import BaseTool, ToolResult


class CalculatorTool(BaseTool):
    """数学计算器工具"""
    
    name = "calculator"
    description = "执行数学计算。支持基本运算（加减乘除）、幂运算、三角函数、对数等。输入数学表达式，返回计算结果。"
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，如 '2 + 3 * 4'、'sqrt(16)'、'sin(pi/2)'"
            }
        },
        "required": ["expression"]
    }
    
    # 安全的数学函数
    SAFE_FUNCTIONS = {
        # 基本数学函数
        'abs': abs,
        'round': round,
        'min': min,
        'max': max,
        'sum': sum,
        'pow': pow,
        
        # math模块函数
        'sqrt': math.sqrt,
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'asin': math.asin,
        'acos': math.acos,
        'atan': math.atan,
        'sinh': math.sinh,
        'cosh': math.cosh,
        'tanh': math.tanh,
        'exp': math.exp,
        'log': math.log,
        'log10': math.log10,
        'log2': math.log2,
        'floor': math.floor,
        'ceil': math.ceil,
        'factorial': math.factorial,
        'gcd': math.gcd,
        'degrees': math.degrees,
        'radians': math.radians,
        
        # 常量
        'pi': math.pi,
        'e': math.e,
        'inf': math.inf,
        
        # 统计函数
        'mean': statistics.mean,
        'median': statistics.median,
        'stdev': statistics.stdev,
        'variance': statistics.variance,
    }
    
    def execute(self, expression: str) -> ToolResult:
        """执行计算"""
        try:
            # 清理表达式
            expression = expression.strip()
            
            # 替换常见的数学符号
            expression = expression.replace('^', '**')
            expression = expression.replace('×', '*')
            expression = expression.replace('÷', '/')
            expression = expression.replace('π', 'pi')
            
            # 安全求值
            result = self._safe_eval(expression)
            
            # 格式化结果
            if isinstance(result, float):
                if result.is_integer():
                    result = int(result)
                else:
                    result = round(result, 10)
            
            return ToolResult(
                success=True,
                output=f"{expression} = {result}",
                data=result
            )
            
        except ZeroDivisionError:
            return ToolResult(
                success=False,
                output="",
                error="除零错误"
            )
        except ValueError as e:
            return ToolResult(
                success=False,
                output="",
                error=f"数学错误: {str(e)}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"计算错误: {str(e)}"
            )
    
    def _safe_eval(self, expression: str) -> Union[int, float]:
        """安全地求值表达式"""
        # 编译表达式
        code = compile(expression, '<string>', 'eval')
        
        # 检查是否使用了不安全的名称
        for name in code.co_names:
            if name not in self.SAFE_FUNCTIONS:
                raise ValueError(f"不支持的函数或变量: {name}")
        
        # 在受限环境中执行
        return eval(code, {"__builtins__": {}}, self.SAFE_FUNCTIONS)


class UnitConverterTool(BaseTool):
    """单位转换工具"""
    
    name = "unit_converter"
    description = "进行单位转换。支持长度、重量、温度、面积、体积等常见单位的转换。"
    parameters = {
        "type": "object",
        "properties": {
            "value": {
                "type": "number",
                "description": "要转换的数值"
            },
            "from_unit": {
                "type": "string",
                "description": "源单位，如 'km'、'kg'、'celsius'"
            },
            "to_unit": {
                "type": "string",
                "description": "目标单位，如 'm'、'g'、'fahrenheit'"
            }
        },
        "required": ["value", "from_unit", "to_unit"]
    }
    
    # 转换系数（转换到基本单位）
    CONVERSIONS = {
        # 长度 -> 米
        'km': ('length', 1000),
        'm': ('length', 1),
        'cm': ('length', 0.01),
        'mm': ('length', 0.001),
        'mile': ('length', 1609.344),
        'yard': ('length', 0.9144),
        'foot': ('length', 0.3048),
        'ft': ('length', 0.3048),
        'inch': ('length', 0.0254),
        'in': ('length', 0.0254),
        
        # 重量 -> 克
        'kg': ('weight', 1000),
        'g': ('weight', 1),
        'mg': ('weight', 0.001),
        'ton': ('weight', 1000000),
        'pound': ('weight', 453.592),
        'lb': ('weight', 453.592),
        'ounce': ('weight', 28.3495),
        'oz': ('weight', 28.3495),
        
        # 温度（特殊处理）
        'celsius': ('temperature', None),
        'c': ('temperature', None),
        'fahrenheit': ('temperature', None),
        'f': ('temperature', None),
        'kelvin': ('temperature', None),
        'k': ('temperature', None),
        
        # 面积 -> 平方米
        'km2': ('area', 1000000),
        'm2': ('area', 1),
        'cm2': ('area', 0.0001),
        'hectare': ('area', 10000),
        'acre': ('area', 4046.86),
        
        # 体积 -> 升
        'l': ('volume', 1),
        'ml': ('volume', 0.001),
        'm3': ('volume', 1000),
        'gallon': ('volume', 3.78541),
        'quart': ('volume', 0.946353),
        'pint': ('volume', 0.473176),
    }
    
    def execute(self, value: float, from_unit: str, to_unit: str) -> ToolResult:
        """执行单位转换"""
        try:
            from_unit = from_unit.lower().strip()
            to_unit = to_unit.lower().strip()
            
            if from_unit not in self.CONVERSIONS:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"不支持的源单位: {from_unit}"
                )
            
            if to_unit not in self.CONVERSIONS:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"不支持的目标单位: {to_unit}"
                )
            
            from_type, from_factor = self.CONVERSIONS[from_unit]
            to_type, to_factor = self.CONVERSIONS[to_unit]
            
            if from_type != to_type:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"无法在 {from_type} 和 {to_type} 之间转换"
                )
            
            # 温度特殊处理
            if from_type == 'temperature':
                result = self._convert_temperature(value, from_unit, to_unit)
            else:
                # 先转换到基本单位，再转换到目标单位
                base_value = value * from_factor
                result = base_value / to_factor
            
            result = round(result, 6)
            
            return ToolResult(
                success=True,
                output=f"{value} {from_unit} = {result} {to_unit}",
                data=result
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"转换错误: {str(e)}"
            )
    
    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> float:
        """温度转换"""
        # 标准化单位名称
        from_unit = from_unit[0] if from_unit in ['celsius', 'fahrenheit', 'kelvin'] else from_unit
        to_unit = to_unit[0] if to_unit in ['celsius', 'fahrenheit', 'kelvin'] else to_unit
        
        # 先转换到摄氏度
        if from_unit == 'c':
            celsius = value
        elif from_unit == 'f':
            celsius = (value - 32) * 5 / 9
        elif from_unit == 'k':
            celsius = value - 273.15
        else:
            raise ValueError(f"未知温度单位: {from_unit}")
        
        # 从摄氏度转换到目标单位
        if to_unit == 'c':
            return celsius
        elif to_unit == 'f':
            return celsius * 9 / 5 + 32
        elif to_unit == 'k':
            return celsius + 273.15
        else:
            raise ValueError(f"未知温度单位: {to_unit}")


# 导出工具实例
calculator_tool = CalculatorTool()
unit_converter_tool = UnitConverterTool()
