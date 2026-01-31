"""
代码执行工具 - 安全地执行Python代码
"""
import sys
import io
import traceback
import contextlib
from typing import Dict, Any, Optional
import signal

from src.tools.base import BaseTool, ToolResult
from config import Config


class TimeoutError(Exception):
    """代码执行超时"""
    pass


def timeout_handler(signum, frame):
    raise TimeoutError("代码执行超时")


class CodeExecutorTool(BaseTool):
    """Python代码执行工具"""
    
    name = "python_executor"
    description = """执行Python代码并返回结果。
用于数据分析、计算、字符串处理等任务。
支持的库：pandas, numpy, math, statistics, datetime, json, re
代码中使用print()输出结果。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "要执行的Python代码"
            }
        },
        "required": ["code"]
    }
    
    # 允许导入的模块
    ALLOWED_MODULES = {
        'math', 'statistics', 'datetime', 'json', 're', 'random',
        'collections', 'itertools', 'functools', 'operator',
        'string', 'textwrap', 'unicodedata',
        'decimal', 'fractions',
    }
    
    # 可选的数据分析模块
    OPTIONAL_MODULES = {'pandas', 'numpy', 'matplotlib', 'seaborn'}
    
    def __init__(self, timeout: int = None):
        self.timeout = timeout or Config.CODE_EXECUTION_TIMEOUT
        self._prepare_environment()
    
    def _prepare_environment(self):
        """准备执行环境"""
        self.globals = {'__builtins__': {}}
        
        # 添加安全的内置函数
        safe_builtins = [
            'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray',
            'bytes', 'callable', 'chr', 'complex', 'dict', 'dir',
            'divmod', 'enumerate', 'filter', 'float', 'format',
            'frozenset', 'getattr', 'hasattr', 'hash', 'hex', 'id',
            'int', 'isinstance', 'issubclass', 'iter', 'len', 'list',
            'map', 'max', 'min', 'next', 'oct', 'ord', 'pow', 'print',
            'range', 'repr', 'reversed', 'round', 'set', 'slice',
            'sorted', 'str', 'sum', 'tuple', 'type', 'zip',
            'True', 'False', 'None',
        ]
        
        import builtins
        for name in safe_builtins:
            if hasattr(builtins, name):
                self.globals['__builtins__'][name] = getattr(builtins, name)
        
        # 预导入常用模块
        for module_name in self.ALLOWED_MODULES:
            try:
                module = __import__(module_name)
                self.globals[module_name] = module
            except ImportError:
                pass
        
        # 尝试导入可选模块
        for module_name in self.OPTIONAL_MODULES:
            try:
                module = __import__(module_name)
                self.globals[module_name] = module
                if module_name == 'pandas':
                    self.globals['pd'] = module
                elif module_name == 'numpy':
                    self.globals['np'] = module
                elif module_name == 'matplotlib':
                    # 使用非交互式后端
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    self.globals['plt'] = plt
            except ImportError:
                pass
    
    def execute(self, code: str) -> ToolResult:
        """执行代码"""
        # 捕获输出
        stdout = io.StringIO()
        stderr = io.StringIO()
        
        # 创建局部变量空间
        local_vars = {}
        
        try:
            # 设置超时（仅在Unix系统有效）
            if hasattr(signal, 'SIGALRM'):
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(self.timeout)
            
            # 重定向输出
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                # 执行代码
                exec(code, self.globals, local_vars)
            
            # 取消超时
            if hasattr(signal, 'SIGALRM'):
                signal.alarm(0)
            
            # 获取输出
            output = stdout.getvalue()
            errors = stderr.getvalue()
            
            # 如果没有print输出，尝试获取最后一个表达式的值
            if not output and not errors:
                # 尝试eval最后一行
                lines = code.strip().split('\n')
                if lines:
                    last_line = lines[-1].strip()
                    if last_line and not last_line.startswith(('#', 'import', 'from', 'def', 'class', 'if', 'for', 'while', 'try', 'with')):
                        try:
                            result = eval(last_line, self.globals, local_vars)
                            if result is not None:
                                output = repr(result)
                        except:
                            pass
            
            if errors:
                return ToolResult(
                    success=True,
                    output=f"输出:\n{output}\n\n警告:\n{errors}" if output else f"警告:\n{errors}",
                    data={'stdout': output, 'stderr': errors, 'variables': self._safe_vars(local_vars)}
                )
            
            return ToolResult(
                success=True,
                output=output or "代码执行成功（无输出）",
                data={'stdout': output, 'variables': self._safe_vars(local_vars)}
            )
            
        except TimeoutError:
            return ToolResult(
                success=False,
                output="",
                error=f"代码执行超时（超过{self.timeout}秒）"
            )
        except SyntaxError as e:
            return ToolResult(
                success=False,
                output="",
                error=f"语法错误: {e.msg} (第{e.lineno}行)"
            )
        except Exception as e:
            # 获取详细的错误信息
            tb = traceback.format_exc()
            return ToolResult(
                success=False,
                output="",
                error=f"执行错误: {str(e)}\n\n{tb}"
            )
        finally:
            # 确保取消超时
            if hasattr(signal, 'SIGALRM'):
                signal.alarm(0)
            stdout.close()
            stderr.close()
    
    def _safe_vars(self, local_vars: Dict) -> Dict[str, str]:
        """安全地获取变量值的字符串表示"""
        safe = {}
        for k, v in local_vars.items():
            if not k.startswith('_'):
                try:
                    safe[k] = repr(v)[:500]  # 限制长度
                except:
                    safe[k] = f"<{type(v).__name__}>"
        return safe


class DataAnalysisTool(BaseTool):
    """数据分析工具 - 专门用于分析上传的数据文件"""
    
    name = "data_analyzer"
    description = """分析数据文件（CSV、Excel、JSON）。
可以执行：
- 数据概览（行列数、数据类型、缺失值）
- 统计分析（均值、中位数、标准差等）
- 数据筛选和查询
- 简单的数据可视化
文件路径会在上下文中提供。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "数据文件路径"
            },
            "operation": {
                "type": "string",
                "description": "操作类型：info（概览）、describe（统计）、head（前几行）、query（查询）、plot（绘图）",
                "enum": ["info", "describe", "head", "query", "plot"]
            },
            "params": {
                "type": "object",
                "description": "操作参数，如query的条件、plot的类型等"
            }
        },
        "required": ["file_path", "operation"]
    }
    
    def execute(
        self,
        file_path: str,
        operation: str,
        params: Dict = None
    ) -> ToolResult:
        """执行数据分析"""
        try:
            import pandas as pd
        except ImportError:
            return ToolResult(
                success=False,
                output="",
                error="需要安装pandas: pip install pandas"
            )
        
        params = params or {}
        
        try:
            # 加载数据
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path)
            elif file_path.endswith('.json'):
                df = pd.read_json(file_path)
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"不支持的文件格式: {file_path}"
                )
            
            # 执行操作
            if operation == 'info':
                return self._info(df)
            elif operation == 'describe':
                return self._describe(df)
            elif operation == 'head':
                n = params.get('n', 5)
                return self._head(df, n)
            elif operation == 'query':
                condition = params.get('condition', '')
                return self._query(df, condition)
            elif operation == 'plot':
                plot_type = params.get('type', 'bar')
                x = params.get('x')
                y = params.get('y')
                return self._plot(df, plot_type, x, y)
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"未知操作: {operation}"
                )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"数据分析错误: {str(e)}"
            )
    
    def _info(self, df) -> ToolResult:
        """数据概览"""
        info = []
        info.append(f"📊 数据概览")
        info.append(f"- 行数: {len(df)}")
        info.append(f"- 列数: {len(df.columns)}")
        info.append(f"- 列名: {list(df.columns)}")
        info.append(f"\n数据类型:")
        for col, dtype in df.dtypes.items():
            null_count = df[col].isnull().sum()
            info.append(f"  - {col}: {dtype} (缺失: {null_count})")
        
        return ToolResult(
            success=True,
            output="\n".join(info),
            data={'shape': df.shape, 'columns': list(df.columns)}
        )
    
    def _describe(self, df) -> ToolResult:
        """统计描述"""
        desc = df.describe(include='all').to_string()
        return ToolResult(
            success=True,
            output=f"📊 统计描述:\n{desc}",
            data=df.describe(include='all').to_dict()
        )
    
    def _head(self, df, n: int = 5) -> ToolResult:
        """前几行"""
        head = df.head(n).to_string()
        return ToolResult(
            success=True,
            output=f"📊 前{n}行数据:\n{head}",
            data=df.head(n).to_dict()
        )
    
    def _query(self, df, condition: str) -> ToolResult:
        """查询数据"""
        if not condition:
            return ToolResult(
                success=False,
                output="",
                error="请提供查询条件"
            )
        
        result = df.query(condition)
        return ToolResult(
            success=True,
            output=f"📊 查询结果 ({len(result)}行):\n{result.to_string()}",
            data=result.to_dict()
        )
    
    def _plot(self, df, plot_type: str, x: str = None, y: str = None) -> ToolResult:
        """绘图"""
        try:
            import matplotlib.pyplot as plt
            import io
            import base64
            
            plt.figure(figsize=(10, 6))
            
            if plot_type == 'bar':
                if x and y:
                    df.plot(kind='bar', x=x, y=y)
                else:
                    df.plot(kind='bar')
            elif plot_type == 'line':
                if x and y:
                    df.plot(kind='line', x=x, y=y)
                else:
                    df.plot(kind='line')
            elif plot_type == 'hist':
                df.hist()
            elif plot_type == 'scatter':
                if x and y:
                    df.plot(kind='scatter', x=x, y=y)
                else:
                    return ToolResult(
                        success=False,
                        output="",
                        error="散点图需要指定x和y参数"
                    )
            
            plt.tight_layout()
            
            # 保存为图片
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode()
            plt.close()
            
            return ToolResult(
                success=True,
                output=f"📊 已生成{plot_type}图表",
                data={'image_base64': img_base64}
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"绑图错误: {str(e)}"
            )


# 导出工具实例
code_executor_tool = CodeExecutorTool()
data_analysis_tool = DataAnalysisTool()
