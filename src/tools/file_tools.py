"""
文件操作工具 - 读取、写入、分析文件
"""
import os
import json
import csv
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from src.tools.base import BaseTool, ToolResult
from config import Config


class FileReaderTool(BaseTool):
    """文件读取工具"""
    
    name = "file_reader"
    description = """读取文件内容。支持的文件类型：
- 文本文件：.txt, .md, .py, .js, .html, .css, .json, .xml, .yaml
- 数据文件：.csv（返回前几行预览）
用于查看文件内容、分析代码等。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "文件路径"
            },
            "max_lines": {
                "type": "integer",
                "description": "最大读取行数，默认100"
            }
        },
        "required": ["file_path"]
    }
    
    # 支持的文本文件类型
    TEXT_EXTENSIONS = {
        '.txt', '.md', '.py', '.js', '.ts', '.html', '.css', 
        '.json', '.xml', '.yaml', '.yml', '.ini', '.cfg',
        '.sh', '.bash', '.sql', '.r', '.java', '.cpp', '.c', '.h'
    }
    
    def execute(self, file_path: str, max_lines: int = 100) -> ToolResult:
        """读取文件"""
        try:
            path = Path(file_path)
            
            if not path.exists():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"文件不存在: {file_path}"
                )
            
            if not path.is_file():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"不是文件: {file_path}"
                )
            
            # 检查文件大小
            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb > Config.MAX_FILE_SIZE_MB:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"文件太大: {size_mb:.2f}MB（最大{Config.MAX_FILE_SIZE_MB}MB）"
                )
            
            ext = path.suffix.lower()
            
            # CSV文件特殊处理
            if ext == '.csv':
                return self._read_csv(path, max_lines)
            
            # 文本文件
            if ext in self.TEXT_EXTENSIONS or ext == '':
                return self._read_text(path, max_lines)
            
            # JSON文件
            if ext == '.json':
                return self._read_json(path)
            
            return ToolResult(
                success=False,
                output="",
                error=f"不支持的文件类型: {ext}"
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"读取文件错误: {str(e)}"
            )
    
    def _read_text(self, path: Path, max_lines: int) -> ToolResult:
        """读取文本文件"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1']
        
        for encoding in encodings:
            try:
                with open(path, 'r', encoding=encoding) as f:
                    lines = []
                    for i, line in enumerate(f):
                        if i >= max_lines:
                            lines.append(f"\n... (截断，共读取{max_lines}行)")
                            break
                        lines.append(line.rstrip())
                
                content = '\n'.join(lines)
                return ToolResult(
                    success=True,
                    output=f"📄 文件: {path.name}\n\n{content}",
                    data={'content': content, 'encoding': encoding}
                )
            except UnicodeDecodeError:
                continue
        
        return ToolResult(
            success=False,
            output="",
            error="无法解码文件"
        )
    
    def _read_csv(self, path: Path, max_lines: int) -> ToolResult:
        """读取CSV文件"""
        try:
            import pandas as pd
            df = pd.read_csv(path, nrows=max_lines)
            
            info = [
                f"📄 CSV文件: {path.name}",
                f"总行数: 约{len(df)}+行（预览前{max_lines}行）",
                f"列数: {len(df.columns)}",
                f"列名: {list(df.columns)}",
                "",
                "数据预览:",
                df.to_string()
            ]
            
            return ToolResult(
                success=True,
                output='\n'.join(info),
                data={'columns': list(df.columns), 'preview': df.to_dict()}
            )
        except ImportError:
            # 没有pandas，使用csv模块
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                rows = []
                for i, row in enumerate(reader):
                    if i >= max_lines:
                        break
                    rows.append(row)
            
            return ToolResult(
                success=True,
                output=f"📄 CSV文件: {path.name}\n\n" + '\n'.join([','.join(row) for row in rows]),
                data={'rows': rows}
            )
    
    def _read_json(self, path: Path) -> ToolResult:
        """读取JSON文件"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        formatted = json.dumps(data, ensure_ascii=False, indent=2)
        
        # 如果太长，截断
        if len(formatted) > 5000:
            formatted = formatted[:5000] + "\n... (内容过长，已截断)"
        
        return ToolResult(
            success=True,
            output=f"📄 JSON文件: {path.name}\n\n{formatted}",
            data=data
        )


class FileWriterTool(BaseTool):
    """文件写入工具"""
    
    name = "file_writer"
    description = """写入内容到文件。可以创建新文件或覆盖已有文件。
支持的文件类型：.txt, .md, .json, .csv, .py等文本文件。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "文件路径"
            },
            "content": {
                "type": "string",
                "description": "要写入的内容"
            },
            "mode": {
                "type": "string",
                "description": "写入模式：write（覆盖）或append（追加）",
                "enum": ["write", "append"]
            }
        },
        "required": ["file_path", "content"]
    }
    
    def execute(
        self,
        file_path: str,
        content: str,
        mode: str = "write"
    ) -> ToolResult:
        """写入文件"""
        try:
            path = Path(file_path)
            
            # 确保目录存在
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # 选择写入模式
            write_mode = 'w' if mode == 'write' else 'a'
            
            with open(path, write_mode, encoding='utf-8') as f:
                f.write(content)
            
            action = "已覆盖" if mode == "write" else "已追加到"
            return ToolResult(
                success=True,
                output=f"✅ {action}文件: {file_path}\n写入了 {len(content)} 个字符",
                data={'path': str(path.absolute()), 'size': len(content)}
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"写入文件错误: {str(e)}"
            )


class DirectoryTool(BaseTool):
    """目录操作工具"""
    
    name = "directory_tool"
    description = """列出目录内容或获取目录信息。
可以查看文件列表、文件大小、修改时间等。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "directory_path": {
                "type": "string",
                "description": "目录路径"
            },
            "recursive": {
                "type": "boolean",
                "description": "是否递归列出子目录，默认False"
            },
            "pattern": {
                "type": "string",
                "description": "文件匹配模式，如 '*.py'"
            }
        },
        "required": ["directory_path"]
    }
    
    def execute(
        self,
        directory_path: str,
        recursive: bool = False,
        pattern: str = None
    ) -> ToolResult:
        """列出目录内容"""
        try:
            path = Path(directory_path)
            
            if not path.exists():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"目录不存在: {directory_path}"
                )
            
            if not path.is_dir():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"不是目录: {directory_path}"
                )
            
            # 获取文件列表
            if recursive:
                if pattern:
                    files = list(path.rglob(pattern))
                else:
                    files = list(path.rglob('*'))
            else:
                if pattern:
                    files = list(path.glob(pattern))
                else:
                    files = list(path.iterdir())
            
            # 整理文件信息
            file_info = []
            total_size = 0
            
            for f in sorted(files):
                if f.is_file():
                    size = f.stat().st_size
                    total_size += size
                    mtime = datetime.fromtimestamp(f.stat().st_mtime)
                    
                    file_info.append({
                        'name': str(f.relative_to(path)),
                        'type': 'file',
                        'size': size,
                        'size_str': self._format_size(size),
                        'modified': mtime.strftime('%Y-%m-%d %H:%M:%S')
                    })
                else:
                    file_info.append({
                        'name': str(f.relative_to(path)),
                        'type': 'directory',
                        'size': 0,
                        'size_str': '-',
                        'modified': '-'
                    })
            
            # 格式化输出
            output_lines = [f"📁 目录: {directory_path}", ""]
            
            for info in file_info[:50]:  # 限制显示数量
                icon = "📄" if info['type'] == 'file' else "📁"
                output_lines.append(
                    f"{icon} {info['name']:40} {info['size_str']:>10} {info['modified']}"
                )
            
            if len(file_info) > 50:
                output_lines.append(f"\n... 还有 {len(file_info) - 50} 个项目")
            
            output_lines.append(f"\n总计: {len(file_info)} 个项目, {self._format_size(total_size)}")
            
            return ToolResult(
                success=True,
                output='\n'.join(output_lines),
                data={'files': file_info, 'total_size': total_size}
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"目录操作错误: {str(e)}"
            )
    
    def _format_size(self, size: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f}{unit}"
            size /= 1024
        return f"{size:.1f}TB"


# 导出工具实例
file_reader_tool = FileReaderTool()
file_writer_tool = FileWriterTool()
directory_tool = DirectoryTool()
