"""
网络搜索工具 - 搜索网络信息
"""
import json
import urllib.parse
from typing import List, Dict, Optional
from datetime import datetime

from src.tools.base import BaseTool, ToolResult


class WebSearchTool(BaseTool):
    """网络搜索工具（模拟）"""
    
    name = "web_search"
    description = """搜索网络获取信息。用于查找最新信息、新闻、知识等。
返回搜索结果列表，包含标题、摘要和链接。
注意：这是一个模拟工具，实际使用需要接入真实的搜索API。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词"
            },
            "num_results": {
                "type": "integer",
                "description": "返回结果数量，默认5"
            }
        },
        "required": ["query"]
    }
    
    def execute(self, query: str, num_results: int = 5) -> ToolResult:
        """执行搜索（模拟）"""
        # 这是一个模拟实现
        # 实际使用时可以接入：
        # - Bing Search API
        # - Google Custom Search API
        # - SerpAPI
        # - DuckDuckGo API
        
        # 模拟搜索结果
        mock_results = [
            {
                "title": f"关于「{query}」的搜索结果 1",
                "snippet": f"这是关于{query}的相关信息摘要。包含了主要的概念介绍和基本用法说明...",
                "url": f"https://example.com/article1?q={urllib.parse.quote(query)}",
                "date": datetime.now().strftime("%Y-%m-%d")
            },
            {
                "title": f"{query} - 详细教程和指南",
                "snippet": f"完整的{query}教程，从入门到精通，包含实例代码和最佳实践...",
                "url": f"https://example.com/tutorial?q={urllib.parse.quote(query)}",
                "date": datetime.now().strftime("%Y-%m-%d")
            },
            {
                "title": f"{query}最新动态和新闻",
                "snippet": f"最新的{query}相关新闻和行业动态，了解最前沿的发展趋势...",
                "url": f"https://example.com/news?q={urllib.parse.quote(query)}",
                "date": datetime.now().strftime("%Y-%m-%d")
            },
        ]
        
        # 格式化输出
        output_lines = [f"🔍 搜索: {query}", ""]
        
        for i, result in enumerate(mock_results[:num_results], 1):
            output_lines.append(f"[{i}] {result['title']}")
            output_lines.append(f"    {result['snippet'][:100]}...")
            output_lines.append(f"    🔗 {result['url']}")
            output_lines.append("")
        
        output_lines.append("⚠️ 注意：这是模拟搜索结果。实际部署时请接入真实的搜索API。")
        
        return ToolResult(
            success=True,
            output='\n'.join(output_lines),
            data={'results': mock_results[:num_results], 'query': query}
        )


class WebFetchTool(BaseTool):
    """网页内容获取工具"""
    
    name = "web_fetch"
    description = """获取网页内容。输入URL，返回网页的主要文本内容。
用于读取文章、文档等网页内容。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "要获取的网页URL"
            }
        },
        "required": ["url"]
    }
    
    def execute(self, url: str) -> ToolResult:
        """获取网页内容"""
        try:
            import requests
            from urllib.parse import urlparse
        except ImportError:
            return ToolResult(
                success=False,
                output="",
                error="需要安装requests: pip install requests"
            )
        
        # 验证URL
        try:
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return ToolResult(
                    success=False,
                    output="",
                    error="无效的URL"
                )
        except:
            return ToolResult(
                success=False,
                output="",
                error="无效的URL格式"
            )
        
        try:
            # 设置请求头
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            # 发送请求
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # 尝试提取主要文本
            content = response.text
            
            # 简单的HTML清理
            try:
                from html.parser import HTMLParser
                
                class TextExtractor(HTMLParser):
                    def __init__(self):
                        super().__init__()
                        self.text = []
                        self.skip_tags = {'script', 'style', 'nav', 'footer', 'header'}
                        self.current_tag = None
                    
                    def handle_starttag(self, tag, attrs):
                        self.current_tag = tag
                    
                    def handle_endtag(self, tag):
                        self.current_tag = None
                    
                    def handle_data(self, data):
                        if self.current_tag not in self.skip_tags:
                            text = data.strip()
                            if text:
                                self.text.append(text)
                
                extractor = TextExtractor()
                extractor.feed(content)
                text_content = '\n'.join(extractor.text)
                
            except:
                # 如果HTML解析失败，返回原始内容
                text_content = content
            
            # 截断过长的内容
            if len(text_content) > 5000:
                text_content = text_content[:5000] + "\n\n... (内容过长，已截断)"
            
            return ToolResult(
                success=True,
                output=f"🌐 网页: {url}\n\n{text_content}",
                data={'url': url, 'content': text_content}
            )
            
        except requests.exceptions.Timeout:
            return ToolResult(
                success=False,
                output="",
                error="请求超时"
            )
        except requests.exceptions.RequestException as e:
            return ToolResult(
                success=False,
                output="",
                error=f"网络请求错误: {str(e)}"
            )


class WikipediaTool(BaseTool):
    """Wikipedia搜索工具"""
    
    name = "wikipedia"
    description = """搜索Wikipedia获取知识。用于查询百科知识、概念解释、人物介绍等。
返回Wikipedia页面的摘要内容。"""
    
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索词"
            },
            "language": {
                "type": "string",
                "description": "语言代码，如'zh'(中文)、'en'(英文)，默认'zh'",
                "enum": ["zh", "en"]
            }
        },
        "required": ["query"]
    }
    
    def execute(self, query: str, language: str = "zh") -> ToolResult:
        """搜索Wikipedia"""
        try:
            import requests
        except ImportError:
            return ToolResult(
                success=False,
                output="",
                error="需要安装requests: pip install requests"
            )
        
        try:
            # Wikipedia API
            api_url = f"https://{language}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(query)}"
            
            response = requests.get(api_url, timeout=10)
            
            if response.status_code == 404:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"未找到关于「{query}」的Wikipedia页面"
                )
            
            response.raise_for_status()
            data = response.json()
            
            # 提取信息
            title = data.get('title', query)
            extract = data.get('extract', '无内容')
            page_url = data.get('content_urls', {}).get('desktop', {}).get('page', '')
            
            output = f"""📚 Wikipedia: {title}

{extract}

🔗 {page_url}"""
            
            return ToolResult(
                success=True,
                output=output,
                data={'title': title, 'extract': extract, 'url': page_url}
            )
            
        except requests.exceptions.RequestException as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Wikipedia请求错误: {str(e)}"
            )


# 导出工具实例
web_search_tool = WebSearchTool()
web_fetch_tool = WebFetchTool()
wikipedia_tool = WikipediaTool()
