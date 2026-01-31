"""
LLM模块 - 支持多种大模型后端
支持Function Calling的LLM封装
"""
import json
from typing import List, Optional, Dict, Any, Callable, Generator
from dataclasses import dataclass
from abc import ABC, abstractmethod

from config import Config


@dataclass
class ToolCall:
    """工具调用"""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Message:
    """消息"""
    role: str  # system, user, assistant, tool
    content: str
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


@dataclass 
class LLMResponse:
    """LLM响应"""
    content: str
    tool_calls: Optional[List[ToolCall]] = None
    finish_reason: str = "stop"


class BaseLLM(ABC):
    """LLM基类"""
    
    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> LLMResponse:
        """聊天"""
        pass
    
    @abstractmethod
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        """流式聊天"""
        pass


class DashScopeLLM(BaseLLM):
    """通义千问API - 支持Function Calling"""
    
    def __init__(self, api_key: str = None, model: str = None):
        try:
            import dashscope
            from dashscope import Generation
            self.dashscope = dashscope
            self.Generation = Generation
        except ImportError:
            raise ImportError("请安装dashscope: pip install dashscope")
        
        self.api_key = api_key or Config.DASHSCOPE_API_KEY
        if not self.api_key:
            raise ValueError("请设置DASHSCOPE_API_KEY")
        
        self.dashscope.api_key = self.api_key
        self.model = model or Config.DASHSCOPE_MODEL
        print(f"✅ 通义千问LLM初始化完成，模型: {self.model}")
    
    def _convert_messages(self, messages: List[Message]) -> List[Dict]:
        """转换消息格式"""
        result = []
        for msg in messages:
            m = {'role': msg.role, 'content': msg.content or ''}
            
            if msg.tool_calls:
                m['tool_calls'] = [
                    {
                        'id': tc.id,
                        'type': 'function',
                        'function': {
                            'name': tc.name,
                            'arguments': json.dumps(tc.arguments, ensure_ascii=False)
                        }
                    }
                    for tc in msg.tool_calls
                ]
            
            if msg.tool_call_id:
                m['tool_call_id'] = msg.tool_call_id
                m['role'] = 'tool'
                m['name'] = msg.name
            
            result.append(m)
        return result
    
    def _convert_tools(self, tools: List[Dict]) -> List[Dict]:
        """转换工具格式"""
        return [
            {
                'type': 'function',
                'function': tool
            }
            for tool in tools
        ]
    
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> LLMResponse:
        """聊天"""
        converted_messages = self._convert_messages(messages)
        
        kwargs = {
            'model': self.model,
            'messages': converted_messages,
            'temperature': temperature,
            'result_format': 'message'
        }
        
        if tools:
            kwargs['tools'] = self._convert_tools(tools)
        
        response = self.Generation.call(**kwargs)
        
        if response.status_code != 200:
            raise Exception(f"API调用失败: {response.code} - {response.message}")
        
        choice = response.output.choices[0]
        message = choice.message
        
        # 解析tool_calls
        tool_calls = None
        if hasattr(message, 'tool_calls') and message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.get('id', ''),
                    name=tc['function']['name'],
                    arguments=json.loads(tc['function']['arguments'])
                ))
        
        return LLMResponse(
            content=message.content or '',
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason
        )
    
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        """流式聊天（不支持tools时使用）"""
        converted_messages = self._convert_messages(messages)
        
        responses = self.Generation.call(
            model=self.model,
            messages=converted_messages,
            temperature=temperature,
            result_format='message',
            stream=True,
            incremental_output=True
        )
        
        for response in responses:
            if response.status_code == 200:
                content = response.output.choices[0].message.content
                if content:
                    yield content


class OpenAICompatibleLLM(BaseLLM):
    """OpenAI兼容API - 支持Function Calling"""
    
    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model: str = None
    ):
        try:
            from openai import OpenAI
            self.OpenAI = OpenAI
        except ImportError:
            raise ImportError("请安装openai: pip install openai")
        
        self.api_key = api_key or Config.OPENAI_API_KEY
        self.base_url = base_url or Config.OPENAI_BASE_URL
        self.model = model or Config.OPENAI_MODEL
        
        if not self.api_key:
            raise ValueError("请设置OPENAI_API_KEY")
        
        client_kwargs = {'api_key': self.api_key}
        if self.base_url:
            client_kwargs['base_url'] = self.base_url
        
        self.client = self.OpenAI(**client_kwargs)
        print(f"✅ OpenAI兼容LLM初始化完成，模型: {self.model}")
    
    def _convert_messages(self, messages: List[Message]) -> List[Dict]:
        """转换消息格式"""
        result = []
        for msg in messages:
            m = {'role': msg.role, 'content': msg.content or ''}
            
            if msg.tool_calls:
                m['tool_calls'] = [
                    {
                        'id': tc.id,
                        'type': 'function',
                        'function': {
                            'name': tc.name,
                            'arguments': json.dumps(tc.arguments, ensure_ascii=False)
                        }
                    }
                    for tc in msg.tool_calls
                ]
            
            if msg.tool_call_id:
                m['tool_call_id'] = msg.tool_call_id
                m['role'] = 'tool'
                m['name'] = msg.name
            
            result.append(m)
        return result
    
    def _convert_tools(self, tools: List[Dict]) -> List[Dict]:
        """转换工具格式"""
        return [
            {
                'type': 'function',
                'function': tool
            }
            for tool in tools
        ]
    
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> LLMResponse:
        """聊天"""
        converted_messages = self._convert_messages(messages)
        
        kwargs = {
            'model': self.model,
            'messages': converted_messages,
            'temperature': temperature
        }
        
        if tools:
            kwargs['tools'] = self._convert_tools(tools)
        
        response = self.client.chat.completions.create(**kwargs)
        
        choice = response.choices[0]
        message = choice.message
        
        # 解析tool_calls
        tool_calls = None
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments)
                ))
        
        return LLMResponse(
            content=message.content or '',
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason
        )
    
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        """流式聊天"""
        converted_messages = self._convert_messages(messages)
        
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=converted_messages,
            temperature=temperature,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class OllamaLLM(BaseLLM):
    """Ollama本地部署"""
    
    def __init__(self, base_url: str = None, model: str = None):
        import requests
        self.requests = requests
        
        self.base_url = base_url or Config.OLLAMA_BASE_URL
        self.model = model or Config.OLLAMA_MODEL
        
        # 检查连接
        try:
            response = self.requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                raise ConnectionError("Ollama服务不可用")
        except Exception as e:
            raise ConnectionError(f"无法连接到Ollama: {e}")
        
        print(f"✅ Ollama LLM初始化完成，模型: {self.model}")
    
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> LLMResponse:
        """聊天（Ollama的tools支持有限）"""
        # 转换消息
        converted_messages = [
            {'role': msg.role, 'content': msg.content}
            for msg in messages
        ]
        
        # 如果有tools，添加到system prompt中
        if tools:
            tools_desc = self._format_tools_for_prompt(tools)
            if converted_messages and converted_messages[0]['role'] == 'system':
                converted_messages[0]['content'] += f"\n\n{tools_desc}"
            else:
                converted_messages.insert(0, {
                    'role': 'system',
                    'content': tools_desc
                })
        
        response = self.requests.post(
            f"{self.base_url}/api/chat",
            json={
                'model': self.model,
                'messages': converted_messages,
                'stream': False,
                'options': {'temperature': temperature}
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"Ollama API调用失败: {response.text}")
        
        content = response.json()['message']['content']
        
        # 尝试解析工具调用
        tool_calls = self._parse_tool_calls(content) if tools else None
        
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason='stop'
        )
    
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        """流式聊天"""
        converted_messages = [
            {'role': msg.role, 'content': msg.content}
            for msg in messages
        ]
        
        response = self.requests.post(
            f"{self.base_url}/api/chat",
            json={
                'model': self.model,
                'messages': converted_messages,
                'stream': True,
                'options': {'temperature': temperature}
            },
            stream=True
        )
        
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if 'message' in data and 'content' in data['message']:
                    yield data['message']['content']
    
    def _format_tools_for_prompt(self, tools: List[Dict]) -> str:
        """将工具格式化为提示词"""
        lines = ["你可以使用以下工具。当需要使用工具时，请严格按照JSON格式输出：",
                 '{"tool": "工具名", "arguments": {参数}}', "", "可用工具："]
        
        for tool in tools:
            lines.append(f"\n### {tool['name']}")
            lines.append(f"描述: {tool['description']}")
            if 'parameters' in tool:
                lines.append(f"参数: {json.dumps(tool['parameters'], ensure_ascii=False, indent=2)}")
        
        return "\n".join(lines)
    
    def _parse_tool_calls(self, content: str) -> Optional[List[ToolCall]]:
        """从输出中解析工具调用"""
        import re
        
        # 尝试匹配JSON格式的工具调用
        pattern = r'\{[^{}]*"tool"[^{}]*\}'
        matches = re.findall(pattern, content, re.DOTALL)
        
        tool_calls = []
        for i, match in enumerate(matches):
            try:
                data = json.loads(match)
                if 'tool' in data:
                    tool_calls.append(ToolCall(
                        id=f"call_{i}",
                        name=data['tool'],
                        arguments=data.get('arguments', {})
                    ))
            except json.JSONDecodeError:
                continue
        
        return tool_calls if tool_calls else None


def create_llm(backend: str = None) -> BaseLLM:
    """创建LLM实例"""
    backend = backend or Config.LLM_BACKEND
    
    if backend == 'dashscope':
        return DashScopeLLM()
    elif backend == 'openai':
        return OpenAICompatibleLLM()
    elif backend == 'ollama':
        return OllamaLLM()
    else:
        raise ValueError(f"不支持的LLM后端: {backend}")
