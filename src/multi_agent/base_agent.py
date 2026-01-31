"""
基础智能体类
定义智能体的通用接口和行为
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import uuid


class AgentRole(Enum):
    """智能体角色"""
    COORDINATOR = "coordinator"      # 协调者
    RETRIEVER = "retriever"          # 检索者
    REASONER = "reasoner"            # 推理者
    CRITIC = "critic"                # 批评者
    REFINER = "refiner"              # 优化者
    PLANNER = "planner"              # 规划者
    EXECUTOR = "executor"            # 执行者
    VALIDATOR = "validator"          # 验证者


class MessageType(Enum):
    """消息类型"""
    QUERY = "query"              # 查询
    RESPONSE = "response"        # 响应
    FEEDBACK = "feedback"        # 反馈
    INSTRUCTION = "instruction"  # 指令
    RESULT = "result"            # 结果
    ERROR = "error"              # 错误


@dataclass
class AgentMessage:
    """智能体消息"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = ""
    receiver: str = ""
    msg_type: MessageType = MessageType.QUERY
    content: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    parent_id: Optional[str] = None  # 回复哪条消息

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "sender": self.sender,
            "receiver": self.receiver,
            "msg_type": self.msg_type.value,
            "content": self.content,
            "data": self.data,
            "timestamp": self.timestamp,
            "parent_id": self.parent_id
        }


@dataclass
class AgentState:
    """智能体状态"""
    status: str = "idle"  # idle, working, waiting, done, error
    current_task: Optional[str] = None
    progress: float = 0.0
    history: List[AgentMessage] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """基础智能体抽象类

    所有智能体的基类，定义通用接口
    """

    def __init__(
        self,
        name: str,
        role: AgentRole,
        llm=None,
        description: str = "",
        system_prompt: str = ""
    ):
        self.id = str(uuid.uuid4())[:8]
        self.name = name
        self.role = role
        self.llm = llm
        self.description = description
        self.system_prompt = system_prompt or self._default_system_prompt()

        # 状态
        self.state = AgentState()

        # 消息处理器
        self._message_handlers: Dict[MessageType, Callable] = {}
        self._register_default_handlers()

        # 观察者（用于消息广播）
        self._observers: List["BaseAgent"] = []

    def _default_system_prompt(self) -> str:
        """默认系统提示"""
        return f"""你是一个{self.role.value}智能体，名为{self.name}。
你的职责是: {self.description}
请专注于你的角色，与其他智能体协作完成任务。"""

    def _register_default_handlers(self):
        """注册默认消息处理器"""
        self._message_handlers[MessageType.QUERY] = self._handle_query
        self._message_handlers[MessageType.FEEDBACK] = self._handle_feedback
        self._message_handlers[MessageType.INSTRUCTION] = self._handle_instruction

    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理输入，返回输出

        这是智能体的核心方法，子类必须实现
        """
        pass

    def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """接收并处理消息"""
        self.state.history.append(message)

        # 根据消息类型选择处理器
        handler = self._message_handlers.get(message.msg_type)
        if handler:
            return handler(message)

        return None

    def send_message(
        self,
        receiver: str,
        content: str,
        msg_type: MessageType = MessageType.RESPONSE,
        data: Dict[str, Any] = None,
        parent_id: str = None
    ) -> AgentMessage:
        """发送消息"""
        message = AgentMessage(
            sender=self.name,
            receiver=receiver,
            msg_type=msg_type,
            content=content,
            data=data or {},
            parent_id=parent_id
        )
        self.state.history.append(message)
        return message

    def _handle_query(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理查询消息"""
        result = self.process({
            "query": message.content,
            "data": message.data
        })

        return self.send_message(
            receiver=message.sender,
            content=result.get("response", ""),
            msg_type=MessageType.RESPONSE,
            data=result,
            parent_id=message.id
        )

    def _handle_feedback(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理反馈消息"""
        # 存储反馈到记忆
        self.state.memory["last_feedback"] = message.content
        return None

    def _handle_instruction(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理指令消息"""
        result = self.process({
            "instruction": message.content,
            "data": message.data
        })

        return self.send_message(
            receiver=message.sender,
            content=result.get("response", "指令已执行"),
            msg_type=MessageType.RESULT,
            data=result,
            parent_id=message.id
        )

    def add_observer(self, agent: "BaseAgent"):
        """添加观察者"""
        if agent not in self._observers:
            self._observers.append(agent)

    def notify_observers(self, message: AgentMessage):
        """通知所有观察者"""
        for observer in self._observers:
            observer.receive_message(message)

    def reset(self):
        """重置状态"""
        self.state = AgentState()

    def get_context(self) -> str:
        """获取上下文（用于LLM调用）"""
        context_parts = [self.system_prompt]

        # 添加记忆
        if self.state.memory:
            context_parts.append("\n## 记忆")
            for key, value in self.state.memory.items():
                context_parts.append(f"- {key}: {value}")

        # 添加最近历史
        if self.state.history:
            context_parts.append("\n## 最近消息")
            for msg in self.state.history[-5:]:
                context_parts.append(f"[{msg.sender} -> {msg.receiver}]: {msg.content[:100]}")

        return "\n".join(context_parts)

    def think(self, input_text: str) -> str:
        """思考（调用LLM）"""
        if self.llm is None:
            return f"[{self.name}] 无LLM，无法思考"

        from src.llm import Message

        messages = [
            Message(role="system", content=self.get_context()),
            Message(role="user", content=input_text)
        ]

        response = self.llm.chat(messages)
        return response.content

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, role={self.role.value})"
