"""LLM客户端模块 - OpenAI兼容协议 + 多模型路由 + 多模态支持

功能:
1. 关键词路由：根据用户输入选择不同模型
2. 流式输出：边生成边返回
3. 多模态：支持发送图像给视觉模型
4. 句子分割：流式输出按句切分供TTS使用
"""

import base64
import logging
import re
from typing import Generator

logger = logging.getLogger(__name__)


class LLMRouter:
    """LLM路由器 - 根据关键词选择模型"""

    def __init__(self, config):
        self.config = config.llm
        self.routes = {}
        for route in self.config.routing:
            self.routes[route.name] = route

    def select_model(self, user_input: str, has_image: bool = False):
        """根据用户输入选择最合适的模型"""
        # 如果有图像，优先选择视觉模型
        if has_image:
            for route in self.config.routing:
                if getattr(route, 'vision', False):
                    logger.info(f"路由到视觉模型: {route.name}")
                    return route
            logger.warning("没有配置视觉模型，使用默认模型")

        # 关键词匹配
        for route in self.config.routing:
            if route.keywords:
                for keyword in route.keywords:
                    if keyword in user_input:
                        logger.info(f"路由到模型: {route.name} (关键词: {keyword})")
                        return route

        # 默认模型
        default = self.routes.get(self.config.default_model)
        if default:
            logger.info(f"使用默认模型: {default.name}")
            return default

        # 第一个模型
        if self.config.routing:
            route = self.config.routing[0]
            logger.info(f"使用首个模型: {route.name}")
            return route

        raise ValueError("没有可用的LLM模型配置")


class LLMClient:
    """OpenAI兼容协议LLM客户端 - 支持流式输出和多模态"""

    def __init__(self, config):
        self.config = config
        self.router = LLMRouter(config)

    def chat_stream(self, user_input: str, history: list = None,
                    image_base64: str = None) -> Generator[str, None, None]:
        """
        流式对话
        - user_input: 用户输入文本
        - history: 对话历史
        - image_base64: 可选的base64编码图像
        返回: 生成器，每次yield一个文本片段
        """
        has_image = image_base64 is not None
        route = self.router.select_model(user_input, has_image=has_image)
        return self._stream_chat(route, user_input, history, image_base64)

    def _stream_chat(self, route, user_input: str, history: list = None,
                     image_base64: str = None) -> Generator[str, None, None]:
        """执行流式请求"""
        try:
            from openai import OpenAI
        except ImportError:
            logger.error("openai 未安装，请运行: pip install openai")
            yield "[错误: openai库未安装]"
            return

        client = OpenAI(
            base_url=route.endpoint,
            api_key=route.api_key,
        )

        messages = []
        if route.system_prompt:
            messages.append({"role": "system", "content": route.system_prompt})

        if history:
            messages.extend(history)

        # 构建用户消息
        if image_base64 and getattr(route, 'vision', False):
            # 多模态消息
            user_message = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_input},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}",
                            "detail": "low",
                        }
                    }
                ]
            }
        else:
            user_message = {"role": "user", "content": user_input}

        messages.append(user_message)

        try:
            response = client.chat.completions.create(
                model=route.model,
                messages=messages,
                max_tokens=self.config.llm.max_tokens,
                temperature=self.config.llm.temperature,
                stream=True,
            )

            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"LLM 请求失败: {e}")
            yield f"[LLM请求失败: {e}]"

    def chat(self, user_input: str, history: list = None,
             image_base64: str = None) -> str:
        """非流式对话 - 等待完整响应"""
        full_text = ""
        for chunk in self.chat_stream(user_input, history, image_base64):
            full_text += chunk
        return full_text


class SentenceSplitter:
    """
    句子分割器 - 将流式LLM输出按句子切分
    用于流式TTS：每凑够一个完整句子就送去TTS
    """

    # 中英文句子结束标记
    SENTENCE_ENDINGS = re.compile(r'[。！？；\.\!\?;]')

    def __init__(self, min_length: int = 4):
        self.buffer = ""
        self.min_length = min_length

    def add_text(self, text: str) -> list[str]:
        """添加文本片段，返回已完成的句子列表"""
        self.buffer += text
        sentences = []

        while self.buffer:
            match = self.SENTENCE_ENDINGS.search(self.buffer)
            if match:
                end_pos = match.end()
                sentence = self.buffer[:end_pos].strip()
                if sentence and len(sentence) >= self.min_length:
                    sentences.append(sentence)
                self.buffer = self.buffer[end_pos:]
            else:
                break

        return sentences

    def flush(self) -> str:
        """刷新缓冲区，返回剩余文本"""
        remaining = self.buffer.strip()
        self.buffer = ""
        return remaining if remaining else ""
