"""单元测试 - LLM客户端"""

import pytest

from src.llm.client import LLMClient, LLMRouter, SentenceSplitter
from src.config.manager import LLMConfig, LLMRouteConfig, AppConfig


class TestLLMRouter:
    """LLM路由器测试"""

    def _make_config(self):
        config = AppConfig()
        config.llm = LLMConfig(
            default_model="general",
            routing=[
                LLMRouteConfig(
                    name="general",
                    model="qwen2:7b",
                    keywords=[],
                ),
                LLMRouteConfig(
                    name="tech",
                    model="qwen2:7b",
                    keywords=["代码", "编程", "技术"],
                ),
                LLMRouteConfig(
                    name="vision",
                    model="llava:7b",
                    vision=True,
                    keywords=["看", "看到"],
                ),
            ],
        )
        return config

    def test_default_model(self):
        """无关键词匹配时使用默认模型"""
        config = self._make_config()
        router = LLMRouter(config)
        route = router.select_model("你好")
        assert route.name == "general"

    def test_keyword_routing(self):
        """关键词路由"""
        config = self._make_config()
        router = LLMRouter(config)
        route = router.select_model("帮我写代码")
        assert route.name == "tech"

    def test_vision_routing(self):
        """有图像时路由到视觉模型"""
        config = self._make_config()
        router = LLMRouter(config)
        route = router.select_model("这是什么", has_image=True)
        assert route.name == "vision"

    def test_no_vision_model_fallback(self):
        """没有视觉模型时回退到默认"""
        config = AppConfig()
        config.llm = LLMConfig(
            default_model="general",
            routing=[
                LLMRouteConfig(name="general", model="qwen2:7b"),
            ],
        )
        router = LLMRouter(config)
        route = router.select_model("这是什么", has_image=True)
        assert route.name == "general"


class TestSentenceSplitter:
    """句子分割器测试"""

    def test_chinese_sentences(self):
        """中文句子分割"""
        splitter = SentenceSplitter()
        sentences = splitter.add_text("你好。我是语音助手！")
        assert len(sentences) == 2
        assert sentences[0] == "你好。"
        assert sentences[1] == "我是语音助手！"

    def test_english_sentences(self):
        """英文句子分割"""
        splitter = SentenceSplitter()
        sentences = splitter.add_text("Hello. I am a voice assistant!")
        assert len(sentences) == 2

    def test_streaming_chunks(self):
        """流式分块输入"""
        splitter = SentenceSplitter()
        all_sentences = []

        chunks = ["你好", "，我", "是语音", "助手。", "很高兴认识你！"]
        for chunk in chunks:
            sentences = splitter.add_text(chunk)
            all_sentences.extend(sentences)

        # 刷新剩余
        remaining = splitter.flush()
        if remaining:
            all_sentences.append(remaining)

        assert len(all_sentences) >= 2

    def test_min_length_filter(self):
        """最小长度过滤"""
        splitter = SentenceSplitter(min_length=5)
        sentences = splitter.add_text("好。这是一段足够长的句子。")
        # "好。" 只有2个字符，被过滤
        assert all(len(s) >= 5 for s in sentences)

    def test_flush(self):
        """刷新缓冲区"""
        splitter = SentenceSplitter()
        splitter.add_text("这是没有结束的文本")
        remaining = splitter.flush()
        assert remaining == "这是没有结束的文本"

    def test_empty_flush(self):
        """空缓冲区刷新"""
        splitter = SentenceSplitter()
        remaining = splitter.flush()
        assert remaining == ""
