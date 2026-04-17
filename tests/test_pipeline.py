"""单元测试 - Pipeline状态管理"""

import pytest

from src.pipeline.assistant import PipelineState, VoiceAssistantPipeline
from src.config.manager import AppConfig


class TestPipelineState:
    """Pipeline状态测试"""

    def test_initial_state(self):
        """初始状态为IDLE"""
        config = AppConfig()
        pipeline = VoiceAssistantPipeline(config)
        assert pipeline.current_state == PipelineState.IDLE

    def test_state_values(self):
        """状态值正确"""
        assert PipelineState.IDLE.value == "idle"
        assert PipelineState.LISTENING.value == "listening"
        assert PipelineState.ASR.value == "asr"
        assert PipelineState.LLM.value == "llm"
        assert PipelineState.TTS.value == "tts"
        assert PipelineState.SPEAKING.value == "speaking"
