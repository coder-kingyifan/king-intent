"""单元测试 - 音频输入VAD"""

import numpy as np
import pytest

from src.audio_input.capture import AudioInput, AudioRecorder


class TestVAD:
    """VAD检测测试"""

    def _make_config(self):
        """创建测试配置"""
        from src.config.manager import AppConfig
        config = AppConfig()
        return config

    def test_energy_vad_speech(self):
        """能量VAD检测语音"""
        config = self._make_config()
        import queue
        audio_input = AudioInput(config, queue.Queue())
        audio_input._vad_type = "energy"

        # 生成高能量音频（模拟语音）
        speech = (np.random.randn(480) * 5000).astype(np.int16).tobytes()
        assert audio_input.is_speech(speech) is True

    def test_energy_vad_silence(self):
        """能量VAD检测静音"""
        config = self._make_config()
        import queue
        audio_input = AudioInput(config, queue.Queue())
        audio_input._vad_type = "energy"

        # 生成低能量音频（模拟静音）
        silence = (np.random.randn(480) * 10).astype(np.int16).tobytes()
        assert audio_input.is_speech(silence) is False

    def test_no_vad_always_speech(self):
        """无VAD时默认为语音"""
        config = self._make_config()
        import queue
        audio_input = AudioInput(config, queue.Queue())
        audio_input._vad_type = "none"

        data = np.zeros(480, dtype=np.int16).tobytes()
        assert audio_input.is_speech(data) is True
