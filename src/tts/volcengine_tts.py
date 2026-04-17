"""火山引擎TTS模块 - 文本转语音

功能:
1. 同步/流式TTS合成
2. 采样率从配置读取
3. 统一引擎封装
"""

import json
import logging
import queue
import threading
import base64

logger = logging.getLogger(__name__)


class VolcengineTTS:
    """火山引擎TTS客户端"""

    def __init__(self, config):
        self.config = config.tts.volcengine
        self._running = False

    def synthesize(self, text: str) -> dict:
        """
        同步TTS - 将文本转为语音
        返回: {"audio": bytes, "sample_rate": int} 或空dict
        """
        import requests

        url = "https://openspeech.bytedance.com/api/v1/tts"
        sample_rate = self.config.sample_rate

        payload = {
            "header": {
                "appid": self.config.app_id,
                "cluster": "volcano_tts",
            },
            "payload": {
                "model_params": {
                    "speaker": self.config.speaker_id,
                    "speed": self.config.speed,
                    "volume": self.config.volume,
                    "pitch": self.config.pitch,
                },
                "audio_params": {
                    "format": "pcm",
                    "sample_rate": sample_rate,
                },
                "text": text,
            },
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer;{self.config.access_token}",
        }

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            result = resp.json()

            audio_b64 = result.get("payload", {}).get("audio_data", "")
            if audio_b64:
                return {
                    "audio": base64.b64decode(audio_b64),
                    "sample_rate": sample_rate,
                }
            else:
                logger.error(f"TTS 返回为空: {result}")
                return {}
        except Exception as e:
            logger.error(f"TTS 合成失败: {e}")
            return {}

    def synthesize_streaming(self, text_queue: queue.Queue, audio_queue: queue.Queue):
        """
        流式TTS - 从text_queue读取句子，合成后放入audio_queue
        - text_queue: 输入文本队列，None表示结束
        - audio_queue: 输出音频队列，None表示结束
        """
        self._running = True

        while self._running:
            try:
                text = text_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if text is None:
                audio_queue.put(None)
                break

            if not text.strip():
                continue

            logger.info(f"TTS 合成: {text[:30]}...")
            result = self.synthesize(text)

            if result and result.get("audio"):
                audio_queue.put(result)
            else:
                logger.warning(f"TTS 合成失败，跳过: {text[:30]}")

        self._running = False

    def stop(self):
        """停止TTS"""
        self._running = False


class TTSEngine:
    """TTS引擎封装 - 统一接口"""

    def __init__(self, config):
        self.config = config
        self.provider = config.tts.provider

    def synthesize(self, text: str) -> dict:
        """一次性合成语音"""
        if self.provider == "volcengine":
            client = VolcengineTTS(self.config)
            return client.synthesize(text)
        raise ValueError(f"不支持的TTS提供商: {self.provider}")

    def create_streaming(self, text_queue: queue.Queue, audio_queue: queue.Queue):
        """创建流式TTS会话"""
        if self.provider == "volcengine":
            client = VolcengineTTS(self.config)
            thread = threading.Thread(
                target=client.synthesize_streaming,
                args=(text_queue, audio_queue),
                daemon=True,
            )
            thread.start()
            return thread
        raise ValueError(f"不支持的TTS提供商: {self.provider}")
