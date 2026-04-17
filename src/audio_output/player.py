"""音频输出模块 - 喇叭播放

功能:
1. AudioOutput - 简单播放
2. StreamingAudioPlayer - 流式边收边播
3. 采样率从配置/TTS输出读取，支持动态切换
"""

import logging
import queue
import threading

logger = logging.getLogger(__name__)


class AudioOutput:
    """音频输出 - 简单播放"""

    def __init__(self, config):
        self.config = config
        self.sample_rate = config.audio.sample_rate
        self.output_device = config.audio.output_device
        self._running = False
        self._audio_queue = queue.Queue()
        self._thread = None
        self._pa = None

    def start(self):
        """启动音频输出"""
        self._running = True
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()
        logger.info("音频输出已启动")

    def play(self, audio_data: bytes, sample_rate: int = None):
        """播放音频数据"""
        if not audio_data:
            return
        sr = sample_rate or self.sample_rate
        self._audio_queue.put({"audio": audio_data, "sample_rate": sr})

    def play_queue(self) -> queue.Queue:
        """获取播放队列"""
        return self._audio_queue

    def _playback_loop(self):
        """播放主循环"""
        import pyaudio

        self._pa = pyaudio.PyAudio()

        while self._running:
            try:
                item = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                break

            audio_data = item.get("audio", b"")
            sr = item.get("sample_rate", self.sample_rate)

            if not audio_data:
                continue

            try:
                self._play_pcm(audio_data, sr)
            except Exception as e:
                logger.error(f"播放音频失败: {e}")

        if self._pa:
            self._pa.terminate()

    def _play_pcm(self, pcm_data: bytes, sample_rate: int):
        """播放PCM音频数据"""
        import pyaudio

        stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            output=True,
            output_device_index=self.output_device,
        )

        chunk_size = 4096
        offset = 0
        while offset < len(pcm_data):
            end = min(offset + chunk_size, len(pcm_data))
            stream.write(pcm_data[offset:end])
            offset = end

        stream.stop_stream()
        stream.close()

    def stop(self):
        """停止音频输出"""
        self._running = False
        self._audio_queue.put(None)
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("音频输出已停止")

    def wait_until_done(self, timeout: float = 30.0):
        """等待播放完成"""
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)


class StreamingAudioPlayer:
    """流式音频播放器 - 支持边收边播，动态采样率"""

    def __init__(self, config):
        self.config = config
        self.default_sample_rate = config.audio.sample_rate
        self._running = False
        self._audio_queue = queue.Queue()
        self._thread = None
        self._pa = None

    def start(self):
        """启动流式播放"""
        self._running = True
        self._thread = threading.Thread(target=self._streaming_playback, daemon=True)
        self._thread.start()

    def enqueue(self, audio_data: bytes, sample_rate: int = None):
        """入队一段音频"""
        self._audio_queue.put({
            "audio": audio_data,
            "sample_rate": sample_rate or self.default_sample_rate,
        })

    def signal_end(self):
        """标记播放结束"""
        self._audio_queue.put(None)

    def _streaming_playback(self):
        """流式播放主循环"""
        import pyaudio

        self._pa = pyaudio.PyAudio()
        current_stream = None
        current_sr = 0

        while self._running:
            try:
                item = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                break

            audio_data = item["audio"]
            sr = item.get("sample_rate", self.default_sample_rate)

            if not audio_data:
                continue

            # 采样率变化时重新创建流
            if current_stream is None or sr != current_sr:
                if current_stream:
                    current_stream.stop_stream()
                    current_stream.close()
                current_sr = sr
                try:
                    current_stream = self._pa.open(
                        format=pyaudio.paInt16,
                        channels=1,
                        rate=current_sr,
                        output=True,
                        output_device_index=self.config.audio.output_device,
                    )
                except Exception as e:
                    logger.error(f"打开音频流失败 (sr={current_sr}): {e}")
                    current_stream = None
                    continue

            # 分块写入
            chunk_size = 4096
            offset = 0
            while offset < len(audio_data):
                end = min(offset + chunk_size, len(audio_data))
                current_stream.write(audio_data[offset:end])
                offset = end

        if current_stream:
            current_stream.stop_stream()
            current_stream.close()
        if self._pa:
            self._pa.terminate()

    def stop(self):
        """停止播放"""
        self._running = False
        self._audio_queue.put(None)
        if self._thread:
            self._thread.join(timeout=3.0)
