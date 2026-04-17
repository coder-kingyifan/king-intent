"""音频输入模块 - 麦克风采集 + VAD语音活动检测

VAD策略（优先级从高到低）:
1. Silero VAD - 高精度，需要torch（Jetson通常已预装）
2. WebRTC VAD - 轻量级，无需torch，延迟极低
3. 能量检测 - 最简降级方案
"""

import logging
import queue
import threading

import numpy as np

logger = logging.getLogger(__name__)


class AudioInput:
    """麦克风音频采集，支持多种VAD"""

    def __init__(self, config, audio_queue: queue.Queue):
        self.config = config
        self.audio_queue = audio_queue
        self.sample_rate = config.audio.sample_rate
        self.channels = config.audio.channels
        self.chunk_size = config.audio.chunk_size
        self.input_device = config.audio.input_device
        self._running = False
        self._stream = None
        self._pa = None
        self._lock = threading.Lock()

        # VAD引擎
        self._vad_type = "none"   # silero / webrtc / energy / none
        self._vad_silero = None
        self._vad_webrtc = None

    def start(self):
        """启动麦克风采集"""
        import pyaudio

        self._running = True
        self._pa = pyaudio.PyAudio()

        # 初始化VAD
        self._init_vad()

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.input_device,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback,
        )
        self._stream.start_stream()
        logger.info(f"音频输入已启动: {self.sample_rate}Hz, chunk={self.chunk_size}, VAD={self._vad_type}")

    def _init_vad(self):
        """初始化VAD引擎，按优先级尝试"""
        # 1. 尝试 Silero VAD
        if self._init_silero_vad():
            self._vad_type = "silero"
            return

        # 2. 尝试 WebRTC VAD
        if self._init_webrtc_vad():
            self._vad_type = "webrtc"
            return

        # 3. 降级到能量检测
        self._vad_type = "energy"
        logger.warning("所有VAD引擎不可用，使用能量检测降级模式")

    def _init_silero_vad(self) -> bool:
        """初始化Silero VAD"""
        try:
            import torch
            self._vad_silero, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
            logger.info("Silero VAD 加载成功")
            return True
        except Exception as e:
            logger.debug(f"Silero VAD 不可用: {e}")
            return False

    def _init_webrtc_vad(self) -> bool:
        """初始化WebRTC VAD（轻量级，适合Jetson）"""
        try:
            import webrtcvad
            # chunk_size=480 @ 16kHz = 30ms，符合WebRTC VAD要求
            self._vad_webrtc = webrtcvad.Vad()
            self._vad_webrtc.set_mode(2)  # 0-3, 3=最激进过滤
            logger.info("WebRTC VAD 加载成功")
            return True
        except ImportError:
            logger.debug("webrtcvad 未安装，跳过")
            return False
        except Exception as e:
            logger.debug(f"WebRTC VAD 不可用: {e}")
            return False

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio回调 - 将音频数据放入队列"""
        if self._running:
            self.audio_queue.put(in_data)
        return (in_data, pyaudio.paContinue)

    def stop(self):
        """停止麦克风采集"""
        self._running = False
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa:
            self._pa.terminate()
        logger.info("音频输入已停止")

    def is_speech(self, audio_data: bytes) -> bool:
        """使用VAD检测是否为语音"""
        if self._vad_type == "silero":
            return self._is_speech_silero(audio_data)
        elif self._vad_type == "webrtc":
            return self._is_speech_webrtc(audio_data)
        elif self._vad_type == "energy":
            return self._is_speech_energy(audio_data)
        return True  # 无VAD时默认为语音

    def _is_speech_silero(self, audio_data: bytes) -> bool:
        """Silero VAD 检测"""
        try:
            import torch
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_tensor = torch.from_numpy(audio_np)
            speech_prob = self._vad_silero(audio_tensor, self.sample_rate).item()
            return speech_prob > 0.5
        except Exception:
            return True

    def _is_speech_webrtc(self, audio_data: bytes) -> bool:
        """WebRTC VAD 检测"""
        try:
            return self._vad_webrtc.is_speech(audio_data, self.sample_rate)
        except Exception:
            return True

    def _is_speech_energy(self, audio_data: bytes) -> bool:
        """简单能量检测"""
        try:
            audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            energy = np.sqrt(np.mean(audio ** 2))
            return energy > 300  # 能量阈值
        except Exception:
            return True

    @property
    def running(self) -> bool:
        return self._running

    @property
    def vad_type(self) -> str:
        return self._vad_type


class AudioRecorder:
    """录音器 - 录制一段完整语音（VAD端点检测）"""

    def __init__(self, audio_input: AudioInput):
        self.audio_input = audio_input
        self.sample_rate = audio_input.sample_rate

    def record_utterance(self, timeout: float = 10.0, silence_duration: float = 1.2) -> bytes:
        """
        录制一段完整语音
        - timeout: 最大录音时长
        - silence_duration: 静音多久认为说完
        返回: PCM音频数据(bytes)
        """
        frames = []
        silence_frames = 0
        speech_started = False
        max_frames = int(timeout * self.sample_rate / self.audio_input.chunk_size)
        silence_limit = int(silence_duration * self.sample_rate / self.audio_input.chunk_size)

        for _ in range(max_frames):
            try:
                data = self.audio_input.audio_queue.get(timeout=0.1)
            except queue.Empty:
                if speech_started:
                    silence_frames += 1
                    if silence_frames > silence_limit:
                        break
                continue

            is_speech = self.audio_input.is_speech(data)

            if is_speech:
                speech_started = True
                frames.append(data)
                silence_frames = 0
            elif speech_started:
                frames.append(data)
                silence_frames += 1
                if silence_frames > silence_limit:
                    break

        if not frames:
            return b""

        return b"".join(frames)
