"""流式Pipeline编排 - ASR → LLM → TTS 全链路流式处理

完整流程: 唤醒词 → 录音(VAD) → ASR → LLM(流式+视觉) → TTS(按句) → 播放
打断机制: 播放中检测到唤醒词，立即停止播放重新监听
摄像头: 唤醒后自动拍照，LLM可"看"到当前场景
"""

import logging
import queue
import threading
import time
from enum import Enum

from src.config.manager import AppConfig
from src.audio_input.capture import AudioInput
from src.wake_word.detector import WakeWordDetector
from src.asr.volcengine_asr import ASREngine
from src.llm.client import LLMClient, SentenceSplitter
from src.tts.volcengine_tts import TTSEngine
from src.audio_output.player import StreamingAudioPlayer
from src.vision.camera import RealSenseCamera

logger = logging.getLogger(__name__)


class PipelineState(Enum):
    IDLE = "idle"               # 等待唤醒词
    LISTENING = "listening"     # 正在录音
    ASR = "asr"                 # 语音识别中
    LLM = "llm"                 # 大模型推理中
    TTS = "tts"                 # 语音合成中
    SPEAKING = "speaking"       # 播放中


class VoiceAssistantPipeline:
    """
    语音助手全链路Pipeline

    核心优化:
    1. LLM流式输出，每凑够一个句子就送去TTS，边生成边播放
    2. 唤醒后自动拍照，LLM可结合图像理解用户意图
    3. 播放中支持打断
    4. 音频分发器避免唤醒词/录音数据竞争
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.state = PipelineState.IDLE
        self._running = False
        self._state_lock = threading.Lock()

        # 对话历史
        self._history = []
        self._max_history = 10

        # ---- 音频路由 ----
        self._raw_audio_queue = queue.Queue(maxsize=200)
        self._wake_queue = queue.Queue(maxsize=200)
        self._record_queue = queue.Queue(maxsize=200)
        self._dispatch_thread = None

        # 初始化各模块
        self.audio_input = AudioInput(config, self._raw_audio_queue)
        self.wake_word = WakeWordDetector(config, self._wake_queue)
        self.asr_engine = ASREngine(config)
        self.llm_client = LLMClient(config)
        self.tts_engine = TTSEngine(config)
        self.audio_player = StreamingAudioPlayer(config)

        # 摄像头（可选）
        self.camera = RealSenseCamera(config)
        self._vision_enabled = False

        # 打断控制
        self._interrupted = threading.Event()
        self._current_tts_text_queue = None

    # ============================================================
    # 启动 / 停止
    # ============================================================

    def start(self):
        """启动语音助手"""
        self._running = True

        # 启动音频输入
        self.audio_input.start()

        # 启动音频分发
        self._dispatch_thread = threading.Thread(
            target=self._audio_dispatch_loop, daemon=True
        )
        self._dispatch_thread.start()

        # 启动播放器
        self.audio_player.start()

        # 启动摄像头（可选）
        self._vision_enabled = self.camera.start()
        if not self._vision_enabled:
            logger.info("摄像头不可用，视觉功能已禁用（不影响语音功能）")

        # 启动唤醒词检测
        self.wake_word.start(on_wake=self._on_wake_word)

        self._set_state(PipelineState.IDLE)
        logger.info("=" * 50)
        logger.info("  King-Intent 语音助手已启动")
        logger.info(f"  VAD引擎: {self.audio_input.vad_type}")
        logger.info(f"  摄像头: {'已启用' if self._vision_enabled else '未启用'}")
        logger.info("  等待唤醒词...")
        logger.info("=" * 50)

    def stop(self):
        """停止语音助手"""
        self._running = False
        self._interrupted.set()
        self.wake_word.stop()
        self.audio_input.stop()
        self.audio_player.stop()
        self.camera.stop()
        logger.info("King-Intent 语音助手已停止")

    # ============================================================
    # 音频分发
    # ============================================================

    def _audio_dispatch_loop(self):
        """将原始音频路由到唤醒词/录音队列"""
        while self._running:
            try:
                data = self._raw_audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            state = self.state

            if state == PipelineState.IDLE:
                self._put_nonblocking(self._wake_queue, data)

            elif state in (PipelineState.LISTENING, PipelineState.ASR):
                self._put_nonblocking(self._record_queue, data)

            elif state in (PipelineState.LLM, PipelineState.TTS, PipelineState.SPEAKING):
                # 播放期间送唤醒词队列（支持打断）
                self._put_nonblocking(self._wake_queue, data)

    @staticmethod
    def _put_nonblocking(q: queue.Queue, item):
        """非阻塞放入队列，满则丢弃最旧"""
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    # ============================================================
    # 状态管理
    # ============================================================

    def _set_state(self, state: PipelineState):
        with self._state_lock:
            old = self.state
            self.state = state
        logger.info(f"状态变更: {old.value} → {state.value}")

    # ============================================================
    # 唤醒词回调
    # ============================================================

    def _on_wake_word(self):
        """唤醒词回调"""
        current = self.state

        # 打断
        if current in (PipelineState.SPEAKING, PipelineState.TTS, PipelineState.LLM):
            logger.info("打断！停止当前播放，重新监听")
            self._interrupt_current()
            time.sleep(0.1)

        if current == PipelineState.IDLE or current in (
            PipelineState.SPEAKING, PipelineState.TTS, PipelineState.LLM
        ):
            self._start_listening()
        else:
            logger.debug(f"当前状态 {current.value}，忽略唤醒")

    def _interrupt_current(self):
        """打断当前流程"""
        self._interrupted.set()
        self.audio_player.stop()
        self.audio_player = StreamingAudioPlayer(self.config)
        self.audio_player.start()
        if self._current_tts_text_queue:
            self._current_tts_text_queue.put(None)

    # ============================================================
    # 录音 + ASR
    # ============================================================

    def _start_listening(self):
        """开始监听用户语音"""
        logger.info("唤醒词触发！开始监听...")
        self.wake_word.stop()
        self._drain_queue(self._record_queue)
        self._play_beep()
        self._set_state(PipelineState.LISTENING)
        self._interrupted.clear()

        asr_session = self.asr_engine.create_streaming()
        asr_result_queue = asr_session.get_results()

        # 唤醒后立即拍照（异步，不阻塞录音）
        image_base64 = None
        if self._vision_enabled:
            image_base64 = self.camera.capture_base64(quality=80, max_size=512)
            if image_base64:
                logger.info("已拍照，将发送给视觉模型")

        threading.Thread(
            target=self._record_and_send,
            args=(asr_session, asr_result_queue, image_base64),
            daemon=True,
        ).start()

    def _record_and_send(self, asr_session, asr_result_queue: queue.Queue,
                         image_base64: str = None):
        """录音并发送到ASR"""
        self._set_state(PipelineState.ASR)

        silence_count = 0
        max_silence = int(1.5 * self.config.audio.sample_rate / self.config.audio.chunk_size)
        speech_detected = False
        max_duration = int(15 * self.config.audio.sample_rate / self.config.audio.chunk_size)
        frame_count = 0

        while self._running and frame_count < max_duration and not self._interrupted.is_set():
            try:
                data = self._record_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            frame_count += 1
            is_speech = self.audio_input.is_speech(data)

            if is_speech:
                speech_detected = True
                silence_count = 0
                asr_session._audio_queue.put(data)
            elif speech_detected:
                silence_count += 1
                asr_session._audio_queue.put(data)
                if silence_count > max_silence:
                    logger.info("检测到静音，结束录音")
                    break

        asr_session._audio_queue.put(None)
        self._collect_asr_result(asr_result_queue, image_base64)

    def _collect_asr_result(self, result_queue: queue.Queue,
                            image_base64: str = None):
        """收集ASR识别结果"""
        if self._interrupted.is_set():
            self._back_to_idle()
            return

        full_text = ""
        while True:
            try:
                result = result_queue.get(timeout=10.0)
            except queue.Empty:
                logger.warning("ASR 超时，使用已有结果")
                break

            if result["type"] == "interim":
                logger.debug(f"ASR 中间结果: {result['text']}")
            elif result["type"] == "final":
                full_text = result["text"]
                break
            elif result["type"] == "error":
                logger.error(f"ASR 错误: {result['text']}")
                break

        if self._interrupted.is_set():
            self._back_to_idle()
            return

        if full_text.strip():
            logger.info(f"用户: {full_text}")
            self._run_llm_pipeline(full_text, image_base64)
        else:
            logger.info("未识别到有效语音，回到待机")
            self._back_to_idle()

    # ============================================================
    # LLM + TTS + 播放
    # ============================================================

    def _run_llm_pipeline(self, user_text: str, image_base64: str = None):
        """运行LLM推理 + TTS合成 + 播放"""
        self._set_state(PipelineState.LLM)

        # 更新对话历史
        self._history.append({"role": "user", "content": user_text})
        if len(self._history) > self._max_history * 2:
            self._history = self._history[-(self._max_history * 2):]

        tts_text_queue = queue.Queue()
        tts_audio_queue = queue.Queue()
        self._current_tts_text_queue = tts_text_queue

        # 启动TTS流式合成
        self.tts_engine.create_streaming(tts_text_queue, tts_audio_queue)

        # 启动播放线程
        def play_worker():
            self._set_state(PipelineState.SPEAKING)
            while not self._interrupted.is_set():
                try:
                    item = tts_audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                if item is None:
                    break

                audio_data = item.get("audio", b"")
                sample_rate = item.get("sample_rate", self.config.tts.volcengine.sample_rate)
                if audio_data:
                    self.audio_player.enqueue(audio_data, sample_rate)

            if not self._interrupted.is_set():
                self._back_to_idle()
            else:
                logger.info("播放被中断")

        play_thread = threading.Thread(target=play_worker, daemon=True)
        play_thread.start()

        # 流式LLM + 按句送TTS
        self._set_state(PipelineState.TTS)
        splitter = SentenceSplitter()
        full_response = ""

        try:
            for chunk in self.llm_client.chat_stream(
                user_text, self._history, image_base64=image_base64
            ):
                if self._interrupted.is_set():
                    logger.info("LLM 输出被中断")
                    break

                full_response += chunk
                sentences = splitter.add_text(chunk)
                for sentence in sentences:
                    if not self._interrupted.is_set():
                        tts_text_queue.put(sentence)
        except Exception as e:
            logger.error(f"LLM 流式输出错误: {e}")

        if not self._interrupted.is_set():
            remaining = splitter.flush()
            if remaining:
                tts_text_queue.put(remaining)

        tts_text_queue.put(None)

        if full_response:
            self._history.append({"role": "assistant", "content": full_response})
            logger.info(f"助手: {full_response[:100]}")

    # ============================================================
    # 辅助方法
    # ============================================================

    def _play_beep(self):
        """播放提示音"""
        import numpy as np
        sr = 16000
        duration = 0.15
        t = np.linspace(0, duration, int(sr * duration), False)
        tone = np.sin(2 * np.pi * 440 * t) * 0.3
        pcm = (tone * 32767).astype(np.int16).tobytes()
        self.audio_player.enqueue(pcm, sr)

    def _back_to_idle(self):
        """回到待机状态"""
        self._set_state(PipelineState.IDLE)
        self._interrupted.clear()
        self._current_tts_text_queue = None
        self._drain_queue(self._record_queue)
        self._drain_queue(self._wake_queue)
        self.wake_word.start(on_wake=self._on_wake_word)
        logger.info("回到待机，等待唤醒词...")

    @staticmethod
    def _drain_queue(q: queue.Queue):
        """清空队列"""
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    @property
    def current_state(self) -> PipelineState:
        return self.state
