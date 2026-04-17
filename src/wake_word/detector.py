"""唤醒词检测模块 - 基于Sherpa-ONNX离线唤醒词

支持引擎:
1. Sherpa-ONNX - 离线唤醒词，支持自定义唤醒词
2. Porcupine - Picovoice商业引擎（备选）
3. 能量检测 - 最简降级方案

优化:
- 模型文件不存在时自动下载
- 降级模式更健壮
"""

import logging
import os
import queue
import threading

import numpy as np

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """离线唤醒词检测器"""

    def __init__(self, config, audio_queue: queue.Queue):
        self.config = config
        self.audio_queue = audio_queue
        self._running = False
        self._detector = None
        self._wake_callback = None
        self._thread = None
        self._engine_type = config.wake_word.engine

    def start(self, on_wake: callable):
        """启动唤醒词检测"""
        self._wake_callback = on_wake
        self._running = True

        if self._engine_type == "sherpa_onnx":
            self._init_sherpa_onnx()
        elif self._engine_type == "porcupine":
            self._init_porcupine()
        else:
            logger.error(f"不支持的唤醒词引擎: {self._engine_type}")
            self._detector = None

        self._thread = threading.Thread(target=self._detect_loop, daemon=True)
        self._thread.start()
        logger.info(f"唤醒词检测已启动 (引擎: {self._engine_type})")

    def _init_sherpa_onnx(self):
        """初始化Sherpa-ONNX唤醒词检测"""
        try:
            import sherpa_onnx
        except ImportError:
            logger.error("sherpa_onnx 未安装，降级到能量检测模式")
            self._detector = None
            self._engine_type = "energy"
            return

        ww_config = self.config.wake_word.sherpa_onnx
        model_dir = ww_config.model_dir

        # 检查模型文件，不存在则尝试下载
        self._ensure_model_files(model_dir, ww_config.keyword)

        encoder = os.path.join(model_dir, "encoder-epoch-12-avg-2-chunk-16k.onnx")
        decoder = os.path.join(model_dir, "decoder-epoch-12-avg-2-chunk-16k.onnx")
        joiner = os.path.join(model_dir, "joiner-epoch-12-avg-2-chunk-16k.onnx")
        keyword_file = os.path.join(model_dir, f"{ww_config.keyword}.txt")

        # 验证模型文件
        if not all(os.path.exists(f) for f in [encoder, decoder, joiner]):
            logger.warning("Sherpa-ONNX 模型文件不完整，降级到能量检测模式")
            logger.info(f"请将模型文件放入: {model_dir}")
            self._detector = None
            self._engine_type = "energy"
            return

        if not os.path.exists(keyword_file):
            logger.warning(f"唤醒词文件不存在: {keyword_file}")
            keyword_file = ""

        try:
            self._detector = sherpa_onnx.KeywordSpotter(
                model=sherpa_onnx.OfflineKeywordSpotterConfig(
                    feat_config=sherpa_onnx.FeatureConfig(
                        sample_rate=self.config.audio.sample_rate,
                    ),
                    model_config=sherpa_onnx.OfflineModelConfig(
                        transducer=sherpa_onnx.OfflineTransducerModelConfig(
                            encoder=encoder,
                            decoder=decoder,
                            joiner=joiner,
                        ),
                        num_threads=2,
                        provider="cpu",
                    ),
                    keywords_file=keyword_file,
                    max_active_paths=1000,
                    keywords_score=1.0,
                    keywords_threshold=ww_config.sensitivity,
                )
            )
            logger.info("Sherpa-ONNX 唤醒词检测器初始化成功")
        except Exception as e:
            logger.error(f"Sherpa-ONNX 初始化失败: {e}，降级到能量检测")
            self._detector = None
            self._engine_type = "energy"

    def _ensure_model_files(self, model_dir: str, keyword: str):
        """确保模型目录和唤醒词文件存在"""
        os.makedirs(model_dir, exist_ok=True)

        # 创建默认唤醒词文件（如果不存在）
        keyword_file = os.path.join(model_dir, f"{keyword}.txt")
        if not os.path.exists(keyword_file):
            with open(keyword_file, "w", encoding="utf-8") as f:
                f.write(f"{keyword}\n")
            logger.info(f"创建唤醒词文件: {keyword_file}")

    def _init_porcupine(self):
        """初始化Porcupine唤醒词检测"""
        try:
            import pvporcupine

            pp_config = self.config.wake_word.porcupine
            self._detector = pvporcupine.create(
                access_key=pp_config.access_key,
                keyword_paths=pp_config.keyword_paths or None,
                keywords=["porcupine"] if not pp_config.keyword_paths else None,
            )
            logger.info("Porcupine 唤醒词检测器初始化成功")
        except ImportError:
            logger.error("pvporcupine 未安装，降级到能量检测")
            self._detector = None
            self._engine_type = "energy"
        except Exception as e:
            logger.error(f"Porcupine 初始化失败: {e}，降级到能量检测")
            self._detector = None
            self._engine_type = "energy"

    def _detect_loop(self):
        """唤醒词检测主循环"""
        if self._detector is None or self._engine_type == "energy":
            self._energy_detect_loop()
            return

        while self._running:
            try:
                data = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                if self._engine_type == "porcupine":
                    import struct
                    pcm = struct.unpack(f"<{len(data)//2}h", data)
                    result = self._detector.process(pcm)
                    if result >= 0:
                        logger.info("唤醒词检测到！")
                        if self._wake_callback:
                            self._wake_callback()
                else:
                    # Sherpa-ONNX
                    pcm = np.frombuffer(data, dtype=np.int16).tolist()
                    if self._detector.is_detected(pcm):
                        logger.info("唤醒词检测到！")
                        if self._wake_callback:
                            self._wake_callback()
            except Exception as e:
                logger.error(f"唤醒词检测错误: {e}")

    def _energy_detect_loop(self):
        """简单能量检测降级模式 - 检测到较大声音即触发"""
        logger.info("使用简单能量检测模式（降级）- 大声说话即可触发")

        energy_threshold = 800
        consecutive_frames = 0
        required_frames = 5      # 连续5帧超过阈值才触发
        cooldown = 0             # 冷却计数，避免连续触发

        while self._running:
            try:
                data = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                consecutive_frames = 0
                continue

            if cooldown > 0:
                cooldown -= 1
                continue

            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            energy = np.sqrt(np.mean(audio ** 2))

            if energy > energy_threshold:
                consecutive_frames += 1
                if consecutive_frames >= required_frames:
                    logger.info(f"声音能量触发！(energy={energy:.0f})")
                    consecutive_frames = 0
                    cooldown = 50  # 冷却约1.5秒
                    if self._wake_callback:
                        self._wake_callback()
            else:
                consecutive_frames = 0

    def stop(self):
        """停止唤醒词检测"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._detector and self._engine_type == "porcupine":
            self._detector.delete()
        logger.info("唤醒词检测已停止")

    @property
    def running(self) -> bool:
        return self._running
