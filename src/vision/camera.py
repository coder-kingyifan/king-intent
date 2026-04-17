"""Intel RealSense D435 摄像头模块 - RGB图像采集 + 深度数据

功能:
1. 采集RGB图像（用于LLM视觉理解）
2. 采集深度数据（可选，用于距离感知）
3. 图像编码为base64，供多模态LLM使用
4. 支持Jetson Orin Nano Super
"""

import base64
import io
import logging
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)


class RealSenseCamera:
    """Intel RealSense D435 摄像头封装"""

    def __init__(self, config=None):
        self.config = config
        self._pipeline = None
        self._profile = None
        self._lock = threading.Lock()
        self._started = False

        # 默认参数
        self._width = 640
        self._height = 480
        self._fps = 15
        self._enable_depth = False

        if config and hasattr(config, 'vision'):
            self._width = getattr(config.vision, 'width', 640)
            self._height = getattr(config.vision, 'height', 480)
            self._fps = getattr(config.vision, 'fps', 15)
            self._enable_depth = getattr(config.vision, 'enable_depth', False)

    def start(self):
        """启动摄像头"""
        try:
            import pyrealsense2 as rs
        except ImportError:
            logger.error("pyrealsense2 未安装，请运行: pip install pyrealsense2")
            logger.info("Jetson上安装: 参考 https://github.com/IntelRealSense/librealsense/blob/master/doc/installation_jetson.md")
            return False

        try:
            self._pipeline = rs.pipeline()
            config = rs.config()

            # RGB流
            config.enable_stream(
                rs.stream.color,
                self._width, self._height,
                rs.format.bgr8, self._fps
            )

            # 深度流（可选）
            if self._enable_depth:
                config.enable_stream(
                    rs.stream.depth,
                    self._width, self._height,
                    rs.format.z16, self._fps
                )

            self._profile = self._pipeline.start(config)

            # 自动曝光预热
            for _ in range(5):
                self._pipeline.wait_for_frames()

            self._started = True
            logger.info(f"D435 摄像头已启动: {self._width}x{self._height} @ {self._fps}fps")
            return True

        except Exception as e:
            logger.error(f"D435 摄像头启动失败: {e}")
            logger.info("请检查: 1) 摄像头已连接 2) realsense-sdk已安装 3) USB权限")
            self._pipeline = None
            return False

    def stop(self):
        """停止摄像头"""
        if self._pipeline:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
        self._started = False
        logger.info("D435 摄像头已停止")

    def capture_frame(self) -> np.ndarray | None:
        """
        采集一帧RGB图像
        返回: numpy数组 (H, W, 3) BGR格式，失败返回None
        """
        if not self._started or not self._pipeline:
            return None

        with self._lock:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=3000)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    return None
                return np.asanyarray(color_frame.get_data())
            except Exception as e:
                logger.error(f"采集图像失败: {e}")
                return None

    def capture_depth_frame(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        采集一帧RGB + 深度图像
        返回: (color_image, depth_image) 或 (None, None)
        """
        if not self._started or not self._pipeline:
            return None, None

        with self._lock:
            try:
                import pyrealsense2 as rs
                frames = self._pipeline.wait_for_frames(timeout_ms=3000)

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                color_image = np.asanyarray(color_frame.get_data()) if color_frame else None
                depth_image = np.asanyarray(depth_frame.get_data()) if depth_frame else None

                return color_image, depth_image
            except Exception as e:
                logger.error(f"采集图像失败: {e}")
                return None, None

    def capture_base64(self, quality: int = 85, max_size: int = 512) -> str | None:
        """
        采集一帧图像并编码为base64 JPEG
        - quality: JPEG质量 (1-100)
        - max_size: 最大边长，超过则缩放
        返回: base64编码字符串，失败返回None
        """
        frame = self.capture_frame()
        if frame is None:
            return None

        return self._encode_base64(frame, quality, max_size)

    @staticmethod
    def _encode_base64(image: np.ndarray, quality: int = 85, max_size: int = 512) -> str:
        """将numpy图像编码为base64 JPEG"""
        try:
            from PIL import Image
        except ImportError:
            # 降级：使用OpenCV
            return RealSenseCamera._encode_base64_cv2(image, quality, max_size)

        # 缩放
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image = np.array(Image.fromarray(image).resize((new_w, new_h)))

        # 编码
        img = Image.fromarray(image)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _encode_base64_cv2(image: np.ndarray, quality: int = 85, max_size: int = 512) -> str:
        """使用OpenCV编码base64"""
        import cv2

        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))

        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, encoded = cv2.imencode('.jpg', image, encode_param)
        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    def get_distance(self, x: int = None, y: int = None) -> float | None:
        """
        获取指定像素点的距离（米）
        需要启用深度流
        """
        if not self._enable_depth:
            return None

        _, depth = self.capture_depth_frame()
        if depth is None:
            return None

        if x is None:
            x = depth.shape[1] // 2
        if y is None:
            y = depth.shape[0] // 2

        try:
            import pyrealsense2 as rs
            depth_sensor = self._profile.get_device().first_depth_sensor()
            depth_scale = depth_sensor.get_depth_scale()
            distance = depth[y, x] * depth_scale
            return float(distance)
        except Exception:
            return None

    @property
    def is_available(self) -> bool:
        """摄像头是否可用"""
        return self._started and self._pipeline is not None
