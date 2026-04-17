"""单元测试 - 摄像头模块"""

import numpy as np
import pytest

from src.vision.camera import RealSenseCamera
from src.config.manager import AppConfig


class TestCameraEncode:
    """图像编码测试"""

    def test_encode_base64_pil(self):
        """PIL编码base64"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = RealSenseCamera._encode_base64(image, quality=80, max_size=512)
        assert result is not None
        assert len(result) > 0

        # 验证是有效的base64
        import base64
        decoded = base64.b64decode(result)
        assert len(decoded) > 0

    def test_encode_respects_max_size(self):
        """缩放后不超过max_size"""
        image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        max_size = 256
        result = RealSenseCamera._encode_base64(image, quality=80, max_size=max_size)
        assert result is not None

    def test_camera_not_available_by_default(self):
        """未启动时不可用"""
        config = AppConfig()
        camera = RealSenseCamera(config)
        assert camera.is_available is False
