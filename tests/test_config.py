"""单元测试 - 配置管理"""

import os
import tempfile
import pytest

from src.config.manager import (
    AppConfig, AudioConfig, VisionConfig, LLMConfig, LLMRouteConfig,
    load_config, _dict_to_dataclass, _apply_env_overrides,
)


class TestConfigLoad:
    """配置加载测试"""

    def test_load_default_config(self):
        """不存在的配置文件应返回默认配置"""
        config = load_config("/nonexistent/config.yaml")
        assert isinstance(config, AppConfig)
        assert config.audio.sample_rate == 16000
        assert config.vision.enabled is True

    def test_load_yaml_config(self):
        """从YAML文件加载配置"""
        yaml_content = """
audio:
  sample_rate: 8000
  channels: 2
vision:
  enabled: false
  width: 320
llm:
  default_model: "test-model"
  routing:
    - name: "test"
      endpoint: "http://test:8080/v1"
      model: "test-model"
      vision: true
      keywords: ["test", "测试"]
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            config = load_config(f.name)

        os.unlink(f.name)

        assert config.audio.sample_rate == 8000
        assert config.audio.channels == 2
        assert config.vision.enabled is False
        assert config.vision.width == 320
        assert config.llm.default_model == "test-model"
        assert len(config.llm.routing) == 1
        assert config.llm.routing[0].name == "test"
        assert config.llm.routing[0].vision is True
        assert "测试" in config.llm.routing[0].keywords


class TestEnvOverrides:
    """环境变量覆盖测试"""

    def test_override_asr_app_id(self):
        """环境变量覆盖ASR app_id"""
        config = AppConfig()
        os.environ["VOLCENGINE_ASR_APP_ID"] = "test_app_id"
        try:
            _apply_env_overrides(config)
            assert config.asr.volcengine.app_id == "test_app_id"
        finally:
            del os.environ["VOLCENGINE_ASR_APP_ID"]

    def test_override_llm_api_key(self):
        """环境变量覆盖所有路由的api_key"""
        config = AppConfig()
        config.llm.routing = [
            LLMRouteConfig(name="a", api_key="old_key"),
            LLMRouteConfig(name="b", api_key="old_key"),
        ]
        os.environ["LLM_API_KEY"] = "new_key"
        try:
            _apply_env_overrides(config)
            assert config.llm.routing[0].api_key == "new_key"
            assert config.llm.routing[1].api_key == "new_key"
        finally:
            del os.environ["LLM_API_KEY"]

    def test_no_override_when_env_empty(self):
        """环境变量为空时不覆盖"""
        config = AppConfig()
        config.asr.volcengine.app_id = "original"
        # 确保环境变量不存在
        os.environ.pop("VOLCENGINE_ASR_APP_ID", None)
        _apply_env_overrides(config)
        assert config.asr.volcengine.app_id == "original"


class TestDictToDataclass:
    """字典转dataclass测试"""

    def test_simple_conversion(self):
        """简单转换"""
        data = {"sample_rate": 8000, "channels": 2}
        result = _dict_to_dataclass(AudioConfig, data)
        assert result.sample_rate == 8000
        assert result.channels == 2

    def test_nested_conversion(self):
        """嵌套转换"""
        data = {
            "audio": {"sample_rate": 48000},
            "vision": {"enabled": False, "width": 1920},
        }
        result = _dict_to_dataclass(AppConfig, data)
        assert result.audio.sample_rate == 48000
        assert result.vision.enabled is False
        assert result.vision.width == 1920

    def test_list_conversion(self):
        """列表转换（LLM路由）"""
        data = {
            "routing": [
                {"name": "a", "model": "m1", "keywords": ["k1"]},
                {"name": "b", "model": "m2", "vision": True},
            ]
        }
        result = _dict_to_dataclass(LLMConfig, data)
        assert len(result.routing) == 2
        assert result.routing[0].name == "a"
        assert result.routing[1].vision is True