"""配置管理模块 - 加载和管理YAML配置，支持环境变量覆盖"""

import os
import logging
import dataclasses
import yaml
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# 配置数据类
# ============================================================

@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 480          # 30ms @ 16kHz
    input_device: Optional[int] = None
    output_device: Optional[int] = None


@dataclass
class VisionConfig:
    enabled: bool = True
    width: int = 640
    height: int = 480
    fps: int = 15
    enable_depth: bool = False
    auto_capture: bool = True
    image_quality: int = 80
    max_image_size: int = 512


@dataclass
class SherpaOnnxConfig:
    model_dir: str = "./models/wake_word"
    keyword: str = "xiaofei"
    sensitivity: float = 0.5


@dataclass
class PorcupineConfig:
    access_key: str = ""
    keyword_paths: list = field(default_factory=list)


@dataclass
class WakeWordConfig:
    engine: str = "sherpa_onnx"
    sherpa_onnx: SherpaOnnxConfig = field(default_factory=SherpaOnnxConfig)
    porcupine: PorcupineConfig = field(default_factory=PorcupineConfig)


@dataclass
class VolcengineASRConfig:
    app_id: str = ""
    token: str = ""
    cluster: str = "volcengine_streaming_common"
    language: str = "zh-CN"
    streaming: bool = True
    interim_results: bool = True


@dataclass
class ASRConfig:
    provider: str = "volcengine"
    volcengine: VolcengineASRConfig = field(default_factory=VolcengineASRConfig)


@dataclass
class LLMRouteConfig:
    name: str = ""
    description: str = ""
    endpoint: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen2:7b"
    system_prompt: str = "你是一个智能语音助手，回答要简洁。"
    keywords: list = field(default_factory=list)
    vision: bool = False


@dataclass
class LLMConfig:
    default_model: str = "model-a"
    routing: list = field(default_factory=list)   # List[LLMRouteConfig]
    max_tokens: int = 256
    temperature: float = 0.7
    stream: bool = True


@dataclass
class VolcengineTTSConfig:
    app_id: str = ""
    access_token: str = ""
    speaker_id: str = "zh_female_tianmeixiaoyuan"
    speed: float = 1.0
    volume: float = 1.0
    pitch: float = 1.0
    streaming: bool = True
    sample_rate: int = 24000


@dataclass
class TTSConfig:
    provider: str = "volcengine"
    volcengine: VolcengineTTSConfig = field(default_factory=VolcengineTTSConfig)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "./logs/king-intent.log"


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ============================================================
# 环境变量覆盖映射
# ============================================================

_ENV_OVERRIDES = {
    "VOLCENGINE_ASR_APP_ID":       ("asr", "volcengine", "app_id"),
    "VOLCENGINE_ASR_TOKEN":        ("asr", "volcengine", "token"),
    "VOLCENGINE_TTS_APP_ID":       ("tts", "volcengine", "app_id"),
    "VOLCENGINE_TTS_ACCESS_TOKEN": ("tts", "volcengine", "access_token"),
    "LLM_API_KEY":                 ("llm",),
    "LLM_ENDPOINT":                ("llm",),
}


def _apply_env_overrides(config: AppConfig):
    """用环境变量覆盖配置中的敏感字段"""
    for env_key, path in _ENV_OVERRIDES.items():
        env_val = os.environ.get(env_key)
        if not env_val:
            continue

        obj = config
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break

        if obj is None:
            continue

        if isinstance(obj, list):
            continue

        if path == ("llm",):
            if env_key == "LLM_API_KEY":
                for route in config.llm.routing:
                    route.api_key = env_val
                logger.debug(f"环境变量 {env_key} 已覆盖所有路由的 api_key")
            elif env_key == "LLM_ENDPOINT":
                for route in config.llm.routing:
                    route.endpoint = env_val
                logger.debug(f"环境变量 {env_key} 已覆盖所有路由的 endpoint")
            continue

        field_name = path[-1]
        if dataclasses.is_dataclass(obj):
            if hasattr(obj, field_name):
                setattr(obj, field_name, env_val)
                logger.debug(f"环境变量 {env_key} 已覆盖 {'.'.join(path)}")


# ============================================================
# 字典 → dataclass 转换
# ============================================================

_LIST_ITEM_TYPES = {
    "routing": LLMRouteConfig,
}


def _dict_to_dataclass(cls, data: dict):
    """递归地将字典转换为dataclass"""
    if not isinstance(data, dict):
        return data

    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    kwargs = {}

    for field_name, field_type in field_types.items():
        if field_name not in data:
            continue

        value = data[field_name]

        if dataclasses.is_dataclass(field_type):
            kwargs[field_name] = _dict_to_dataclass(field_type, value)

        elif hasattr(field_type, '__origin__') and field_type.__origin__ is list:
            item_cls = _LIST_ITEM_TYPES.get(field_name)
            if item_cls and isinstance(value, list) and value and isinstance(value[0], dict):
                kwargs[field_name] = [_dict_to_dataclass(item_cls, item) for item in value]
            else:
                kwargs[field_name] = value
        else:
            kwargs[field_name] = value

    return cls(**kwargs)


# ============================================================
# 加载入口
# ============================================================

def load_config(config_path: str = "config.yaml") -> AppConfig:
    """加载YAML配置文件，支持环境变量覆盖"""
    env_path = os.environ.get("KING_INTENT_CONFIG", "")
    if env_path:
        config_path = env_path

    if not os.path.exists(config_path):
        logger.warning(f"配置文件 {config_path} 不存在，使用默认配置")
        config = AppConfig()
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        config = _dict_to_dataclass(AppConfig, data)

    _apply_env_overrides(config)

    return config
