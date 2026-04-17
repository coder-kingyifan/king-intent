# King-Intent 语音助手

基于 Jetson Orin Nano Super 的离线/半离线语音助手，支持语音唤醒、视觉理解、多模型路由、流式对话。

## 架构

```
唤醒词 → 录音(VAD) → ASR(火山引擎) → LLM(多模型路由+视觉) → TTS(火山引擎) → 播放
                                    ↑
                              D435 摄像头(视觉理解)
```

**核心优化**：LLM 流式输出，每凑够一个完整句子就送去 TTS，实现**边生成边播放**，大幅降低首字延迟。

## 功能

| 功能 | 说明 |
|------|------|
| 语音唤醒 | Sherpa-ONNX 离线唤醒词，降级到能量检测 |
| VAD | Silero VAD / WebRTC VAD / 能量检测，三级降级 |
| ASR | 火山引擎流式语音识别，支持中间结果 |
| LLM | OpenAI 兼容协议，支持 Ollama/vLLM/任意兼容服务 |
| 多模型路由 | 关键词自动路由到不同模型（通用/技术/视觉） |
| 视觉理解 | D435 摄像头拍照，发送给视觉模型（如 LLaVA） |
| TTS | 火山引擎文本转语音，按句流式合成 |
| 打断 | 播放中说出唤醒词可打断当前播放 |
| 流式 | LLM→TTS→播放 全链路流式，最小化响应延迟 |

## 目录结构

```
king-intent/
├── main.py                  # 主入口
├── config.yaml              # 配置文件
├── requirements.txt         # Python 依赖
├── .env.example             # 环境变量模板
├── src/
│   ├── config/manager.py    # 配置管理（YAML + 环境变量覆盖）
│   ├── audio_input/         # 麦克风采集 + VAD
│   ├── wake_word/           # 唤醒词检测
│   ├── asr/                 # 火山引擎 ASR
│   ├── llm/                 # LLM 客户端 + 路由 + 句子分割
│   ├── tts/                 # 火山引擎 TTS
│   ├── audio_output/        # 音频播放
│   ├── vision/              # D435 摄像头
│   └── pipeline/            # 全链路编排
├── scripts/
│   ├── setup_jetson.sh      # Jetson 部署脚本
│   └── install_service.sh   # systemd 服务安装
├── tests/                   # 单元测试
└── models/wake_word/        # 唤醒词模型文件
```

## 快速开始

### 1. 部署（Jetson Orin Nano Super）

```bash
# 一键部署
bash scripts/setup_jetson.sh
```

脚本会自动安装：
- 系统依赖（PortAudio 等）
- Python 包
- WebRTC VAD（轻量级语音活动检测）
- Sherpa-ONNX（离线唤醒词，ARM64 预编译包）
- 唤醒词模型文件
- Intel RealSense SDK（D435 摄像头）

### 2. 配置

编辑 `config.yaml`，填入你的 API 凭证：

```yaml
# 火山引擎 ASR
asr:
  volcengine:
    app_id: "你的app_id"
    token: "你的token"

# 火山引擎 TTS
tts:
  volcengine:
    app_id: "你的app_id"
    access_token: "你的access_token"

# LLM - 默认使用 Ollama
llm:
  routing:
    - name: "model-a"
      endpoint: "http://localhost:11434/v1"
      model: "qwen2:7b"
    - name: "model-vision"
      endpoint: "http://localhost:11434/v1"
      model: "llava:7b"
      vision: true
```

或使用环境变量（不修改配置文件）：

```bash
cp .env.example .env
# 编辑 .env 填入凭证
```

### 3. 启动 Ollama

```bash
# 安装 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 拉取模型
ollama pull qwen2:7b      # 通用对话模型
ollama pull llava:7b      # 视觉理解模型

# 启动服务
ollama serve
```

### 4. 运行

```bash
# 直接运行
python3 main.py

# 调试模式
python3 main.py -v

# 自定义配置
python3 main.py -c my_config.yaml

# 安装为系统服务（开机自启）
sudo bash scripts/install_service.sh
```

## 配置说明

### 音频

| 参数 | 默认 | 说明 |
|------|------|------|
| `audio.sample_rate` | 16000 | 采样率 |
| `audio.channels` | 1 | 声道数 |
| `audio.chunk_size` | 480 | 每帧采样数（30ms@16kHz） |
| `audio.input_device` | null | 麦克风设备索引，null=默认 |
| `audio.output_device` | null | 喇叭设备索引，null=默认 |

### 摄像头

| 参数 | 默认 | 说明 |
|------|------|------|
| `vision.enabled` | true | 启用摄像头 |
| `vision.width` | 640 | 分辨率宽度 |
| `vision.height` | 480 | 分辨率高度 |
| `vision.fps` | 15 | 帧率 |
| `vision.auto_capture` | true | 唤醒后自动拍照 |
| `vision.image_quality` | 80 | JPEG 质量 |
| `vision.max_image_size` | 512 | 图像最大边长（像素） |

### 唤醒词

| 参数 | 默认 | 说明 |
|------|------|------|
| `wake_word.engine` | sherpa_onnx | 引擎：sherpa_onnx / porcupine / energy |
| `wake_word.sherpa_onnx.keyword` | xiaofei | 唤醒词名称 |
| `wake_word.sherpa_onnx.sensitivity` | 0.5 | 灵敏度（0-1） |

**降级策略**：Sherpa-ONNX 不可用时自动降级到能量检测模式（大声说话即可触发）。

### LLM 路由

支持配置多个模型，根据关键词自动路由：

```yaml
llm:
  default_model: "model-a"
  routing:
    - name: "model-a"          # 通用模型
      model: "qwen2:7b"
      keywords: []             # 空列表 = 默认路由

    - name: "model-vision"     # 视觉模型
      model: "llava:7b"
      vision: true             # 标记为视觉模型
      keywords: ["看", "看到", "这是什么"]

    - name: "model-b"          # 技术模型
      model: "qwen2:7b"
      keywords: ["代码", "编程", "技术"]
```

路由规则：
1. 有图像时 → 优先路由到 `vision: true` 的模型
2. 用户输入包含关键词 → 路由到对应模型
3. 无匹配 → 使用 `default_model`

### TTS

| 参数 | 默认 | 说明 |
|------|------|------|
| `tts.volcengine.speaker_id` | zh_female_tianmeixiaoyuan | 音色 |
| `tts.volcengine.speed` | 1.0 | 语速 |
| `tts.volcengine.sample_rate` | 24000 | 输出采样率 |

## VAD 降级策略

| 优先级 | 引擎 | 依赖 | 说明 |
|--------|------|------|------|
| 1 | Silero VAD | torch | 高精度，Jetson 通常已预装 torch |
| 2 | WebRTC VAD | webrtcvad | 轻量级，无 torch 依赖，推荐 Jetson |
| 3 | 能量检测 | 无 | 最简降级，检测声音能量超过阈值 |

## 打断机制

播放过程中说出唤醒词可打断当前播放，立即重新进入监听状态。实现方式：
- 播放期间音频分发器同时将音频送入唤醒词检测队列
- 检测到唤醒词后立即停止 TTS/播放
- 重新开始录音

## 环境变量

| 变量 | 说明 |
|------|------|
| `VOLCENGINE_ASR_APP_ID` | 火山引擎 ASR App ID |
| `VOLCENGINE_ASR_TOKEN` | 火山引擎 ASR Token |
| `VOLCENGINE_TTS_APP_ID` | 火山引擎 TTS App ID |
| `VOLCENGINE_TTS_ACCESS_TOKEN` | 火山引擎 TTS Access Token |
| `LLM_API_KEY` | 覆盖所有路由的 API Key |
| `LLM_ENDPOINT` | 覆盖所有路由的 Endpoint |
| `KING_INTENT_CONFIG` | 配置文件路径 |

## 测试

```bash
pip install pytest
pytest tests/ -v
```

## 硬件要求

- **计算**: Jetson Orin Nano Super (8GB/16GB)
- **摄像头**: Intel RealSense D435（可选，无摄像头也可运行）
- **麦克风**: USB 麦克风或 3.5mm 麦克风
- **喇叭**: 3.5mm 音频输出或 USB 喇叭

## 常见问题

### 唤醒词不生效

1. 检查 `models/wake_word/` 目录下是否有模型文件
2. 如果没有 Sherpa-ONNX 模型，系统会自动降级到能量检测模式
3. 能量检测模式下，大声说话即可触发

### 摄像头不可用

1. 确认 D435 已连接：`lsusb | grep Intel`
2. 确认 RealSense SDK 已安装：`python3 -c "import pyrealsense2"`
3. Jetson 安装参考：[librealsense Jetson 文档](https://github.com/IntelRealSense/librealsense/blob/master/doc/installation_jetson.md)
4. 摄像头不可用不影响语音功能

### 音频设备问题

```bash
# 查看音频设备
python3 -c "import pyaudio; pa=pyaudio.PyAudio(); [print(i, pa.get_device_info_by_index(i)['name']) for i in range(pa.get_device_count())]"
```

在 `config.yaml` 中设置 `audio.input_device` 和 `audio.output_device` 为对应索引。

### Ollama 连接失败

1. 确认 Ollama 正在运行：`ollama serve`
2. 确认模型已拉取：`ollama list`
3. 测试连接：`curl http://localhost:11434/v1/models`

## License

MIT
