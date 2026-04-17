#!/bin/bash
# King-Intent 语音助手 - Jetson Orin Nano Super 部署脚本
# 使用方法: bash scripts/setup_jetson.sh

set -e

echo "=========================================="
echo "  King-Intent 语音助手 - 部署脚本"
echo "  目标: Jetson Orin Nano Super"
echo "=========================================="

# 1. 系统依赖
echo ""
echo "[1/7] 安装系统依赖..."
sudo apt-get update
sudo apt-get install -y \
    python3-pip \
    portaudio19-dev \
    libsndfile1 \
    wget \
    git \
    cmake \
    build-essential

# 2. Python依赖
echo ""
echo "[2/7] 安装Python依赖..."
pip3 install -r requirements.txt

# 3. WebRTC VAD (轻量级，推荐)
echo ""
echo "[3/7] 安装WebRTC VAD..."
pip3 install webrtcvad || echo "WebRTC VAD 安装失败，将使用能量检测降级模式"

# 4. Sherpa-ONNX (ARM64唤醒词)
echo ""
echo "[4/7] 安装Sherpa-ONNX..."
if ! python3 -c "import sherpa_onnx" 2>/dev/null; then
    echo "正在安装Sherpa-ONNX (aarch64)..."
    SHERPA_VERSION="1.9.26"
    wget -q "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/sherpa-onnx-v${SHERPA_VERSION}-aarch64-linux-gnu-shared.tar.bz2" -O /tmp/sherpa-onnx.tar.bz2 2>/dev/null || {
        echo "预编译包下载失败，尝试pip安装..."
        pip3 install sherpa-onnx
    }
    if [ -f /tmp/sherpa-onnx.tar.bz2 ]; then
        tar xf /tmp/sherpa-onnx.tar.bz2 -C /tmp/
        pip3 install /tmp/sherpa-onnx-v${SHERPA_VERSION}-aarch64-linux-gnu-shared/sherpa_onnx*.whl 2>/dev/null || {
            echo "whl安装失败，尝试pip安装..."
            pip3 install sherpa-onnx
        }
        rm -f /tmp/sherpa-onnx.tar.bz2
    fi
else
    echo "Sherpa-ONNX 已安装，跳过"
fi

# 5. 下载唤醒词模型
echo ""
echo "[5/7] 下载唤醒词模型..."
MODEL_DIR="./models/wake_word"
mkdir -p "$MODEL_DIR"
if [ ! -f "$MODEL_DIR/encoder-epoch-12-avg-2-chunk-16k.onnx" ]; then
    echo "下载Sherpa-ONNX唤醒词模型..."
    wget -q "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-models.zip" -O /tmp/kws-models.zip 2>/dev/null || {
        echo "模型下载失败，请手动下载或使用能量检测模式"
    }
    if [ -f /tmp/kws-models.zip ]; then
        unzip -o /tmp/kws-models.zip -d /tmp/kws-models/
        cp -r /tmp/kws-models/sherpa-onnx-kws-models/* "$MODEL_DIR/" 2>/dev/null || true
        rm -f /tmp/kws-models.zip
        echo "唤醒词模型已下载到 $MODEL_DIR"
    fi
else
    echo "唤醒词模型已存在，跳过"
fi

# 创建默认唤醒词文件
if [ ! -f "$MODEL_DIR/xiaofei.txt" ]; then
    echo "xiaofei" > "$MODEL_DIR/xiaofei.txt"
    echo "创建唤醒词文件: $MODEL_DIR/xiaofei.txt"
fi

# 6. Intel RealSense D435 驱动
echo ""
echo "[6/7] 检查Intel RealSense驱动..."
if python3 -c "import pyrealsense2" 2>/dev/null; then
    echo "pyrealsense2 已安装"
else
    echo "安装RealSense SDK..."
    # Jetson上需要从源码编译或使用预编译包
    echo "注意: Jetson上安装RealSense SDK需要额外步骤"
    echo "参考: https://github.com/IntelRealSense/librealsense/blob/master/doc/installation_jetson.md"
    echo "尝试pip安装..."
    pip3 install pyrealsense2 || echo "pip安装失败，请参考上述文档手动安装"
fi

# 检查摄像头连接
if lsusb | grep -qi "Intel.*RealSense"; then
    echo "检测到RealSense摄像头已连接"
else
    echo "警告: 未检测到RealSense摄像头，请确认已连接USB"
fi

# 7. 创建必要目录
echo ""
echo "[7/7] 创建目录..."
mkdir -p logs
mkdir -p models/wake_word

# 验证安装
echo ""
echo "=========================================="
echo "  部署完成！安装验证:"
echo "=========================================="

python3 -c "
import sys
modules = {
    'numpy': 'numpy',
    'pyaudio': 'pyaudio',
    'yaml': 'pyyaml',
    'websockets': 'websockets',
    'openai': 'openai',
    'webrtcvad': 'webrtcvad',
}
for name, pkg in modules.items():
    try:
        __import__(name)
        print(f'  ✓ {pkg}')
    except ImportError:
        print(f'  ✗ {pkg} (未安装)')

try:
    import sherpa_onnx
    print('  ✓ sherpa-onnx')
except ImportError:
    print('  ✗ sherpa-onnx (唤醒词将使用能量检测降级模式)')

try:
    import pyrealsense2
    print('  ✓ pyrealsense2')
except ImportError:
    print('  ✗ pyrealsense2 (摄像头功能不可用)')

try:
    import torch
    print('  ✓ torch (Silero VAD可用)')
except ImportError:
    print('  - torch (Silero VAD不可用，使用WebRTC VAD)')
" 2>/dev/null

echo ""
echo "=========================================="
echo "  使用方法:"
echo "=========================================="
echo ""
echo "  1. 编辑配置:"
echo "     nano config.yaml"
echo "     填入火山引擎 ASR/TTS 的 app_id 和 token"
echo "     配置LLM模型 endpoint 和 model"
echo ""
echo "  2. 或使用环境变量:"
echo "     cp .env.example .env"
echo "     nano .env"
echo ""
echo "  3. 启动:"
echo "     python3 main.py                    # 默认配置"
echo "     python3 main.py -c my_config.yaml  # 自定义配置"
echo "     python3 main.py -v                 # 调试日志"
echo ""
echo "  4. 安装为系统服务:"
echo "     sudo bash scripts/install_service.sh"
echo ""
