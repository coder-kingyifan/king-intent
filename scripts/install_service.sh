#!/bin/bash
# King-Intent 语音助手 - 安装为 systemd 服务
# 使用方法: sudo bash scripts/install_service.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(dirname "$SCRIPT_DIR")"
SERVICE_NAME="king-intent"

echo "安装 King-Intent 为系统服务..."
echo "应用目录: $APP_DIR"

# 创建服务文件
cat > /tmp/${SERVICE_NAME}.service << EOF
[Unit]
Description=King-Intent Voice Assistant
After=network.target sound.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
ExecStart=/usr/bin/python3 $APP_DIR/main.py
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

# 环境变量
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

# 安装
sudo cp /tmp/${SERVICE_NAME}.service /etc/systemd/system/
rm -f /tmp/${SERVICE_NAME}.service

sudo systemctl daemon-reload
sudo systemctl enable ${SERVICE_NAME}

echo ""
echo "服务已安装！"
echo ""
echo "  启动:   sudo systemctl start ${SERVICE_NAME}"
echo "  停止:   sudo systemctl stop ${SERVICE_NAME}"
echo "  状态:   sudo systemctl status ${SERVICE_NAME}"
echo "  日志:   journalctl -u ${SERVICE_NAME} -f"
echo "  开机启动: 已启用"