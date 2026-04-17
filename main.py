"""King-Intent 语音助手 - 主入口"""

import argparse
import logging
import os
import signal
import sys

from src.config.manager import load_config
from src.pipeline.assistant import VoiceAssistantPipeline


def load_dotenv():
    """加载 .env 文件到环境变量（简单实现，无需python-dotenv）"""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                # 不覆盖已存在的环境变量
                if key and key not in os.environ:
                    os.environ[key] = value


def setup_logging(config):
    """配置日志"""
    log_config = config.logging
    log_dir = os.path.dirname(log_config.file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    try:
        import colorlog
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(colorlog.ColoredFormatter(
            "%(asctime)s [%(log_color)s%(levelname)s%(reset)s] %(name)s: %(message)s",
            log_colors={
                "DEBUG": "cyan", "INFO": "green", "WARNING": "yellow",
                "ERROR": "red", "CRITICAL": "bold_red",
            },
        ))
    except ImportError:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))

    handlers = [handler]
    if log_config.file:
        handlers.append(logging.FileHandler(log_config.file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, log_config.level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def main():
    # 加载 .env 文件
    load_dotenv()

    parser = argparse.ArgumentParser(description="King-Intent 语音助手")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 配置日志
    if args.verbose:
        config.logging.level = "DEBUG"
    setup_logging(config)

    logger = logging.getLogger("main")
    logger.info("King-Intent 语音助手启动中...")

    # 创建Pipeline
    pipeline = VoiceAssistantPipeline(config)

    # 信号处理 - 优雅退出
    def signal_handler(sig, frame):
        logger.info("收到退出信号，正在停止...")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 启动
    try:
        pipeline.start()

        # 主线程保持运行
        while True:
            import time
            time.sleep(1)

    except KeyboardInterrupt:
        logger.info("用户中断，正在停止...")
    except Exception as e:
        logger.error(f"运行错误: {e}", exc_info=True)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
