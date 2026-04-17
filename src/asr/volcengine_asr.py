"""火山引擎流式ASR模块 - WebSocket实时语音识别

修复要点:
1. 使用独立 asyncio 事件循环运行在工作线程中（避免 asyncio.run 冲突）
2. 使用 asyncio.Queue 替代 threading.Queue 在 async 代码中
3. 线程间通过同步 Queue 桥接
"""

import json
import logging
import queue
import threading
import base64
import asyncio

logger = logging.getLogger(__name__)


class VolcengineASR:
    """火山引擎流式语音识别客户端"""

    def __init__(self, config):
        self.config = config.asr.volcengine
        self._running = False
        self._result_queue = queue.Queue()   # 线程安全，对外输出
        self._audio_queue = queue.Queue()    # 线程安全，外部写入音频
        self._thread = None
        self._loop = None                    # 工作线程的事件循环

    def start_streaming(self) -> queue.Queue:
        """
        启动流式识别会话
        返回: 音频输入队列，调用者往里放PCM数据
        """
        self._running = True
        self._audio_queue = queue.Queue()
        self._result_queue = queue.Queue()
        self._thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self._thread.start()
        return self._audio_queue

    def get_results(self) -> queue.Queue:
        """获取识别结果队列"""
        return self._result_queue

    def stop_streaming(self):
        """停止流式识别"""
        self._running = False
        self._audio_queue.put(None)  # 哨兵，通知工作线程结束
        if self._thread:
            self._thread.join(timeout=5.0)

    # ----------------------------------------------------------
    # 工作线程入口
    # ----------------------------------------------------------

    def _run_event_loop(self):
        """在工作线程中创建并运行 asyncio 事件循环"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._ws_session())
        except Exception as e:
            logger.error(f"ASR 会话异常: {e}", exc_info=True)
            self._result_queue.put({"type": "error", "text": str(e)})
        finally:
            self._loop.close()
            self._loop = None

    # ----------------------------------------------------------
    # WebSocket 通信
    # ----------------------------------------------------------

    def _build_url(self) -> str:
        """构建火山引擎ASR WebSocket URL"""
        app_id = self.config.app_id
        token = self.config.token
        cluster = self.config.cluster

        base_url = "wss://openspeech.bytedance.com/api/v1/asr"
        params = {
            "appid": app_id,
            "cluster": cluster,
            "token": token,
        }
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{base_url}?{query}"

    async def _ws_session(self):
        """完整的 WebSocket 会话"""
        import websockets

        url = self._build_url()
        logger.info(f"连接火山引擎ASR: {url[:80]}...")

        try:
            async with websockets.connect(url) as ws:
                # 发送初始配置
                config_msg = {
                    "header": {
                        "appid": self.config.app_id,
                        "cluster": self.config.cluster,
                    },
                    "payload": {
                        "model_params": {
                            "language": self.config.language,
                        },
                        "audio_params": {
                            "format": "pcm",
                            "sample_rate": 16000,
                            "channels": 1,
                            "bits": 16,
                        },
                    },
                }
                await ws.send(json.dumps(config_msg))
                logger.debug("ASR 配置已发送")

                # 并发收发
                send_task = asyncio.create_task(self._send_audio(ws))
                recv_task = asyncio.create_task(self._receive_results(ws))

                done, pending = await asyncio.wait(
                    [send_task, recv_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        except Exception as e:
            logger.error(f"ASR WebSocket 连接失败: {e}")
            self._result_queue.put({"type": "error", "text": str(e)})

    async def _send_audio(self, ws):
        """从同步队列读取音频数据，发送到 WebSocket"""
        while self._running:
            # 用 run_in_executor 将阻塞的 queue.get 变为非阻塞
            try:
                data = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self._audio_queue.get(timeout=0.1)
                )
            except queue.Empty:
                continue

            if data is None:
                # 发送结束信号
                end_msg = {
                    "header": {"message_id": "end", "appid": self.config.app_id},
                    "payload": {"audio_data": ""},
                }
                await ws.send(json.dumps(end_msg))
                logger.debug("ASR 音频发送完毕")
                break

            # 发送音频数据 (base64编码)
            audio_b64 = base64.b64encode(data).decode("utf-8")
            msg = {
                "header": {"message_id": "audio", "appid": self.config.app_id},
                "payload": {"audio_data": audio_b64},
            }
            await ws.send(json.dumps(msg))

    async def _receive_results(self, ws):
        """接收识别结果"""
        while self._running:
            try:
                response = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"ASR 接收错误: {e}")
                break

            try:
                result = json.loads(response)
                payload = result.get("payload", {})
                text = payload.get("result", "")
                is_final = payload.get("is_final", False)

                self._result_queue.put({
                    "type": "final" if is_final else "interim",
                    "text": text,
                })

                if is_final:
                    logger.info(f"ASR 最终结果: {text}")
                    break
            except json.JSONDecodeError:
                logger.warning(f"ASR 响应解析失败: {response[:100]}")


# ============================================================
# HTTP 非流式备选
# ============================================================

class VolcengineASRHTTP:
    """火山引擎HTTP ASR - 非流式备选方案"""

    def __init__(self, config):
        self.config = config.asr.volcengine

    def recognize(self, audio_data: bytes) -> str:
        """一次性识别完整音频"""
        import requests

        url = "https://openspeech.bytedance.com/api/v1/auc"
        audio_b64 = base64.b64encode(audio_data).decode("utf-8")

        payload = {
            "header": {
                "appid": self.config.app_id,
                "cluster": self.config.cluster,
            },
            "payload": {
                "model_params": {
                    "language": self.config.language,
                },
                "audio_params": {
                    "format": "pcm",
                    "sample_rate": 16000,
                },
                "audio_data": audio_b64,
            },
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer;{self.config.token}",
        }

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            result = resp.json()
            return result.get("payload", {}).get("result", "")
        except Exception as e:
            logger.error(f"ASR HTTP 识别失败: {e}")
            return ""


# ============================================================
# 统一引擎封装
# ============================================================

class ASREngine:
    """ASR引擎封装 - 统一接口"""

    def __init__(self, config):
        self.config = config
        self.provider = config.asr.provider

    def create_streaming(self) -> VolcengineASR:
        """创建流式ASR会话"""
        if self.provider == "volcengine":
            return VolcengineASR(self.config)
        raise ValueError(f"不支持的ASR提供商: {self.provider}")

    def recognize_once(self, audio_data: bytes) -> str:
        """一次性识别"""
        if self.provider == "volcengine":
            client = VolcengineASRHTTP(self.config)
            return client.recognize(audio_data)
        raise ValueError(f"不支持的ASR提供商: {self.provider}")
