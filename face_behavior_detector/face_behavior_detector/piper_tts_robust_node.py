#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""piper_tts_robust_node.py -- Piper TTS 异步播报节点（可打断 + 播报状态发布）

与 piper_tts_node.py（笔记 54）的关系：
  - 完全独立的新节点，不修改、不依赖原节点代码
  - 订阅同一个 /ros_piper/speak，因此两者二选一运行，不要同时启动
  - 新增 /tts_speaking 发布、/tts_stop 订阅、进程访问加锁、合成超时保护

相对 piper_tts_node.py 的差异：
  1) 发布 /tts_speaking (Bool)：aplay 启动前 True，播放结束后 False
  2) 订阅 /tts_stop   (Bool)：收到 True 时立即终止当前 aplay，并清空队列
  3) current_process 访问加锁，避免 speak_cb 与 _play_worker 并发竞争
  4) piper 合成用 subprocess.run(timeout=15)，合成卡死不会阻塞 worker
  5) 播报开始/结束时在日志里显式打印，便于调试
"""
import os
import queue
import subprocess
import tempfile
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


class PiperTTSRobustNode(Node):
    def __init__(self):
        super().__init__("piper_tts_robust_node")

        # ---- 参数（与原节点保持一致，便于直接切换）----
        self.declare_parameter(
            "model_path",
            os.path.expanduser("~/.config/piper/models/zh_CN-huayan-medium.onnx"))
        self.declare_parameter("synth_timeout_s", 15.0)

        self.model = self.get_parameter("model_path").value
        self.synth_timeout = float(self.get_parameter("synth_timeout_s").value)

        if not os.path.exists(self.model):
            self.get_logger().error(f"Piper 模型不存在: {self.model}")

        # ---- ROS 接口 ----
        # 订阅与原节点相同，保证上游（robot_brain_robust_node）无需改代码
        self.create_subscription(String, "/ros_piper/speak", self.speak_cb, 10)
        # 新增：接收打断指令
        self.create_subscription(Bool, "/tts_stop", self.stop_cb, 10)
        # 新增：播报状态发布，供 voice_segment_node 闭麦
        self.pub_speaking = self.create_publisher(Bool, "/tts_speaking", 10)

        # ---- 内部状态 ----
        self.audio_queue = queue.Queue()
        self.current_process = None
        self._lock = threading.Lock()

        threading.Thread(target=self._play_worker, daemon=True).start()

        self.get_logger().info(
            f"🔊 Piper TTS Robust 就绪 | model={os.path.basename(self.model)} | "
            f"合成超时 {self.synth_timeout:.0f}s")

    # ------------------------------------------------------------------
    # 话题回调
    # ------------------------------------------------------------------
    def speak_cb(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return

        # 新消息进来时，如果正在播报，先打断旧的
        self._terminate_current()
        self.audio_queue.put(text)
        self.get_logger().info(f"📥 入队: {text}")

    def stop_cb(self, msg: Bool):
        if not msg.data:
            return
        self.get_logger().info("🛑 收到 /tts_stop，终止当前播报并清空队列")
        self._terminate_current()
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.task_done()
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    # 打断
    # ------------------------------------------------------------------
    def _terminate_current(self):
        with self._lock:
            proc = self.current_process
            self.current_process = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 播放 worker
    # ------------------------------------------------------------------
    def _play_worker(self):
        while True:
            text = self.audio_queue.get()
            if text is None:
                break

            tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            try:
                # 1) piper 合成（超时保护）
                synth = subprocess.run(
                    ["piper", "--model", self.model, "--output_file", tmp_wav],
                    input=text.encode("utf-8"),
                    capture_output=True,
                    timeout=self.synth_timeout,
                )
                if synth.returncode != 0:
                    err = synth.stderr.decode("utf-8", "ignore")[:200]
                    self.get_logger().error(f"piper 合成失败: {err}")
                    continue

                # 2) aplay 播放（锁内启动，避免与 stop_cb 竞争）
                with self._lock:
                    self.current_process = subprocess.Popen(
                        ["aplay", "-q", tmp_wav],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    proc = self.current_process

                self.pub_speaking.publish(Bool(data=True))
                self.get_logger().info(f"🔊 开始播报: {text}")

                proc.wait()
                self.get_logger().info("✅ 播报结束")
            except subprocess.TimeoutExpired:
                self.get_logger().error(f"piper 合成超时（>{self.synth_timeout:.0f}s），丢弃: {text[:30]}")
            except Exception as e:
                self.get_logger().error(f"TTS 失败: {type(e).__name__}: {e}")
            finally:
                with self._lock:
                    self.current_process = None
                self.pub_speaking.publish(Bool(data=False))
                if os.path.exists(tmp_wav):
                    try:
                        os.remove(tmp_wav)
                    except OSError:
                        pass
                self.audio_queue.task_done()


def main(args=None):
    rclpy.init(args=args)
    node = PiperTTSRobustNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
