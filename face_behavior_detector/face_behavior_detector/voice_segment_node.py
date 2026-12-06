#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_segment_node.py -- Silero VAD 分段，发布 /voice/segment (16k float32 mono)

三处保险：
  1) 启动时探测 processed_mic 是否存在，不存在回退默认输入设备，不静默崩溃；
  2) 子线程异常写入 _fatal_error，主线程定时检查后 raise，避免节点"活着但没声"；
  3) TTS 播报期间闭麦：丢弃音频、清空 VAD 与余数缓冲，切断"音箱 -> 麦克风 -> ASR"自激环。
"""
import os
import queue
import threading
import time

import numpy as np
import rclpy
import sherpa_onnx
import sounddevice as sd
from scipy import signal
from rclpy.node import Node
from std_msgs.msg import Bool, Float32MultiArray

VAD_WINDOW_SIZE = 512   # Silero VAD 固定窗口：16 kHz 下 32 ms


class VoiceSegmentNode(Node):
    def __init__(self):
        super().__init__("voice_segment_node")
        self.declare_parameter("vad_model", os.path.expanduser("~/models/vad/silero_vad.onnx"))
        self.declare_parameter("device", "processed_mic")
        self.declare_parameter("device_sr", 48000)
        self.declare_parameter("target_sr", 16000)
        self.declare_parameter("min_silence_s", 0.45)
        self.declare_parameter("min_speech_s", 0.25)

        vad_model = self.get_parameter("vad_model").value
        self.device_sr = int(self.get_parameter("device_sr").value)
        self.target_sr = int(self.get_parameter("target_sr").value)

        # ---- 设备探测：名字不存在就回退默认输入 ----
        self.device = self._resolve_device(self.get_parameter("device").value)

        # ---- 保存 config，供 _drop_backlog 里重建 VAD 用 ----
        self._vad_config = sherpa_onnx.VadModelConfig()
        self._vad_config.silero_vad.model = vad_model
        self._vad_config.silero_vad.threshold = 0.5
        self._vad_config.silero_vad.min_silence_duration = float(
            self.get_parameter("min_silence_s").value)
        self._vad_config.silero_vad.min_speech_duration = float(
            self.get_parameter("min_speech_s").value)
        self._vad_config.sample_rate = self.target_sr
        self._vad_config.num_threads = 1
        self.vad = sherpa_onnx.VoiceActivityDetector(
            self._vad_config, buffer_size_in_seconds=30)

        self.pub = self.create_publisher(Float32MultiArray, "/voice/segment", 10)
        self.q = queue.Queue()
        self._resample = (self.device_sr != self.target_sr)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._fatal_error = None

        # ---- TTS 播放期间闭麦（切断自激环）----
        self.tts_speaking = False
        self._gate_until = 0.0
        self.create_subscription(Bool, "/tts_speaking", self._cb_tts, 10)

        threading.Thread(target=self._loop, daemon=True).start()
        self.create_timer(1.0, self._check_fatal)

        self.get_logger().info(
            f"🎙️ VAD 分段就绪 | device={self.device} | {self.device_sr}→{self.target_sr}")

    # ------------------------------------------------------------------
    def _resolve_device(self, name: str):
        try:
            sd.query_devices(name, kind="input")
            self.get_logger().info(f"✅ 找到输入设备: {name}")
            return name
        except Exception:
            self.get_logger().warn(
                f"⚠️ 设备 '{name}' 不存在（AEC 可能未加载或被 PipeWire 抢占），回退默认输入设备")
            return None          # None = sounddevice 默认输入

    def _check_fatal(self):
        if self._fatal_error is not None:
            err = self._fatal_error
            self._fatal_error = None
            raise RuntimeError(f"VAD 线程已死: {err}")

    # ------------------------------------------------------------------
    def _cb_tts(self, msg: Bool):
        speaking = bool(msg.data)
        if self.tts_speaking and not speaking:
            self._gate_until = time.time() + 0.25
        self.tts_speaking = speaking

    def _cb(self, indata, frames, t, status):
        x = indata[:, 0].copy()
        if self._resample:
            x = signal.resample_poly(x, self.target_sr, self.device_sr).astype(np.float32)
        self.q.put(x)

    def _feed_vad(self, pcm: np.ndarray):
        """严格按 512 样本分帧，余数留到下一块"""
        x = np.concatenate([self._buffer, pcm]) if len(self._buffer) else pcm
        n = len(x) // VAD_WINDOW_SIZE
        for i in range(n):
            self.vad.accept_waveform(x[i * VAD_WINDOW_SIZE:(i + 1) * VAD_WINDOW_SIZE])
        self._buffer = x[n * VAD_WINDOW_SIZE:].copy()

    def _drop_backlog(self):
        """丢弃积压音频 + 清空 VAD 状态，防止 TTS 声音被拼进下一段"""
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._buffer = np.zeros(0, dtype=np.float32)
        try:
            self.vad.reset()
        except AttributeError:
            # 老版本没有 reset()，重建实例，避免 TTS 尾音残留在内部状态
            self.vad = sherpa_onnx.VoiceActivityDetector(
                self._vad_config, buffer_size_in_seconds=30)

    def _loop(self):
        try:
            with sd.InputStream(device=self.device, channels=1, samplerate=self.device_sr,
                                dtype="float32", blocksize=1600, callback=self._cb):
                while rclpy.ok():
                    try:
                        block = self.q.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    # 闭麦窗口：TTS 正在播报，或播报刚结束的 250ms 内
                    if self.tts_speaking or time.time() < self._gate_until:
                        self._drop_backlog()
                        continue

                    self._feed_vad(block)
                    while not self.vad.empty():
                        seg = self.vad.front
                        samples = np.asarray(seg.samples, dtype=np.float32)
                        if len(samples) >= self.target_sr * 0.25:
                            msg = Float32MultiArray()
                            msg.data = samples.tolist()
                            self.pub.publish(msg)
                            self.get_logger().info(
                                f"🔊 发布语音段 {len(samples)/self.target_sr:.2f}s")
                        self.vad.pop()
        except Exception as e:
            self._fatal_error = e
            self.get_logger().error(f"❌ VAD 线程异常退出: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = VoiceSegmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
