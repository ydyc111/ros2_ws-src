#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""piper_tts_node.py (v6) -- 文本转语音：常驻模型 + 分句流播 + 可打断

相对 v5 的改动（对应诊断报告 P11 + 自激/打断修复）：
  1. Piper 模型常驻内存（v5 每条都起一次 subprocess，每次都要重新加载 onnx）
  2. 按标点分句，合成一句播一句 —— 首字延迟从"整段合成完"降到"第一句合成完"
  3. /tts_stop 打断：立即终止播放并作废剩余句子（配合语音节点的唤醒词打断）
  4. 代际号（gen）：合成期间被打断，成品直接丢弃，不会播"过时的话"
  5. 播放进程用锁保护，消除"播一半就断"的竞态
  6. 三条合成路径自动降级：piper 1.3 API -> 1.2 API -> CLI subprocess
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

# 可选依赖：装不上就走 CLI 回退
try:
    from piper import PiperVoice
except Exception:
    PiperVoice = None


class PiperTTSNode(Node):
    def __init__(self):
        super().__init__("piper_tts_node")

        self.declare_parameter("model", "~/.config/piper/models/zh_CN-huayan-medium.onnx")
        self.declare_parameter("config", "")            # 空 = 用 <model>.json
        self.declare_parameter("speaker_device", "")    # 如 "plughw:1,0"；空=系统默认
        self.declare_parameter("length_scale", 1.0)     # >1 更慢
        self.declare_parameter("dedup_s", 2.0)
        self.declare_parameter("synth_timeout", 20.0)
        self.declare_parameter("chunk_chars", 26)       # 单句最长字数
        self.declare_parameter("use_python_api", True)

        self.model = os.path.expanduser(self.get_parameter("model").value)
        self.cfg = os.path.expanduser(self.get_parameter("config").value or "")
        if not self.cfg:
            self.cfg = self.model + ".json"
        self.dev = str(self.get_parameter("speaker_device").value or "")
        self.length_scale = float(self.get_parameter("length_scale").value)
        self.dedup_s = float(self.get_parameter("dedup_s").value)
        self.synth_timeout = float(self.get_parameter("synth_timeout").value)
        self.chunk_chars = int(self.get_parameter("chunk_chars").value)
        self.use_python_api = bool(self.get_parameter("use_python_api").value)

        if not os.path.exists(self.model):
            self.get_logger().error(f"❌ 模型不存在: {self.model}")

        # ---------------- 常驻模型 ----------------
        self.voice = None
        self.engine = "cli"
        if self.use_python_api and PiperVoice is not None and os.path.exists(self.model):
            try:
                self.voice = PiperVoice.load(self.model)
                self.engine = "python"
            except Exception as e:
                self.get_logger().warn(f"Python API 加载失败，回退 CLI: {e}")
        if self.voice is None and shutil.which("piper") is None:
            self.get_logger().error("❌ 找不到 piper 命令，先 pip install piper-tts")

        # ---------------- ROS ----------------
        self.pub_speaking = self.create_publisher(Bool, "/tts_speaking", 10)
        self.create_subscription(String, "/ros_piper/speak", self.speak_cb, 10)
        self.create_subscription(Bool, "/tts_stop", self.stop_cb, 10)

        # ---------------- 运行时 ----------------
        self.q = []                      # [(gen, text), ...]
        self.cv = threading.Condition()
        self.gen = 0                     # 代际号，打断/新消息时 +1
        self.cur_proc = None
        self.plk = threading.Lock()
        self._speaking = False
        self.last_text = ""
        self.last_text_time = 0.0

        threading.Thread(target=self._worker, daemon=True).start()
        self.get_logger().info(
            f"🔊 Piper TTS v6 就绪｜引擎 {self.engine}｜模型 {os.path.basename(self.model)}"
            f"｜设备 {self.dev or '默认'}｜分句 {self.chunk_chars} 字")

    # ---------------- 接收 ----------------
    def speak_cb(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return
        now = time.time()
        if text == self.last_text and (now - self.last_text_time) < self.dedup_s:
            self.get_logger().debug("重复文本，忽略")
            return
        self.last_text, self.last_text_time = text, now

        sentences = self._split(text)
        with self.cv:
            self.gen += 1
            g = self.gen
            self.q.clear()
            self.q.extend((g, s) for s in sentences)
            self.cv.notify_all()
        # 新内容优先：立刻掐掉正在播的旧内容
        self._kill_current()
        self.get_logger().info(f"🗣 {len(sentences)} 句入队: {text}")

    def stop_cb(self, msg: Bool):
        if not bool(msg.data):
            return
        with self.cv:
            self.gen += 1
            self.q.clear()
            self.cv.notify_all()
        self._kill_current()
        self._set_speaking(False)
        self.get_logger().info("🛑 收到打断，清空待播内容")

    # ---------------- 分句 ----------------
    def _split(self, text: str):
        parts = re.split(r"(?<=[。！？!?；;\n])", text)
        out = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            while len(p) > self.chunk_chars:
                seg = p[:self.chunk_chars]
                cut = max(seg.rfind("，"), seg.rfind(","), seg.rfind("、"), seg.rfind(" "))
                if cut < 6:
                    cut = self.chunk_chars - 1
                out.append(p[:cut + 1].strip())
                p = p[cut + 1:].strip()
            if p:
                out.append(p)
        return out or ([text] if text else [])

    # ---------------- 状态 ----------------
    def _set_speaking(self, val: bool):
        if val != self._speaking:
            self._speaking = val
            self.pub_speaking.publish(Bool(data=val))

    def _kill_current(self):
        with self.plk:
            p = self.cur_proc
            self.cur_proc = None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=0.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    # ---------------- 播放线程 ----------------
    def _worker(self):
        while rclpy.ok():
            with self.cv:
                if not self.q:
                    self.cv.wait(0.3)
                    continue
                gen, text = self.q.pop(0)
                if gen != self.gen:
                    continue

            if not self._speaking:
                self._set_speaking(True)

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            try:
                ok = self._synth(text, tmp)
                # 合成期间可能已被打断：代际变了就不要播了
                if ok and gen == self.gen:
                    self._play(tmp, gen)
            except Exception as e:
                self.get_logger().error(f"TTS 失败: {type(e).__name__}: {e}")
            finally:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass

            with self.cv:
                pending = any(g == self.gen for g, _ in self.q)
            if not pending and self._speaking:
                self._set_speaking(False)

    def _play(self, path: str, gen: int):
        cmd = ["aplay", "-q"]
        if self.dev:
            cmd += ["-D", self.dev]
        cmd.append(path)
        with self.plk:
            if gen != self.gen:
                return
            self.cur_proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            proc = self.cur_proc
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self._kill_current()
        finally:
            with self.plk:
                if self.cur_proc is proc:
                    self.cur_proc = None

    # ---------------- 合成（三路降级） ----------------
    def _synth(self, text: str, path: str) -> bool:
        if self.voice is not None:
            # 路径 1：piper >= 1.3，synthesize(text) 返回 AudioChunk 迭代器
            try:
                res = self.voice.synthesize(text)
                if hasattr(res, "__iter__") and not isinstance(res, (str, bytes)):
                    chunks = list(res)
                    if chunks:
                        sr = getattr(chunks[0], "sample_rate", None) or \
                            getattr(getattr(self.voice, "config", None), "sample_rate", 22050)
                        with wave.open(path, "wb") as w:
                            w.setnchannels(1)
                            w.setsampwidth(2)
                            w.setframerate(int(sr))
                            for ch in chunks:
                                data = getattr(ch, "audio_int16_bytes", None)
                                if data is None:
                                    data = getattr(ch, "audio", b"")
                                w.writeframes(data)
                        return os.path.getsize(path) > 44
            except TypeError:
                pass
            except Exception as e:
                self.get_logger().warn(f"1.3 合成失败: {e}")

            # 路径 2：piper 1.2，synthesize(text, wav_file)
            try:
                with wave.open(path, "wb") as w:
                    try:
                        self.voice.synthesize(text, w, length_scale=self.length_scale)
                    except TypeError:
                        self.voice.synthesize(text, w)
                return os.path.getsize(path) > 44
            except Exception as e:
                self.get_logger().warn(f"1.2 合成失败: {e}")

        # 路径 3：CLI 回退
        return self._synth_cli(text, path)

    def _synth_cli(self, text: str, path: str) -> bool:
        if shutil.which("piper") is None:
            return False
        cmd = ["piper", "--model", self.model]
        if os.path.exists(self.cfg):
            cmd += ["--config", self.cfg]
        cmd += ["--length_scale", str(self.length_scale), "--output_file", path]
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p.communicate(text.encode("utf-8"), timeout=self.synth_timeout)
            return p.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 44
        except subprocess.TimeoutExpired:
            self.get_logger().error("CLI 合成超时")
            try:
                p.kill()
            except Exception:
                pass
            return False
        except Exception as e:
            self.get_logger().error(f"CLI 合成失败: {e}")
            return False


def main(args=None):
    rclpy.init(args=args)
    node = PiperTTSNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
