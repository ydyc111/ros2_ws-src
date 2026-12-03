#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""book_dialog_node.py -- 结合书本上下文的多轮语音解答（模型名已更新）"""

import json
import os
import queue
import threading
import time
import numpy as np
import rclpy
import sherpa_onnx
import sounddevice as sd
from scipy import signal
from openai import OpenAI
from rclpy.node import Node
from std_msgs.msg import String


class BookDialogNode(Node):
    def __init__(self):
        super().__init__("book_dialog_node")

        self.declare_parameter("kws_model_dir", os.path.expanduser("~/models/kws"))
        self.declare_parameter("asr_model_dir", os.path.expanduser("~/models/asr"))
        self.declare_parameter("api_key", os.environ.get("DEEPSEEK_API_KEY", ""))
        self.declare_parameter("base_url", "https://api.deepseek.com")
        # 关键修正：deepseek-chat 已弃用，改用 deepseek-v4-flash
        self.declare_parameter("model", "deepseek-v4-flash")
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("mic_device", 0)

        self.sr = int(self.get_parameter("sample_rate").value)
        self.kws_dir = self.get_parameter("kws_model_dir").value
        self.asr_dir = self.get_parameter("asr_model_dir").value
        self.mic_device = int(self.get_parameter("mic_device").value)

        self.api_key = self.get_parameter("api_key").value
        self.base_url = self.get_parameter("base_url").value
        self.model = self.get_parameter("model").value

        self.device_sr = 48000
        self.need_resample = True

        # ---------- 初始化 KWS (唤醒词) ----------
        try:
            self.kws = sherpa_onnx.KeywordSpotter(
                tokens=os.path.join(self.kws_dir, "tokens.txt"),
                encoder=os.path.join(self.kws_dir, "encoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
                decoder=os.path.join(self.kws_dir, "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
                joiner=os.path.join(self.kws_dir, "joiner-epoch-12-avg-2-chunk-16-left-64.onnx"),
                num_threads=2,
                keywords_file=os.path.join(self.kws_dir, "keywords.txt"),
                provider="cpu",
            )
            self.kws_stream = self.kws.create_stream()
            self.get_logger().info("✅ 唤醒词模型加载成功！")
        except Exception as e:
            self.get_logger().error(f"❌ KWS 模型加载失败: {e}")
            raise e

        # ---------- 初始化 ASR (语音识别) ----------
        try:
            self.asr = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=os.path.join(self.asr_dir, "model.int8.onnx"),
                tokens=os.path.join(self.asr_dir, "tokens.txt"),
                num_threads=2,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self.get_logger().info("✅ 语音识别 (ASR) 模型加载成功！")
        except Exception as e:
            self.get_logger().error(f"❌ ASR 模型加载失败: {e}")
            raise e

        # ---------- LLM 客户端 ----------
        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    default_headers={"Accept-Encoding": "gzip"},
                    timeout=15.0,
                    max_retries=1,
                )
                self.get_logger().info(f"✅ 对话 LLM 客户端就绪: {self.base_url} / {self.model}")
            except Exception as e:
                self.get_logger().error(f"❌ LLM 客户端初始化失败: {e}")
        else:
            self.get_logger().error("❌ 未设置对话 API Key，语音问答将不可用！")

        self.latest_book_context = "目前还没有解析书本内容。"
        self.is_busy = False

        self.create_subscription(String, "/book_context", self.cb_context, 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)

        self.audio_q = queue.Queue()
        self.listening_for_command = False
        self.command_buffer = []
        self.command_start_t = 0.0
        self.ignore_echo_until = 0.0
        self.has_spoken = False
        self.silent_start = 0.0

        threading.Thread(target=self._audio_loop, daemon=True).start()
        self.get_logger().info("🎤 语音问答节点就绪，等待唤醒词“小助手”...")

    def cb_context(self, msg: String):
        try:
            data = json.loads(msg.data)
            self.latest_book_context = data.get("book_summary", "") or self.latest_book_context
            self.get_logger().info(f"📚 已更新书本上下文: {self.latest_book_context[:20]}...")
        except Exception:
            pass

    def _audio_callback(self, indata, frames, time_info, status):
        audio_chunk = indata[:, 0].copy()
        if self.need_resample:
            audio_chunk = signal.resample_poly(audio_chunk, self.sr, self.device_sr)
        self.audio_q.put(audio_chunk)

    def _audio_loop(self):
        try:
            with sd.InputStream(
                device=self.mic_device,
                channels=1,
                samplerate=self.device_sr,
                dtype="float32",
                blocksize=1600,
                callback=self._audio_callback,
            ):
                while rclpy.ok():
                    try:
                        block = self.audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    self._process_block(block)
        except Exception as e:
            self.get_logger().error(f"❌ 麦克风打开失败: {e}")

    def _process_block(self, block: np.ndarray):
        if not self.listening_for_command:
            self.kws_stream.accept_waveform(self.sr, block)
            while self.kws.is_ready(self.kws_stream):
                self.kws.decode_stream(self.kws_stream)

            result = self.kws.get_result(self.kws_stream)
            if result:
                self.kws.reset_stream(self.kws_stream)
                self.listening_for_command = True
                self.command_buffer = []
                self.has_spoken = False
                self.silent_start = 0.0
                self.get_logger().info("🔔 唤醒词已触发！")
                self.pub_tts.publish(String(data="我在听，请说。"))
                self.ignore_echo_until = time.time() + 1.0
                self.command_start_t = time.time()
            return

        if time.time() < self.ignore_echo_until:
            return

        rms = float(np.sqrt(np.mean(block ** 2)))

        if rms > 0.005:
            self.has_spoken = True
            self.silent_start = 0.0
            self.command_buffer.append(block)
        elif self.has_spoken:
            self.command_buffer.append(block)
            if self.silent_start == 0.0:
                self.silent_start = time.time()

            if time.time() - self.silent_start > 1.5:
                audio = np.concatenate(self.command_buffer)
                self.listening_for_command = False

                if len(audio) > self.sr * 0.5:
                    text = self._transcribe(audio)
                    if text.strip():
                        self.get_logger().info(f"🗣️ 识别到提问: {text}")
                        threading.Thread(target=self._call_llm, args=(text,), daemon=True).start()
                        return
                self.get_logger().warn("⚠️ 未检测到有效语音。")
                return

        if time.time() - self.command_start_t > 15.0:
            self.listening_for_command = False
            self.get_logger().warn("⚠️ 录音超时。")

    def _transcribe(self, audio: np.ndarray) -> str:
        stream = self.asr.create_stream()
        stream.accept_waveform(self.sr, audio)
        self.asr.decode_stream(stream)
        return stream.result.text

    def _call_llm(self, user_text: str):
        if self.is_busy:
            return
        if self.client is None:
            self.get_logger().error("❌ LLM 客户端未初始化，无法回答。")
            self.pub_tts.publish(String(data="我还没有配置好问答模型，请检查 API Key。"))
            return

        self.is_busy = True
        try:
            system_prompt = (
                "你是一个耐心的AI辅导老师。\n"
                f"【当前书本背景】：{self.latest_book_context}\n"
                "【任务】：请结合上述书本背景，解答用户的提问。\n"
                "【要求】：回答要口语化，通俗易懂，控制在 50 字以内，像面对面交流一样。"
            )

            self.get_logger().info("🚀 结合书本上下文请求大模型...")
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.7,
                max_tokens=100,
            )
            reply = (resp.choices[0].message.content or "").strip()
            if reply:
                self.get_logger().info(f"🤖 解答: {reply}")
                self.pub_tts.publish(String(data=reply))
            else:
                self.pub_tts.publish(String(data="抱歉，我没有想出合适的回答。"))
        except Exception as e:
            self.get_logger().error(f"❌ 调用失败: {e}")
            self.pub_tts.publish(String(data="老师这边网络开小差了，请稍后再试。"))
        finally:
            self.is_busy = False


def main(args=None):
    rclpy.init(args=args)
    node = BookDialogNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
