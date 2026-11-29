#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_psych_node.py (v6) -- 只负责听：唤醒 -> VAD 录音 -> ASR -> /asr_text

相对 v5 的改动（对应诊断报告 P1/P2/P3/P4）：
  P1  新增会话续听窗口：说完一句不再直接回 idle，而是留在 waiting
      窗口内（默认 8s）继续听下一句，支持补充、改口、多轮
  P1  sil_hold 0.65 -> 1.10，max_record 12 -> 20，wait_speech 3.5 -> 6.0
  P2  TTS 插话时同时清空 self.buf（v5 只清音频队列，会把录音挖掉一段）
  P3  ASR 移到独立线程，采集线程永不被解码阻塞
  P4  新增 /dialog_active 广播，供大脑判断"是否在对话中"
  +   录音按麦克风原生采样率累积，收尾时整段重采样一次
      （v5 每 32ms 块独立 resample_poly，块边界相位断裂，识别率下降）
  +   TTS 播报期间仍监听唤醒词，命中即发 /tts_stop 打断（语义级 barge-in）
"""
import os
import queue
import threading
import time

import numpy as np
import rclpy
import sherpa_onnx
import sounddevice as sd
from rclpy.node import Node
from scipy import signal
from std_msgs.msg import Bool, String


class VoicePsychNode(Node):
    def __init__(self):
        super().__init__("voice_psych_node")

        # ---------------- 参数 ----------------
        self.declare_parameter("kws_model_dir", os.path.expanduser("~/models/kws"))
        self.declare_parameter("asr_model_dir", os.path.expanduser("~/models/asr"))
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("mic_name", "USB")
        self.declare_parameter("speech_rms", 0.015)
        self.declare_parameter("sil_hold_s", 1.10)      # P1: 0.65 -> 1.10
        self.declare_parameter("min_speech_s", 0.35)
        self.declare_parameter("max_record_s", 20.0)    # P1: 12 -> 20
        self.declare_parameter("save_wav", False)
        self.declare_parameter("debug_level", True)
        self.declare_parameter("clip_ratio", 0.95)
        self.declare_parameter("wait_speech_s", 6.0)    # P1: 3.5 -> 6.0
        self.declare_parameter("wake_mute_s", 0.35)
        self.declare_parameter("followup_s", 8.0)       # P1: 会话续听窗口
        self.declare_parameter("barge_in", True)        # 播报中唤醒词可打断
        self.declare_parameter("vad_margin", 3.0)       # 阈值 = max(固定值, 噪声*系数)

        self.sr = int(self.get_parameter("sample_rate").value)
        self.kws_dir = self.get_parameter("kws_model_dir").value
        self.asr_dir = self.get_parameter("asr_model_dir").value
        self.mic_kw = self.get_parameter("mic_name").value
        self.SPEECH_RMS = float(self.get_parameter("speech_rms").value)
        self.SIL_HOLD = float(self.get_parameter("sil_hold_s").value)
        self.MIN_SPEECH = float(self.get_parameter("min_speech_s").value)
        self.MAX_RECORD = float(self.get_parameter("max_record_s").value)
        self.save_wav = bool(self.get_parameter("save_wav").value)
        self.debug_level = bool(self.get_parameter("debug_level").value)
        self.CLIP = float(self.get_parameter("clip_ratio").value)
        self.WAIT_SPEECH = float(self.get_parameter("wait_speech_s").value)
        self.WAKE_MUTE = float(self.get_parameter("wake_mute_s").value)
        self.FOLLOWUP = float(self.get_parameter("followup_s").value)
        self.barge_in = bool(self.get_parameter("barge_in").value)
        self.VAD_MARGIN = float(self.get_parameter("vad_margin").value)
        self._last_lvl = 0.0

        # ---------------- 设备探测 ----------------
        self.dev_idx, self.dev_sr, self.dev_name = self._pick_device()
        self.stream_sr = self.dev_sr
        if self.stream_sr > 48000:          # 96k/192k 设备降到 48k，省 CPU
            self.stream_sr = 48000
        self.need_resample = abs(self.stream_sr - self.sr) > 100
        self.get_logger().info(
            f"🎤 麦克风: [{self.dev_idx}] {self.dev_name} @ {self.stream_sr} Hz"
            f"（录音后整段重采样 -> {self.sr} Hz）")

        # ---------------- 模型 ----------------
        try:
            self.kws = sherpa_onnx.KeywordSpotter(
                tokens=os.path.join(self.kws_dir, "tokens.txt"),
                encoder=os.path.join(
                    self.kws_dir, "encoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
                decoder=os.path.join(
                    self.kws_dir, "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
                joiner=os.path.join(
                    self.kws_dir, "joiner-epoch-12-avg-2-chunk-16-left-64.onnx"),
                num_threads=2,
                keywords_file=os.path.join(self.kws_dir, "keywords.txt"),
                provider="cpu",
            )
            self.kws_stream = self.kws.create_stream()

            self.asr = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=os.path.join(self.asr_dir, "model.int8.onnx"),
                tokens=os.path.join(self.asr_dir, "tokens.txt"),
                num_threads=2,
                sample_rate=self.sr,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self.get_logger().info("✅ 唤醒词 + ASR 模型加载成功")
        except Exception as e:
            self.get_logger().error(f"❌ 模型加载失败: {e}")
            raise

        # ---------------- ROS 接口 ----------------
        self.pub_asr = self.create_publisher(String, "/asr_text", 10)
        self.pub_speak = self.create_publisher(String, "/ros_piper/speak", 10)
        self.pub_stop = self.create_publisher(Bool, "/tts_stop", 10)
        self.pub_dialog = self.create_publisher(Bool, "/dialog_active", 10)
        self.create_subscription(Bool, "/tts_speaking", self._cb_tts, 10)

        # ---------------- 运行时状态 ----------------
        self.audio_q = queue.Queue(maxsize=64)
        self.asr_q = queue.Queue(maxsize=2)          # P3: 异步 ASR
        self._lk = threading.RLock()
        self.tts_speaking = False
        self.buf = []
        self.t_start = 0.0
        self.last_voice = 0.0
        self.rms_hist = __import__("collections").deque(maxlen=100)
        self.stage = "idle"          # idle / waiting / recording
        self.t_stage = 0.0
        self.wait_limit = self.WAIT_SPEECH
        self.wake_mute_until = 0.0
        self.dialog_active = False
        self._last_level_drop = 0

        threading.Thread(target=self._audio_loop, daemon=True).start()
        threading.Thread(target=self._asr_worker, daemon=True).start()
        self.get_logger().info(
            f"🎤 就绪，等待唤醒词…（续听窗口 {self.FOLLOWUP:.0f}s，"
            f"判停 {self.SIL_HOLD:.2f}s，打断={'开' if self.barge_in else '关'}）")

    # ---------------- 设备 ----------------
    def _pick_device(self):
        try:
            devs = sd.query_devices()
        except Exception as e:
            raise RuntimeError(f"sounddevice 列不出设备: {e}")
        cand = []
        for i, d in enumerate(devs):
            if d["max_input_channels"] < 1:
                continue
            cand.append((i, d))
        if not cand:
            raise RuntimeError("没有任何录音设备")
        if self.mic_kw:
            for i, d in cand:
                if self.mic_kw.lower() in d["name"].lower():
                    return i, int(d["default_samplerate"]), d["name"]
        i, d = cand[0]
        return i, int(d["default_samplerate"]), d["name"]

    # ---------------- 对话状态广播 ----------------
    def _set_dialog(self, active: bool):
        if active != self.dialog_active:
            self.dialog_active = active
            self.pub_dialog.publish(Bool(data=active))
            self.get_logger().info(
                "💬 会话开启" if active else "💤 会话结束，回到待唤醒")

    # ---------------- TTS 门控 ----------------
    def _cb_tts(self, msg: Bool):
        speaking = bool(msg.data)
        with self._lk:
            if speaking and not self.tts_speaking:
                # P2: 播报开始 —— 作废当前录音，同时清 buf，避免"挖掉一段"
                self._clear()
                self.buf = []
                if self.stage == "recording":
                    self.stage = "waiting"
                    self.t_stage = time.time()
                    self.wait_limit = self.FOLLOWUP
            elif (not speaking) and self.tts_speaking:
                # 播报结束 —— 清掉播放期间积压的尾音，并重新打开续听窗口
                self._clear()
                self.buf = []
                self.wake_mute_until = time.time() + 0.25
                if self.stage == "waiting" and self.dialog_active:
                    self.t_stage = time.time()
                    self.wait_limit = self.FOLLOWUP
            self.tts_speaking = speaking

    # ---------------- 采集 ----------------
    def _audio_cb(self, indata, frames, t_info, status):
        chunk = indata[:, 0].copy()
        try:
            self.audio_q.put_nowait(chunk)
        except queue.Full:
            pass

    def _clear(self):
        while not self.audio_q.empty():
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                break

    def _to16k(self, block: np.ndarray) -> np.ndarray:
        if not self.need_resample:
            return block
        return signal.resample_poly(block, self.sr, self.stream_sr).astype(np.float32)

    def _audio_loop(self):
        try:
            with sd.InputStream(device=self.dev_idx, channels=1,
                                samplerate=self.stream_sr, dtype="float32",
                                blocksize=int(self.stream_sr * 0.032),
                                callback=self._audio_cb):
                while rclpy.ok():
                    try:
                        block = self.audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    self._process(block)
        except Exception as e:
            self.get_logger().error(f"❌ 麦克风打开失败: {e}")

    # ---------------- 状态机 ----------------
    def _process(self, block: np.ndarray):
        now = time.time()
        rms = float(np.sqrt(np.mean(block ** 2) + 1e-12))
        self.rms_hist.append(rms)

        with self._lk:
            # 实时电平（每秒一次，非录音时）
            if self.debug_level and self.stage != "recording":
                if now - self._last_lvl > 1.0:
                    pk = float(np.max(np.abs(block)))
                    flag = "  ⚠️ 削波(降 alsamixer 增益)" if pk > self.CLIP else ""
                    self.get_logger().info(f"🎚 rms={rms:.3f} peak={pk:.3f}{flag}")
                    self._last_lvl = now

            # ---------- TTS 播报中 ----------
            if self.tts_speaking:
                self._clear()
                # 语义级 barge-in：只听唤醒词，命中就让 TTS 闭嘴
                if self.barge_in:
                    b16 = self._to16k(block)
                    self.kws_stream.accept_waveform(self.sr, b16)
                    while self.kws.is_ready(self.kws_stream):
                        self.kws.decode_stream(self.kws_stream)
                    if self.kws.get_result(self.kws_stream):
                        self.kws.reset_stream(self.kws_stream)
                        self.pub_stop.publish(Bool(data=True))
                        self.get_logger().info("✋ 唤醒词命中，打断播报")
                        self.stage = "waiting"
                        self.t_stage = now
                        self.wait_limit = self.WAIT_SPEECH
                        self.wake_mute_until = now + self.WAKE_MUTE
                        self.buf = []
                        self._set_dialog(True)
                return

            noise = (float(np.percentile(self.rms_hist, 20))
                     if len(self.rms_hist) > 20 else 0.005)
            thr = max(self.SPEECH_RMS, noise * self.VAD_MARGIN)

            # ---------- IDLE：等唤醒词 ----------
            if self.stage == "idle":
                b16 = self._to16k(block)
                self.kws_stream.accept_waveform(self.sr, b16)
                while self.kws.is_ready(self.kws_stream):
                    self.kws.decode_stream(self.kws_stream)
                if self.kws.get_result(self.kws_stream):
                    self.kws.reset_stream(self.kws_stream)
                    self.stage = "waiting"
                    self.t_stage = now
                    self.wait_limit = self.WAIT_SPEECH
                    self.wake_mute_until = now + self.WAKE_MUTE
                    self.buf = []
                    self._clear()
                    self._set_dialog(True)
                    self.get_logger().info(
                        f"🔔 唤醒，等待您开口（最长 {self.WAIT_SPEECH:.1f}s）")
                return

            # ---------- WAITING：等开口（也可能是续听窗口） ----------
            if self.stage == "waiting":
                self.buf.append(block)
                max_pre = int(1.0 / 0.032)      # 保留 1s 前置，避免吞第一个字
                if len(self.buf) > max_pre:
                    self.buf.pop(0)

                if now < self.wake_mute_until:
                    return
                if rms > thr:
                    self.stage = "recording"
                    self.t_start = now
                    self.last_voice = now
                    self.get_logger().info("🎤 检测到开口，正式录音")
                    return
                if now - self.t_stage > self.wait_limit:
                    self.stage = "idle"
                    self.buf = []
                    self._set_dialog(False)
                    self.get_logger().info(
                        f"⏳ {self.wait_limit:.1f}s 内无语音，会话结束")
                return

            # ---------- RECORDING ----------
            self.buf.append(block)
            if rms > thr:
                self.last_voice = now

            elapsed = now - self.t_start
            silent_for = now - self.last_voice
            if elapsed < 0.5:
                return
            if not ((silent_for > self.SIL_HOLD) or (elapsed > self.MAX_RECORD)):
                return

            # 收尾：回 waiting（续听窗口），而不是 idle
            self.stage = "waiting"
            self.t_stage = now
            self.wait_limit = self.FOLLOWUP
            raw = np.concatenate(self.buf) if self.buf else np.zeros(0, dtype=np.float32)
            self.buf = []
            hit_max = elapsed > self.MAX_RECORD

        if raw.size == 0:
            return

        # 整段重采样一次（P: 避免逐块 resample 的边界断裂）
        if self.need_resample:
            audio = signal.resample_poly(raw, self.sr, self.stream_sr).astype(np.float32)
        else:
            audio = raw.astype(np.float32)

        peak = float(np.max(np.abs(audio)))
        if peak < self.SPEECH_RMS:
            self.get_logger().warn(f"⚠️ 全程电平过低(peak={peak:.3f})，丢弃")
            return

        thr_cut = max(self.SPEECH_RMS * 0.8, peak * 0.20)
        idx = np.where(np.abs(audio) > thr_cut)[0]
        if idx.size == 0:
            return
        audio = audio[idx[0]: idx[-1] + 1]

        speech_s = audio.size / self.sr
        clipped = peak > self.CLIP
        self.get_logger().info(
            f"📊 录音 {elapsed:.1f}s｜有效语音 {speech_s:.2f}s｜峰值 {peak:.3f}"
            + ("  （已达最长录音上限，后半句可能被截断）" if hit_max else "")
            + ("  ⚠️ 已削波，识别必错" if clipped else ""))
        if clipped:
            audio = (audio / peak) * 0.70
            self.get_logger().warn(
                "削波已归一化，但波形已失真。请把 alsamixer 的 capture 增益降到 40% 左右")
        if speech_s < self.MIN_SPEECH:
            self.get_logger().warn(f"⚠️ 有效语音过短({speech_s:.2f}s)，丢弃")
            return

        if self.save_wav:
            self._dump(audio)

        # P3: 丢给工作线程，采集线程立刻返回
        try:
            self.asr_q.put_nowait(audio)
        except queue.Full:
            self.get_logger().warn("ASR 队列已满，丢弃本条")

    # ---------------- ASR 工作线程 ----------------
    def _asr_worker(self):
        while rclpy.ok():
            try:
                audio = self.asr_q.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.time()
            text = self._transcribe(audio)
            cost = time.time() - t0
            if text and len(text.strip()) >= 2:
                self.get_logger().info(f"🗣️ ASR({cost:.2f}s): {text}")
                self.pub_asr.publish(String(data=text.strip()))
            else:
                self.get_logger().warn(f"⚠️ ASR 结果过短，丢弃: {text!r}")
                self.pub_tts_hint()

    def pub_tts_hint(self):
        self.pub_speak.publish(String(data="我没听清，您再说一遍好吗"))

    def _dump(self, audio: np.ndarray):
        try:
            d = os.path.expanduser("~/asr_debug")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, time.strftime("rec_%H%M%S.wav"))
            import wave
            with wave.open(p, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.sr)
                w.writeframes((audio * 32767).astype(np.int16).tobytes())
            self.get_logger().info(f"💾 已存 {p}")
        except Exception as e:
            self.get_logger().warn(f"存 wav 失败: {e}")

    def _transcribe(self, audio: np.ndarray) -> str:
        stream = self.asr.create_stream()
        stream.accept_waveform(self.sr, audio)
        self.asr.decode_stream(stream)
        return stream.result.text


def main(args=None):
    rclpy.init(args=args)
    node = VoicePsychNode()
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
