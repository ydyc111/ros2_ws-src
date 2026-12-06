#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_robust_asr_node.py -- SenseVoice + 声学置信度 + 云端受限纠错

订阅 /voice/segment (Float32MultiArray, 16k float32 mono)
发布 /asr_text (String, JSON: {text, corrected, confidence, route, ts})

与上一版差异：
  - SAFETY_WORDS 与 robot_brain_robust_node 中那份完全一致（8 个词）
  - 启动时打印 ONNX 输入集合，便于读者对照模型规格
  - 云端纠错先试 JSON 模式，API 不支持时自动回退普通文本 + 正则抠 JSON
  - 编辑距离闸门仍在外层，任何回退路径都必经；最后回退 return fallback（不是 raw）
  - 只用 DeepSeek：-p api_key:= 覆盖，否则读环境变量 DEEPSEEK_API_KEY
  - 429 限流即冷却，不重试；另有最小调用间隔
  - edit_distance_limit 默认 6，给中英混排留余量（如 VINS-Fusion → 维斯fusion）
"""
import json
import os
import re
import time

import numpy as np
import rclpy
import sherpa_onnx
from openai import OpenAI
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from face_behavior_detector.sensevoice_confidence import SenseVoiceConfidence

# ⚠️ 这份安全词表必须与 robot_brain_robust_node.py 里的 SAFETY_WORDS 完全一致。
#    任何一边新增/删除一个词，另一边必须同步。
SAFETY_WORDS = {
    "停", "急停", "松开", "别动", "取消", "暂停", "暂停一下", "等一下",
}


def resolve_llm(node, timeout: float):
    """读取 DeepSeek key 并构造 client。返回 (client, model)。

    -p api_key:=  显式覆盖 key（留空则读环境变量 DEEPSEEK_API_KEY）
    -p model:=    换模型（留空用 deepseek-v4-flash，它是 deepseek-flash 的兼容别名）
    """
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()

    p_key = node.get_parameter("api_key").value
    p_model = node.get_parameter("model").value
    if p_key:
        key = p_key
    model = p_model or "deepseek-v4-flash"

    if not key:
        node.get_logger().error("未设置 DEEPSEEK_API_KEY，云端功能禁用")
        return None, model

    if not key.isascii():
        node.get_logger().error(
            f"DEEPSEEK_API_KEY 含非 ASCII 字符（{len(key)} 字符，疑似占位符），"
            f"开头={key[:6]!r}，云端功能禁用")
        return None, model

    node.get_logger().info(f"🧠 云端 model={model} | key_len={len(key)}")
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com",
                    timeout=timeout, max_retries=0)
    return client, model


class VoiceRobustASRNode(Node):
    def __init__(self):
        super().__init__("voice_robust_asr_node")

        self.declare_parameter("asr_model_dir", os.path.expanduser("~/models/asr_sensevoice"))
        self.declare_parameter("hotwords",
            "DOFBOT,VINS-Fusion,树莓派5,夹爪,机械臂,小助手,急停,松开,抓取")
        self.declare_parameter("confidence_threshold", 0.80)
        self.declare_parameter("cloud_timeout_s", 2.0)
        self.declare_parameter("edit_distance_limit", 6)   # 从 4 提到 6
        self.declare_parameter("cloud_min_interval_s", 1.5)
        self.declare_parameter("rate_limit_cooldown_s", 30.0)
        self.declare_parameter("api_key", "")
        self.declare_parameter("model", "")

        asr_dir = self.get_parameter("asr_model_dir").value
        model_onnx = os.path.join(asr_dir, "model.int8.onnx")
        tokens = os.path.join(asr_dir, "tokens.txt")

        # ---- sherpa-onnx 文本解码 ----
        self.asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_onnx,
            tokens=tokens,
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            use_itn=False,
            provider="cpu",
        )

        # ---- onnxruntime 置信度 ----
        self.conf_engine = SenseVoiceConfidence(model_onnx)

        self.hotwords = self.get_parameter("hotwords").value
        self.thr = float(self.get_parameter("confidence_threshold").value)
        self.cloud_timeout = float(self.get_parameter("cloud_timeout_s").value)
        self.edit_limit = int(self.get_parameter("edit_distance_limit").value)
        self.cloud_min_interval = float(self.get_parameter("cloud_min_interval_s").value)
        self.rate_limit_cooldown = float(self.get_parameter("rate_limit_cooldown_s").value)

        self._cooldown_until = 0.0
        self._last_cloud_t = 0.0

        # ---- 大模型 client（DeepSeek）----
        self.client, self.model = resolve_llm(self, self.cloud_timeout)

        self.create_subscription(Float32MultiArray, "/voice/segment", self.cb_segment, 10)
        self.pub = self.create_publisher(String, "/asr_text", 10)

        self.get_logger().info(
            f"✅ SenseVoice + 声学置信度就绪 | 阈值 {self.thr} | "
            f"编辑距离上限 {self.edit_limit} | "
            f"热词(仅云端纠错用) {len(self.hotwords.split(','))} 个")
        self.get_logger().info(f"🔎 {self.conf_engine.describe_inputs()}")
        self.get_logger().info(
            f"🧠 云端纠错: {self.model}"
            f"{' 已启用' if self.client else ' 禁用'}"
            f" | 最小间隔 {self.cloud_min_interval}s"
            f" | 限流冷却 {self.rate_limit_cooldown}s")

    # ------------------------------------------------------------------
    def cb_segment(self, msg: Float32MultiArray):
        audio = np.asarray(msg.data, dtype=np.float32)
        if len(audio) < 16000 * 0.25:
            return

        text = self._transcribe(audio)
        conf = self._confidence(audio)

        route = "local_accept"
        corrected = text

        if self._cloud_allowed(text, conf):
            route = "cloud_correct"
            corrected = self._cloud_correct(text)
            if corrected != text:
                route = "cloud_corrected"

        payload = {
            "text": text,
            "corrected": corrected,
            "confidence": round(conf, 4),
            "route": route,
            "ts": round(time.time(), 3),
        }
        self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self.get_logger().info(
            f"🗣️ [{route}] conf={conf:.3f} | {text}"
            + (f" → {corrected}" if corrected != text else ""))

    def _cloud_allowed(self, text: str, conf: float) -> bool:
        """云端调用闸门：key 可用、文本非空、非安全词、置信度低、未冷却、未节流"""
        if self.client is None:
            return False
        if not text or text in SAFETY_WORDS:
            return False
        if conf >= self.thr:
            return False
        now = time.time()
        if now < self._cooldown_until:
            return False
        if now - self._last_cloud_t < self.cloud_min_interval:
            return False
        return True

    # ------------------------------------------------------------------
    def _transcribe(self, audio: np.ndarray) -> str:
        stream = self.asr.create_stream()
        stream.accept_waveform(16000, audio)
        self.asr.decode_stream(stream)
        return (stream.result.text or "").strip()

    def _confidence(self, audio: np.ndarray) -> float:
        try:
            return self.conf_engine.confidence(audio, language="auto", text_norm="woitn")
        except Exception as e:
            self.get_logger().warn(f"置信度计算失败，回退低置信: {e}")
            return 0.0

    # ------------------------------------------------------------------
    def _cloud_correct(self, text: str) -> str:
        prompt = (
            f'你是机器人语音指令的受限纠错器。\n'
            f'离线 ASR 原文："{text}"\n'
            f'热词表：{self.hotwords}\n\n'
            f'规则（必须严格遵守）：\n'
            f'1. 只替换同音或近音的错误词，不要改写句式，不要增删超过 2 个字符。\n'
            f'2. 如果原文已经语义通顺，原样返回，不要“优化”。\n'
            f'3. 只输出 JSON，格式：{{"corrected": "修正后的文本"}}。\n'
            f'4. 如果无法确定怎么改，corrected 字段原样返回原文。'
        )

        corrected = self._call_llm_json(prompt, fallback=text)
        corrected = (corrected or "").strip()

        if not corrected:
            return text
        if self._edit_distance(text, corrected) > self.edit_limit:
            self.get_logger().warn(f"⛔ 编辑距离闸门拒绝: {text} → {corrected}")
            return text
        return corrected

    def _call_llm_json(self, prompt: str, fallback: str) -> str:
        """JSON 优先，不支持时回退普通文本 + 正则抠 JSON；任何路径失败都返回 fallback"""
        if self.client is None or time.time() < self._cooldown_until:
            return fallback

        self._last_cloud_t = time.time()
        messages = [{"role": "user", "content": prompt}]

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=80,
                response_format={"type": "json_object"},
            )
            raw = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            err = str(e)
            low = err.lower()
            if ("429" in err or "rate limit" in low
                    or "throttl" in low or "quota" in low):
                self._cooldown_until = time.time() + self.rate_limit_cooldown
                self.get_logger().warn(
                    f"⛔ 云端 429 限流，冷却 {self.rate_limit_cooldown:.0f}s，本地识别照常工作")
                return fallback

            self.get_logger().warn(f"JSON 模式不可用，回退普通调用: {err}")
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=80,
                )
                raw = (resp.choices[0].message.content or "").strip()
            except Exception as e2:
                self.get_logger().error(f"❌ 云端纠错失败: {type(e2).__name__}: {e2}")
                return fallback

        if not raw:
            self.get_logger().warn("大模型没有返回内容")
            return fallback

        try:
            return json.loads(raw).get("corrected", fallback)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    return json.loads(m.group(0)).get("corrected", fallback)
                except json.JSONDecodeError:
                    pass
            # 抠不到 JSON：返回 fallback，避免解释文本被当成纠错结果
            self.get_logger().warn(f"无法解析为 JSON，回退原文: {raw[:80]!r}")
            return fallback

    @staticmethod
    def _edit_distance(a: str, b: str) -> int:
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1,
                            prev + (0 if a[i - 1] == b[j - 1] else 1))
                prev = cur
        return dp[n]


def main(args=None):
    rclpy.init(args=args)
    node = VoiceRobustASRNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
