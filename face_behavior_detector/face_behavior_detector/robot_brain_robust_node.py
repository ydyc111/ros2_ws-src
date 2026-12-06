#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robot_brain_robust_node.py -- 情绪-语音融合大脑 v2（与 voice_robust_asr_node 配套）

与 robot_brain_node (v1) 的关键差异：
  1) /asr_text 消费新版 JSON（含 text/corrected/confidence/route），
     同时兼容旧版纯文本（voice_psych_node 发布的内容）
  2) 路由感知追问：route=cloud_correct 时在回复里加软确认；route=cloud_corrected 直接响应
  3) 安全指令（停/急停/松开...）走快路径，不经过 LLM，直接发 TTS 确认
  4) 保留原有的情绪状态、事件、主动关怀、TTS 打断逻辑
  5) 只用 DeepSeek：-p api_key:= 覆盖，否则读环境变量 DEEPSEEK_API_KEY
  6) SAFETY_WORDS 与 voice_robust_asr_node 中那份完全一致

订阅：
  /face_behavior_state  String(JSON)
  /face_behavior_event  String(JSON)
  /asr_text             String(JSON 或旧版纯文本)
  /dialog_active        Bool
  /tts_speaking         Bool
发布：
  /ros_piper/speak      String
  /tts_stop             Bool
"""
import json
import os
import threading
import time
from collections import deque

import rclpy
from openai import OpenAI
from rclpy.node import Node
from std_msgs.msg import Bool, String

# ⚠️ 这份安全词表必须与 voice_robust_asr_node.py 里的 SAFETY_WORDS 完全一致。
#    任何一边新增/删除一个词，另一边必须同步。
SAFETY_WORDS = {
    "停", "急停", "松开", "别动", "取消", "暂停", "暂停一下", "等一下",
}


QUAD_DESC = {
    "Q0": "接近中性", "Q1": "兴奋/愉悦", "Q2": "紧张/愤怒",
    "Q3": "低落/疲惫", "Q4": "平静/放松",
}

EVT_DESC = {
    "brow_down_high": "眉头压低",
    "yawn": "打哈欠",
    "eyes_closed_long": "闭眼超过两秒",
    "face_lost": "离开画面",
    "face_back": "回到画面",
    "stress_high": "紧张升高",
}

EVT_SCORE = {
    "yawn": 1.0,
    "eyes_closed_long": 1.2,
    "brow_down_high": 0.6,
    "face_lost": 0.0,
    "face_back": 0.0,
}


def _get(d, *keys, default=0.0):
    """安全取值：d 依次按 keys 下钻，失败返回 default"""
    cur = d
    for k in keys:
        if isinstance(cur, dict):
            cur = cur.get(k)
        elif isinstance(cur, (list, tuple)) and isinstance(k, int) and -len(cur) <= k < len(cur):
            cur = cur[k]
        else:
            return default
        if cur is None:
            return default
    if isinstance(cur, bool):
        return float(cur)
    if isinstance(cur, (int, float)):
        return float(cur)
    if isinstance(cur, str):
        try:
            return float(cur)
        except ValueError:
            return default
    return default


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
        node.get_logger().error("未设置 DEEPSEEK_API_KEY，对话与关怀将走兜底文案")
        return None, model

    if not key.isascii():
        node.get_logger().error(
            f"DEEPSEEK_API_KEY 含非 ASCII 字符（{len(key)} 字符，疑似占位符），"
            f"开头={key[:6]!r}，对话与关怀将走兜底文案")
        return None, model

    node.get_logger().info(f"🧠 云端 model={model} | key_len={len(key)}")
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com",
                    timeout=timeout, max_retries=0)
    return client, model


class RobotBrainRobustNode(Node):
    def __init__(self):
        super().__init__("robot_brain_robust_node")

        # ---------------- 参数 ----------------
        self.declare_parameter("api_key", "")
        self.declare_parameter("model", "")
        self.declare_parameter("max_reply_chars", 60)
        self.declare_parameter("llm_timeout", 8.0)
        self.declare_parameter("max_hist", 12)
        self.declare_parameter("proactive_gap_s", 90.0)
        self.declare_parameter("proactive_hold_s", 20.0)
        self.declare_parameter("proactive_fast_s", 6.0)
        self.declare_parameter("proactive_score_on", 2.2)
        self.declare_parameter("proactive_score_fast", 3.0)
        self.declare_parameter("dialog_cooldown_s", 8.0)
        self.declare_parameter("trace_period_s", 30.0)

        self.max_chars = int(self.get_parameter("max_reply_chars").value)
        self.llm_timeout = float(self.get_parameter("llm_timeout").value)
        self.max_hist = int(self.get_parameter("max_hist").value)
        self.proactive_gap = float(self.get_parameter("proactive_gap_s").value)
        self.proactive_hold = float(self.get_parameter("proactive_hold_s").value)
        self.proactive_fast = float(self.get_parameter("proactive_fast_s").value)
        self.score_on = float(self.get_parameter("proactive_score_on").value)
        self.score_fast = float(self.get_parameter("proactive_score_fast").value)
        self.dialog_cooldown = float(self.get_parameter("dialog_cooldown_s").value)
        self.trace_period = float(self.get_parameter("trace_period_s").value)

        # ---------------- 大模型 client ----------------
        self.client, self.model = resolve_llm(self, self.llm_timeout)

        # ---------------- 感知状态 ----------------
        self.st = {
            "v": 0.0, "a": 0.0, "quadrant": "Q0", "label": "neutral",
            "state_now": "接近中性", "trend": "样本不足", "summary": "",
            "face_ok": False, "stamp": 0.0,
            "psych": {"cognitive_load": 0.0, "fatigue": 0.0, "engagement": 0.0,
                      "tension": 0.0, "sadness": 0.0},
        }
        self.last_face_t = 0.0
        self.events = deque(maxlen=30)
        self.emotion_trace = deque(maxlen=8)
        self.last_trace_t = 0.0

        # ---------------- 对话 ----------------
        self.history = []
        self.last_turn_end = 0.0
        self.last_care = 0.0
        self.bad_since = None
        self.dialog_active = False
        self.tts_speaking = False
        self.last_reply = ""

        # ---------------- 覆盖式排队 ----------------
        self.pending = None
        self.busy = False
        self.llm_lock = threading.Lock()

        # ---------------- ROS ----------------
        self.create_subscription(String, "/face_behavior_state", self.cb_visual, 10)
        self.create_subscription(String, "/face_behavior_event", self.cb_event, 10)
        self.create_subscription(String, "/asr_text", self.cb_asr, 10)
        self.create_subscription(Bool, "/dialog_active", self.cb_dialog, 10)
        self.create_subscription(Bool, "/tts_speaking", self.cb_tts, 10)

        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        self.pub_stop = self.create_publisher(Bool, "/tts_stop", 10)

        self.create_timer(1.0, self._check_proactive)

        self.get_logger().info(
            f"🧠 大脑 v2 就绪 | model={self.model} | "
            f"key={'OK' if self.client else 'NONE'} | "
            f"关怀: 分数>={self.score_on:.1f} 起算, 证据充分等 {self.proactive_fast:.0f}s")

    # ==================================================================
    # 视觉
    # ==================================================================
    def cb_visual(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            return

        beh = d.get("behavior") or {}
        tr = d.get("trend") or {}
        sh = tr.get("short") or {}
        mid = tr.get("mid") or {}
        ps = d.get("psych_state") or {}

        v = d.get("v")
        if v is None:
            va = beh.get("va_now")
            v = va[0] if isinstance(va, (list, tuple)) and va else sh.get("v_now")
        a = d.get("a")
        if a is None:
            va = beh.get("va_now")
            a = va[1] if isinstance(va, (list, tuple)) and len(va) > 1 else sh.get("a_now")

        self.st["v"] = _get({"x": v}, "x", default=self.st["v"])
        self.st["a"] = _get({"x": a}, "x", default=self.st["a"])
        self.st["quadrant"] = beh.get("quadrant") or d.get("quadrant") or self.st["quadrant"]
        self.st["label"] = (d.get("label") or beh.get("label")
                            or sh.get("state_now") or self.st["label"])
        self.st["state_now"] = sh.get("state_now") or self.st["state_now"]
        self.st["trend"] = mid.get("trend") or tr.get("trend") or self.st["trend"]
        self.st["summary"] = ps.get("summary") or self.st["summary"]
        self.st["face_ok"] = bool(d.get("face_ok", True))
        self.st["stamp"] = _get({"x": d.get("stamp")}, "x", default=time.time())

        for k in self.st["psych"]:
            self.st["psych"][k] = _get(ps, k, default=self.st["psych"][k])

        now = time.time()
        if self.st["face_ok"]:
            self.last_face_t = now
            if now - self.last_trace_t >= self.trace_period:
                self.last_trace_t = now
                p = self.st["psych"]
                self.emotion_trace.append(
                    (now, self.st["quadrant"], p["fatigue"], p["sadness"], p["tension"]))

    def cb_event(self, msg: String):
        try:
            e = json.loads(msg.data)
        except Exception:
            return
        name = e.get("type") or e.get("event") or ""
        if not name:
            return
        desc = EVT_DESC.get(name, name)
        self.events.append({
            "ts": time.time(), "name": name, "desc": desc,
            "score": EVT_SCORE.get(name, 0.0),
        })
        if name == "yawn":
            self.get_logger().info("🥱 视觉：检测到哈欠")
        elif name == "eyes_closed_long":
            self.get_logger().info("😴 视觉：闭眼超过两秒")

    # ==================================================================
    # 语音（兼容新版 JSON / 旧版纯文本）
    # ==================================================================
    def cb_asr(self, msg: String):
        route = "unknown"
        confidence = 0.0
        raw_text = ""

        try:
            payload = json.loads(msg.data)
            if isinstance(payload, dict):
                raw_text = payload.get("corrected") or payload.get("text") or ""
                route = payload.get("route", "unknown")
                try:
                    confidence = float(payload.get("confidence", 0.0))
                except (TypeError, ValueError):
                    confidence = 0.0
            else:
                raw_text = str(payload)
        except json.JSONDecodeError:
            raw_text = msg.data

        text = (raw_text or "").strip()
        if not text:
            return

        if self.tts_speaking:
            self.pub_stop.publish(Bool(data=True))

        self.get_logger().info(
            f"🗣️ [route={route} conf={confidence:.3f}] {text}")
        self.bad_since = None

        self.pending = {
            "text": text,
            "route": route,
            "confidence": confidence,
            "ts": time.time(),
        }
        self._kick()

    def cb_dialog(self, msg: Bool):
        self.dialog_active = bool(msg.data)

    def cb_tts(self, msg: Bool):
        self.tts_speaking = bool(msg.data)

    # ==================================================================
    # 队列
    # ==================================================================
    def _kick(self):
        if self.busy:
            return
        if self.pending is None:
            return
        with self.llm_lock:
            if self.busy:
                return
            self.busy = True
        payload = self.pending
        self.pending = None
        threading.Thread(target=self._process, args=(payload,), daemon=True).start()

    def _process(self, payload: dict):
        try:
            text = payload["text"]
            route = payload.get("route", "unknown")

            if text.strip() in SAFETY_WORDS:
                self.get_logger().info(f"⚡ 安全指令，跳过 LLM: {text}")
                self._publish_tts("好的。")
                self.last_turn_end = time.time()
                return

            reply = self._call_llm(text, route)
            if not reply:
                return

            self.get_logger().info(f"🤖 回复: {reply}")
            self.last_reply = reply
            self._publish_tts(reply)

            self.history.append({"role": "user", "content": text})
            self.history.append({"role": "assistant", "content": reply})
            if len(self.history) > self.max_hist:
                self.history = self.history[-self.max_hist:]
            self.last_turn_end = time.time()
        except Exception as e:
            self.get_logger().error(f"❌ _process 异常: {e}")
        finally:
            with self.llm_lock:
                self.busy = False
            self._kick()

    # ==================================================================
    # 上下文构造
    # ==================================================================
    def _state_block(self) -> str:
        s, p = self.st, self.st["psych"]
        if not s["face_ok"]:
            return ("【感知】画面里现在没有人脸，面部数据不可用。"
                    "只依据用户的话回应，不要说“看到您……”这类句子。")

        lines = ["【当前感知｜仅供你判断语气，不要在回复里念出来】"]
        lines.append(f"面部：{s['quadrant']} {QUAD_DESC.get(s['quadrant'], '')}"
                     f"｜{s['state_now']}｜效价 {s['v']:+.2f}｜唤醒 {s['a']:+.2f}")
        lines.append(f"指标：负荷 {p['cognitive_load']:.2f}｜疲劳 {p['fatigue']:.2f}"
                     f"｜专注 {p['engagement']:.2f}｜紧张 {p['tension']:.2f}"
                     f"｜低落 {p['sadness']:.2f}")
        if s["trend"] and s["trend"] != "样本不足":
            lines.append(f"趋势：{s['trend']}")
        if s["summary"]:
            lines.append(f"综合判断：{s['summary']}")

        now = time.time()
        recent = [e for e in self.events if now - e["ts"] < 60]
        if recent:
            lines.append("近 1 分钟：" + "；".join(
                f"{int(now - e['ts'])} 秒前{e['desc']}" for e in recent[-3:]))

        trace = self._trace_line()
        if trace:
            lines.append(f"近 3 分钟轨迹：{trace}")

        age = now - s["stamp"] if s["stamp"] else 999
        if age > 3:
            lines.append(f"（注意：视觉数据已有 {age:.0f} 秒未更新）")
        return "\n".join(lines)

    def _trace_line(self) -> str:
        items = list(self.emotion_trace)
        if len(items) < 2:
            return ""
        segs = []
        for _, q, f, sad, ten in items[-3:]:
            segs.append(f"{QUAD_DESC.get(q, q)}/疲劳{f:.1f}/低落{sad:.1f}/紧张{ten:.1f}")
        return " → ".join(segs) + " → 现在"

    # ==================================================================
    # LLM 调用（路由感知）
    # ==================================================================
    def _call_llm(self, text: str, route: str) -> str:
        if self.client is None:
            return "我这边还没连上大模型，先记下你的话了。"

        state = self._state_block()

        if route == "cloud_correct":
            route_hint = (
                "【注意】这句话是离线 ASR 识别、云端尝试纠错但没有把握的结果，"
                "可能存在同音错误。如果回复里需要复述关键词，请用“您是说……吗？”的软确认方式，"
                "不要直接假装完全听懂了。"
            )
        elif route == "cloud_corrected":
            route_hint = (
                "【注意】这句话经过云端受限纠错，通常已经比较准确，"
                "直接按纠正后的意思回应即可。"
            )
        else:
            route_hint = ""

        system_prompt = (
            "你是一个住在机器人里的小助手。"
            "你温和、耐心、有边界感，像一位贴心的晚辈。"
            f"回答控制在 {self.max_chars} 字以内，适合语音播报。"
            "如果感知数据显示用户疲劳或低落，语气要更轻、更关切。"
            "不要使用医疗诊断术语，不要强行干预，不要连续追问。"
        )
        if route_hint:
            system_prompt += "\n" + route_hint

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.history)
        messages.append({
            "role": "user",
            "content": f"{text}\n\n{state}",
        })

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=150,
            )
            reply = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            self.get_logger().error(f"❌ 大模型调用失败: {type(e).__name__}: {e}")
            return "我这边暂时连不上大脑，稍后再试。"

        if not reply:
            self.get_logger().warn("大模型没有返回内容")
            return ""
        return reply

    # ==================================================================
    # 主动关怀
    # ==================================================================
    def _check_proactive(self):
        now = time.time()

        if now - self.last_care < self.proactive_gap:
            return
        if now - self.last_turn_end < self.dialog_cooldown:
            return
        if not self.st["face_ok"]:
            return
        if now - self.last_face_t > 5.0:
            return

        score = 0.0
        reasons = []

        recent = [e for e in self.events if now - e["ts"] < 60]
        for e in recent:
            score += e["score"]
            reasons.append(e["desc"])

        p = self.st["psych"]
        if p["fatigue"] > 0.70:
            score += 1.0
            reasons.append(f"疲劳{p['fatigue']:.2f}")
        if p["sadness"] > 0.60:
            score += 0.8
            reasons.append(f"低落{p['sadness']:.2f}")
        if p["tension"] > 0.70:
            score += 0.6
            reasons.append(f"紧张{p['tension']:.2f}")

        if score >= self.score_fast:
            hold = self.proactive_fast
        elif score >= self.score_on:
            hold = self.proactive_hold
        else:
            self.bad_since = None
            return

        if self.bad_since is None:
            self.bad_since = now
            return
        if now - self.bad_since < hold:
            return

        self.last_care = now
        self.bad_since = None
        self.get_logger().info(
            f"💗 主动关怀触发 | score={score:.2f} | {', '.join(reasons)}")
        threading.Thread(
            target=self._proactive_care,
            args=(score, reasons),
            daemon=True,
        ).start()

    def _proactive_care(self, score: float, reasons: list):
        # 无 client 时发兜底文案，而不是静默 return
        if self.client is None:
            self.get_logger().warn("主动关怀：无 LLM，发送兜底文案")
            self._publish_tts("我先记下了，您要是需要什么随时叫我。")
            return

        prompt = (
            f"你观察到用户可能出现以下状态：{', '.join(reasons)}。"
            f"请主动用一句轻声、贴心的话关心他（例如提醒休息、喝水、换个姿势等），"
            f"不要提问，不要要求他回答，控制在 30 个字以内。"
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个温暖、贴心的机器人助手，说话简短自然。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=50,
            )
            reply = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            self.get_logger().error(f"❌ 主动关怀 LLM 失败: {type(e).__name__}: {e}")
            return

        if not reply:
            self.get_logger().warn("大模型没有返回内容")
            return

        self.get_logger().info(f"💗 关怀内容: {reply}")
        self._publish_tts(reply)
        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > self.max_hist:
            self.history = self.history[-self.max_hist:]

    # ==================================================================
    # 工具
    # ==================================================================
    def _publish_tts(self, text: str):
        self.pub_tts.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = RobotBrainRobustNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
