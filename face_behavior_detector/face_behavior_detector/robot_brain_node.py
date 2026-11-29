#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robot_brain_node.py (v6) -- 情绪-语音融合大脑

相对 v5 的改动（对应诊断报告 P4/P5/P6/P9/P10）：

  ★ 修 bug：v5 取 v/a 的路径 [("behavior","v"), ("trend","mid","v"), ("v",)]
    在实际数据结构里【全部不存在】——behavior 只有 va_now:[v,a]，trend.mid
    没有 v，顶层也没有 v。所以 st["v"] 恒为 0，矛盾检测从未触发过。
    v6 改为 behavior.va_now -> trend.short.v_now 的降级链。

  P4  非阻塞锁丢话 -> pending 覆盖式排队，处理完立刻消费下一句
  P5  timeout 20 -> 8，max_retries=0（否则 8s×3 次重试更久），回复 40 -> 60 字
  P5  prompt 结构化：先接情绪、再给一个具体小建议、不追问
  P6  识别 face_ok，无人脸时不主动关怀、不声称"看到您…"
  P9  主动关怀改为"指标分 + 事件分"联合判定，证据充分时只等 6 秒
  P10 近 3 分钟情绪轨迹进 prompt（不进 history，保持对话干净）
  +   事件名映射修正（v5 写的是 brow_alert，实际发的是 brow_down_high）
  +   收到新语音时打断正在播放的关怀语（/tts_stop）
"""
import json
import os
import re
import threading
import time
from collections import deque

import rclpy
from openai import OpenAI
from rclpy.node import Node
from std_msgs.msg import Bool, String

# ---------------- 词表 ----------------
POS_WORDS = ("没事", "挺好", "还行", "不错", "开心", "好着呢", "不用担心",
             "没关系", "还好", "可以", "别担心", "不累", "挺好听的")
NEG_WORDS = ("累", "难受", "疼", "烦", "睡不着", "不想", "没意思", "闷",
             "压力", "孤单", "算了", "不想动", "没劲", "难过", "害怕",
             "没意思", "空落落", "没盼头")

QUAD_DESC = {
    "Q0": "接近中性", "Q1": "兴奋/愉悦", "Q2": "紧张/愤怒",
    "Q3": "低落/疲惫", "Q4": "平静/放松",
}

# v6: 事件名以视觉节点实际发布的为准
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


class RobotBrainNode(Node):
    def __init__(self):
        super().__init__("robot_brain_node")

        # ---------------- 参数 ----------------
        self.declare_parameter("api_key", os.environ.get("DEEPSEEK_API_KEY", ""))
        self.declare_parameter("base_url", "https://api.deepseek.com")
        self.declare_parameter("model", "deepseek-chat")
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

        self.api_key = self.get_parameter("api_key").value
        self.model = self.get_parameter("model").value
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

        if not self.api_key:
            self.get_logger().error("DEEPSEEK_API_KEY 为空！先 export 或写进 ~/.ds_key")

        # max_retries=0：否则 SDK 会重试 3 次，8s 超时实际卡 24s
        self.client = OpenAI(api_key=self.api_key or "sk-empty",
                             base_url=self.get_parameter("base_url").value,
                             timeout=self.llm_timeout, max_retries=0)

        # ---------------- 感知状态 ----------------
        self.st = {
            "v": 0.0, "a": 0.0, "quadrant": "Q0", "label": "neutral",
            "state_now": "接近中性", "trend": "样本不足", "summary": "",
            "face_ok": False, "stamp": 0.0,
            "psych": {"cognitive_load": 0.0, "fatigue": 0.0, "engagement": 0.0,
                      "tension": 0.0, "sadness": 0.0},
        }
        self.last_face_t = 0.0
        self.events = deque(maxlen=30)          # {"ts","name","desc","score"}
        self.emotion_trace = deque(maxlen=8)    # (ts, quadrant, fatigue, sadness, tension)
        self.last_trace_t = 0.0

        # ---------------- 对话 ----------------
        self.history = []
        self.last_turn_end = 0.0
        self.last_care = 0.0
        self.bad_since = None
        self.dialog_active = False
        self.tts_speaking = False
        self.last_reply = ""

        # P4: 覆盖式排队，不丢话
        self.pending = None
        self.busy = False                 # 是否有一轮 LLM 正在生成（锁内读写）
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
            f"🧠 大脑 v6 就绪｜model={self.model}｜key_len={len(self.api_key)}｜"
            f"关怀: 分数>={self.score_on:.1f} 起算, 证据充分等 {self.proactive_fast:.0f}s")

    # ================= 视觉 =================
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

        # ★ 修复核心 bug：v/a 的真实位置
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
            # 情绪轨迹采样（P10）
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

    # ================= 语音 =================
    def cb_asr(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return
        self.get_logger().info(f"🗣️ 收到语音: {text}")
        self.bad_since = None
        # 用户开口就打断正在播的话（关怀语/上一句回复）
        if self.tts_speaking:
            self.pub_stop.publish(Bool(data=True))
        self.pending = text
        self._kick()

    def cb_dialog(self, msg: Bool):
        self.dialog_active = bool(msg.data)

    def cb_tts(self, msg: Bool):
        self.tts_speaking = bool(msg.data)

    # ================= 上下文 =================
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

    def _evidence(self) -> str:
        now = time.time()
        recent = [e for e in self.events if now - e["ts"] < 120]
        parts = []
        yawns = [e for e in recent if e["name"] == "yawn"]
        if len(yawns) >= 2:
            parts.append(f"最近两分钟打了 {len(yawns)} 个哈欠")
        elif yawns:
            parts.append("刚打了个哈欠")
        if any(e["name"] == "eyes_closed_long" for e in recent):
            parts.append("闭着眼歇了一会儿")
        if any(e["name"] == "brow_down_high" for e in recent):
            parts.append("眉头一直皱着")
        if self.st["trend"] not in ("基本平稳", "样本不足", ""):
            parts.append(self.st["trend"])
        if not parts:
            p = self.st["psych"]
            if p["fatigue"] > 0.60:
                parts.append("看着有点乏")
            elif p["sadness"] > 0.50:
                parts.append("情绪有点低")
            elif p["tension"] > 0.60:
                parts.append("有点紧绷")
        return "，".join(parts)

    def _polarity(self, text: str) -> str:
        p = sum(1 for w in POS_WORDS if w in text)
        n = sum(1 for w in NEG_WORDS if w in text)
        return "pos" if p > n else ("neg" if n > p else "neu")

    def _contradiction_hint(self, text: str) -> str:
        if not self.st["face_ok"]:
            return ""
        pol = self._polarity(text)
        v, p = self.st["v"], self.st["psych"]
        if pol == "pos" and (v < -0.15 or p["tension"] > 0.55 or p["sadness"] > 0.40):
            return ("【一致性提示】用户口头说“没事/还好”这类话，但面部效价 "
                    f"{v:+.2f}、紧张 {p['tension']:.2f}、低落 {p['sadness']:.2f} 偏高。"
                    "不要戳穿，也不要追问，用留余地的方式表达关心"
                    "（例如“那咱就慢慢来，先歇会儿”）。")
        if pol == "neg" and v > 0.30:
            return ("【一致性提示】用户口头在抱怨，但面部偏愉快。"
                    "可以轻松回应，不必过度安慰。")
        return ""

    # ================= LLM =================
    def _kick(self):
        """P4: 有排队的话就开一轮，处理完再回来拿下一句"""
        with self.llm_lock:
            if self.busy or self.pending is None:
                return
            text, self.pending = self.pending, None
            self.busy = True
        threading.Thread(target=self._call_llm, args=(text, False), daemon=True).start()

    def _start_proactive(self) -> bool:
        """主动关怀走同一把锁；有用户的话排队时让位给用户"""
        with self.llm_lock:
            if self.busy or self.pending is not None:
                return False
            self.busy = True
        self.last_care = time.time()
        threading.Thread(target=self._call_llm, args=("", True), daemon=True).start()
        return True

    def _sys_main(self) -> str:
        return (
            "你是家里的陪伴机器人，说话像家人，不用敬语套话，也不用“亲爱的”这类词。"
            f"每次不超过 {self.max_chars} 个字，一到两句，口语。"
            "规则："
            "1) 先用一句话接住对方的情绪，不复述数字，不加括号，不加动作或表情标注；"
            "2) 如果感知显示疲惫、低落或紧张偏高，就给一个很小、马上能做的建议"
            "（喝口水、靠着歇一会儿、把窗开条缝），不要讲大道理；"
            "3) 不追问，一句话里最多一个问题，也不要说“您怎么了”这种空问题；"
            "4) 完全没听清时，只回：我没听清，您再说一遍好吗。"
        )

    def _call_llm(self, user_text: str, proactive: bool):
        try:
            msgs = [{"role": "system", "content": self._sys_main()},
                    {"role": "system", "content": self._state_block()}]
            msgs += self.history[-self.max_hist:]

            if proactive:
                ev = self._evidence()
                ask = "根据当前感知，主动说一句关心的话。"
                if ev:
                    ask += f"你观察到的细节：{ev}。要自然带出来，不要念数字。"
                ask += "不要提问，不要解释原因，不超过 30 字。"
                msgs.append({"role": "user", "content": ask})
            else:
                hint = self._contradiction_hint(user_text)
                if hint:
                    msgs.append({"role": "system", "content": hint})
                msgs.append({"role": "user", "content": user_text})

            self.get_logger().info("🚀 调用大模型…")
            t0 = time.time()
            resp = self.client.chat.completions.create(
                model=self.model, messages=msgs,
                temperature=0.7, max_tokens=180, timeout=self.llm_timeout)
            reply = (resp.choices[0].message.content or "").strip()
            reply = re.sub(r"[（(].*?[)）]|\[.*?\]|\*.*?\*", "", reply).strip()
            reply = self._trim(reply)
            if not reply:
                reply = "我在听呢，您继续说。"

            cost = time.time() - t0
            self.get_logger().info(f"✅ {reply}  ({cost:.1f}s)")
            self.pub_tts.publish(String(data=reply))
            self.last_reply = reply

            self.history.append({"role": "user",
                                 "content": user_text or "（主动关怀）"})
            self.history.append({"role": "assistant", "content": reply})
            if len(self.history) > self.max_hist * 2:
                self.history = self.history[-self.max_hist:]

            now = time.time()
            self.last_turn_end = now
            if proactive:
                self.last_care = now
        except Exception as e:
            self.get_logger().error(f"❌ API 调用失败: {type(e).__name__}: {e}")
        finally:
            self.busy = False
            # P4: 释放后立刻消费排队的下一句（主动关怀结束后，用户的话优先）
            self._kick()

    def _trim(self, reply: str) -> str:
        """超长时在最后一个句末标点处截断，避免说到一半被切"""
        if len(reply) <= self.max_chars:
            return reply
        head = reply[:self.max_chars]
        cut = max(head.rfind(c) for c in "。！？!?；;")
        if cut >= 8:
            return head[:cut + 1]
        cut = max(head.rfind(c) for c in "，,")
        return head[:cut + 1] if cut >= 8 else head

    # ================= 主动关怀 =================
    def _care_score(self) -> float:
        now = time.time()
        p = self.st["psych"]
        ev = sum(e["score"] for e in self.events if now - e["ts"] < 90)
        return (1.6 * p["fatigue"] + 1.3 * p["sadness"]
                + 0.9 * p["tension"] + min(ev, 2.5))

    def _check_proactive(self):
        now = time.time()

        # 没人脸不关怀
        if not self.st["face_ok"] or (now - self.last_face_t) > 3.0:
            self.bad_since = None
            return
        # 对话进行中不插话
        if self.dialog_active and (now - self.last_turn_end) < self.dialog_cooldown:
            self.bad_since = None
            return
        if self.tts_speaking or self.busy:
            return
        if (now - self.last_care) < self.proactive_gap:
            return

        score = self._care_score()
        if score < self.score_on:
            self.bad_since = None
            return

        if self.bad_since is None:
            self.bad_since = now
            p = self.st["psych"]
            self.get_logger().info(
                f"⏳ 关怀计时开始｜分数 {score:.2f}｜疲劳 {p['fatigue']:.2f} "
                f"低落 {p['sadness']:.2f} 紧张 {p['tension']:.2f}")
            return

        need = self.proactive_fast if score >= self.score_fast else self.proactive_hold
        if (now - self.bad_since) < need:
            return

        self.bad_since = None
        self.get_logger().info(f"🔔 主动关怀｜分数 {score:.2f}｜{self._evidence()}")
        if not self._start_proactive():
            return


def main(args=None):
    rclpy.init(args=args)
    node = RobotBrainNode()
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
