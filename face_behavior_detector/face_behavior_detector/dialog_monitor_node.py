#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dialog_monitor_node.py -- 对话看板：语音 -> 大脑 -> TTS 全链路可视化

订阅：
  /asr_text            用户说的话（ASR 结果）
  /ros_piper/speak     大模型回复（即将播报的文本）
  /tts_speaking        TTS 是否正在播
  /face_behavior_state 当前情绪状态
发布：
  /dialog_log          String(JSON)，每轮结束时一行，供录制/分析/入库

用法：
  ros2 run face_behavior_detector dialog_monitor_node
  ros2 run face_behavior_detector dialog_monitor_node --ros-args \
       -p keep_turns:=8 -p log_file:="$HOME/dialog.log" -p clear_screen:=false
"""
import json
import os
import sys
import time
from collections import deque

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

C = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    "gray": "\033[90m",
}

HINT_TEXTS = ("没听清", "再说一遍", "哎，您说", "我在听")


class Turn:
    """一轮对话：用户说 -> 模型想 -> 机器人说"""
    __slots__ = ("idx", "t", "user", "reply", "t_user", "t_reply",
                 "tts_on", "tts_off", "is_hint")

    def __init__(self, idx, t, user="", is_hint=False):
        self.idx = idx
        self.t = t
        self.user = user
        self.reply = ""
        self.t_user = t if user else None
        self.t_reply = None
        self.tts_on = None
        self.tts_off = None
        self.is_hint = is_hint

    def latency(self):
        """返回 (LLM 秒, TTS 秒, 总秒)，未知的项为 None"""
        llm = (self.t_reply - self.t_user) if (self.t_user and self.t_reply) else None
        tts = (self.tts_off - self.tts_on) if (self.tts_on and self.tts_off) else None
        total = None
        if self.t_user:
            end = self.tts_off or self.t_reply
            if end:
                total = end - self.t_user
        return llm, tts, total


class DialogMonitorNode(Node):
    def __init__(self):
        super().__init__("dialog_monitor_node")
        self.declare_parameter("keep_turns", 6)
        self.declare_parameter("log_file", os.path.expanduser("~/dialog.log"))
        self.declare_parameter("clear_screen", True)
        self.declare_parameter("show_state", True)

        self.keep = int(self.get_parameter("keep_turns").value)
        self.log_file = self.get_parameter("log_file").value
        self.clear = bool(self.get_parameter("clear_screen").value) and sys.stdout.isatty()
        self.show_state = bool(self.get_parameter("show_state").value)

        self.turns = deque(maxlen=self.keep)
        self.idx = 0
        self.state = "idle"          # idle / hearing / thinking / speaking
        self.state_t = time.time()
        self.t0 = time.time()

        self.emo = {"quadrant": "-", "label": "-", "fatigue": 0.0,
                    "tension": 0.0, "sadness": 0.0, "summary": ""}
        self.tts_speaking = False

        self.create_subscription(String, "/asr_text", self.cb_asr, 10)
        self.create_subscription(String, "/ros_piper/speak", self.cb_speak, 10)
        self.create_subscription(Bool, "/tts_speaking", self.cb_tts, 10)
        self.create_subscription(String, "/face_behavior_state", self.cb_face, 10)
        self.pub_log = self.create_publisher(String, "/dialog_log", 10)

        self.create_timer(0.5, self._tick)
        self._render()
        self.get_logger().info(f"📋 对话看板启动｜保留 {self.keep} 轮｜日志 {self.log_file}")

    # ---------- 订阅回调 ----------
    def cb_asr(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return
        self.idx += 1
        self.turns.appendleft(Turn(self.idx, time.time(), user=text))
        self._set_state("thinking")
        self._render()

    def cb_speak(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return
        is_hint = any(h in text for h in HINT_TEXTS)
        # 找最近一条还没回复的轮次（3 秒内）
        target = None
        now = time.time()
        for t in self.turns:
            if not t.reply and (is_hint or (t.t_user and now - t.t_user < 8)):
                target = t
                break
        if target is None:
            self.idx += 1
            target = Turn(self.idx, now, user="（主动/系统）", is_hint=is_hint)
            self.turns.appendleft(target)
        target.reply = text
        target.t_reply = now
        target.is_hint = is_hint
        if self.state != "speaking":
            self._set_state("thinking")
        self._render()

    def cb_tts(self, msg: Bool):
        on = bool(msg.data)
        if on == self.tts_speaking:
            return
        self.tts_speaking = on
        now = time.time()
        if on:
            self._set_state("speaking")
            for t in self.turns:
                if t.reply and t.tts_on is None:
                    t.tts_on = now
                    break
        else:
            self._set_state("idle")
            for t in self.turns:
                if t.tts_on and t.tts_off is None:
                    t.tts_off = now
                    self._log_turn(t)
                    break
        self._render()

    def cb_face(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        beh = d.get("behavior") or {}
        ps = d.get("psych_state") or {}
        self.emo["quadrant"] = beh.get("quadrant") or d.get("quadrant") or "-"
        self.emo["label"] = beh.get("label") or d.get("label") or "-"
        for k in ("fatigue", "tension", "sadness"):
            v = ps.get(k)
            if isinstance(v, (int, float)):
                self.emo[k] = float(v)
        self.emo["summary"] = ps.get("summary") or ""
        if self.state in ("idle",):
            self._render()

    # ---------- 内部 ----------
    def _set_state(self, s):
        if s != self.state:
            self.state = s
            self.state_t = time.time()

    def _log_turn(self, t: Turn):
        rec = {
            "turn": t.idx, "ts": round(t.t, 3), "user": t.user, "reply": t.reply,
            "is_hint": t.is_hint,
            "llm_s": None, "tts_s": None, "total_s": None,
            "emo": dict(self.emo),
        }
        llm, tts, total = t.latency()
        rec["llm_s"] = round(llm, 2) if llm is not None else None
        rec["tts_s"] = round(tts, 2) if tts is not None else None
        rec["total_s"] = round(total, 2) if total is not None else None
        try:
            with open(os.path.expanduser(self.log_file), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            self.get_logger().warn(f"写日志失败: {e}")
        self.pub_log.publish(String(data=json.dumps(rec, ensure_ascii=False)))

    def _tick(self):
        # thinking 超过 15 秒没结果，退回 idle，避免状态卡死
        if self.state == "thinking" and time.time() - self.state_t > 15:
            self._set_state("idle")
        self._render()

    # ---------- 渲染 ----------
    def _state_line(self):
        s = self.state
        dur = time.time() - self.state_t
        if s == "speaking":
            return f"{C['green']}● 播报中{C['reset']} {dur:.1f}s"
        if s == "thinking":
            return f"{C['yellow']}● 思考中{C['reset']} {dur:.1f}s"
        if s == "hearing":
            return f"{C['cyan']}● 拾音中{C['reset']}"
        return f"{C['gray']}● 待唤醒{C['reset']}"

    def _render(self):
        if self.clear:
            sys.stdout.write("\033[2J\033[H")
        up = int(time.time() - self.t0)
        hh, mm, ss = up // 3600, (up % 3600) // 60, up % 60
        W = 72
        out = []
        out.append(f"{C['bold']}{'═' * W}{C['reset']}")
        out.append(f"{C['bold']}  对话看板{C['reset']}   运行 {hh:02d}:{mm:02d}:{ss:02d}"
                   f"   轮次 {self.idx}   {self._state_line()}")
        out.append(f"{C['bold']}{'═' * W}{C['reset']}")

        if self.show_state:
            e = self.emo
            out.append(
                f"  情绪 {C['magenta']}{e['quadrant']}{C['reset']} {e['label']}"
                f"   疲劳 {e['fatigue']:.2f}  紧张 {e['tension']:.2f}  低落 {e['sadness']:.2f}")
            if e["summary"]:
                out.append(f"  {C['dim']}{e['summary']}{C['reset']}")
            out.append(f"{C['gray']}{'─' * W}{C['reset']}")

        if not self.turns:
            out.append(f"  {C['dim']}还没有对话。先喊唤醒词，再说一句话。{C['reset']}")
        for t in self.turns:
            llm, tts, total = t.latency()
            tag = "提示" if t.is_hint else "对话"
            ts = time.strftime("%H:%M:%S", time.localtime(t.t))
            out.append(f"  {C['dim']}第 {t.idx} 轮 · {ts} · {tag}{C['reset']}")
            if t.user:
                color = C["gray"] if t.is_hint else C["cyan"]
                out.append(f"    {color}🗣 你  {C['reset']}{t.user}")
            if t.reply:
                color = C["yellow"] if t.is_hint else C["green"]
                out.append(f"    {color}🤖 机器人{C['reset']}{t.reply}")
                lat = []
                if llm is not None:
                    lat.append(f"LLM {llm:.1f}s")
                if tts is not None:
                    lat.append(f"TTS {tts:.1f}s")
                if total is not None:
                    lat.append(f"总 {total:.1f}s")
                if lat:
                    out.append(f"    {C['dim']}⏱ {' | '.join(lat)}{C['reset']}")
            else:
                out.append(f"    {C['dim']}🤖 机器人  ……等待回复{C['reset']}")
            out.append(f"{C['gray']}{'─' * W}{C['reset']}")

        out.append(f"{C['bold']}{'═' * W}{C['reset']}")
        print("\n".join(out), flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = DialogMonitorNode()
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
