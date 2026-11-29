#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""face_behavior_node_renew.py (v6) -- 纯感知：面部动作 + 心理状态 + 行为事件

相对 v5 的改动（对应诊断报告 P6/P7/P8）：
  P6  payload 显式携带 face_ok，无人脸时不再发布"v=0 / 平稳"的假状态
  P7  时间戳改为真实时钟（原来固定 +33ms，实际帧率低于 30 时会错乱）
  P7  新增 target_fps 限帧，把 CPU 让给 ASR / Piper（VM 上这是"整体慢"的根因）
  P8  新增 yawn / eyes_closed_long / face_lost / face_back 事件，滞回防抖
  +   顶层补齐 v / a / label / quadrant，兼容下游解析（v5 的 brain 取不到 v/a）
  +   无人脸时冻结 behavior/trend/psych，不让"没人"污染统计与基线
"""
import csv
import json
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# 导入包内核心模块（笔记53核心）
from face_behavior_detector.face_behavior import (
    FaceBehaviorAnalyzer,
    RuleCoordinateEstimator,
    apply_baseline,
)
from face_behavior_detector.affect_trend import AffectTrendAnalyzer
from face_behavior_detector.psych_state import PsychStateEstimator

# ---------------- 表情规则 ----------------
EXPRESSION_RULES = {
    "happy":   [("mouthSmileLeft", 0.9), ("mouthSmileRight", 0.9),
                ("cheekSquintLeft", 0.35), ("cheekSquintRight", 0.35)],
    "sad":     [("browInnerUp", 1.0), ("mouthFrownLeft", 0.9),
                ("mouthFrownRight", 0.9), ("mouthPressLeft", 0.4), ("mouthPressRight", 0.4)],
    "angry":   [("browDownLeft", 0.9), ("browDownRight", 0.9),
                ("eyeSquintLeft", 0.4), ("eyeSquintRight", 0.4),
                ("noseSneerLeft", 0.5), ("noseSneerRight", 0.5)],
    "surprise": [("jawOpen", 0.8), ("browOuterUpLeft", 0.6),
                 ("browOuterUpRight", 0.6)],
    "fear":    [("browInnerUp", 0.6), ("eyeWideLeft", 0.8),
                ("eyeWideRight", 0.8), ("mouthStretchLeft", 0.5),
                ("mouthStretchRight", 0.5)],
    "disgust": [("noseSneerLeft", 1.0), ("noseSneerRight", 1.0),
                ("mouthUpperUpLeft", 0.6), ("mouthUpperUpRight", 0.6)],
}

SOFTMAX_T, P_GATE, RAW_GATE = 0.25, 0.35, 0.08

EN_STATE = {
    "接近中性": "Neutral", "兴奋/愉悦": "Excited", "紧张/警觉": "Alert",
    "愤怒/激越": "Angry", "失望/低落": "Down", "悲伤/疲惫": "Sad",
    "平静/松弛": "Calm", "安宁/安心": "Peaceful", "满足/愉快": "Happy",
    "样本不足": "Insufficient"
}
EN_TREND = {
    "基本平稳": "Stable", "向兴奋/愉悦方向移动": "Moving to Excited",
    "向紧张/警觉方向移动": "Moving to Alert", "向愤怒/激越方向移动": "Moving to Angry",
    "向失望/低落方向移动": "Moving to Down", "向悲伤/疲惫方向移动": "Moving to Sad",
    "向平静/松弛方向移动": "Moving to Calm", "向安宁/安心方向移动": "Moving to Peaceful",
    "向满足/愉快方向移动": "Moving to Happy", "样本不足": "Insufficient"
}


class EMA:
    def __init__(self, alpha=0.35):
        self.alpha = float(alpha)
        self.v = {}

    def update(self, d):
        for k, val in d.items():
            self.v[k] = val if k not in self.v else self.alpha * val + (1 - self.alpha) * self.v[k]
        return dict(self.v)


def score_expressions(au):
    raw = {}
    for name, rules in EXPRESSION_RULES.items():
        s = sum(w for _, w in rules)
        raw[name] = sum(w * au.get(k, 0.0) for k, w in rules) / s
    raw["neutral"] = max(0.0, 1.0 - max(raw.values())) if raw else 0.0
    m = max(raw.values())
    ex = {k: float(np.exp((v - m) / SOFTMAX_T)) for k, v in raw.items()}
    tot = sum(ex.values())
    probs = {k: ex[k] / tot for k in ex}
    return raw, probs


def decide(raw, probs):
    best = max(probs, key=probs.get)
    if best != "neutral" and probs[best] >= P_GATE and raw.get(best, 0.0) >= RAW_GATE:
        return best, raw[best]
    neg_emotions = ["sad", "angry", "fear", "disgust"]
    best_neg = max(neg_emotions, key=lambda x: raw[x])
    if raw[best_neg] > 0.08 and probs[best_neg] > 0.20:
        return best_neg, raw[best_neg]
    return "neutral", 0.0


class Hysteresis:
    """上升沿触发 + 持续时长要求，避免事件抖动"""

    def __init__(self, on, off, hold=0.0):
        self.on = float(on)
        self.off = float(off)
        self.hold = float(hold)
        self.active = False
        self.since = None

    def step(self, t, val):
        if self.active:
            if val < self.off:
                self.active = False
                self.since = None
                return "off"
            return None
        if val >= self.on:
            if self.since is None:
                self.since = t
            if (t - self.since) >= self.hold:
                self.active = True
                return "on"
        else:
            self.since = None
        return None


def _empty_behavior():
    keys = ["brow_down", "brow_inner", "smile", "cheek", "eye_closure_ratio",
            "mouth_open_ratio", "expressivity", "face_ratio", "neg_load",
            "action_load", "participation"]
    return {
        "t": 0.0, "va_now": [0.0, 0.0], "va_mean": [0.0, 0.0], "va_std": [0.0, 0.0],
        "quadrant": "Q0", "quadrant_desc": "接近原点",
        "indices": {k: 0.0 for k in keys},
        "level": {"action_load": "低", "participation": "低"},
        "n": 0, "window_s": 0.0,
    }


def _empty_trend():
    return {
        "short": {"v_now": 0.0, "a_now": 0.0, "r_now": 0.0, "theta_deg": 0.0,
                  "state_now": "接近中性", "intensity_now": "极低"},
        "mid": {"slope_v": 0.0, "slope_a": 0.0, "trend": "样本不足",
                "trend_mag": 0.0, "n_mid": 0},
        "long": {"v_mean": 0.0, "a_mean": 0.0, "r_mean": 0.0, "v_std": 0.0,
                 "a_std": 0.0, "inertia_v": 0.0, "inertia_a": 0.0,
                 "state_baseline": "样本不足", "n_long": 0},
        "state_summary": "样本不足",
    }


def _empty_psych():
    return {"cognitive_load": 0.0, "fatigue": 0.0, "engagement": 0.0,
            "tension": 0.0, "sadness": 0.0, "summary": "样本不足"}


class FaceBehaviorNode(Node):
    def __init__(self):
        super().__init__("face_behavior_node_renew")

        # ---------------- 参数 ----------------
        self.declare_parameter("model_path", os.path.expanduser("~/models/face_landmarker.task"))
        self.declare_parameter("baseline_path", "")
        self.declare_parameter("ema_alpha", 0.35)
        self.declare_parameter("window_short", 30.0)
        self.declare_parameter("window_long", 180.0)
        self.declare_parameter("trend_short_s", 30.0)
        self.declare_parameter("trend_mid_s", 180.0)
        self.declare_parameter("trend_long_s", 900.0)
        self.declare_parameter("brow_alert", 0.50)
        self.declare_parameter("enable_csv", True)
        self.declare_parameter("csv_dir", os.path.expanduser("~/expr_behavior/out"))
        # ---- v6 新增 ----
        self.declare_parameter("target_fps", 12.0)      # 限帧，默认 12fps 足够情绪识别
        self.declare_parameter("jaw_yawn", 0.55)        # 哈欠：张口阈值
        self.declare_parameter("eye_closed", 0.85)      # 闭眼：眼睑闭合比
        self.declare_parameter("eye_closed_hold", 2.0)  # 闭眼持续多久算事件
        self.declare_parameter("face_lost_s", 3.0)      # 多久没人脸算离开

        model_path = self.get_parameter("model_path").value
        baseline_path = self.get_parameter("baseline_path").value
        alpha = self.get_parameter("ema_alpha").value
        w_short = self.get_parameter("window_short").value
        w_long = self.get_parameter("window_long").value
        self.brow_alert = float(self.get_parameter("brow_alert").value)
        self.enable_csv = bool(self.get_parameter("enable_csv").value)
        csv_dir = self.get_parameter("csv_dir").value
        self.target_fps = max(1.0, float(self.get_parameter("target_fps").value))
        self.jaw_yawn = float(self.get_parameter("jaw_yawn").value)
        self.eye_closed = float(self.get_parameter("eye_closed").value)
        self.eye_closed_hold = float(self.get_parameter("eye_closed_hold").value)
        self.face_lost_s = float(self.get_parameter("face_lost_s").value)

        # ---------------- 模型初始化 ----------------
        if not os.path.exists(model_path):
            self.get_logger().error(f"模型文件不存在: {model_path}")
            raise FileNotFoundError(model_path)

        opt = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
        )
        self.lm = vision.FaceLandmarker.create_from_options(opt)

        # ---------------- 分析器（笔记53核心） ----------------
        self.ema = EMA(alpha)
        self.est = RuleCoordinateEstimator()
        self.behavior = FaceBehaviorAnalyzer(w_short, w_long)
        self.trend = AffectTrendAnalyzer(
            short_s=float(self.get_parameter("trend_short_s").value),
            mid_s=float(self.get_parameter("trend_mid_s").value),
            long_s=float(self.get_parameter("trend_long_s").value),
        )
        self.psych = PsychStateEstimator()

        self.base = None
        if baseline_path and os.path.exists(baseline_path):
            self.base = json.load(open(baseline_path, encoding="utf-8"))
            self.get_logger().info(f"已加载基线: {baseline_path}")

        # ---------------- ROS 接口 ----------------
        self.bridge = CvBridge()
        self.ts_ms = 0
        self.t0 = time.time()
        self.alerted = False
        self.last_print = 0.0
        self._last_proc = 0.0

        # 无人脸时的缓存（冻结，不污染统计）
        self.last_behavior = _empty_behavior()
        self.last_trend = _empty_trend()
        self.last_psych = _empty_psych()
        self.face_ok = False
        self.last_face_t = 0.0
        self.face_lost_fired = False

        # 事件滞回器（P8）
        self.ev_yawn = Hysteresis(self.jaw_yawn, self.jaw_yawn * 0.45, 0.10)
        self.ev_eye = Hysteresis(self.eye_closed, self.eye_closed - 0.15, self.eye_closed_hold)
        self.ev_brow = Hysteresis(self.brow_alert, self.brow_alert * 0.8, 0.20)

        # 发布者
        self.pub_state = self.create_publisher(String, "/face_behavior_state", 10)
        self.pub_img = self.create_publisher(Image, "/face_behavior_image", 10)
        self.pub_evt = self.create_publisher(String, "/face_behavior_event", 10)

        # 订阅者
        self.create_subscription(Image, "/image_raw", self.cb, 10)

        # ---------------- CSV 初始化 ----------------
        self.csv_file = None
        self.csv_writer = None
        if self.enable_csv:
            os.makedirs(csv_dir, exist_ok=True)
            csv_path = os.path.join(csv_dir, "ros_face_behavior.csv")
            self.csv_file = open(csv_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "t", "face_ok", "label", "v", "a", "quadrant",
                "brow_down", "smile", "eye_closure_ratio", "mouth_open_ratio",
                "expressivity", "face_ratio", "action_load", "participation",
                "state_now", "trend_label", "state_baseline", "inertia_v",
                "cog_load", "fatigue", "engagement", "tension", "sadness", "psych_summary"
            ])
            self.get_logger().info(f"CSV 正在写入: {csv_path}")

        self.get_logger().info(
            f"视觉感知 v6 就绪: 限帧 {self.target_fps:.0f}fps，发布纯状态 + 4 类行为事件")

    # ---------------- 事件发布 ----------------
    def _emit(self, t, etype, **kw):
        evt = {"type": etype, "t": round(t, 2), "ts": round(time.time(), 3)}
        evt.update(kw)
        self.pub_evt.publish(String(data=json.dumps(evt, ensure_ascii=False)))

    def cb(self, msg: Image):
        now = time.time()

        # ---- P7: 限帧，别和 ASR/Piper 抢 CPU ----
        if now - self._last_proc < 1.0 / self.target_fps:
            return
        self._last_proc = now

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        iw = 320
        small = cv2.resize(frame, (iw, int(iw * h / w)), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

        # ---- P7: 真实时间戳（原来固定 +33ms，会与真实帧率脱节）----
        self.ts_ms = int((now - self.t0) * 1000)
        res = self.lm.detect_for_video(mp_img, self.ts_ms)
        t = now - self.t0

        face_ok = bool(res.face_blendshapes)
        label, score, v, a = "neutral", 0.0, 0.0, 0.0

        if face_ok:
            self.last_face_t = t
            if self.face_lost_fired:
                self.face_lost_fired = False
                self._emit(t, "face_back")
            self.face_ok = True

            au_raw = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            au = self.ema.update(au_raw)
            au_use = apply_baseline(au, self.base)
            raw, probs = score_expressions(au)
            label, score = decide(raw, probs)
            v, a = self.est.estimate(probs)

            # 1. 行为统计
            behavior = self.behavior.update(
                t, v, a, au_use,
                face_ok=True,
                jaw=au_use.get("jawOpen", 0.0),
                label=label,
            )
            # 2. 趋势分析
            trend = self.trend.update(t, v, a)
            # 3. 心理状态分析
            psych = self.psych.update(behavior, trend)

            self.last_behavior, self.last_trend, self.last_psych = behavior, trend, psych
        else:
            # ---- P6: 没人脸就冻结，不发布"v=0/平稳"的假状态 ----
            self.face_ok = False
            behavior, trend, psych = self.last_behavior, self.last_trend, self.last_psych
            # 不动 EMA：脸回来时 AU 是连续的；事件检测值按 0 处理，避免残留哈欠
            au_use = {}

            if (not self.face_lost_fired) and (t - self.last_face_t > self.face_lost_s):
                self.face_lost_fired = True
                self._emit(t, "face_lost", gap_s=round(t - self.last_face_t, 1))

        # ---------------- 事件检测（P8）----------------
        idx = behavior.get("indices", {})
        jaw_val = float(au_use.get("jawOpen", 0.0))
        eye_val = float(idx.get("eye_closure_ratio", 0.0))
        brow_val = float(idx.get("brow_down", 0.0))

        if self.ev_yawn.step(t, jaw_val) == "on":
            self._emit(t, "yawn", jaw=round(jaw_val, 2))
        if self.ev_eye.step(t, eye_val) == "on":
            self._emit(t, "eyes_closed_long", eye=round(eye_val, 2),
                       hold_s=self.eye_closed_hold)
        if self.ev_brow.step(t, brow_val) == "on":
            self._emit(t, "brow_down_high", brow=round(brow_val, 2))

        # ---------------- 可视化 ----------------
        s_short = trend["short"]
        m_mid = trend["mid"]
        l_long = trend["long"]
        state_en = EN_STATE.get(s_short.get("state_now", ""), "Unknown")
        trend_en = EN_TREND.get(m_mid.get("trend", ""), "Stable")

        if face_ok and res.face_landmarks:
            for i in range(0, len(res.face_landmarks[0]), 4):
                lm = res.face_landmarks[0][i]
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 200, 0), -1)

        if face_ok:
            cv2.putText(frame, f"{label.upper()} {score:.2f}  VA=({v:+.2f},{a:+.2f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "NO FACE", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"State: {state_en} (R={s_short.get('r_now', 0.0):.2f})",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Trend: {trend_en}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        size = 100
        x0, y0 = w - size - 10, 10
        cv2.rectangle(frame, (x0, y0), (x0 + size, y0 + size), (50, 50, 50), -1)
        cx, cy = x0 + size // 2, y0 + size // 2
        cv2.line(frame, (cx, y0), (cx, y0 + size), (100, 100, 100), 1)
        cv2.line(frame, (x0, cy), (x0 + size, cy), (100, 100, 100), 1)
        px = int(cx + v * (size // 2 - 10))
        py = int(cy - a * (size // 2 - 10))
        cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        def draw_bar(img, x, y, label_text, val, color):
            cv2.putText(img, label_text, (x, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
            cv2.rectangle(img, (x + 70, y - 8), (x + 170, y + 8), (50, 50, 50), -1)
            w_bar = int(100 * max(0.0, min(1.0, float(val))))
            cv2.rectangle(img, (x + 70, y - 8), (x + 70 + w_bar, y + 8), color, -1)
            cv2.putText(img, f"{val:.2f}", (x + 175, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        start_y = 120
        draw_bar(frame, 10, start_y, "CogLoad ", psych["cognitive_load"], (0, 165, 255))
        draw_bar(frame, 10, start_y + 20, "Fatigue ", psych["fatigue"], (0, 0, 255))
        draw_bar(frame, 10, start_y + 40, "Engage  ", psych["engagement"], (0, 255, 0))
        draw_bar(frame, 10, start_y + 60, "Tension ", psych["tension"], (255, 0, 0))
        draw_bar(frame, 10, start_y + 80, "Sadness ", psych["sadness"], (0, 0, 255))

        psych_summary_en = (psych["summary"]
                            .replace("高负荷", "HighLoad").replace("疲劳", "Fatigue")
                            .replace("专注", "Engaged").replace("紧张", "Tension")
                            .replace("低落", "Sadness").replace("平稳", "Stable"))
        cv2.putText(frame, f"Psych: {psych_summary_en}", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # ---------------- 发布 ----------------
        payload = {
            "stamp": round(time.time(), 3),
            "t": round(t, 2),
            "face_ok": bool(face_ok),
            # 顶层补齐：v5 的 brain 就是因为没有这三个键而永远读到 0
            "label": label,
            "v": round(v, 3),
            "a": round(a, 3),
            "quadrant": behavior.get("quadrant", "Q0"),
            "behavior": behavior,
            "trend": trend,
            "psych_state": psych,
        }
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))
        self.pub_state.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        if t - self.last_print >= 1.0:
            self.last_print = t
            self.get_logger().info(
                f"[{t:6.1f}s] {'FACE' if face_ok else 'NONE'} {label:<7} | "
                f"负荷={psych['cognitive_load']:.2f} 疲劳={psych['fatigue']:.2f} "
                f"专注={psych['engagement']:.2f} 紧张={psych['tension']:.2f} "
                f"低落={psych['sadness']:.2f} | {psych['summary']}")

        if self.csv_writer and behavior.get("n", 0) > 0:
            idx = behavior["indices"]
            self.csv_writer.writerow([
                round(t, 2), int(face_ok), label, round(v, 3), round(a, 3),
                behavior["quadrant"],
                idx["brow_down"], idx["smile"], idx["eye_closure_ratio"],
                idx["mouth_open_ratio"], idx["expressivity"],
                idx["face_ratio"], idx["action_load"], idx["participation"],
                s_short["state_now"], m_mid["trend"], l_long["state_baseline"], l_long["inertia_v"],
                psych["cognitive_load"], psych["fatigue"], psych["engagement"],
                psych["tension"], psych["sadness"], psych["summary"]
            ])

    def destroy_node(self):
        if self.csv_file:
            self.csv_file.close()
        try:
            self.lm.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FaceBehaviorNode()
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
