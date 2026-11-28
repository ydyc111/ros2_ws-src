#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""face_behavior_node.py -- ROS 2 面部动作与心理状态估算节点"""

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

from face_behavior_detector.face_behavior import (
    FaceBehaviorAnalyzer,
    RuleCoordinateEstimator,
    apply_baseline,
    FEAT_AU,
)
from face_behavior_detector.affect_trend import AffectTrendAnalyzer
from face_behavior_detector.psych_state import PsychStateEstimator

# ---------------- 表情规则（大幅提升负面权重） ----------------
EXPRESSION_RULES = {
    "happy":   [("mouthSmileLeft", 0.9), ("mouthSmileRight", 0.9),
                ("cheekSquintLeft", 0.35), ("cheekSquintRight", 0.35)],
    # 悲伤/抑郁：强调八字眉和嘴角下垂
    "sad":     [("browInnerUp", 1.0), ("mouthFrownLeft", 0.9),
                ("mouthFrownRight", 0.9), ("mouthPressLeft", 0.4), ("mouthPressRight", 0.4)],
    # 愤怒：强调皱眉、眯眼、抿嘴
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

# 大幅降低门限值
SOFTMAX_T, P_GATE, RAW_GATE = 0.25, 0.35, 0.08

# ---------------- 画面显示的英文映射 ----------------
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
    
    # 1. 正常高分判定
    if best != "neutral" and probs[best] >= P_GATE and raw.get(best, 0.0) >= RAW_GATE:
        return best, raw[best]
        
    # 2. 负面情绪专项兜底（防 Neutral 吞掉微弱难过/愤怒）
    neg_emotions = ["sad", "angry", "fear", "disgust"]
    best_neg = max(neg_emotions, key=lambda x: raw[x])
    
    # 只要有微小的负面肌肉动作(0.08以上)，且不是极度接近0，直接强行拉起
    if raw[best_neg] > 0.08 and probs[best_neg] > 0.20:
        return best_neg, raw[best_neg]
        
    return "neutral", 0.0


class FaceBehaviorNode(Node):
    def __init__(self):
        super().__init__("face_behavior_node")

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

        model_path = self.get_parameter("model_path").value
        baseline_path = self.get_parameter("baseline_path").value
        alpha = self.get_parameter("ema_alpha").value
        w_short = self.get_parameter("window_short").value
        w_long = self.get_parameter("window_long").value
        self.brow_alert = float(self.get_parameter("brow_alert").value)
        self.enable_csv = bool(self.get_parameter("enable_csv").value)
        csv_dir = self.get_parameter("csv_dir").value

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

        # ---------------- 分析器 ----------------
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

        self.pub_state = self.create_publisher(String, "/face_behavior_state", 10)
        self.pub_img = self.create_publisher(Image, "/face_behavior_image", 10)
        self.pub_evt = self.create_publisher(String, "/face_behavior_event", 10)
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
                "t", "label", "v", "a", "quadrant",
                "brow_down", "smile", "eye_closure_ratio", "mouth_open_ratio",
                "expressivity", "face_ratio", "action_load", "participation",
                "state_now", "trend_label", "state_baseline", "inertia_v",
                "cog_load", "fatigue", "engagement", "tension", "sadness", "psych_summary"
            ])
            self.get_logger().info(f"CSV 正在写入: {csv_path}")

        self.get_logger().info("face_behavior_node 就绪: 发布 /face_behavior_state + trend + psych")

    def cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        iw = 320
        small = cv2.resize(frame, (iw, int(iw * h / w)), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.ts_ms += 33
        res = self.lm.detect_for_video(mp_img, self.ts_ms)
        t = time.time() - self.t0

        label, score, v, a = "neutral", 0.0, 0.0, 0.0
        if res.face_blendshapes:
            au_raw = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            au = self.ema.update(au_raw)
            au_use = apply_baseline(au, self.base)
            raw, probs = score_expressions(au)
            label, score = decide(raw, probs)
            v, a = self.est.estimate(probs)
        else:
            au_use = self.ema.update({k: 0.0 for k in FEAT_AU})

        # 1. 行为统计
        behavior = self.behavior.update(
            t, v, a, au_use,
            face_ok=bool(res.face_blendshapes),
            jaw=au_use.get("jawOpen", 0.0),
            label=label,
        )
        # 2. 趋势分析
        trend = self.trend.update(t, v, a)
        
        # 3. 心理状态分析
        psych = self.psych.update(behavior, trend)

        # ================= 可视化绘制开始 =================
        s_short = trend["short"]
        m_mid = trend["mid"]
        l_long = trend["long"]

        # 画面英文映射
        state_en = EN_STATE.get(s_short['state_now'], "Unknown")
        trend_en = EN_TREND.get(m_mid['trend'], "Stable")

        # 画关键点
        if res.face_landmarks:
            for i in range(0, len(res.face_landmarks[0]), 4):
                lm = res.face_landmarks[0][i]
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 200, 0), -1)

        # 画左上角基础信息
        cv2.putText(frame, f"{label.upper()} {score:.2f}  VA=({v:+.2f},{a:+.2f})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"State: {state_en} (R={s_short['r_now']:.2f})",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Trend: {trend_en}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # 画右上角 VA 象限图
        size = 100
        x0, y0 = w - size - 10, 10
        cv2.rectangle(frame, (x0, y0), (x0+size, y0+size), (50, 50, 50), -1)
        cx, cy = x0+size//2, y0+size//2
        cv2.line(frame, (cx, y0), (cx, y0+size), (100, 100, 100), 1)
        cv2.line(frame, (x0, cy), (x0+size, cy), (100, 100, 100), 1)
        px = int(cx + v * (size//2 - 10))
        py = int(cy - a * (size//2 - 10))
        cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        # 画左下方心理状态进度条 (增加 Sadness)
        def draw_bar(img, x, y, label_text, val, color):
            cv2.putText(img, label_text, (x, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
            cv2.rectangle(img, (x + 70, y - 8), (x + 170, y + 8), (50, 50, 50), -1)
            w_bar = int(100 * val)
            cv2.rectangle(img, (x + 70, y - 8), (x + 70 + w_bar, y + 8), color, -1)
            cv2.putText(img, f"{val:.2f}", (x + 175, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        start_y = 120
        draw_bar(frame, 10, start_y, "CogLoad ", psych["cognitive_load"], (0, 165, 255))
        draw_bar(frame, 10, start_y + 20, "Fatigue ", psych["fatigue"], (0, 0, 255))
        draw_bar(frame, 10, start_y + 40, "Engage  ", psych["engagement"], (0, 255, 0))
        draw_bar(frame, 10, start_y + 60, "Tension ", psych["tension"], (255, 0, 0))
        draw_bar(frame, 10, start_y + 80, "Sadness ", psych["sadness"], (255, 0, 255))
        
        # 底部综合状态文字 (英文替换)
        psych_summary_en = psych["summary"].replace("高负荷", "HighLoad").replace("疲劳", "Fatigue").replace("专注", "Engaged").replace("紧张", "Tension").replace("低落", "Sadness").replace("平稳", "Stable")
        cv2.putText(frame, f"Psych: {psych_summary_en}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        # ================= 可视化绘制结束 =================

        payload = {
            "stamp": round(t, 2),
            "behavior": behavior,
            "trend": trend,
            "psych_state": psych,
        }

        self.pub_img.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))
        self.pub_state.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        # 事件触发 (brow_down 过高)
        brow = behavior["indices"]["brow_down"]
        if brow >= self.brow_alert and not self.alerted:
            self.alerted = True
            evt = {"type": "brow_down_high", "t": round(t, 2), "brow_down": brow}
            self.pub_evt.publish(String(data=json.dumps(evt, ensure_ascii=False)))
        elif brow < self.brow_alert * 0.8:
            self.alerted = False

        # 终端打印
        if t - self.last_print >= 1.0:
            self.last_print = t
            self.get_logger().info(
                f"[{t:6.1f}s] {label:<7} | 负荷={psych['cognitive_load']:.2f} 疲劳={psych['fatigue']:.2f} "
                f"专注={psych['engagement']:.2f} 紧张={psych['tension']:.2f} 低落={psych['sadness']:.2f} | {psych['summary']}"
            )

        # 写入 CSV
        if self.csv_writer:
            idx = behavior["indices"]
            self.csv_writer.writerow([
                round(t, 2), label, round(v, 3), round(a, 3),
                behavior["quadrant"],
                idx["brow_down"], idx["smile"], idx["eye_closure_ratio"],
                idx["mouth_open_ratio"], idx["expressivity"],
                idx["face_ratio"], idx["action_load"], idx["participation"],
                s_short["state_now"], m_mid["trend"], l_long["state_baseline"], l_long["inertia_v"],
                psych["cognitive_load"], psych["fatigue"], psych["engagement"], psych["tension"], psych["sadness"], psych["summary"]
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
        rclpy.shutdown()


if __name__ == "__main__":
    main()
