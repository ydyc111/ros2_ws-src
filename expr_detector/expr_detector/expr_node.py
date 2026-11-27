#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, time#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 2 节点：订阅 /image_raw，发布 /expr_image、/expression_info、/expr_event"""
import os, json, time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

EXPRESSION_RULES = {
    "happy":   [("mouthSmileLeft", 0.9), ("mouthSmileRight", 0.9),
                ("cheekSquintLeft", 0.35), ("cheekSquintRight", 0.35)],
    "sad":     [("browInnerUp", 0.8), ("mouthFrownLeft", 0.6),
                ("mouthFrownRight", 0.6), ("mouthShrugLower", 0.3)],
    "angry":   [("browDownLeft", 0.8), ("browDownRight", 0.8),
                ("eyeSquintLeft", 0.4), ("eyeSquintRight", 0.4),
                ("mouthPressLeft", 0.35), ("mouthPressRight", 0.35)],
    "surprise":[("jawOpen", 0.8), ("browOuterUpLeft", 0.6), ("browOuterUpRight", 0.6),
                ("eyeWideLeft", 0.5), ("eyeWideRight", 0.5)],
    "fear":    [("browInnerUp", 0.6), ("eyeWideLeft", 0.6), ("eyeWideRight", 0.6),
                ("mouthStretchLeft", 0.5), ("mouthStretchRight", 0.5)],
    "disgust": [("noseSneerLeft", 0.9), ("noseSneerRight", 0.9),
                ("mouthUpperUpLeft", 0.5), ("mouthUpperUpRight", 0.5),
                ("browDownLeft", 0.25), ("browDownRight", 0.25)],
}
CLASSES = list(EXPRESSION_RULES.keys())
SOFTMAX_T, P_GATE, RAW_GATE = 0.12, 0.42, 0.18


class ExprNode(Node):
    def __init__(self):
        super().__init__("expr_node")
        self.declare_parameter("model_path", os.path.expanduser("~/models/face_landmarker.task"))
        self.declare_parameter("ema_alpha", 0.35)
        self.declare_parameter("on_thr", 0.45)
        self.declare_parameter("off_thr", 0.30)
        model = self.get_parameter("model_path").value
        self.alpha = self.get_parameter("ema_alpha").value
        self.on_thr = self.get_parameter("on_thr").value
        self.off_thr = self.get_parameter("off_thr").value

        opt = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opt)

        self.bridge = CvBridge()
        self.ema = {}
        self.state, self.pending, self.pending_n, self.exit_n = "neutral", None, 0, 0
        self.cur = None
        self.ts_ms = 0

        self.pub_img = self.create_publisher(Image, "/expr_image", 10)
        self.pub_info = self.create_publisher(String, "/expression_info", 10)
        self.pub_evt = self.create_publisher(String, "/expr_event", 10)
        self.create_subscription(Image, "/image_raw", self.cb, 10)
        self.get_logger().info("expr_node 已启动，订阅 /image_raw")

    def score(self, au):
        raw = {}
        for name, rules in EXPRESSION_RULES.items():
            s = sum(w for _, w in rules)
            raw[name] = sum(w * au.get(k, 0.0) for k, w in rules) / s
        m = max(raw.values())
        ex = {k: float(np.exp((v - m) / SOFTMAX_T)) for k, v in raw.items()}
        tot = sum(ex.values())
        probs = {k: ex[k] / tot for k in ex}
        best = max(probs, key=probs.get)
        if probs[best] >= P_GATE and raw[best] >= RAW_GATE:
            return best, raw[best], raw, probs
        return "neutral", 0.0, raw, probs

    def update_state(self, label, score, now):
        evt = None
        if self.state == "neutral":
            if label == "neutral" or score < self.on_thr:
                self.pending, self.pending_n = None, 0
                return None
            self.pending_n = self.pending_n + 1 if label == self.pending else 1
            self.pending = label
            if self.pending_n >= 3:
                self.state = label
                self.cur = {"label": label, "t_start": now, "peak": score}
                self.pending, self.pending_n = None, 0
        else:
            if label == self.state and score >= self.off_thr:
                self.exit_n = 0
                self.cur["peak"] = max(self.cur["peak"], score)
            else:
                self.exit_n += 1
                if self.exit_n >= 5:
                    evt = {"label": self.cur["label"],
                           "t_start": round(self.cur["t_start"], 2),
                           "t_end": round(now, 2),
                           "duration": round(now - self.cur["t_start"], 2),
                           "peak": round(self.cur["peak"], 3)}
                    self.get_logger().info(f"事件: {evt}")
                    self.state, self.exit_n, self.cur = "neutral", 0, None
        return evt

    def cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        iw = 320
        small = cv2.resize(frame, (iw, int(iw * h / w)), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.ts_ms += 33
        res = self.landmarker.detect_for_video(mp_img, self.ts_ms)

        label, score, raw = "neutral", 0.0, {k: 0.0 for k in CLASSES}
        if res.face_blendshapes:
            au_raw = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            for k, v in au_raw.items():
                self.ema[k] = v if k not in self.ema else self.alpha * v + (1 - self.alpha) * self.ema[k]
            label, score, raw, _ = self.score(self.ema)
            if res.face_landmarks:
                for i in range(0, len(res.face_landmarks[0]), 4):
                    lm = res.face_landmarks[0][i]
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 200, 0), -1)

        now = time.time()
        evt = self.update_state(label, score, now)

        cv2.putText(frame, f"{label.upper()} {score:.2f}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))
        self.pub_info.publish(String(data=json.dumps({
            "stamp": round(now, 3),
            "label": label,
            "score": round(score, 3),
            "scores": {k: round(v, 3) for k, v in raw.items()},
            "face": bool(res.face_blendshapes),
            "state": self.state,
        }, ensure_ascii=False)))
        if evt:
            self.pub_evt.publish(String(data=json.dumps(evt, ensure_ascii=False)))

    def destroy_node(self):
        self.landmarker.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = ExprNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
