#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""face_behavior.py -- 面部动作统计（不推断情绪或心理状态）"""
import collections
import numpy as np

PROTOTYPE_COORDS = {
    "happy":    (0.80, 0.35),
    "sad":      (-0.70, -0.35),
    "angry":    (-0.60, 0.70),
    "surprise": (0.10, 0.80),
    "fear":     (-0.55, 0.75),
    "disgust":  (-0.75, 0.30),
    "neutral":  (0.00, 0.00),
}
# 补全了 missing 的 right 嘴角特征
FEAT_AU = [
    "mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "jawOpen", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "noseSneerLeft", "noseSneerRight", "mouthFrownLeft", "mouthFrownRight",
]
QUADRANTS = {
    "Q0": "接近原点", "Q1": "V+ A+", "Q2": "V- A+",
    "Q3": "V- A-", "Q4": "V+ A-",
}

def apply_baseline(au, base):
    if not base:
        return au
    m = base.get("mean", {})
    if not m:
        return au
    return {k: float(max(0.0, v - m.get(k, 0.0))) for k, v in au.items()}

def quadrant_of(v, a, dead=0.12):
    if abs(v) < dead and abs(a) < dead:
        return "Q0"
    if v >= 0 and a >= 0:
        return "Q1"
    if v < 0 <= a:
        return "Q2"
    if v < 0 and a < 0:
        return "Q3"
    return "Q4"

class RuleCoordinateEstimator:
    def estimate(self, probs):
        v = sum(float(p) * PROTOTYPE_COORDS.get(k, (0.0, 0.0))[0]
                for k, p in probs.items())
        a = sum(float(p) * PROTOTYPE_COORDS.get(k, (0.0, 0.0))[1]
                for k, p in probs.items())
        return float(np.clip(v, -1, 1)), float(np.clip(a, -1, 1))

class FaceBehaviorAnalyzer:
    def __init__(self, window_short=30.0, window_long=180.0):
        self.w_short = float(window_short)
        self.w_long = float(window_long)
        self.buf = collections.deque(maxlen=int(max(window_long, 1) * 60))
        self.t_start = None

    def update(self, t, v, a, au, face_ok=True, ear=None, jaw=None, label="neutral"):
        if self.t_start is None:
            self.t_start = t
        au_vec = [float(au.get(k, 0.0)) for k in FEAT_AU]
        self.buf.append({
            "t": t, "v": float(v), "a": float(a), "au": au_vec,
            "face": bool(face_ok), "ear": ear, "jaw": jaw, "label": label,
        })
        while self.buf and t - self.buf[0]["t"] > self.w_long:
            self.buf.popleft()
        return self.compute(t)

    def compute(self, t):
        if not self.buf:
            return self._empty()
        short = [x for x in self.buf if t - x["t"] <= self.w_short] or list(self.buf)
        long_ = list(self.buf)

        vs = np.array([x["v"] for x in long_], dtype=np.float32)
        as_ = np.array([x["a"] for x in long_], dtype=np.float32)
        vs_s = np.array([x["v"] for x in short], dtype=np.float32)
        as_s = np.array([x["a"] for x in short], dtype=np.float32)

        v_mean, a_mean = float(vs.mean()), float(as_.mean())
        v_std, a_std = float(vs.std()), float(as_.std())
        v_now, a_now = float(vs_s[-1]), float(as_s[-1])
        a_s_mean = float(as_s.mean())

        au_mat = np.array([x["au"] for x in short], dtype=np.float32)
        expressivity = float(au_mat.std(axis=0).mean()) if len(short) > 2 else 0.0

        neg = self._negative_au_load(short)
        brow_down = float(np.mean([(x["au"][4] + x["au"][5]) * 0.5 for x in short]))
        brow_inner = float(np.mean([x["au"][6] for x in short]))
        smile = float(np.mean([(x["au"][0] + x["au"][1]) * 0.5 for x in short]))
        cheek = float(np.mean([(x["au"][2] + x["au"][3]) * 0.5 for x in short]))
        face_ratio = float(np.mean([1.0 if x["face"] else 0.0 for x in short]))

        ears = [x["ear"] for x in short if x["ear"] is not None]
        jaws = [x["jaw"] for x in short if x["jaw"] is not None]
        eye_closure_ratio = float(np.mean([1.0 if e < 0.21 else 0.0 for e in ears])) if ears else 0.0
        mouth_open_ratio = float(np.mean([1.0 if j > 0.5 else 0.0 for j in jaws])) if jaws else 0.0

        flatness = float(np.clip(1.0 - expressivity / 0.10, 0.0, 1.0))
        action_load = float(np.clip(
            0.45 * neg + 0.30 * brow_down + 0.25 * max(0.0, a_s_mean), 0, 1
        ))
        participation = float(np.clip(
            0.40 * face_ratio + 0.30 * (1.0 - flatness)
            + 0.30 * min(expressivity / 0.12, 1.0), 0, 1
        ))

        q = quadrant_of(v_mean, a_mean)
        return {
            "t": round(float(t), 2),
            "va_now": [round(v_now, 3), round(a_now, 3)],
            "va_mean": [round(v_mean, 3), round(a_mean, 3)],
            "va_std": [round(v_std, 3), round(a_std, 3)],
            "quadrant": q,
            "quadrant_desc": QUADRANTS[q],
            "indices": {
                "brow_down": round(brow_down, 3),
                "brow_inner": round(brow_inner, 3),
                "smile": round(smile, 3),
                "cheek": round(cheek, 3),
                "eye_closure_ratio": round(eye_closure_ratio, 3),
                "mouth_open_ratio": round(mouth_open_ratio, 3),
                "expressivity": round(expressivity, 4),
                "face_ratio": round(face_ratio, 3),
                "neg_load": round(neg, 3),
                "action_load": round(action_load, 3),
                "participation": round(participation, 3),
            },
            "level": {
                "action_load": _level(action_load, 0.35, 0.6),
                "participation": _level(participation, 0.35, 0.6),
            },
            "n": len(long_),
            "window_s": round(float(long_[-1]["t"] - long_[0]["t"]), 1),
        }

    @staticmethod
    def _negative_au_load(frames):
        vals = []
        for x in frames:
            au = x["au"]
            # 索引: 4,5=browDown; 6=browInnerUp; 12,13=eyeWide; 14,15=noseSneer; 16,17=mouthFrown
            sad = au[6] * 0.7 + (au[16] + au[17]) * 0.3
            angry = (au[4] + au[5]) * 0.7 + (au[14] + au[15]) * 0.3
            fear = (au[12] + au[13]) * 0.8 + au[6] * 0.2
            disgust = (au[14] + au[15]) * 0.9 + (au[16] + au[17]) * 0.1
            vals.append(max(sad, angry, fear, disgust))
        return float(np.mean(vals)) if vals else 0.0

    def _empty(self):
        keys = [
            "brow_down", "brow_inner", "smile", "cheek",
            "eye_closure_ratio", "mouth_open_ratio", "expressivity",
            "face_ratio", "neg_load", "action_load", "participation",
        ]
        return {
            "t": 0.0, "va_now": [0.0, 0.0], "va_mean": [0.0, 0.0],
            "va_std": [0.0, 0.0], "quadrant": "Q0",
            "quadrant_desc": QUADRANTS["Q0"],
            "indices": {k: 0.0 for k in keys},
            "level": {"action_load": "低", "participation": "低"},
            "n": 0, "window_s": 0.0,
        }

    def summary(self):
        if not self.buf:
            return {}
        t = self.buf[-1]["t"]
        s = self.compute(t)
        vs = np.array([x["v"] for x in self.buf])
        as_ = np.array([x["a"] for x in self.buf])
        t0 = self.t_start if self.t_start is not None else self.buf[0]["t"]
        return {
            "duration_s": round(float(t - t0), 1),
            "va_mean": [round(float(vs.mean()), 3), round(float(as_.mean()), 3)],
            "va_std": [round(float(vs.std()), 3), round(float(as_.std()), 3)],
            "stability": round(float(np.clip(1.0 - (vs.std() + as_.std()) / 1.2, 0, 1)), 3),
            "final": s,
            "notice": "仅面部动作统计，不推断情绪、心理状态或疾病。",
        }

def _level(x, lo, hi):
    return "低" if x < lo else ("中" if x < hi else "高")
