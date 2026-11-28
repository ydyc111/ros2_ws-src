#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""affect_trend.py -- VA轨迹、趋势与多时间尺度状态描述
   输出均为面部动作统计意义上的描述，不做心理诊断。
"""
import numpy as np

# ------------------------------------------------------------
# 八方向状态标签（Russell环形模型的工程化八分区）
# 仅在强度 r >= min_r 时才给出强标签；中心区统一为“接近中性”
# ------------------------------------------------------------
OCTANTS = [
    ("兴奋/愉悦",  22.5,  67.5,  "高唤醒 + 高效价"),
    ("紧张/警觉",  67.5, 112.5,  "高唤醒 + 低效价"),
    ("愤怒/激越", 112.5, 157.5,  "高唤醒 + 低效价（更强负向）"),
    ("失望/低落", 157.5, 202.5,  "低唤醒 + 低效价"),
    ("悲伤/疲惫", 202.5, 247.5,  "低唤醒 + 低效价（低激活）"),
    ("平静/松弛", 247.5, 292.5,  "低唤醒 + 高效价"),
    ("安宁/安心", 292.5, 337.5,  "低唤醒 + 高效价（更稳定）"),
    ("满足/愉快", 337.5,  22.5,  "高效价 + 中等唤醒"),
]


def state_label(v, a, min_r=0.15):
    """由VA给出八方向状态标签。中心区不强行贴强标签。"""
    r = float(np.hypot(v, a))
    if r < min_r:
        return "接近中性", r, 0.0
    theta = float(np.degrees(np.arctan2(a, v))) % 360.0
    for name, lo, hi, _ in OCTANTS:
        if lo <= hi:
            if lo <= theta < hi:
                return name, r, theta
        else:  # 跨0度
            if theta >= lo or theta < hi:
                return name, r, theta
    return "未分类", r, theta


def intensity_level(r):
    if r < 0.15:
        return "极低"
    if r < 0.35:
        return "低"
    if r < 0.60:
        return "中等"
    return "高"


# ------------------------------------------------------------
# 趋势
# ------------------------------------------------------------
def linear_slope(xs, ys):
    """最小二乘斜率；xs 为秒，ys 为VA值。返回每秒变化量。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) < 3 or xs[-1] - xs[0] < 1e-6:
        return 0.0
    x0 = xs - xs.mean()
    denom = (x0 ** 2).sum()
    if denom < 1e-12:
        return 0.0
    return float((x0 * (ys - ys.mean())).sum() / denom)


def trend_label(slope_v, slope_a, min_slope=0.004):
    """把两个维度的斜率合成为一个可读的趋势描述。"""
    mag = float(np.hypot(slope_v, slope_a))
    if mag < min_slope:
        return "基本平稳"
    ang = float(np.degrees(np.arctan2(slope_a, slope_v))) % 360.0
    if 22.5 <= ang < 67.5:
        return "向兴奋/愉悦方向移动"
    if 67.5 <= ang < 112.5:
        return "向紧张/警觉方向移动"
    if 112.5 <= ang < 157.5:
        return "向愤怒/激越方向移动"
    if 157.5 <= ang < 202.5:
        return "向失望/低落方向移动"
    if 202.5 <= ang < 247.5:
        return "向悲伤/疲惫方向移动"
    if 247.5 <= ang < 292.5:
        return "向平静/松弛方向移动"
    if 292.5 <= ang < 337.5:
        return "向安宁/安心方向移动"
    return "向满足/愉快方向移动"


def inertia_ar1(values):
    """一阶自回归斜率。越接近1，当前状态越“粘”。"""
    x = np.asarray(values, dtype=np.float64)
    if len(x) < 5:
        return 0.0
    prev, cur = x[:-1], x[1:]
    if prev.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(prev, cur)[0, 1])


# ------------------------------------------------------------
# 多时间尺度聚合器
# ------------------------------------------------------------
class AffectTrendAnalyzer:
    def __init__(self, short_s=30.0, mid_s=180.0, long_s=900.0):
        self.short_s = float(short_s)
        self.mid_s = float(mid_s)
        self.long_s = float(long_s)
        self.ts, self.vs, self.as_ = [], [], []

    def update(self, t, v, a):
        self.ts.append(float(t))
        self.vs.append(float(v))
        self.as_.append(float(a))
        # 只保留长窗所需的历史，防止无限增长
        while self.ts and t - self.ts[0] > self.long_s:
            self.ts.pop(0)
            self.vs.pop(0)
            self.as_.pop(0)
        return self.compute(t)

    def _window(self, t, length):
        idx = [i for i, tt in enumerate(self.ts) if t - tt <= length]
        if not idx:
            return [], [], []
        return ([self.ts[i] for i in idx],
                [self.vs[i] for i in idx],
                [self.as_[i] for i in idx])

    def compute(self, t):
        out = {}

        # ---------- 短窗：即时 ----------
        ts_s, vs_s, as_s = self._window(t, self.short_s)
        if len(vs_s) >= 2:
            v_now, a_now = vs_s[-1], as_s[-1]
        else:
            v_now = a_now = 0.0
        r_now = float(np.hypot(v_now, a_now))
        name_now, _, theta_now = state_label(v_now, a_now)
        out["short"] = {
            "v_now": round(v_now, 3),
            "a_now": round(a_now, 3),
            "r_now": round(r_now, 3),
            "theta_deg": round(theta_now, 1),
            "state_now": name_now,
            "intensity_now": intensity_level(r_now),
        }

        # ---------- 中窗：趋势 ----------
        ts_m, vs_m, as_m = self._window(t, self.mid_s)
        if len(vs_m) >= 5:
            sv = linear_slope(ts_m, vs_m)
            sa = linear_slope(ts_m, as_m)
            out["mid"] = {
                "slope_v": round(sv, 5),
                "slope_a": round(sa, 5),
                "trend": trend_label(sv, sa),
                "trend_mag": round(float(np.hypot(sv, sa)), 5),
                "n_mid": len(vs_m),
            }
        else:
            out["mid"] = {
                "slope_v": 0.0, "slope_a": 0.0,
                "trend": "样本不足", "trend_mag": 0.0, "n_mid": len(vs_m),
            }

        # ---------- 长窗：心境基线 ----------
        ts_l, vs_l, as_l = self._window(t, self.long_s)
        if len(vs_l) >= 10:
            v_arr = np.asarray(vs_l)
            a_arr = np.asarray(as_l)
            inertia_v = inertia_ar1(v_arr)
            inertia_a = inertia_ar1(a_arr)
            base_v = float(v_arr.mean())
            base_a = float(a_arr.mean())
            base_name, base_r, _ = state_label(base_v, base_a)
            out["long"] = {
                "v_mean": round(base_v, 3),
                "a_mean": round(base_a, 3),
                "r_mean": round(base_r, 3),
                "v_std": round(float(v_arr.std()), 3),
                "a_std": round(float(a_arr.std()), 3),
                "inertia_v": round(inertia_v, 3),
                "inertia_a": round(inertia_a, 3),
                "state_baseline": base_name,
                "n_long": len(vs_l),
            }
        else:
            out["long"] = {
                "v_mean": 0.0, "a_mean": 0.0, "r_mean": 0.0,
                "v_std": 0.0, "a_std": 0.0,
                "inertia_v": 0.0, "inertia_a": 0.0,
                "state_baseline": "样本不足", "n_long": len(vs_l),
            }

        # ---------- 综合一句“当前状态描述” ----------
        out["state_summary"] = self._summary(out)
        return out

    def _summary(self, out):
        s = out["short"]
        m = out["mid"]
        l = out["long"]
        base = f"当前 VA≈({s['v_now']:+.2f}, {s['a_now']:+.2f})，{s['state_now']}，强度{s['intensity_now']}"
        if m["trend"] == "基本平稳":
            base += "；近{:.0f}s基本平稳".format(self.mid_s)
        else:
            base += "；近{:.0f}s{}".format(self.mid_s, m["trend"])
        if l["state_baseline"] not in ("样本不足",):
            base += f"；长时基线为“{l['state_baseline']}”，VA波动约{l['v_std']:.2f}/{l['a_std']:.2f}"
        base += "。仅基于面部动作统计，不构成心理诊断。"
        return base
