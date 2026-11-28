#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""psych_state.py -- 基于面部动作的心理状态代理指标估计"""

import numpy as np


class PsychStateEstimator:
    def __init__(self):
        self.alpha = 0.2
        self.smoothed = {
            "cognitive_load": 0.0,
            "fatigue": 0.0,
            "engagement": 0.0,
            "tension": 0.0,
            "sadness": 0.0,  # 新增：抑郁/低落度
        }

    def update(self, behavior, trend, fps=10.0):
        idx = behavior["indices"]
        l_long = trend["long"]

        # 1. 认知负荷
        brow = idx["brow_down"]
        expressivity = idx["expressivity"]
        cognitive_load_raw = 0.8 * brow + 0.2 * (1.0 - min(expressivity / 0.1, 1.0))
        
        # 2. 疲劳度
        eye_close = idx["eye_closure_ratio"]
        mouth_open = idx["mouth_open_ratio"]
        fatigue_raw = (0.5 * min(eye_close / 0.2, 1.0) + 
                       0.3 * min(mouth_open / 0.1, 1.0) + 
                       0.2 * (1.0 - min(expressivity / 0.1, 1.0)))

        # 3. 参与度
        face_ratio = idx["face_ratio"]
        engagement_raw = 0.4 * face_ratio + 0.6 * min(expressivity / 0.15, 1.0)

        # 4. 紧张度
        neg_load = idx["neg_load"]
        base_tension = 0.0
        if l_long["state_baseline"] in ["紧张/警觉", "愤怒/激越", "悲伤/疲惫", "失望/低落"]:
            base_tension = 0.6
        tension_raw = 0.7 * neg_load + 0.3 * base_tension

        # 5. 抑郁/难过度 (Sadness)
        # 难过或抑郁的典型特征：面部僵硬（低参与度）+ 负面表情（嘴角下垂、八字眉）+ 长时基线不佳
        base_sad = 0.0
        if l_long["state_baseline"] in ["悲伤/疲惫", "失望/低落"]:
            base_sad = 0.6
        # 如果有较长的时间处于负向状态且缺乏积极反馈，极易被判为难过/抑郁
        sadness_raw = 0.4 * idx["neg_load"] + 0.3 * (1.0 - engagement_raw) + 0.3 * base_sad

        targets = {
            "cognitive_load": cognitive_load_raw,
            "fatigue": fatigue_raw,
            "engagement": engagement_raw,
            "tension": tension_raw,
            "sadness": sadness_raw,
        }

        for k in targets:
            self.smoothed[k] = self.alpha * targets[k] + (1 - self.alpha) * self.smoothed[k]
            self.smoothed[k] = float(np.clip(self.smoothed[k], 0.0, 1.0))

        result = dict(self.smoothed)
        result["summary"] = self._generate_summary()
        return result

    def _generate_summary(self):
        tags = []
        if self.smoothed["cognitive_load"] > 0.5:
            tags.append("高负荷")
        if self.smoothed["fatigue"] > 0.6:
            tags.append("疲劳")
        if self.smoothed["engagement"] > 0.6:
            tags.append("专注")
        if self.smoothed["tension"] > 0.5:
            tags.append("紧张")
        if self.smoothed["sadness"] > 0.5:
            tags.append("低落") # 标签设置为低落，更符合技术描述
        
        if not tags:
            return "平稳"
        return "+".join(tags)
