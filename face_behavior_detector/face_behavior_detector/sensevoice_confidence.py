#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sensevoice_confidence.py -- SenseVoice CTC 声学置信度（绕过 sherpa-onnx 封装）

不同时间导出的 SenseVoice ONNX 输入集合不同：有的带 x_length，有的不带；
有的 language / text_norm 是可选。这里用 input_names 动态探测，缺失的输入自动跳过，
避免 "Invalid input name" 直接崩。
"""
import numpy as np
import onnxruntime as ort
import kaldi_native_fbank as knf

LANG_ID = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12}
TEXT_NORM = {"withitn": 14, "woitn": 15}
BLANK_ID = 0


def _fbank_lfr(samples: np.ndarray, sr: int = 16000) -> np.ndarray:
    """80 维 kaldi fbank + LFR(m=7, n=6) → [T', 560]"""
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = sr
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False          # 与 SenseVoice 官方导出对齐
    opts.mel_opts.num_bins = 80

    f = knf.OnlineFbank(opts)
    f.accept_waveform(sr, samples.tolist())
    f.input_finished()

    if f.num_frames_ready == 0:
        return np.zeros((0, 560), dtype=np.float32)

    feat = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])
    T = feat.shape[0]
    m, l = 7, 6
    frames = []
    for i in range(max(1, (T - m + l - 1) // l + 1)):
        s = i * l
        frames.append(np.concatenate([feat[min(s + k, T - 1)] for k in range(m)]))
    return np.stack(frames).astype(np.float32)


class SenseVoiceConfidence:
    def __init__(self, model_path: str):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def describe_inputs(self) -> str:
        """供节点启动时打日志，读者跑不通时第一眼就能看到缺哪个输入"""
        return f"ONNX 输入: {sorted(self.input_names)}"

    def confidence(self, samples: np.ndarray, language: str = "auto",
                   text_norm: str = "woitn") -> float:
        """CTC greedy 路径上非 blank 帧的平均最大概率。

        注意：这不是校准后的概率，只用于可比较的路由。
        经验分布：清晰人声约 0.93，白噪声约 0.59，纯静音约 0.61。
        阈值 0.75–0.85 是稳妥起点，换麦克风后需要重新校准。
        """
        x = _fbank_lfr(samples)[None, :, :]        # [1, T, 560]
        if x.shape[1] == 0:
            return 0.0

        feeds = {"x": x}
        if "x_length" in self.input_names:
            feeds["x_length"] = np.array([x.shape[1]], dtype=np.int32)
        if "language" in self.input_names:
            feeds["language"] = np.array([LANG_ID.get(language, 0)], dtype=np.int32)
        if "text_norm" in self.input_names:
            feeds["text_norm"] = np.array([TEXT_NORM.get(text_norm, 15)], dtype=np.int32)

        logits = self.sess.run(["logits"], feeds)[0][0]   # [T, 25055]

        ids = logits.argmax(-1)
        mask = ids != BLANK_ID
        if not mask.any():
            return 0.0

        z = logits - logits.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        return float(p.max(-1)[mask].mean())
