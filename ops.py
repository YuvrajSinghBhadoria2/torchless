"""NumPy reference ops for a Llama-style arch with RMSNorm, GQA + RoPE.

Precision: fp32 throughout (this is the correctness oracle; the CUDA path is
the performance path and uses fp16 for the matmul).
"""

from __future__ import annotations

import numpy as np


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """x: [..., D] float32, w: [D] -> same shape."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-x)))


def softmax(v: np.ndarray) -> np.ndarray:
    m = np.max(v)
    e = np.exp(v - m)
    return e / np.sum(e)


def rope(x: np.ndarray, pos: int, n_rot: float, freq_base: float) -> np.ndarray:
    """x: [..., d] float32. ggml/llama.cpp pair-rotation, pair j angle =
    pos * freq_base ** (-2*j/d)."""
    x = x.astype(np.float32)
    d = x.shape[-1]
    if d != n_rot or n_rot <= 0:
        return x  # no rotation for this variant
    half = d // 2
    j = np.arange(half, dtype=np.float64)
    ang = pos * (float(freq_base) ** (-2.0 * j / d))
    ang = np.asarray(ang, dtype=np.float32)
    cos = np.cos(ang)
    sin = np.sin(ang)
    e = x[..., 0::2].astype(np.float32)
    o = x[..., 1::2].astype(np.float32)
    ne = e * cos - o * sin
    no = e * sin + o * cos
    out = np.empty_like(x)
    out[..., 0::2] = ne
    out[..., 1::2] = no
    if d % 2 == 1:
        out[..., d - 1] = x[..., d - 1]
    return out
