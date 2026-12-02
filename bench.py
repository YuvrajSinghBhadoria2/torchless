"""Benchmark the hand-written Q8_0 GEMV/GEMM vs llama.cpp's Q8_0 kernel."""

from __future__ import annotations

import time

import numpy as np

from engine import Engine, BLOCK
from gguf import GGUF


def q8_gemv_benchmark(g: GGUF, x: np.ndarray, w_name: str, repeats: int = 3) -> tuple[float, float]:
    """Returns (ours_seconds, ours_gflops) for a Q8_0 GEMV on x (K,)."""
    eng = Engine(g)
    t0 = time.perf_counter()
    y = eng.gemv(x, w_name)
    t1 = time.perf_counter()
    secs = (t1 - t0) / repeats
    N, K = g.tensors[w_name]["shape"]
    FLOPs = 2.0 * N * K
    return secs, FLOPs / max(secs, 1e-12) / 1e9


def q8_matmul_benchmark(g: GGUF, x: np.ndarray, w_name: str, repeats: int = 3) -> tuple[float, float]:
    eng = Engine(g)
    t0 = time.perf_counter()
    y = eng.matmul(x, w_name)
    t1 = time.perf_counter()
    secs = (t1 - t0) / repeats
    M, K = x.shape
    N, _ = g.tensors[w_name]["shape"]
    return secs, 2.0 * M * N * K / max(secs, 1e-12) / 1e9


def dequant_time(g: GGUF, name: str) -> float:
    t0 = time.perf_counter()
    W = g.dequant(name).astype(np.float32)
    t1 = time.perf_counter()
    return t1 - t0
