"""Measure the real cost of a batched forward vs single-token forward on a model.

This is the premise of speculative decoding: B tokens in one weight pass must
cost much less than B single-token passes. Prints per-token cost for B=1..8.
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from model import Model
from kernels.q8lib import Fwd, set_threads
from bench_vs_llamacpp import tokenize


def time_single(f: Fwd, ids: list[int], reps: int) -> float:
    """Median seconds per single-token forward."""
    ts = []
    for _ in range(reps):
        f.reset()
        for p, t in enumerate(ids):
            f.step(t, p)
        t0 = time.perf_counter()
        pos = len(ids)
        for _ in range(8):
            f.step(ids[-1], pos)
            pos += 1
        ts.append((time.perf_counter() - t0) / 8)
    return statistics.median(ts)


def time_batch(f: Fwd, ids: list[int], B: int, reps: int) -> float:
    """Median seconds per batched forward of B tokens."""
    ts = []
    for _ in range(reps):
        f.reset()
        for p, t in enumerate(ids):
            f.step(t, p)
        t0 = time.perf_counter()
        pos = len(ids)
        for _ in range(4):
            f.forward_batch([ids[-1]] * B, pos)
            pos += B
        ts.append((time.perf_counter() - t0) / 4)
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-1.7b-q8_0.gguf")
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    set_threads(args.threads)
    m = Model(args.model, lazy=True)
    f = Fwd(m, cap=2048)
    ids = tokenize(args.model, args.prompt)
    print(f"model={args.model} threads={args.threads}")

    t1 = time_single(f, ids, args.reps)
    print(f"single-token forward : {t1*1e3:7.2f} ms   {1/t1:6.2f} tok/s   (per token)")
    for B in (2, 3, 4, 5, 6, 7, 8):
        tb = time_batch(f, ids, B, args.reps)
        print(f"batched B={B}          : {tb*1e3:7.2f} ms   "
              f"cost {tb/t1:5.2f}x single   {B/tb:6.2f} tok/s   "
              f"({(tb/t1)/B:5.2f}x per-token vs single)")


if __name__ == "__main__":
    main()
