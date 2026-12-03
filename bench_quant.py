"""Same native engine, different weight formats: decode throughput vs bytes read.

Single-stream decode streams every weight once per token, so tok/s should track
1/bytes if the kernel is bandwidth-bound. This times greedy decode for each
model file with the identical engine and prompt, then reports effective GB/s
(file bytes x tok/s) and the speedup relative to the first model.

    python3 bench_quant.py --threads 6 --n 64 --rounds 3
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from model import Model
from kernels.q8lib import Fwd, set_threads
from bench_vs_llamacpp import tokenize

PROMPT = "Q: What is 2+2? A: "


def bench_one(path: str, prompt: str, n: int, rounds: int) -> tuple[float, int, list[int]]:
    m = Model(path, lazy=True)
    f = Fwd(m, cap=max(256, n + 64))
    ids = tokenize(path, prompt)
    tps: list[float] = []
    gen: list[int] = []
    for _ in range(rounds):
        f.reset()
        nxt = ids[-1]
        for p, t in enumerate(ids):
            nxt = f.step(t, p)
        pos = len(ids)
        gen = [nxt]
        t0 = time.perf_counter()
        for _ in range(n - 1):
            nxt = f.step(gen[-1], pos)
            gen.append(nxt)
            pos += 1
        tps.append(n / (time.perf_counter() - t0))
    return statistics.median(tps), os.path.getsize(path), gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=(
        "models/smollm2-1.7b-q8_0.gguf,models/smollm2-1.7b-q4_0.gguf"))
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    set_threads(args.threads)
    paths = [p.strip() for p in args.models.split(",") if p.strip()]
    print(f"threads={args.threads}  n={args.n}  rounds={args.rounds}")
    print(f"{'model':40s} {'tok/s':>8} {'bytes':>8} {'GB/s':>7}  {'speedup':>8}")

    base_tps = None
    base_name = None
    for path in paths:
        tps, size, _ = bench_one(path, args.prompt, args.n, args.rounds)
        name = os.path.basename(path)
        gbs = size * tps / 1e9
        if base_tps is None:
            base_tps, base_name = tps, name
            sp = "1.00x"
        else:
            sp = f"{tps / base_tps:.2f}x"
        print(f"{name:40s} {tps:8.2f} {size / 1e9:7.2f}G {gbs:6.1f}  {sp:>8}")

    print()
    print(f"speedup is relative to {base_name}")


if __name__ == "__main__":
    main()
