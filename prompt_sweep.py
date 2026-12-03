"""Acceptance-rate sensitivity to prompt and gamma (loads models once)."""
from __future__ import annotations

import argparse
import statistics
import time

from model import Model
from kernels.q8lib import set_threads
from bench_vs_llamacpp import tokenize
from spec_decode import SpecDecoder, greedy_target

PROMPTS = {
    "chat": "Q: What is 2+2? A: ",
    "factual": "The capital of France is",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return ",
    "narrative": "Once upon a time, in a land far away, there lived a",
    "idiom": "The quick brown fox jumps over the lazy",
    "pattern": "1. apple\n2. banana\n3. cherry\n4. ",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="models/smollm2-1.7b-q8_0.gguf")
    ap.add_argument("--draft", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--gammas", default="3,4")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    set_threads(args.threads)
    tgt = Model(args.target, lazy=True)
    dft = Model(args.draft, lazy=True)
    gammas = [int(x) for x in args.gammas.split(",")]

    print(f"draft={args.draft}")
    print(f"{'prompt':>10} {'gamma':>5} {'tok/s':>7} {'speedup':>8} {'accept':>7} {'parity':>8}")
    for name, prompt in PROMPTS.items():
        ids = tokenize(args.target, prompt)
        plain, base = greedy_target(tgt, ids, args.n)
        for g in gammas:
            dec = SpecDecoder(tgt, dft, gamma=g)
            tps, out = [], None
            for _ in range(2):
                out, dt = dec.generate(ids, args.n)
                tps.append(args.n / dt)
            med = statistics.median(tps)
            match = sum(1 for a, b in zip(plain, out) if a == b)
            print(f"{name:>10} {g:5d} {med:7.2f} {med/base:7.2f}x "
                  f"{100*dec.acceptance_rate():6.1f}% {match:>4}/{args.n}")


if __name__ == "__main__":
    main()
