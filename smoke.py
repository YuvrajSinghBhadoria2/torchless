"""Smoke test: load model, forward a context, greedy-generate, bench engine."""
from __future__ import annotations

import time

import numpy as np

from engine import Engine
from gguf import GGUF
from generate import Generator

MODEL = "models/smollm2-135m-q8_0.gguf"


def main() -> None:
    g = GGUF(MODEL)
    eng = Engine(g)
    x = g.dequant("token_embd.weight")[905].astype(np.float32)
    t0 = time.perf_counter()
    y = eng.gemv(x, "token_embd.weight")
    t1 = time.perf_counter()
    print(f"Q8_0 GEMV token_embd: {t1-t0:.4f}s -> {y[:4]}")
    gen = Generator(MODEL)
    t0 = time.perf_counter()
    logits = gen.model.forward([905])
    t1 = time.perf_counter()
    print(f"forward([905]): {t1-t0:.3f}s argmax={int(logits.argmax())}")
    t0 = time.perf_counter()
    ids, toks = gen.generate("The capital of France is Paris", 4)
    t1 = time.perf_counter()
    print(f"generate 4: {t1-t0:.2f}s toks={toks}")


if __name__ == "__main__":
    main()
