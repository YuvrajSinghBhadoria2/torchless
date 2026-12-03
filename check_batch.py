"""Parity check: batched forward (B tokens, one weight pass) vs single-token forward.

Feed the same token stream through both paths and compare the logits produced
at every position. A batched forward of B tokens must reproduce, position by
position, what B single-token forwards produce.
"""
from __future__ import annotations

import argparse

import numpy as np

from model import Model
from kernels.q8lib import Fwd, set_threads
from bench_vs_llamacpp import tokenize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    set_threads(args.threads)
    m = Model(args.model, lazy=True)
    single = Fwd(m, cap=1024)
    bfwd = Fwd(m, cap=1024)
    ids = tokenize(args.model, args.prompt)
    P = len(ids)
    print(f"model={args.model} prompt_tokens={P} batch={args.batch} threads={args.threads}")

    # Reference greedy stream from the single-token path.
    single.reset()
    nxt = ids[-1]
    for p, t in enumerate(ids):
        nxt = single.step(t, p)
    gen = [nxt]
    for _ in range(args.n - 1):
        nxt = single.step(gen[-1], P + len(gen) - 1)
        gen.append(nxt)
    stream = ids + gen[:-1]

    # Reference logits at every position of the stream (single-token).
    single.reset()
    ref = []
    for p, t in enumerate(stream):
        single.step(t, p)
        ref.append(single.logits().copy())

    # Batched path over the same stream.
    bfwd.reset()
    maxd = 0.0
    mism = 0
    pos = 0
    i = 0
    while i < len(stream):
        chunk = stream[i:i + args.batch]
        bfwd.forward_batch(chunk, pos)
        for j in range(len(chunk)):
            got = bfwd.logits_batch(j)
            d = float(np.max(np.abs(got - ref[i + j])))
            maxd = max(maxd, d)
            if int(np.argmax(got)) != int(np.argmax(ref[i + j])):
                mism += 1
        pos += len(chunk)
        i += len(chunk)

    print(f"positions checked : {len(stream)}")
    print(f"max |logit diff|  : {maxd:.5f}")
    print(f"argmax mismatches : {mism}/{len(stream)}")
    print("RESULT", "OK" if (mism == 0 and maxd < 1e-2) else "FAIL")


if __name__ == "__main__":
    main()
