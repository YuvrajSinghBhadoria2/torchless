"""Speculative decoding for the torchless Q8_0 engine.

The insight: single-stream decode is bound by DRAM bandwidth, because every
token re-reads the whole model. A small draft model proposes several tokens,
and the big target model verifies all of them in ONE batched weight pass. The
output is token-identical to the target's own greedy decode (greedy speculative
decoding is exact), but the target reads its weights once per accepted block
instead of once per token.

    python3 spec_decode.py --target models/smollm2-1.7b-q8_0.gguf \
        --draft models/smollm2-135m-q8_0.gguf --gammas 2,3,4,5,6,8 --n 64

Round (carry-based, no wasted forward):
  - draft consumes `carry` and proposes d1..d_{g-1}
  - target runs ONE batch [carry, d1..d_{g-1}] (g tokens) and yields logits
    for every position
  - accept the longest prefix where the target's argmax agrees; emit it plus
    one corrected/bonus token, which becomes the next round's `carry`
  - roll both KV caches back to the accepted length
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from model import Model
from kernels.q8lib import Fwd, set_threads
from bench_vs_llamacpp import tokenize


def _argmax(x: np.ndarray) -> int:
    return int(np.argmax(x))


class SpecDecoder:
    def __init__(self, target: Model, draft: Model, gamma: int = 6, cap: int = 2048):
        if gamma < 2:
            raise ValueError("gamma must be >= 2")
        self.gamma = gamma
        self.tgt = Fwd(target, cap=cap)
        self.dft = Fwd(draft, cap=cap)
        self.n_vocab = target.n_vocab
        tt = target.g.metadata.get("tokenizer.ggml.tokens")
        dt = draft.g.metadata.get("tokenizer.ggml.tokens")
        if target.n_vocab != draft.n_vocab or (tt is not None and dt is not None and tt != dt):
            raise ValueError("draft and target must share the same tokenizer/vocab")
        self.reset()

    def reset(self) -> None:
        self.tgt.reset()
        self.dft.reset()
        self.tgt_len = 0
        self.dft_len = 0
        self.ctx: list[int] = []
        self.carry = -1
        self.out: list[int] = []
        self.proposed = 0
        self.accepted = 0
        self.t_draft = 0.0
        self.t_target = 0.0

    def prefill(self, ids: list[int]) -> None:
        # Target consumes the prompt in gamma-sized batches (one weight pass each).
        pos = 0
        last = None
        while pos < len(ids):
            chunk = ids[pos:pos + self.gamma]
            self.tgt.forward_batch(chunk, pos)
            last = self.tgt.logits_batch(len(chunk) - 1).copy()
            pos += len(chunk)
        self.tgt_len = len(ids)
        self.carry = _argmax(last)
        # Draft consumes the prompt one token at a time.
        for p, t in enumerate(ids):
            self.dft.step(t, p)
        self.dft_len = len(ids)
        self.ctx = list(ids)
        self.out = [self.carry]

    def round(self) -> list[int]:
        g = self.gamma
        start = len(self.ctx)

        # 1. Draft proposes g-1 tokens after consuming the carry.
        d: list[int] = []
        tok = self.carry
        t0 = time.perf_counter()
        for i in range(g - 1):
            tok = self.dft.step(tok, start + i)
            d.append(tok)
        self.t_draft += time.perf_counter() - t0
        dft_consumed = start + (g - 1)

        # 2. Target verifies [carry, d...] in one weight pass.
        t0 = time.perf_counter()
        self.tgt.forward_batch([self.carry] + d, start)
        self.t_target += time.perf_counter() - t0

        # 3. Accept the longest agreeing prefix (target argmax vs draft token).
        a = 0
        for i in range(g - 1):
            if _argmax(self.tgt.logits_batch(i)) == d[i]:
                a += 1
            else:
                break
        self.proposed += g - 1
        self.accepted += a

        # 4. Emit accepted drafts + one corrected/bonus token.
        if a < g - 1:
            new_carry = _argmax(self.tgt.logits_batch(a))
            out = d[:a] + [new_carry]
        else:
            new_carry = _argmax(self.tgt.logits_batch(g - 1))
            out = d + [new_carry]

        # 5. New consumed context = old ctx + carry + accepted drafts.
        self.ctx.extend([self.carry] + d[:a])
        new_len = len(self.ctx)

        # 6. Sync KV caches to the accepted length.
        self.tgt_len = new_len
        self.tgt.set_len(new_len)
        if dft_consumed > new_len:
            self.dft.set_len(new_len)
            dft_consumed = new_len
        while dft_consumed < new_len:
            self.dft.step(self.ctx[dft_consumed], dft_consumed)
            dft_consumed += 1
        self.dft_len = dft_consumed

        self.carry = new_carry
        self.out.extend(out)
        return out

    def generate(self, ids: list[int], n: int) -> tuple[list[int], float]:
        """Prefill (untimed), then time only the speculative decode loop.

        Returns (tokens, decode_seconds) so the benchmark compares decode
        throughput like-for-like with the plain single-token baseline.
        """
        self.reset()
        self.prefill(ids)
        t0 = time.perf_counter()
        while len(self.out) < n:
            self.round()
        dt = time.perf_counter() - t0
        return self.out[:n], dt

    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


def greedy_target(model: Model, ids: list[int], n: int, cap: int = 2048) -> tuple[list[int], float]:
    f = Fwd(model, cap=cap)
    f.reset()
    nxt = ids[-1]
    for p, t in enumerate(ids):
        nxt = f.step(t, p)
    gen = [nxt]
    pos = len(ids)
    t0 = time.perf_counter()
    for _ in range(n - 1):
        nxt = f.step(gen[-1], pos)
        gen.append(nxt)
        pos += 1
    dt = time.perf_counter() - t0
    return gen, (n / dt if dt else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="models/smollm2-1.7b-q8_0.gguf")
    ap.add_argument("--draft", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--gammas", default="2,3,4,5,6,8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    set_threads(args.threads)
    tgt = Model(args.target, lazy=True)
    dft = Model(args.draft, lazy=True)
    ids = tokenize(args.target, args.prompt)
    gammas = [int(x) for x in args.gammas.split(",") if x.strip()]

    plain, plain_tps = greedy_target(tgt, ids, args.n)

    print()
    print(f"target   : {args.target}")
    print(f"draft    : {args.draft}")
    print(f"prompt   : {len(ids)} tokens   generate: {args.n}   threads: {args.threads}")
    print(f"baseline : {plain_tps:6.2f} tok/s  (plain greedy target, single-token)")
    print()
    print(f"{'gamma':>5} {'tok/s':>8} {'speedup':>8} {'accept':>7} "
          f"{'tgt/rd':>8} {'dft/rd':>8} {'tok/rd':>7} {'parity':>8}")

    best = None
    for g in gammas:
        dec = SpecDecoder(tgt, dft, gamma=g)
        tps, out = [], None
        for _ in range(args.rounds):
            out, dt = dec.generate(ids, args.n)
            tps.append(args.n / dt)
        med = statistics.median(tps)
        match = sum(1 for a, b in zip(plain, out) if a == b)
        rounds = dec.proposed / (g - 1)
        tok_per_round = args.n / rounds if rounds else 0.0
        tgt_rd = 1e3 * dec.t_target / rounds if rounds else 0.0
        dft_rd = 1e3 * dec.t_draft / rounds if rounds else 0.0
        print(f"{g:5d} {med:8.2f} {med/plain_tps:7.2f}x {100*dec.acceptance_rate():6.1f}% "
              f"{tgt_rd:7.1f}m {dft_rd:7.1f}m {tok_per_round:6.2f} {match:>4}/{args.n}")
        if match == args.n and (best is None or med > best[1]):
            best = (g, med, dec.acceptance_rate())

    print()
    if best:
        print(f"best: gamma={best[0]}  {best[1]:.2f} tok/s  "
              f"{best[1]/plain_tps:.2f}x  accept={100*best[2]:.1f}%  token-identical")
        print("RESULT OK")
    else:
        print("RESULT MISMATCH")


if __name__ == "__main__":
    main()
