"""Live roofline demo: watch a 1.7B model stream weights off DRAM, token by token.

Single-stream decode must read every weight once per token, so the ceiling is
memory bandwidth. This prints, for each token, how many bytes were streamed,
the effective GB/s, and how close that is to this machine's measured DRAM read
ceiling — a bar you can watch fill up. No BLAS, no ggml, no torch.

    python3 demo.py                        # Q4_0 1.7B (the fast path)
    python3 demo.py --model models/smollm2-1.7b-q8_0.gguf
    python3 demo.py --prompt "The capital of France is" --n 48

The ceiling is measured once with tools/roofline.c (falls back to 18.8 GB/s if
clang is unavailable).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

from gguf import GGUF
from kernels.q8lib import Fwd, set_threads
from model import Model
from tokenizer import Tokenizer

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


def measure_ceiling(threads: int, mb: int = 256) -> float:
    """Measured DRAM read bandwidth (GB/s), or a sane fallback."""
    src = "tools/roofline.c"
    binp = "/tmp/torchless_roofline"
    if not os.path.exists(binp):
        if not os.path.exists(src) or shutil.which("clang") is None:
            return 18.8
        try:
            subprocess.run(["clang", "-O3", "-mavx2", "-o", binp, src, "-lpthread"],
                           check=True, capture_output=True)
        except Exception:
            return 18.8
    try:
        out = subprocess.run([binp, str(mb)], capture_output=True, text=True,
                             check=True, timeout=60).stdout
        peak = {}
        for line in out.strip().splitlines():
            t, gb = line.split()
            peak[int(t)] = float(gb)
        if not peak:
            return 18.8
        return peak.get(threads, peak[min(peak, key=lambda k: abs(k - threads))])
    except Exception:
        return 18.8


def bytes_per_token(g: GGUF) -> float:
    """Weights streamed per decode token (tied embeddings -> whole table)."""
    total = sum(t["nbytes"] for t in g.tensors.values())
    if "output.weight" in g.tensors:  # untied: only one embedding row is read
        te = g.tensors["token_embd.weight"]
        total += te["nbytes"] // te["shape"][0] - te["nbytes"]
    return float(total)


def make_paint(color_on: bool):
    def paint(code: str, s: str) -> str:
        return s if not color_on else code + s + RESET
    return paint


def bar(pct: float, color_on: bool, width: int = 32) -> str:
    fill = max(0, min(width, int(round(pct / 100 * width))))
    code = GREEN if pct >= 90 else YELLOW if pct >= 75 else RED
    head = code + "#" * fill if color_on else "#" * fill
    tail = (DIM if color_on else "") + "." * (width - fill)
    return head + (RESET if color_on else "") + tail + (RESET if color_on else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-1.7b-q4_0.gguf")
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ascii", action="store_true", help="no ANSI colors")
    args = ap.parse_args()
    col = not args.ascii
    paint = make_paint(col)

    if not os.path.exists(args.model):
        sys.exit(f"missing {args.model} (see README 'Models')")

    set_threads(args.threads)
    g = GGUF(args.model)
    tok = Tokenizer(g)
    bpt = bytes_per_token(g)
    ceiling = measure_ceiling(args.threads)

    ids = tok.encode(args.prompt)
    m = Model(args.model, lazy=True)
    f = Fwd(m, cap=max(256, len(ids) + args.n + 32))

    f.reset()
    t_pre = time.perf_counter()
    nxt = ids[-1]
    for p, t in enumerate(ids):
        nxt = f.step(t, p)
    pre_ms = (time.perf_counter() - t_pre) * 1000

    name = os.path.basename(args.model)
    print()
    print(paint(BOLD, f"torchless") + f" — {name}  ·  {bpt / 1e9:.2f} GB streamed per token")
    print(paint(DIM, f"measured DRAM read ceiling ({args.threads} threads): "
                     f"{ceiling:.1f} GB/s  ·  prefill {len(ids)} tok in {pre_ms:.0f} ms"))
    print()
    print(paint(DIM, "  token   ms     GB/s    of ceiling"))

    pos = len(ids)
    gen = [nxt]
    tps_samples: list[float] = []
    for i in range(args.n):
        t0 = time.perf_counter()
        nxt = f.step(gen[-1], pos)
        dt = time.perf_counter() - t0
        pos += 1
        tps = 1.0 / dt
        tps_samples.append(tps)
        gbs = bpt * tps / 1e9
        pct = 100.0 * gbs / ceiling
        piece = tok.decode([gen[-1]]).replace("\n", "\\n")
        shown = (piece[:14] + "…") if len(piece) > 15 else piece
        print(f"  {i + 1:>3}  {dt * 1000:5.1f}  {gbs:5.1f}   "
              f"{bar(pct, col)} {paint(CYAN, f'{pct:5.1f}%')}  {paint(DIM, repr(shown))}")
        gen.append(nxt)

    med = sorted(tps_samples)[len(tps_samples) // 2]
    text = tok.decode(gen[:-1])
    print()
    print(paint(BOLD, args.prompt + text))
    print()
    gbs = bpt * med / 1e9
    print(paint(BOLD, f"median {med:.2f} tok/s  ·  {gbs:.1f} GB/s  ·  "
                      f"{100 * gbs / ceiling:.0f}% of the memory wall"))
    print(paint(DIM, f"Every token reads {bpt / 1e9:.2f} GB. The only way faster is "
                     f"fewer bytes per weight — why Q4_0 (half the bytes) is the real lever."))


if __name__ == "__main__":
    main()
