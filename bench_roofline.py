"""Roofline view: what fraction of this machine's DRAM read bandwidth do the
two engines actually reach?

Decode streams every weight once per token, so bytes/token is ~the model file
size and the ceiling is the measured read bandwidth. Effective GB/s =
tok/s * bytes/token; percent-of-peak = that / measured roofline.

    python3 bench_roofline.py --model models/smollm2-135m-q8_0.gguf --threads 4

Builds tools/roofline.c on first use (needs clang).
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys

from bench_vs_llamacpp import run_llama, run_ours, tokenize
from gguf import GGUF
from kernels.q8lib import Fwd, set_threads
from model import Model


def measure_roofline(bin_path: str, src: str, mb: int) -> dict[int, float]:
    if not os.path.exists(bin_path):
        subprocess.run(["clang", "-O3", "-mavx2", "-o", bin_path, src, "-lpthread"],
                       check=True)
    out = subprocess.run([bin_path, str(mb)], capture_output=True, text=True,
                         check=True).stdout
    peak = {}
    for line in out.strip().splitlines():
        t, gb = line.split()
        peak[int(t)] = float(gb)
    return peak


def pick(peak: dict[int, float], threads: int) -> float:
    if threads in peak:
        return peak[threads]
    return peak[min(peak, key=lambda k: abs(k - threads))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--llama-cli", default="../llama.cpp/build/bin/llama-cli")
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--roofline-bin", default="/tmp/roofline")
    ap.add_argument("--roofline-mb", type=int, default=256)
    args = ap.parse_args()

    peak = measure_roofline(args.roofline_bin, "tools/roofline.c", args.roofline_mb)
    pk = pick(peak, args.threads)

    set_threads(args.threads)
    m = Model(args.model, lazy=True)
    f = Fwd(m, cap=max(256, args.n + 64))
    ids = tokenize(args.model, args.prompt)

    ours, llama = [], []
    for _ in range(args.rounds):
        us, _ = run_ours(f, ids, args.n)
        ls, _ = run_llama(args.llama_cli, args.model, args.prompt, args.n, args.threads)
        ours.append(us)
        llama.append(ls)

    ou, lu = statistics.median(ours), statistics.median(llama)
    # bytes actually streamed per token: every weight once, except the input
    # embedding table, of which only one row is read when output is untied.
    g = GGUF(args.model)
    total = sum(t["nbytes"] for t in g.tensors.values())
    if "output.weight" in g.tensors:
        te = g.tensors["token_embd.weight"]
        total += te["nbytes"] // te["shape"][0] - te["nbytes"]  # one row, not the table
    gb = total / 1e9

    def row(name: str, tps: float) -> str:
        eff = tps * gb
        return f"{name:<18}{tps:8.2f} tok/s{eff:10.2f} GB/s{100 * eff / pk:8.1f}%"

    print(f"model            : {os.path.basename(args.model)}  ({gb:.2f} GB/token)")
    print(f"threads          : {args.threads}")
    print(f"measured roofline: {pk:.2f} GB/s  (read bandwidth, {args.roofline_mb} MB buffer)")
    print()
    print(f"{'engine':<18}{'tok/s':>13}{'effective':>14}{'of peak':>9}")
    print(row("torchless native", ou))
    print(row("llama.cpp CPU", lu))
    print()
    print(f"bandwidth-efficiency ratio: {(ou / lu):.3f}x   "
          f"(we are {100 * ou * gb / pk:.0f}% of roofline, llama {100 * lu * gb / pk:.0f}%)")


if __name__ == "__main__":
    main()
