"""Head-to-head decode benchmark: torchless native Q8_0 engine vs llama.cpp CPU.

Same model file, same prompt, same greedy 64 tokens, same machine, same
thread count. Times only the decode loop (prompt tokens excluded).

    python3 bench_vs_llamacpp.py --threads 4 --rounds 5

Requires a llama.cpp build with llama-cli (path via --llama-cli).
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import time

import numpy as np

from model import Model
from kernels.q8lib import Fwd, set_threads

PROMPT = "Q: What is 2+2? A: "


def tokenize(model: str, text: str) -> list[int]:
    try:
        out = subprocess.run(["/tmp/ref", "tokenize", model, "0", text],
                             capture_output=True, text=True, check=True)
        return [int(x) for x in out.stdout.split()]
    except Exception:
        from tokenizer import Tokenizer
        from gguf import GGUF
        return Tokenizer(GGUF(model)).encode(text)


def run_ours(f: Fwd, ids: list[int], n: int) -> tuple[float, list[int]]:
    f.reset()
    nxt = ids[-1]
    for p, t in enumerate(ids):
        nxt = f.step(t, p)
    pos = len(ids)
    t0 = time.perf_counter()
    gen = [nxt]
    for _ in range(n - 1):
        nxt = f.step(gen[-1], pos)
        gen.append(nxt)
        pos += 1
    dt = time.perf_counter() - t0
    return n / dt, gen


def run_llama(cli: str, model: str, text: str, n: int, threads: int) -> tuple[float, str]:
    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "0"  # force CPU backend
    cmd = [cli, "-m", model, "-p", text, "-n", str(n), "-ngl", "0",
           "-t", str(threads), "--no-display-prompt", "--temp", "0", "--top-k", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    m = re.search(r"Generation:\s*([0-9.]+)\s*t/s", out)
    if not m:
        raise RuntimeError("could not parse llama-cli timings:\n" + out[-800:])
    return float(m.group(1)), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--llama-cli", default="../llama.cpp/build/bin/llama-cli")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()

    set_threads(args.threads)
    m = Model(args.model, lazy=True)
    f = Fwd(m, cap=max(256, args.n + 64))
    ids = tokenize(args.model, args.prompt)

    ours, llama = [], []
    for r in range(args.rounds):
        # Alternate to share thermal / background-load noise.
        us, gen = run_ours(f, ids, args.n)
        ls, _ = run_llama(args.llama_cli, args.model, args.prompt, args.n, args.threads)
        ours.append(us)
        llama.append(ls)
        print(f"round {r + 1}: ours {us:6.2f} tok/s   llama.cpp {ls:6.2f} tok/s", flush=True)

    ou, lu = statistics.median(ours), statistics.median(llama)
    print()
    print(f"threads           : {args.threads}")
    print(f"decode tokens     : {args.n} (greedy, prompt excluded)")
    print(f"torchless native  : {ou:6.2f} tok/s  (median of {args.rounds})")
    print(f"llama.cpp CPU     : {lu:6.2f} tok/s  (median of {args.rounds})")
    print(f"ratio             : {ou / lu:5.3f}x")


if __name__ == "__main__":
    main()
