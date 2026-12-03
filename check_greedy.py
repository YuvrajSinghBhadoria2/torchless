"""Greedy check vs /tmp/ref with near-tie margin reporting."""
from __future__ import annotations
import argparse, subprocess, tempfile, os, time
import numpy as np
from model import Model

def ref_tokenize(model, text, add_special="0"):
    out = subprocess.run(["/tmp/ref","tokenize",model,add_special,text], capture_output=True, text=True, check=True)
    return [int(x) for x in out.stdout.split()]

def ref_logits(model, ids):
    p = tempfile.mktemp(suffix=".bin")
    subprocess.run(["/tmp/ref","dump",model,p]+[str(i) for i in ids], capture_output=True, check=True)
    a = np.fromfile(p, dtype=np.float32); os.unlink(p); return a

def top2(x):
    i = np.argsort(x)[::-1][:2]
    return int(i[0]), float(x[i[0]]), int(i[1]), float(x[i[1]])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/smollm2-135m-q8_0.gguf")
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--add-special", default="0")
    ap.add_argument("--margin-threshold", type=float, default=0.01)
    ap.add_argument("--c", choices=["off", "fast", "exact", "native"], default="fast",
                    help="kernel path: off=numpy, exact/fast=C gemv, native=full C token forward")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    m = Model(args.model, lazy=(args.c == "native"))
    if args.c == "off":
        m.engine._use_c = False
    else:
        m.engine._use_c = True
        m.engine._c_fast = args.c != "exact"
    native = None
    if args.c == "native":
        from kernels.q8lib import Fwd
        native = Fwd(m, cap=max(256, args.n + 64))
        native.set_threads = m.engine.set_threads
    if args.threads:
        m.engine.set_threads(args.threads)
    ctx = ref_tokenize(args.model, args.prompt, args.add_special)
    cur = list(ctx)
    matches = 0
    near_ties = 0
    first_div = None
    t0 = time.time()
    m.reset_cache()
    if native is not None:
        native.reset()
        for p, t in enumerate(cur):
            native.step(t, p)
        logits = native.logits().copy()
    else:
        logits = m.forward(cur, use_cache=True)
    for i in range(args.n):
        ref = ref_logits(args.model, cur)
        o1, ov1, o2, ov2 = top2(logits)
        r1, rv1, r2, rv2 = top2(ref)
        margin = rv1 - rv2
        ok = o1 == r1
        if margin < args.margin_threshold:
            near_ties += 1
        if ok:
            matches += 1
        else:
            if first_div is None:
                first_div = i
            print(f"step {i}: MISMATCH ours={o1}({ov1:.4f}) ref={r1}({rv1:.4f}) ref_margin={margin:.6f} ref2={r2}({rv2:.4f})")
        cur.append(r1)  # follow ref to isolate per-step correctness
        if i + 1 < args.n:
            if native is not None:
                native.step(r1, len(cur) - 1)
                logits = native.logits().copy()
            else:
                logits = m.forward([r1], use_cache=True)
        if (i+1) % 8 == 0:
            print(f"progress {i+1}/{args.n} matches={matches} near_ties={near_ties} elapsed={time.time()-t0:.1f}s", flush=True)
    dt = time.time()-t0
    print(f"RESULT matches={matches}/{args.n} near_ties(<{args.margin_threshold})={near_ties} first_div={first_div} time={dt:.1f}s")

if __name__ == "__main__":
    main()
