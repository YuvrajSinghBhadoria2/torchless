"""Correctness test: triton_q8_0.gemv (or CPU fallback) vs engine.Engine.gemv."""
from __future__ import annotations
import numpy as np
from gguf import GGUF
from engine import Engine
from kernels.triton_q8_0 import q8_0_gemv, HAS_TRITON

def main():
    g = GGUF("models/smollm2-135m-q8_0.gguf")
    eng = Engine(g)
    names = ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"]
    rng = np.random.default_rng(0)
    ok = True
    for name in names:
        info = g.tensors[name]
        N, K = info["shape"]
        x = rng.standard_normal(K, dtype=np.float32)
        d, q = g.q8_blocks(name)
        ref = eng.gemv(x, name)
        got = q8_0_gemv(x, d, q)
        md = float(np.abs(ref-got).max())
        ma = float(np.abs(ref-got).mean())
        print(f"{name:24s} maxdiff={md:.6g} mean={ma:.6g} {'OK' if md < 1e-3 else 'BAD'} triton={HAS_TRITON}")
        ok = ok and md < 1e-3
    print("PASS" if ok else "FAIL")

if __name__ == "__main__":
    main()
