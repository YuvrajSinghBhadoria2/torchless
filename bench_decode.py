"""Decode throughput bench. Works on CPU (slow) or CUDA/Triton when available."""
from __future__ import annotations
import argparse, time, numpy as np
from model import Model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Q: What is 2+2? A: ")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--c", choices=["off", "fast", "exact"], default="fast")
    args = ap.parse_args()

    m = Model(args.model)
    if args.c == "off":
        m.engine._use_c = False
    else:
        m.engine._use_c = True
        m.engine._c_fast = args.c == "fast"
    # naive tokenize via ref if available, else fallback
    try:
        import subprocess
        out = subprocess.run(["/tmp/ref","tokenize",args.model,"0",args.prompt], capture_output=True, text=True, check=True)
        ids = [int(x) for x in out.stdout.split()]
    except Exception:
        from tokenizer import Tokenizer
        ids = Tokenizer(m.g).encode(args.prompt)

    for _ in range(args.warmup):
        m.reset_cache()
        logits = m.forward(ids, use_cache=True)
        nxt = int(np.argmax(logits))
        logits = m.forward([nxt], use_cache=True)

    m.reset_cache()
    t0 = time.perf_counter()
    logits = m.forward(ids, use_cache=True)
    t_prefill = time.perf_counter() - t0

    gen = []
    t_decode0 = time.perf_counter()
    for _ in range(args.n):
        nxt = int(np.argmax(logits))
        gen.append(nxt)
        logits = m.forward([nxt], use_cache=True)
    t_decode = time.perf_counter() - t_decode0

    print(f"prompt_tokens={len(ids)} gen_tokens={len(gen)}")
    print(f"prefill_s={t_prefill:.4f} prefill_tok_s={len(ids)/t_prefill:.2f}")
    print(f"decode_s={t_decode:.4f} decode_tok_s={len(gen)/t_decode:.2f}")
    print(f"first8={gen[:8]}")

if __name__ == "__main__":
    main()
