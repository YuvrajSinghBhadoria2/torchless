# torchless — a from-scratch Q8_0 CPU decode engine

Pure-NumPy correctness oracle plus a hand-written AVX2 Q8_0 inference kernel.
No torch, no ggml, no BLAS in the decode path.

The native path runs the **entire single-token forward pass in C** — embedding
dequant, RMSNorm, QKV, RoPE, grouped-query attention, SwiGLU, residual adds and
the tied LM head — against the raw GGUF `(fp16 scale, int8[32])` blocks.

Validated on `SmolLM2-135M-Instruct-Q8_0.gguf` (30 layers, 576d, 9 Q / 3 KV
heads, head_dim 64, RoPE 100k).

## Result: decode throughput vs llama.cpp CPU (same laptop, same file)

Machine: Intel i7-9750H (6 physical / 12 logical cores, AVX2 + F16C + FMA, no
AVX-512), macOS x86_64. llama.cpp build `76f186d` (2026-11-19), CPU only
(`GGML_METAL_DEVICES=0`, `-ngl 0`).

| threads | torchless native | llama.cpp | ratio |
|---:|---:|---:|---:|
| 1 | 53.1 tok/s | 50.2 tok/s | **1.06×** |
| 4 | 108.0 tok/s | 93.0 tok/s | **1.16×** |
| 6 | 105.8 tok/s | 86.9 tok/s | **1.22×** |

- 4- and 6-thread rows: medians of 5 interleaved rounds, 64 greedy decode
  tokens, prompt excluded, same prompt for both engines.
- Against `llama-bench -p 0 -n 64 -t 4` (96.6 / 95.7 / 93.3 tok/s over 3 runs),
  the 4-thread result is **~1.13×**.
- Rounds alternate engines to share background-load and thermal noise; this
  laptop is a shared workstation (load average ~7 during measurement), so
  absolute numbers move by ±15% between sessions while the ratio is stable.

## Correctness: 64/64 greedy tokens match llama.cpp

Per-step greedy check against libllama (feed each llama.cpp token back, compare
next-token argmax):

```
$ python3 check_greedy.py --n 64 --c native --threads 6
RESULT matches=64/64 near_ties(<0.01)=1 first_div=None
```

The single near-tie is the same one the pure-NumPy oracle hits. Free-running
(no oracle feedback) gives 56/64 for both the NumPy engine and the C engine,
diverging at step 55 on a top-2 margin of ~0.003 — a floating-point tie-break,
not a logic error. Claim is *64/64 per-step greedy*, not bit-exact logits.

## What the kernel does

`kernels/q8_gemv.c`, ~800 lines of C + intrinsics:

1. **Q8_0 GEMV, 8 rows at a time.** A block is 2-byte fp16 scale + 32 int8.
   Blocking 8 output rows lets one load of `x` feed 8 weight rows.
2. **`vpmaddubsw` on full 8-bit data.** Instead of widening int8→int16 twice per
   block, use the sign trick:
   `ax = |x|`, `sy = w * sign(x)`, then `maddubs(ax, sy) == x·w` pairwise
   (same trick llama.cpp uses for AVX2). Fewer ops than widening, exact int8
   arithmetic. `vpmaddwd` folds pairs to int32; one `fmadd` applies
   `d_w * scale_x` per block.
3. **AVX2 x-quantization**, round-to-nearest-even, into a reusable scratch
   buffer (no per-call malloc).
4. **Fused dispatches.** Q/K/V share one input, so they are one batched kernel
   call (x quantized once); same for gate/up.
5. **Persistent thread pool with a spin-then-block barrier.** Decode issues
   ~120 dispatches/token; replacing the pthread condvar barrier with an atomic
   generation counter + `pause` spins took the engine from ~35 to ~110 tok/s.
6. **KV cache is contiguous per layer**, written in place (no `concatenate`).
7. Everything else (RMSNorm, RoPE, GQA softmax attention, SiLU) is AVX2 or
   tight scalar code in the same file, so Python is out of the per-token loop.

Memory read per token: ~143 MB (113 MB transformer blocks + 30 MB Q8_0 LM head),
i.e. the engine runs at ~19 GB/s effective at 4 threads.

## Reproduce

```bash
cd torchless

# 1. build the native kernel
clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o kernels/libq8.dylib \
      kernels/q8_gemv.c -lm -lpthread          # Linux: -shared -fPIC -o libq8.so

# 2. correctness (needs /tmp/ref built from tools/ref.c, see below)
python3 check_greedy.py --n 64 --c native --threads 6

# 3. head-to-head vs llama.cpp (CPU only, same prompt and token count)
python3 bench_vs_llamacpp.py --threads 4 --rounds 5
```

`/tmp/ref` (libllama ground truth for tokenize / dump logits / greedy gen):

```bash
clang -O2 -o /tmp/ref tools/ref.c -I ../llama.cpp/include -I ../llama.cpp/ggml/include \
  ../llama.cpp/build/bin/libllama.dylib ../llama.cpp/build/bin/libggml.dylib \
  ../llama.cpp/build/bin/libggml-base.dylib -Wl,-rpath,$PWD/../llama.cpp/build/bin
```

## Files

| file | role |
|---|---|
| `kernels/q8_gemv.c` | AVX2 Q8_0 GEMV + full C token forward + thread pool |
| `kernels/q8lib.py` | ctypes binding (`gemv`, `gemv_batch`, `Fwd`, `set_threads`) |
| `model.py` | NumPy forward (oracle) + cached decode path |
| `engine.py` | Q8_0 GEMV/GEMM, C or NumPy backend |
| `check_greedy.py` | per-step greedy parity vs libllama |
| `bench_vs_llamacpp.py` | interleaved decode benchmark vs llama.cpp |
| `gguf.py` | GGUF v2/v3 parser (F32/F16/BF16/Q8_0, mmap) |
| `tools/ref.c` | libllama reference harness |

## Scope and caveats

- Single-token **decode** only. Prefill (T > 1) still uses the NumPy/GGML-free
  path and is slow; it is not part of the claim.
- The C fast path uses int8-quantized activations (`x`), so logits differ from
  the fp32 oracle by ~0.9 max; greedy argmax is unchanged over the 64-token test.
- Measured on one laptop CPU. No GPU, no server-class hardware.
- Free-running 64/64 vs llama.cpp is not claimed: step 55 is a genuine fp
  near-tie in the model, and both this engine and the NumPy oracle flip it.
