# torchless — a llama.cpp alternative you can read in one sitting

A from-scratch Q8_0 CPU decode engine in ~900 lines of C + AVX2 intrinsics.
No torch, no ggml, no BLAS. It runs the **entire single-token forward pass** in
C — embedding dequant, RMSNorm, QKV, RoPE, grouped-query attention, SwiGLU,
residual adds and the LM head — against the raw GGUF `(fp16 scale, int8[32])`
blocks.

**The point:** a from-scratch engine can match a decade-old, heavily optimized
project token-for-token, and it runs at the memory roofline.

| | |
|---|---|
| Greedy parity | **64/64** (SmolLM2-135M), **62/64** (MiniCPM5-2B) |
| Decode speed | **~1.10–1.16×** llama.cpp CPU (135M, 4 threads); parity on 2B |
| Weight streaming | **~17.2 GB/s** vs llama.cpp's **~15.2 GB/s** |
| Dependencies | none — C + AVX2 + pthreads |

Validated on two models:

| model | layers | embd | heads (Q/KV) | vocab | notes |
|---|---:|---:|---|---:|---|
| SmolLM2-135M-Instruct Q8_0 | 30 | 576 | 9 / 3 | 49,152 | tied embeddings |
| MiniCPM5-2B Q8_0 | 42 | 2048 | 16 / 2 | 130,560 | **untied** `output.weight` |

### Models

Put both GGUFs under `torchless/models/` (git-ignored):

```bash
mkdir -p models
# SmolLM2-135M-Instruct Q8_0 (145 MB)
curl -L -o models/smollm2-135m-q8_0.gguf \
  https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-GGUF/resolve/main/smollm2-135m-instruct-q8_0.gguf
# MiniCPM5-2B Q8_0 (2.68 GB)
curl -L -o models/minicpm5-2b-q8_0.gguf \
  https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q8_0.gguf
```

| file | bytes | sha256 |
|---|---:|---|
| `smollm2-135m-q8_0.gguf` | 144,811,360 | `5a139571…6bba83` |
| `minicpm5-2b-q8_0.gguf` | 2,679,710,688 | `c5415f89…baba078` |

Full hashes: `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`
and `c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078`.

## Result: decode throughput vs llama.cpp CPU (same laptop, same file)

Machine: Intel i7-9750H (6 physical / 12 logical cores, AVX2 + F16C + FMA, no
AVX-512), macOS x86_64. llama.cpp build `76f186d` (2026-11-19), CPU only
(`GGML_METAL_DEVICES=0`, `-ngl 0`).

SmolLM2-135M (143 MB working set per token):

| threads | torchless native | llama.cpp | ratio |
|---:|---:|---:|---:|
| 1 | 57.6 tok/s | 57.1 tok/s | 1.01× |
| 4 | 120.9 tok/s | 104.5 tok/s | **1.16×** |
| 6 | 106.2 tok/s | 103.6 tok/s | 1.03× |

MiniCPM5-2B (≈2.4 GB working set per token):

| threads | torchless native | llama.cpp | ratio |
|---:|---:|---:|---:|
| 4 | 6.7–7.2 tok/s | 6.3–6.5 tok/s | ~1.05–1.10× |

- 135M rows are medians of 5 interleaved rounds, 64 greedy decode tokens,
  prompt excluded, same prompt for both engines. The **4-thread** result is the
  reproducible win: it held at 1.10–1.16× across sessions. Single-thread and
  6-thread runs land at parity (1.01–1.03×); earlier 1.06×/1.22× figures were
  background-load artifacts and are not claimed.
- 4 threads is the sweet spot on this 6-core/12-thread part; 6 workers add
  hyperthread contention and both engines regress.
- Rounds alternate engines to share background-load noise. This is a shared
  workstation; load average ranged from ~3 to ~16 during sessions, so absolute
  numbers move a lot while interleaved ratios are more stable.

## Memory roofline: this is the ceiling

Decode streams every weight once per token, so it is bound by DRAM **read
bandwidth**, not FLOPs. `bench_roofline.py` measures the machine's read
bandwidth directly (`tools/roofline.c`, 256 MB buffer, median of 5) and turns
each engine's tok/s into effective GB/s:

| engine | effective streaming | of measured roofline |
|---|---:|---:|
| torchless native | **~17.2 GB/s** | ~80–95% |
| llama.cpp CPU | ~15.2 GB/s | ~70–85% |
| measured roofline | ~18–21 GB/s | — |

- Both engines are within ~20% of the memory wall, and the ~1.1–1.16× speedup
  is *exactly* this bandwidth-efficiency gap. There is no algorithmic trick —
  just a tighter streaming kernel (8-row blocking, fused QKV/gate-up
  dispatches) and less per-token overhead (no graph build, no sampler).
- It also means **a larger single-stream win is not available on this
  hardware**: you cannot beat the DRAM roofline. The honest headline is
  "at the memory wall, ~10–15% closer than llama.cpp", not "10× faster".
- The roofline drifts with thermals/background load, so the *absolute* effective
  GB/s (~17.2 vs ~15.2) is more trustworthy than the percentage.

```bash
python3 bench_roofline.py --threads 4
python3 bench_roofline.py --model models/minicpm5-2b-q8_0.gguf --threads 4
```

## Kernel microbenchmark (isolated, single thread)

Where does the 4-thread win come from? `kernels/microbench.c` compares the two
inner loops directly on the same Q8_0 matrix, one thread, with no thread pool
or model overhead. ggml's Q8_0 `vec_dot` processes one output row per call
(`nrc == 1`), so looping it over rows *is* ggml's single-thread GEMV inner loop.

| shape | size | ours | ggml | ratio |
|---|---:|---:|---:|---:|
| cache-resident | 1.1 MB | 15.5 GB/s | 12.3 GB/s | **1.25×** |
| 2B attention | 4.5 MB (L3) | 11.6 GB/s | 10.1 GB/s | **1.15×** |
| 135M LM head | 30 MB | 6.4 GB/s | 6.7 GB/s | ~0.95× |
| DRAM stream | 71 MB | 6.3 GB/s | 6.9 GB/s | ~0.91× |

- **Compute/cache-bound:** the 8-row block wins 1.15–1.27× by sharing the x
  load and quantization across 8 rows and giving the core more independent
  work (ILP).
- **Bandwidth-bound:** both engines saturate the memory bus, so it is parity
  (ours runs a few percent slower on the largest streams). No kernel beats
  DRAM bandwidth.
- So the full-model 4-thread win is a **systems** win — persistent thread
  pool, spin-then-block barrier, fused QKV / gate-up dispatches, and no
  per-token graph build or sampler — not extra single-core bandwidth. That is
  also why the advantage appears at 4 threads rather than 1.

Reproduce:

```bash
clang -O3 -mavx2 -mf16c -mfma -o /tmp/mb kernels/microbench.c kernels/q8_gemv.c \
  ../llama.cpp/build/bin/libggml-cpu.dylib ../llama.cpp/build/bin/libggml-base.dylib \
  ../llama.cpp/build/bin/libggml.dylib -Wl,-rpath,$PWD/../llama.cpp/build/bin -lm -lpthread
/tmp/mb
```

## Correctness vs llama.cpp

Per-step greedy check: feed each llama.cpp token back into the engine and
compare the next-token argmax (isolates per-step correctness from error
accumulation).

```
$ python3 check_greedy.py --n 64 --c native --threads 6            # 135M
RESULT matches=64/64 near_ties(<0.01)=1 first_div=None

$ python3 check_greedy.py --model models/minicpm5-2b-q8_0.gguf \
      --n 64 --c native --threads 4                               # 2B
RESULT matches=62/64 near_ties(<0.01)=0 first_div=17
```

- **135M: 64/64.** The single near-tie is a top-2 margin < 0.01; the pure-NumPy
  oracle hits the same one. Free-running (no oracle feedback) gives 56/64 for
  both engines, diverging at step 55 on that near-tie.
- **2B: 62/64.** The two divergences are steps 17 and 19, where the reference
  top-2 margins are 0.123 and 0.081. Our per-logit error is ~0.1 (first-step
  logits: identical top-5, max abs diff 0.237 over 130,560 logits), so these
  are precision drift across 42 layers at genuinely close calls, not logic
  errors. Kernel-level error is much smaller: per-tensor GEMV vs an exact fp32
  dequant matmul is ~0.02 max, and the two integer kernels agree to ~1e-6.

The claim is *per-step greedy parity*, not bit-exact logits.

## What the kernel does

`kernels/q8_gemv.c`, ~900 lines of C + intrinsics:

1. **Q8_0 GEMV, 8 rows at a time.** A block is 2-byte fp16 scale + 32 int8.
   Blocking 8 output rows lets one load of `x` feed 8 weight rows.
2. **`vpmaddubsw` on full 8-bit data.** Instead of widening int8→int16 twice per
   block, use the sign trick:
   `ax = |x|`, `sy = w * sign(x)`, then `maddubs(ax, sy) == x·w` pairwise
   (the same trick llama.cpp uses for AVX2). `vpmaddwd` folds pairs to int32;
   one `fmadd` applies `d_w * scale_x` per block.
3. **AVX2 x-quantization**, round-to-nearest-even, into a reusable scratch
   buffer (no per-call malloc).
4. **Fused dispatches.** Q/K/V share one input, so they are one batched kernel
   call (x quantized once); same for gate/up.
5. **Persistent thread pool with a spin-then-block barrier.** Decode issues
   ~120 dispatches/token; replacing the pthread condvar barrier with an atomic
   generation counter + `pause` spins took the engine from ~35 to ~110 tok/s.
   The barrier spins briefly and then *blocks*; it never proceeds with partial
   results when a worker is descheduled.
6. **Contiguous per-layer KV cache**, written in place (no `concatenate`).
7. Everything else (RMSNorm, RoPE, GQA softmax attention, SiLU, embedding row
   dequant, LM head) is AVX2 or tight scalar code in the same file, so Python
   is out of the per-token loop.
8. **Untied LM head.** If `output.weight` exists it is used for the final
   projection; otherwise the engine falls back to tied `token_embd.weight`.
   Large embedding tables are dequantized per row on demand, so a 130k-vocab
   model does not need a multi-GB fp32 copy.

Memory read per token: ~143 MB for 135M (113 MB blocks + 30 MB LM head) and
~2.4 GB for the 2B model.

## Reproduce

One-shot (builds, then runs whatever is available; skips missing pieces):

```bash
cd torchless
./reproduce.sh                 # or: PYTHON=/usr/local/bin/python3 ./reproduce.sh
```

Or step by step:

```bash
cd torchless

# 1. build the native kernel
clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o kernels/libq8.dylib \
      kernels/q8_gemv.c -lm -lpthread          # Linux: -shared -fPIC -o libq8.so

# 2. correctness (needs /tmp/ref built from tools/ref.c, see below)
python3 check_greedy.py --n 64 --c native --threads 6
python3 check_greedy.py --model models/minicpm5-2b-q8_0.gguf \
        --n 64 --c native --threads 4

# 3. head-to-head vs llama.cpp (CPU only, same prompt and token count)
python3 bench_vs_llamacpp.py --threads 4 --rounds 5
python3 bench_vs_llamacpp.py --model models/minicpm5-2b-q8_0.gguf \
        --threads 4 --rounds 3
```

`/tmp/ref` (libllama ground truth for tokenize / dump logits / greedy gen):

```bash
clang -O2 -o /tmp/ref tools/ref.c -I ../llama.cpp/include -I ../llama.cpp/ggml/include \
  ../llama.cpp/build/bin/libllama.dylib ../llama.cpp/build/bin/libggml.dylib \
  ../llama.cpp/build/bin/libggml-base.dylib -Wl,-rpath,$PWD/../llama.cpp/build/bin
```

> Note: `dump` uses a roomy context and reads the last output. Passing a tiny
> `n_ctx` and an absolute output index makes some llama.cpp builds return stale
> logits for this model; the harness in `tools/ref.c` is fixed accordingly.

## Files

| file | role |
|---|---|
| `kernels/q8_gemv.c` | AVX2 Q8_0 GEMV + full C token forward + thread pool |
| `kernels/microbench.c` | isolated single-thread GEMV vs ggml `vec_dot` |
| `kernels/q8lib.py` | ctypes binding (`gemv`, `gemv_batch`, `Fwd`, `set_threads`) |
| `model.py` | NumPy forward (oracle) + cached decode path |
| `engine.py` | Q8_0 GEMV/GEMM, C or NumPy backend |
| `check_greedy.py` | per-step greedy parity vs libllama |
| `bench_vs_llamacpp.py` | interleaved decode benchmark vs llama.cpp |
| `gguf.py` | GGUF v2/v3 parser (F32/F16/BF16/Q8_0, mmap, row dequant) |
| `tools/ref.c` | libllama reference harness |
| `tools/roofline.c` | DRAM read-bandwidth measurement |
| `bench_roofline.py` | effective GB/s and % of roofline per engine |
| `reproduce.sh` | build + smoke + parity + bench + microbench |

## Scope and caveats

- Single-token **decode** only. Prefill (T > 1) still uses the NumPy path and is
  slow; it is not part of the claim.
- The C fast path uses int8-quantized activations (`x`), so logits differ from
  the fp32 oracle by ~0.2–0.9 max depending on model depth. Greedy argmax is
  unchanged over 64 tokens on the 135M model and 62/64 on the 2B model.
- Measured on one laptop CPU under variable background load. No GPU, no
  server-class hardware.
- Free-running 64/64 vs llama.cpp is not claimed for either model: the
  divergences are genuine low-margin near-ties in the model, and both this
  engine and the NumPy oracle flip some of them.
