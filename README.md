# torchless — a llama.cpp alternative you can read in one sitting

A from-scratch **Q8_0 / Q4_0** CPU decode engine in ~1,000 lines of C + AVX2
intrinsics. No torch, no ggml, no BLAS. It runs the **entire single-token
forward pass** in C — embedding dequant, RMSNorm, QKV, RoPE, grouped-query
attention, SwiGLU, residual adds and the LM head — against the raw GGUF
`(fp16 scale, quantized)` blocks.

**The point:** a from-scratch engine can match a decade-old, heavily optimized
project token-for-token, and it runs at the memory roofline — then halve the
bytes with Q4_0 for a real 1.6×.

| | |
|---|---|
| Greedy parity | **64/64** (SmolLM2-135M), **62/64** (MiniCPM5-2B) |
| Decode speed | **~1.10–1.16×** llama.cpp CPU (135M, 4 threads); parity on 2B |
| Q4_0 decode | **1.60×** over Q8_0 (1.7B: 16.5 vs 10.3 tok/s), **32/32** parity vs llama.cpp |
| Speculative decode | **~1.25×** over plain Q8 (1.7B + 135M draft), **token-identical** |
| Weight streaming | **~18.8 GB/s** (Q8) / **~15.9 GB/s** (Q4) vs llama.cpp's **~15.2 GB/s** |
| Dependencies | none — C + AVX2 + pthreads |

### Watch the memory wall

`demo.py` streams a real completion and prints, per token, the bytes read, the
effective GB/s, and a live bar against this machine's measured DRAM ceiling:

```
torchless — smollm2-1.7b-q4_0.gguf  ·  0.96 GB streamed per token
measured DRAM read ceiling (6 threads): 17.7 GB/s
  token   ms     GB/s    of ceiling
    1   72.0   13.4   ########################........   75.7%  '2'
    4   63.8   15.1   ###########################.....   85.3%  ' is'
    9   64.0   15.0   ###########################.....   85.1%  '\n'

Q: What is 2+2? A: 2+2 is 4.

median 13.89 tok/s  ·  13.4 GB/s  ·  76% of the memory wall
```

```bash
python3 demo.py                       # Q4_0 1.7B, live roofline
python3 demo.py --model models/smollm2-1.7b-q8_0.gguf --n 48
```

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
# SmolLM2-1.7B Q8_0 (1.82 GB) — speculative-decoding target
curl -L -o models/smollm2-1.7b-q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf
# SmolLM2-1.7B-Instruct Q4_0 (965 MB) — uniform Q4_0 (tied Q4 embedding)
curl -L -o models/smollm2-1.7b-q4_0.gguf \
  https://huggingface.co/mukel/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_0.gguf
```

| file | bytes | sha256 |
|---|---:|---|
| `smollm2-135m-q8_0.gguf` | 144,811,360 | `5a139571…6bba83` |
| `minicpm5-2b-q8_0.gguf` | 2,679,710,688 | `c5415f89…baba078` |
| `smollm2-1.7b-q8_0.gguf` | 1,820,414,944 | `0c6e8955…3cfa2a` |
| `smollm2-1.7b-q4_0.gguf` | 964,776,640 | `f96aa888…b016326` |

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

## Quantization: Q4_0 halves the bytes

The roofline says the only way to go faster is to **read fewer bytes per
weight**. Q4_0 stores 32 values in **18 bytes** (fp16 scale + 16 packed
nibbles) instead of Q8_0's **34 bytes** — half the weight traffic. The kernel
expands each packed byte to two signed nibbles in `[-8, 7]` (a 128→256-bit
shuffle), then runs the *same* signed int8 dot as the Q8 path — no correction
term, full 256-bit width.

**Correctness.** `gguf.py` dequantizes Q4_0 exactly, the batched forward is
bit-exact vs B single-token forwards (`0.00000` logit diff), and per-step greedy
output matches llama.cpp on the same Q4_0 file **32/32** (`check_greedy.py
--c native`, no near-ties).

**Measured (i7-9750H, 6 threads, 64 tokens, same engine and prompt):**

| weights | file | tok/s | effective | vs Q8_0 |
|---|---:|---:|---:|---:|
| Q8_0 | 1.82 GB | 10.31 | 18.8 GB/s | 1.00× |
| Q4_0 | 0.96 GB | **16.53** | 15.9 GB/s | **1.60×** |

Interleaved against llama.cpp on the same Q4_0 file, the two engines track each
other run-for-run (≈1.0×; we have seen llama.cpp report anywhere from ~14 to
~20 tok/s purely from host load, and ours moves with it). The ~1.8× jump over
Q8_0 is the *format*, not a kernel trick.

**Why Q4 does not reach the Q8 bandwidth.** At one thread the Q4 GEMV streams
**~6.2 GB/s** vs Q8's **~10 GB/s**: unpacking nibbles costs ~3× the arithmetic
per byte, so Q4 is compute-bound before it is bandwidth-bound and does not scale
to six threads as cleanly (15.9 vs 18.8 GB/s). llama.cpp closes this with
four-row-repacked kernels; that is the remaining headroom, and it is a kernel
change, not a different conclusion.

```bash
python3 bench_quant.py --threads 6 --n 64 --rounds 3
python3 check_greedy.py --model models/smollm2-1.7b-q4_0.gguf --c native --n 32 --threads 6
```

**Q4 + speculative decoding does not compose well here.** With a Q4 target the
batched verifier becomes compute-bound even sooner, so spec adds only **~1.05×**
on top of Q4 (vs ~1.25× on Q8). The honest best single-stream number is **Q4_0
plain: ~1.6× over Q8_0**; speculation is the better lever only while the
verifier is still bandwidth-bound. Both results follow from the same roofline.

## Speculative decoding: read the weights once, verify many tokens

The roofline says single-stream decode is bound by DRAM bandwidth, because every
token re-reads the whole model. The only way past that wall is to **read the
weights less often**. Speculative decoding does exactly that: a small *draft*
model proposes several tokens, and the big *target* model verifies all of them
in **one batched weight pass**. With greedy acceptance the output is
**token-identical** to the target's own greedy decode — it is an exact
acceleration, not an approximation.

- draft: `SmolLM2-135M` Q8_0 (same tokenizer/vocab as the target — required)
- target: `SmolLM2-1.7B` Q8_0
- verifier: `q8_forward_batch()` — a batched Q8_0 GEMM that loads each weight
  block once and dots it against all `B` input rows (`GEN_GEMM_FAST(2..8)`).

**Correctness.** The batched forward is *bit-exact* against `B` single-token
forwards (`check_batch.py`: max |logit diff| `0.00000`, 0 argmax mismatches on
135M and 2B). The speculative decoder then matches the target's plain greedy
stream **64/64** tokens at every gamma tested. Greedy speculative decoding is
exact, and the measurement confirms it.

**Measured (i7-9750H, 6 threads, 1.7B target + 135M draft, 64 tokens):**

| gamma | tok/s | vs plain | draft acceptance | tokens/round | parity |
|---:|---:|---:|---:|---:|---:|
| 2 | 10.98 | **1.24×** | 70.3% | 1.73 | 64/64 |
| 3 | 10.87 | 1.23× | 60.3% | 2.21 | 64/64 |
| 4 | 9.24 | 1.13× | 46.9% | 2.37 | 64/64 |
| 6 | 7.98 | 0.98× | 38.5% | 2.46 | 64/64 |

Plain greedy target on the same run: **8.83 tok/s**. Run-to-run range on this
shared host is ~1.2–1.4×; acceptance and parity are exact, timing drifts with
background load.

**Why it is ~1.3× and not 3×.** Two measured facts cap it:

1. **Acceptance.** The 135M draft only agrees with the 1.7B target ~60–70% of
   the time, and acceptance decays fast with gamma (70% → 60% → 47% → 38%).
   Tokens per round is therefore ~2, not ~6.
2. **The verifier goes compute-bound.** A single token is bandwidth-bound
   (92 ms ≈ 20 GB/s, i.e. the roofline). Batching helps per *token* (B=4 is
   0.41× the per-token cost) but the *round* cost still grows (B=4 = 1.64×,
   B=6 = 2.19× of one token). Past B≈4 the CPU is doing arithmetic, not
   waiting on memory, so a bigger gamma costs more than it saves.

The honest ceiling on this hardware is therefore ~1.4–1.6×, not the 2–3× you
see on GPUs (where the batch stays bandwidth-bound to much larger B, and a
same-family draft accepts far more often). A third-party 360M draft was tried
and was *worse* (≈40% acceptance — a different training recipe), so the 135M
stays.

**Same-machine comparison.** llama.cpp has its own speculative decoder
(`-md` / `--spec-draft-n-max`). On these exact models it runs at 9.0 / 7.4 /
8.6 tok/s for gamma 3 / 5 / 8 — i.e. **slower than its own plain 9.5 tok/s**.
The regime caps it for everyone; torchless still gets a real ~1.25× because the
batched verifier is a single fused pass with no graph rebuild.

```bash
# build, then:
python3 spec_decode.py --target models/smollm2-1.7b-q8_0.gguf \
    --draft models/smollm2-135m-q8_0.gguf --n 64 --gammas 2,3,4 --threads 6
python3 bench_batch_cost.py --model models/smollm2-1.7b-q8_0.gguf --threads 6
python3 check_batch.py --model models/smollm2-1.7b-q8_0.gguf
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
| `kernels/q8_gemv.c` | AVX2 **Q8_0 + Q4_0** GEMV + batched GEMM + full C forward + thread pool |
| `kernels/microbench.c` | isolated single-thread GEMV vs ggml `vec_dot` |
| `kernels/q8lib.py` | ctypes binding (`gemv`, `gemv_batch`, `Fwd`, `forward_batch`, `set_wtype`, `set_threads`) |
| `model.py` | NumPy forward (oracle) + cached decode path + `lazy=True` metadata-only mode |
| `engine.py` | Q8_0 GEMV/GEMM, C or NumPy backend |
| `spec_decode.py` | greedy speculative decoder (draft propose → batched verify → exact accept) |
| `check_batch.py` | batched-forward vs single-token parity (bit-exact) |
| `bench_batch_cost.py` | per-token cost of B=1..8 batched forward (the spec premise) |
| `prompt_sweep.py` | acceptance rate across prompts and gamma |
| `check_greedy.py` | per-step greedy parity vs libllama |
| `bench_vs_llamacpp.py` | interleaved decode benchmark vs llama.cpp |
| `bench_quant.py` | same-engine Q8_0 vs Q4_0 decode benchmark (the quant headline) |
| `demo.py` | live roofline demo: per-token GB/s vs measured DRAM ceiling |
| `probe_gguf_remote.py` | inspect a remote GGUF's tensor types over HTTP Range (no download) |
| `gguf.py` | GGUF v2/v3 parser (F32/F16/BF16/**Q8_0/Q4_0**, mmap, row dequant) |
| `tools/ref.c` | libllama reference harness |
| `tools/roofline.c` | DRAM read-bandwidth measurement |
| `tools/gemm_micro.c` | batched-GEMM physics microbench (K sequential vs 1 batched pass) |
| `bench_roofline.py` | effective GB/s and % of roofline per engine |
| `reproduce.sh` | build + smoke + parity + bench + microbench |

## Scope and caveats

- **Decode** is the claim. Prompt prefill now has a batched C path
  (`q8_forward_batch`) but the benchmark numbers above are decode-only.
- **The native C engine needs a uniform quant type**: every weight matrix must
  be Q8_0 *or* Q4_0 (the target GGUFs are; mixed-type files are rejected in
  `Fwd`). Norms stay F32. The NumPy oracle path handles any supported type.
- Speculative decoding is exact for **greedy** sampling and token-identical to
  the target's greedy decode. It is not wired into the interactive sampler.
- The C fast path uses int8-quantized activations (`x`), so logits differ from
  the fp32 oracle by ~0.2–0.9 max depending on model depth. Greedy argmax is
  unchanged over 64 tokens on the 135M model and 62/64 on the 2B model.
- Measured on one laptop CPU under variable background load. No GPU, no
  server-class hardware.
- Free-running 64/64 vs llama.cpp is not claimed for either model: the
  divergences are genuine low-margin near-ties in the model, and both this
  engine and the NumPy oracle flip some of them.
