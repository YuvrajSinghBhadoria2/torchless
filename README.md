# torchless — Q8_0/Q4_0 LLM inference from scratch (C + AVX2, no torch, no ggml)

From-scratch CPU AVX2 Q8_0 LLM decode engine — no torch, no ggml. Full token forward pass in C, greedy parity with llama.cpp, reproducible benchmarks.

A single-sequence decoder that runs the **entire token forward pass** in C against raw GGUF blocks — embedding dequant, RMSNorm, QKV, RoPE, grouped-query attention, SwiGLU, residuals, and the LM head — with no PyTorch, no ggml, no BLAS, and no CUDA.

> Measured on an i7-9750H (6C/12T, macOS, AVX2 + F16C + FMA), CPU only (`-ngl 0`), against llama.cpp build `76f186d`:
> **64/64 greedy parity** (SmolLM2-135M), **1.10–1.16×** llama.cpp decode at four threads,
> **1.60×** from Q4_0, **18.8 GB/s** effective Q8_0 stream against an 18–21 GB/s DRAM wall.

📖 **Research note:** [Torchless on the LLM Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/) — the block formats, the AVX2 kernel, the roofline, and where the numbers stop.

## What this is

- **GGUF v2/v3 parser** with mmap for Q8_0, Q4_0, F16, F32, and BF16; row dequant on demand.
- **AVX2 Q8_0 GEMV** processing eight output rows per activation load, using the `vpmaddubsw` sign trick (`|x|` against `w·sign(x)`).
- **Q4_0 GEMV**: packed nibbles expanded with a 128→256-bit shuffle, then the same signed int8 dot.
- **Full C forward pass**: fused QKV and gate/up dispatches, RoPE, GQA with an in-place KV cache, SwiGLU, residuals, final RMSNorm, LM head, argmax.
- **Persistent thread pool** with a spin-then-block barrier instead of a pthread condition variable per dispatch.
- **Batched verifier** (`q8_forward_batch`) for exact greedy speculative decoding.
- **NumPy oracle** and per-step greedy parity checks against libllama.
- **Reproducible benchmarks**: vs llama.cpp, roofline, quantization, batch cost, and speculation.

## Figures

![Decode architecture](assets/torchless-architecture.png)

*Figure 1.* The decode path and the operations inside one transformer block (SmolLM2-1.7B: 24 layers, dim 2,048, FFN 8,192, 32 query / 32 KV heads, head dim 64, vocabulary 49,152). QKV and gate/up share one dispatch.

![Block formats](assets/torchless-block-formats.png)

*Figure 2.* Q8_0 and Q4_0 block layouts. A 34-byte Q8_0 block holds 32 int8 weights; an 18-byte Q4_0 block holds the same 32 values as packed nibbles. Both carry one fp16 scale.

![Byte budget](assets/torchless-byte-budget.png)

*Figure 3.* Bytes read per decoded token for SmolLM2-1.7B, from the real GGUF tensor table. Q4_0 halves every component; the FFN is 70.6% of the stream either way.

![Memory roofline](assets/torchless-roofline.png)

*Figure 4.* Effective streaming bandwidth for torchless Q8_0/Q4_0 and llama.cpp CPU against the measured 18–21 GB/s read ceiling, and decode throughput for the same 1.7B model at Q8_0 and Q4_0.

![Thread scaling](assets/torchless-threads.png)

*Figure 5.* SmolLM2-135M Q8_0 decode vs llama.cpp at 1, 4, and 6 threads, and the isolated single-thread Q8_0 GEMV vs ggml `vec_dot`. The four-thread win is a systems win; single-core bandwidth is at parity on the largest streams.

![Speculative decoding](assets/torchless-spec-decode.png)

*Figure 6.* Speculative decode throughput for a 1.7B Q8_0 target with a 135M Q8_0 draft, and draft acceptance / tokens accepted per round. Acceptance decays with γ, and past γ ≈ 4 the batched verifier is compute-bound.

## Measured

| metric | value |
|---|---:|
| models | SmolLM2-135M, SmolLM2-1.7B, MiniCPM5-2B |
| machine | i7-9750H, 6C/12T, macOS, AVX2 + F16C + FMA |
| formats | Q8_0 and Q4_0, uniform per model |
| greedy parity (per-step) | 64/64 (135M), 62/64 (2B) |
| decode vs llama.cpp | 1.10–1.16× (135M, 4 threads) |
| Q4_0 speedup over Q8_0 | 1.60× (1.7B: 16.53 vs 10.31 tok/s) |
| Q4_0 parity vs llama.cpp | 32/32 |
| effective Q8_0 stream | 18.8 GB/s |
| effective Q4_0 stream | 15.9 GB/s |
| speculative decode | ~1.25× at γ = 2, token-identical |
| DRAM ceiling (laptop) | ~18–21 GB/s |

## The block formats

Q8_0 and Q4_0 are block formats, not per-tensor scales. Each block covers 32 consecutive weights and carries its own fp16 scale, so quantization error is bounded per 32 values and the decoder never materialises a dequantized copy of the tensor.

| type | scale | payload | bytes / 32 weights | bytes / weight | bits / weight |
|---|---|---:|---:|---:|---:|
| Q8_0 | fp16 | 32 × int8 | 34 | 1.0625 | 8.5 |
| Q4_0 | fp16 | 16 × packed nibble | 18 | 0.5625 | 4.5 |

For Q8_0 the stored value is $w_i = d \cdot q_i$, where `d` is the fp16 block scale and `q_i` is signed int8; the kernel keeps everything in integer arithmetic until one float multiply per block. Q4_0 packs two values per byte and stores `q_i = nibble_i − 8`, so the nibble is already signed and no correction sum is needed. The arithmetic is cheaper per byte than Q8_0; the unpacking is not.

## Where the bytes go

Summed from the real SmolLM2-1.7B tensor table, per decoded token:

| component | Q8_0 bytes | share | Q4_0 bytes | share |
|---|---:|---:|---:|---:|
| FFN (`gate`, `up`, `down`) | 1,283,457,024 | 70.6% | 679,477,248 | 70.6% |
| Attention (`q`, `k`, `v`, `o`) | 320,864,256 | 17.6% | 169,869,312 | 17.6% |
| Embedding / LM head | 213,909,504 | 11.8% | 113,246,208 | 11.8% |
| F32 RMSNorm weights | 401,408 | 0.02% | 401,408 | 0.04% |
| **Total** | **1,818,632,192** | **100%** | **962,994,176** | **100%** |

Every linear weight is block-quantized, so the LM head is only 11.8% and the FFN is 70.6%. The largest stream is the one that is easiest to shrink — which is why Q4_0 is the next experiment, not a smarter attention kernel.

## Memory roofline

With batch size one, every token streams the full weight footprint exactly once. Throughput is not a FLOP problem:

$$\text{tok/s} \approx \frac{\text{bandwidth}}{\text{bytes per token}}$$

| engine | effective streaming | vs Q8_0 |
|---|---|---:|
| torchless Q8_0 | 18.8 GB/s (10.31 tok/s) | 1.00× |
| torchless Q4_0 | 15.9 GB/s (16.53 tok/s) | **1.60×** |
| llama.cpp CPU | ~15.2 GB/s | — |

Measured DRAM read ceiling on this laptop: **18–21 GB/s**. Both engines sit within ~20% of the wall. The ~10–15% advantage is a tighter stream and less per-token overhead, not an algorithmic shortcut — a from-scratch engine can be at the memory wall and still be only modestly ahead of a mature, heavily optimised project.

## Thread scaling — SmolLM2-135M vs llama.cpp

Same file, same prompt:

| threads | torchless | llama.cpp | ratio |
|---:|---:|---:|---:|
| 1 | 57.6 tok/s | 57.1 tok/s | 1.01× |
| 4 | **120.9 tok/s** | **104.5 tok/s** | **1.16×** |
| 6 | 106.2 tok/s | 103.6 tok/s | 1.03× |

Four threads is the reproducible win (1.10–1.16× across sessions); single-thread and six-thread runs land at parity. On the 6-core/12-thread part, six workers add hyperthread contention and both engines regress. On MiniCPM5-2B (~2.4 GB/token), torchless is 6.7–7.2 tok/s vs llama.cpp 6.3–6.5 tok/s at four threads (~1.05–1.10×).

The microbenchmark separates the two stories. Isolated, one thread, no thread pool:

| shape | size | torchless | ggml | ratio |
|---|---:|---:|---:|---:|
| cache-resident | 1.1 MB | 15.5 GB/s | 12.3 GB/s | **1.25×** |
| 2B attention | 4.5 MB (L3) | 11.6 GB/s | 10.1 GB/s | **1.15×** |
| 135M LM head | 30 MB | 6.4 GB/s | 6.7 GB/s | ~0.95× |
| DRAM stream | 71 MB | 6.3 GB/s | 6.9 GB/s | ~0.91× |

When the matrix fits in cache, the 8-row block wins by sharing the activation load and quantization across eight rows. When the matrix is a DRAM stream, both engines saturate the bus and the 5–9% deficit on the largest streams is real. The full-model four-thread win is therefore a systems result — persistent thread pool, spin-then-block barrier, fused dispatches — not a faster single-core dot product.

## Q4_0 — halving the bytes

Q4_0 stores the same 32 values in 18 bytes instead of 34:

| weights | file | decode | effective | vs Q8_0 |
|---|---:|---:|---:|---:|
| Q8_0 | 1.82 GB | 10.31 tok/s | 18.8 GB/s | 1.00× |
| Q4_0 | **0.96 GB** | **16.53 tok/s** | 15.9 GB/s | **1.60×** |

This is the format, not a kernel trick. Q4_0 becomes compute-bound before bandwidth-bound (nibble unpack costs ~3× the arithmetic per byte), so it does not scale to six threads as cleanly. The honest best single-stream number is **plain Q4_0 at ~1.6× over Q8_0**. llama.cpp closes part of the gap with four-row-repacked kernels; that is the remaining headroom, and it is a kernel change, not a different conclusion.

## Speculative decoding — read the weights once, verify many tokens

A SmolLM2-135M Q8_0 draft proposes tokens; the SmolLM2-1.7B Q8_0 target verifies them in one batched weight pass. With greedy acceptance the output is **token-identical** to the target's own greedy decode — an exact acceleration, not an approximation.

| γ | tok/s | vs plain | acceptance | tokens / round | parity |
|---:|---:|---:|---:|---:|---:|
| 2 | 10.98 | **1.24×** | 70.3% | 1.73 | 64/64 |
| 3 | 10.87 | 1.23× | 60.3% | 2.21 | 64/64 |
| 4 | 9.24 | 1.13× | 46.9% | 2.37 | 64/64 |
| 6 | 7.98 | 0.98× | 38.5% | 2.46 | 64/64 |

Plain greedy target: 8.83 tok/s. The honest ceiling on this hardware is ~1.4–1.6×, not the 2–3× seen on GPUs: draft acceptance decays with γ, and the verifier goes compute-bound past B ≈ 4. On a **Q4_0 target** speculation adds only ~1.05× on top of Q4, versus ~1.25× on Q8 — Q4 and speculation do not compose well here.

## Correctness

| check | result |
|---|---|
| SmolLM2-135M per-step greedy | **64/64**; one near-tie, top-2 margin < 0.01 |
| MiniCPM5-2B per-step greedy | **62/64**; divergences at steps 17, 19 |
| batched forward vs B single-token forwards | bit-exact, max logit diff `0.00000`, 0 argmax mismatches |
| speculative decode (γ = 2, 3, 4, 6) | **64/64** |
| Q4_0 vs llama.cpp (same file) | **32/32**, no near-ties |
| kernel vs exact fp32 dequant | ~0.02 max per tensor; integer kernels agree to ~1e-6 |

The claim is **per-step greedy parity**, not bit-exact logits. On the 2B model the two divergences are low-margin near-ties (reference top-2 margins 0.123 and 0.081) caused by precision drift across 42 layers, not a logic error. The batched verifier is stronger: it is bit-exact against B separate single-token forwards, which is why speculative decoding reproduces the target's greedy stream exactly.

## Quick start

```bash
# build the native kernel (macOS; Linux: -shared -fPIC -o kernels/libq8.so)
clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o kernels/libq8.dylib \
      kernels/q8_gemv.c -lm -lpthread

# correctness
python3 check_greedy.py --n 64 --c native --threads 6
python3 check_greedy.py --model models/minicpm5-2b-q8_0.gguf \
        --n 64 --c native --threads 4
python3 check_batch.py --model models/smollm2-1.7b-q8_0.gguf

# decode vs llama.cpp, roofline, and the Q4_0 comparison
python3 bench_vs_llamacpp.py --threads 4 --rounds 5
python3 bench_roofline.py --threads 4
python3 bench_quant.py --threads 6 --n 64 --rounds 3

# speculative decoding
python3 spec_decode.py --target models/smollm2-1.7b-q8_0.gguf \
    --draft models/smollm2-135m-q8_0.gguf --n 64 --gammas 2,3,4 --threads 6
```

There is also a one-shot `./reproduce.sh` that builds, runs the available correctness checks, and then runs the benchmarks, skipping whatever is missing rather than failing the whole run.

### Models

Put the GGUFs under `torchless/models/` (git-ignored):

```bash
mkdir -p models
curl -L -o models/smollm2-135m-q8_0.gguf \
  https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-GGUF/resolve/main/smollm2-135m-instruct-q8_0.gguf
curl -L -o models/smollm2-1.7b-q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf
curl -L -o models/smollm2-1.7b-q4_0.gguf \
  https://huggingface.co/mukel/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_0.gguf
curl -L -o models/minicpm5-2b-q8_0.gguf \
  https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q8_0.gguf
```

| file | bytes | sha256 |
|---|---:|---|
| `smollm2-135m-q8_0.gguf` | 144,811,360 | `5a139571…6bba83` |
| `smollm2-1.7b-q8_0.gguf` | 1,820,414,944 | `0c6e8955…3cfa2a` |
| `smollm2-1.7b-q4_0.gguf` | 964,776,640 | `f96aa888…b016326` |
| `minicpm5-2b-q8_0.gguf` | 2,679,710,688 | `c5415f89…baba078` |

## Files

| file | role |
|---|---|
| `kernels/q8_gemv.c` | AVX2 Q8_0/Q4_0 GEMV + batched GEMM + full C forward + thread pool |
| `kernels/microbench.c` | isolated single-thread GEMV vs ggml `vec_dot` |
| `gguf.py` | GGUF v2/v3 parser (F32/F16/BF16/Q8_0/Q4_0, mmap, row dequant) |
| `engine.py` | Q8_0 GEMV/GEMM, C or NumPy backend |
| `spec_decode.py` | greedy speculative decoder (draft propose → batched verify → exact accept) |
| `model.py` | NumPy forward oracle + cached decode path |
| `demo.py` | live roofline demo: per-token GB/s vs measured DRAM ceiling |
| `reproduce.sh` | build + smoke + parity + bench + microbench |
| `assets/` | figures (PNG) |

## Scope and caveats

- **Decode is the claim.** Prompt prefill has a batched C path (`q8_forward_batch`) but the benchmark numbers are decode-only, batch one, greedy, one sequence.
- The native C engine needs a **uniform quant type**: every weight matrix Q8_0 or Q4_0; norms stay F32. Mixed-type GGUFs are rejected.
- Activations are int8-quantized, so logits differ from the fp32 oracle by ~0.2–0.9 max depending on depth; greedy argmax is unchanged over 64 tokens on 135M and 62/64 on 2B.
- Measured on one laptop CPU under variable background load. No GPU, no server hardware; the kernel requires AVX2 + F16C + FMA. Treat absolute tok/s as ±20%.
- Free-running 64/64 is not claimed; the remaining divergences are genuine low-margin near-ties, and both this engine and the NumPy oracle flip some of them.

## Evidence and limits (what to trust)

- **Measured:** greedy parity (`check_greedy.py`), bit-exact batched-vs-single forward (`check_batch.py`), tok/s and effective GB/s (`bench_vs_llamacpp.py`, `bench_roofline.py`, `bench_quant.py`), and microbench GEMV vs ggml (`kernels/microbench.c`).
- **Not claimed:** bit-exact logits vs fp32 oracle, server-class throughput, multi-sequence serving, prompt prefill throughput, or speedups beyond this machine/config.
- **Repro commands:** see Quick start and `./reproduce.sh`. The blog note links the same measurements: https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/

## Why

Single-token decode is a streaming problem: one token reads the whole model once. Getting close to the DRAM roofline is mostly a matter of reading fewer bytes, issuing fewer barriers, and not rebuilding a graph per token. torchless is the small, inspectable version of that idea — real GGUF blocks, a real AVX2 kernel, a real forward pass, and measurements that state where the engine wins, where it ties, and where it loses.

---

*Measured on an i7-9750H (6C/12T, macOS, AVX2 + F16C + FMA) against llama.cpp build `76f186d`, CPU only, `-ngl 0`. Greedy decoding only. Full write-up: [Torchless on the LLM Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/).*
