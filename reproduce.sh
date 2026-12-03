#!/usr/bin/env bash
# Turnkey reproduce: build the kernel, then run smoke / parity / bench / microbench.
#
#   ./reproduce.sh              # everything that is available
#   PYTHON=/usr/local/bin/python3 ./reproduce.sh
#   ./reproduce.sh build        # build only
#
# Missing pieces are skipped with a message, not treated as failures:
#   - models/*.gguf absent      -> download instructions printed
#   - ../llama.cpp not built    -> parity + head-to-head benchmark skipped
set -u
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
LLAMA="${LLAMA:-../llama.cpp}"
BIN="$LLAMA/build/bin"
MODEL_135="models/smollm2-135m-q8_0.gguf"
MODEL_2B="models/minicpm5-2b-q8_0.gguf"
MODEL_17B="models/smollm2-1.7b-q8_0.gguf"
MODEL_17B_Q4="models/smollm2-1.7b-q4_0.gguf"
only="${1:-}"

say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
skip() { printf '   skipped: %s\n' "$*"; }

# --- build ----------------------------------------------------------------
say "build kernels/libq8"
if [ "$(uname)" = "Darwin" ]; then
    clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o kernels/libq8.dylib \
        kernels/q8_gemv.c -lm -lpthread || exit 1
    LIB=kernels/libq8.dylib
else
    cc -O3 -mavx2 -mf16c -mfma -shared -fPIC -o kernels/libq8.so \
        kernels/q8_gemv.c -lm -lpthread || exit 1
    LIB=kernels/libq8.so
fi
echo "   built $LIB"
[ "$only" = "build" ] && exit 0

# --- models ---------------------------------------------------------------
have_models=1
for m in "$MODEL_135" "$MODEL_2B"; do
    [ -f "$m" ] || { have_models=0; skip "$m missing (see README 'Models')"; }
done

# --- smoke ----------------------------------------------------------------
if [ "$have_models" = 1 ]; then
    say "smoke (NumPy oracle)"
    "$PYTHON" smoke.py || echo "   smoke returned $?"
fi

# --- reference harness ----------------------------------------------------
REF=/tmp/ref  # check_greedy.py / bench_vs_llamacpp.py expect this path
if [ -d "$BIN" ]; then
    if [ ! -x "$REF" ]; then
        say "build reference harness -> $REF"
        clang -O2 -o "$REF" tools/ref.c \
            -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
            "$BIN/libllama.dylib" "$BIN/libggml.dylib" "$BIN/libggml-base.dylib" \
            -Wl,-rpath,"$PWD/$BIN" 2>/dev/null \
            || cc -O2 -o "$REF" tools/ref.c \
                -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
                -L "$BIN" -lllama -lggml -lggml-base \
                -Wl,-rpath,"$PWD/$BIN" 2>/dev/null \
            || echo "   reference build failed (check llama.cpp paths)"
    fi
fi

# --- parity ---------------------------------------------------------------
if [ "$have_models" = 1 ] && [ -x "$REF" ]; then
    say "parity: SmolLM2-135M (64 greedy tokens)"
    "$PYTHON" check_greedy.py --model "$MODEL_135" --n 64 --c native --threads 4 \
        2>&1 | grep -E "RESULT|MISMATCH" || true
    say "parity: MiniCPM5-2B (64 greedy tokens, ~5 min)"
    "$PYTHON" check_greedy.py --model "$MODEL_2B" --n 64 --c native --threads 4 \
        2>&1 | grep -E "RESULT|MISMATCH" || true
else
    skip "parity (need models + $REF)"
fi

# --- head-to-head ---------------------------------------------------------
if [ "$have_models" = 1 ] && [ -x "$BIN/llama-cli" ]; then
    say "bench: 135M, 4 threads"
    GGML_METAL_DEVICES=0 "$PYTHON" bench_vs_llamacpp.py \
        --model "$MODEL_135" --threads 4 --rounds 5 2>&1 | grep -E "native|llama.cpp|ratio"
    say "bench: 2B, 4 threads"
    GGML_METAL_DEVICES=0 "$PYTHON" bench_vs_llamacpp.py \
        --model "$MODEL_2B" --threads 4 --rounds 3 2>&1 | grep -E "native|llama.cpp|ratio"
else
    skip "head-to-head (need models + $BIN/llama-cli)"
fi

# --- roofline -------------------------------------------------------------
if [ "$have_models" = 1 ] && [ -x "$BIN/llama-cli" ]; then
    say "roofline: effective GB/s vs measured memory ceiling"
    GGML_METAL_DEVICES=0 "$PYTHON" bench_roofline.py \
        --model "$MODEL_135" --threads 4 --rounds 3 2>&1 | tail -8
else
    skip "roofline (need models + $BIN/llama-cli)"
fi

# --- microbench -----------------------------------------------------------
if [ -f "$BIN/libggml-cpu.dylib" ]; then
    say "microbench: single-thread GEMV vs ggml vec_dot"
    clang -O3 -mavx2 -mf16c -mfma -o /tmp/torchless_mb \
        kernels/microbench.c kernels/q8_gemv.c \
        "$BIN/libggml-cpu.dylib" "$BIN/libggml-base.dylib" "$BIN/libggml.dylib" \
        -Wl,-rpath,"$PWD/$BIN" -lm -lpthread && /tmp/torchless_mb
else
    skip "microbench (need $BIN/libggml-cpu.dylib)"
fi

# --- speculative decoding -------------------------------------------------
if [ -f "$MODEL_135" ] && [ -f "$MODEL_17B" ]; then
    say "speculative decoding: 1.7B target + 135M draft (token-identical)"
    "$PYTHON" check_batch.py --model "$MODEL_135" 2>&1 | grep -E "max|mismatch|RESULT" || true
    "$PYTHON" spec_decode.py --target "$MODEL_17B" --draft "$MODEL_135" \
        --n 64 --gammas 2,3 --threads 6 --rounds 3 2>&1 | tail -8
else
    skip "speculative decoding (need $MODEL_135 and $MODEL_17B)"
fi

# --- quantization (Q4_0) --------------------------------------------------
if [ -f "$MODEL_17B_Q4" ]; then
    say "quantization: Q8_0 vs Q4_0, same engine (the 1.6x lever)"
    if [ -f "$MODEL_17B" ]; then
        "$PYTHON" bench_quant.py --models "$MODEL_17B,$MODEL_17B_Q4" \
            --threads 6 --n 64 --rounds 3 2>&1 | tail -8
    else
        "$PYTHON" bench_quant.py --models "$MODEL_17B_Q4" --threads 6 --n 64 --rounds 1 \
            2>&1 | tail -6
    fi
    say "quantization: batched Q4 forward is bit-exact vs single-token"
    "$PYTHON" check_batch.py --model "$MODEL_17B_Q4" --batch 6 --n 24 --threads 6 \
        2>&1 | grep -E "max|mismatch|RESULT" || true
    say "demo: live memory-roofline meter (Q4_0, 16 tokens)"
    "$PYTHON" demo.py --model "$MODEL_17B_Q4" --n 16 --threads 6 --ascii 2>&1 | tail -6
else
    skip "quantization (need $MODEL_17B_Q4)"
fi
