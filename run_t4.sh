#!/usr/bin/env bash
set -euo pipefail
# Kaggle/T4 runbook for torchless. Run from repo root on a CUDA machine.
# Expects: llama.cpp checked out/built, python3, numpy.

MODEL_SMOL=${MODEL_SMOL:-models/smollm2-135m-q8_0.gguf}
MODEL_MINI=${MODEL_MINI:-models/MiniCPM5-2B-Q8_0.gguf}
LLAMA_CPP=${LLAMA_CPP:-../llama.cpp}

echo "== build ref =="
clang -O2 -o /tmp/ref tools/ref.c \
  -I "$LLAMA_CPP/include" -I "$LLAMA_CPP/ggml/include" \
  -L "$LLAMA_CPP/build/bin" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$PWD/$LLAMA_CPP/build/bin"

echo "== smoke =="
python3 smoke.py

echo "== greedy check smol =="
python3 check_greedy.py --model "$MODEL_SMOL" --prompt "Q: What is 2+2? A: " --n 64

echo "== greedy check mini (if present) =="
if [ -f "$MODEL_MINI" ]; then
  python3 check_greedy.py --model "$MODEL_MINI" --prompt "Q: What is 2+2? A: " --n 64
else
  echo "skip: $MODEL_MINI not found"
fi

echo "== llama.cpp bench (if llama-bench present) =="
if [ -x "$LLAMA_CPP/build/bin/llama-bench" ] && [ -f "$MODEL_MINI" ]; then
  "$LLAMA_CPP/build/bin/llama-bench" -m "$MODEL_MINI" -p 512 -n 128 -ngl 99
else
  echo "skip: llama-bench or mini model missing"
fi
