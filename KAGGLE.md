# Kaggle T4 runbook

## Setup
```bash
# in a Kaggle GPU notebook / T4 VM
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON
cmake --build llama.cpp/build -j --target llama-bench llama-cli

pip install numpy regex

# place this torchless/ dir in workspace, then:
cd torchless
mkdir -p models
# download GGUFs (needs HF access/network)
# SmolLM2-135M-Instruct-Q8_0.gguf (small validation)
# MiniCPM5-2B-Q8_0.gguf (target)
```

## Validate correctness (small first)
```bash
./run_t4.sh
# or manually:
clang -O2 -o /tmp/ref tools/ref.c -I ../llama.cpp/include -I ../llama.cpp/ggml/include \
  ../llama.cpp/build/bin/libllama.so -Wl,-rpath,$PWD/../llama.cpp/build/bin
python3 check_greedy.py --model models/smollm2-135m-q8_0.gguf --prompt "Q: What is 2+2? A: " --n 64
```

## Target numbers
1. **Correctness:** 64/64 greedy tokens identical to libllama on MiniCPM5-2B Q8_0 (or report argmax matches + near-tie margins).
2. **Throughput:** decode tok/s vs `llama-bench -m MiniCPM5-2B-Q8_0.gguf -p 512 -n 128 -ngl 99` on same T4.

## Notes
- `check_greedy.py` follows ref tokens after each step to isolate per-step argmax correctness and reports near-tie margins.
- Current engine is pure numpy (correct but slow). For throughput, replace hot path with Triton/CUDA Q8_0 GEMV + KV cache.
