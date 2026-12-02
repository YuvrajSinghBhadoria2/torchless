# %% [markdown]
# # torchless T4 runbook
# Target: (1) decode tok/s vs llama.cpp on T4 for MiniCPM5-2B Q8_0, (2) 64/64 greedy tokens identical to llama.cpp.
# Copy the `torchless/` directory into the Kaggle working dir.

# %%
import os, subprocess, sys, pathlib
ROOT = pathlib.Path.cwd()
print(ROOT)

# %% [markdown]
# ## 1) Build llama.cpp (CUDA)

# %%
# !git clone https://github.com/ggml-org/llama.cpp
# !cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# !cmake --build llama.cpp/build -j --target llama-bench llama-cli

# %% [markdown]
# ## 2) Build ref harness

# %%
# !clang -O2 -o /tmp/ref tools/ref.c -I llama.cpp/include -I llama.cpp/ggml/include \
#   llama.cpp/build/bin/libllama.so llama.cpp/build/bin/libggml.so llama.cpp/build/bin/libggml-base.so \
#   -Wl,-rpath,$PWD/llama.cpp/build/bin

# %% [markdown]
# ## 3) Download models (set HF token if needed)

# %%
# !mkdir -p models
# !wget -O models/smollm2-135m-q8_0.gguf https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-GGUF/resolve/main/smollm2-135m-instruct-q8_0.gguf
# # MiniCPM5-2B Q8_0: download from openbmb/MiniCPM5-2B-GGUF or the exact GGUF used by your target

# %% [markdown]
# ## 4) Correctness sanity (SmolLM2)

# %%
# !python3 check_greedy.py --model models/smollm2-135m-q8_0.gguf --prompt "Q: What is 2+2? A: " --n 64

# %% [markdown]
# ## 5) Correctness target (MiniCPM5-2B)

# %%
# !python3 check_greedy.py --model models/MiniCPM5-2B-Q8_0.gguf --prompt "Q: What is 2+2? A: " --n 64

# %% [markdown]
# ## 6) llama.cpp baseline

# %%
# !./llama.cpp/build/bin/llama-bench -m models/MiniCPM5-2B-Q8_0.gguf -p 512 -n 128 -ngl 99

# %% [markdown]
# ## 7) torchless decode bench (CPU/numpy baseline; replace with CUDA kernel for perf)

# %%
# !python3 bench_decode.py --model models/MiniCPM5-2B-Q8_0.gguf --n 128

# %% [markdown]
# ## 8) Triton kernel correctness

# %%
# !python3 test_kernel.py
