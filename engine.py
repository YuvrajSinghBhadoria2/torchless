"""Hand-written linear algebra on GGUF Q8_0 weights, no ggml, no torch.

The "kernel" here is: dequantize in blocks and run a fused GEMV / GEMM,
straight from the Q8_0 (d, q) pair. This is the code that replaces the
llama.cpp kernel on the hot path for our "delete PyTorch" engine.
"""

from __future__ import annotations

import numpy as np

from gguf import GGUF

BLOCK = 32  # Q8_0 block size: 32 int8 values + fp16 scale

try:
    from kernels.triton_q8_0 import q8_0_gemv as _triton_q8_0_gemv, HAS_TRITON as _HAS_TRITON
except Exception:  # noqa: BLE001
    _triton_q8_0_gemv = None
    _HAS_TRITON = False

try:
    from kernels.q8lib import gemv as _c_gemv, gemv_batch as _c_gemv_batch
    _HAS_C = True
except Exception:  # noqa: BLE001
    _c_gemv = None
    _c_gemv_batch = None
    _HAS_C = False


class Engine:
    def __init__(self, g: GGUF):
        self.g = g
        self._use_triton = False
        if _HAS_TRITON:
            try:
                import torch
                self._use_triton = torch.cuda.is_available()
            except Exception:  # noqa: BLE001
                self._use_triton = False
        self._use_c = _HAS_C
        self._c_fast = True
        self._raw_cache: dict[str, np.ndarray] = {}

    # -- Q8_0 fused GEMV ------------------------------------------------------
    def _raw(self, w_name: str) -> np.ndarray:
        raw = self._raw_cache.get(w_name)
        if raw is None:
            raw = self.g.raw(w_name)
            self._raw_cache[w_name] = raw
        return raw

    def gemv(self, x: np.ndarray, w_name: str) -> np.ndarray:
        """y (N,) = W (N,K) Q8_0 applied to x (K,). One pass over quant blocks."""
        if self._use_triton and _triton_q8_0_gemv is not None:
            d, q = self.g.q8_blocks(w_name)
            return _triton_q8_0_gemv(x.astype(np.float32), d, q)
        info = self.g.tensors[w_name]
        N, K = info["shape"]
        if self._use_c and _c_gemv is not None:
            return _c_gemv(self._raw(w_name), x.astype(np.float32), N, K, fast=self._c_fast)
        nblk = K // BLOCK
        d, q = self.g.q8_blocks(w_name)
        d = d.astype(np.float32)
        q = q.astype(np.float32)
        y = np.zeros(N, dtype=np.float32)
        for b in range(nblk):
            lo, hi = b * BLOCK, (b + 1) * BLOCK
            xb = x[lo:hi].astype(np.float32)
            y += d[:, b] * (q[:, lo:hi] @ xb)
        return y

    # -- Q8_0 fused GEMM (prefill) -------------------------------------------
    def gemv_batch(self, x: np.ndarray, w_names: list[str]) -> list[np.ndarray]:
        """Several Q8_0 GEMVs sharing x, quantized once and dispatched together."""
        if self._use_c and _c_gemv_batch is not None:
            K = self.g.tensors[w_names[0]]["shape"][1]
            ws = [(self._raw(n), self.g.tensors[n]["shape"][0]) for n in w_names]
            return _c_gemv_batch(ws, x.astype(np.float32), K, fast=self._c_fast)
        return [self.gemv(x, n) for n in w_names]

    def set_threads(self, n: int = 0) -> int:
        from kernels import q8lib

        return q8lib.set_threads(n)
    def matmul(self, x: np.ndarray, w_name: str) -> np.ndarray:
        """x (M, K) -> (M, N) for Q8_0 weight W (N, K)."""
        info = self.g.tensors[w_name]
        N, K = info["shape"]
        if x.shape[0] == 1:
            return self.gemv(x[0], w_name).reshape(1, -1)
        if self._use_triton and _triton_q8_0_gemv is not None:
            # naive per-row; replace with batched kernel
            ys = [self.gemv(x[i], w_name) for i in range(x.shape[0])]
            return np.stack(ys, axis=0)
        W = self.g.dequant(w_name).astype(np.float32)
        return x @ W.T
