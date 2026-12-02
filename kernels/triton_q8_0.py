"""Triton Q8_0 GEMV/GEMM skeleton.

Target: sm_75+ (T4). Q8_0 block = fp16 scale d + 32 int8 qs = 34 bytes.
This file is a scaffold: correctness-first, then tune.

Notes:
- T4 has no bf16; use fp16/fp32 accum.
- Start with fp16/fp32 dequant + tl.dot-like accumulation, then specialize.
"""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    HAS_TRITON = False

import numpy as np


def _require_triton():
    if not HAS_TRITON:
        raise RuntimeError("triton not installed")


if HAS_TRITON:
    @triton.jit
    def q8_0_gemv_kernel(
        X_ptr, D_ptr, Q_ptr, Y_ptr,
        N, K,
        stride_x,
        stride_d_row, stride_d_blk,
        stride_q_row, stride_q_k,
        stride_y,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """y[n] = sum_k dequant(W[n,k]) * x[k], W in Q8_0 blocks of 32."""
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        nblk = K // BLOCK_K
        offs_j = tl.arange(0, BLOCK_K)
        for b in range(0, nblk):
            k_base = b * BLOCK_K
            d_ptrs = D_ptr + offs_n * stride_d_row + b * stride_d_blk
            d = tl.load(d_ptrs, mask=mask_n, other=0.0).to(tl.float32)
            x = tl.load(X_ptr + (k_base + offs_j) * stride_x).to(tl.float32)  # (BLOCK_K,)
            q_ptrs = Q_ptr + offs_n[:, None] * stride_q_row + (k_base + offs_j)[None, :] * stride_q_k
            q = tl.load(q_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)  # (BLOCK_N,BLOCK_K)
            # acc += d * sum_j q[n,j] * x[j]
            acc += d * tl.sum(q * x[None, :], axis=1)
        tl.store(Y_ptr + offs_n * stride_y, acc, mask=mask_n)


def q8_0_gemv(x: np.ndarray, d: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Reference/fallback Q8_0 GEMV. x: (K,) fp32, d: (N,nblk) fp16, q: (N,K) int8 -> (N,) fp32."""
    if HAS_TRITON:
        _require_triton()
        import torch
        if not torch.cuda.is_available():
            # fall back to CPU numpy path below
            pass
        else:
            N, K = q.shape
            xt = torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=torch.float32)
            dt = torch.as_tensor(np.ascontiguousarray(d), device="cuda")
            qt = torch.as_tensor(np.ascontiguousarray(q), device="cuda")
            yt = torch.empty((N,), device="cuda", dtype=torch.float32)
            BLOCK_N = 128
            grid = (triton.cdiv(N, BLOCK_N),)
            q8_0_gemv_kernel[grid](
                xt, dt, qt, yt,
                N, K,
                xt.stride(0),
                dt.stride(0), dt.stride(1),
                qt.stride(0), qt.stride(1),
                yt.stride(0),
                BLOCK_N=BLOCK_N, BLOCK_K=32,
                num_warps=4,
            )
            return yt.detach().cpu().numpy().astype(np.float32)
    # CPU fallback: same math as engine.py
    N, K = q.shape
    nblk = K // 32
    d = d.astype(np.float32)
    qf = q.astype(np.float32)
    y = np.zeros(N, dtype=np.float32)
    for b in range(nblk):
        lo, hi = b * 32, (b + 1) * 32
        y += d[:, b] * (qf[:, lo:hi] @ x[lo:hi].astype(np.float32))
    return y
