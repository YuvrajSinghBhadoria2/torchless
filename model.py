"""Mini-LLM forward pass in numpy, from GGUF weights only (no torch, no ggml).

Supports LlamaForCausalLM-ish arches: RMSNorm, GQA + RoPE, SwiGLU MLP,
causal self-attention. Tied input/output embeddings.
"""

from __future__ import annotations

import numpy as np

from engine import Engine
from gguf import GGUF
from ops import rms_norm, silu, rope


class MissingTensor(RuntimeError):
    pass


class Model:
    def __init__(self, path: str, ctx_len: int = 4096, lazy: bool = False):
        self.g = GGUF(path)
        self.path = path
        self.lazy = lazy
        self.arch = self.g.arch()
        self.block_count = int(self.g.get("llama.block_count", 0))
        self.n_embd = int(self.g.get("llama.embedding_length", 0))
        self.n_ff = int(self.g.get("llama.feed_forward_length", 0))
        self.n_heads = int(self.g.get("llama.attention.head_count", 0))
        self.n_kv = int(self.g.get("llama.attention.head_count_kv", 0))
        self.n_rot = int(self.g.get("llama.rope.dimension_count", 0))
        self.freq_base = float(self.g.get("llama.rope.freq_base", 10000.0))
        self.eps = float(self.g.get("llama.attention.layer_norm_rms_epsilon", 1e-5))
        self.n_ctx = int(self.g.get("llama.context_length", ctx_len))
        self.n_vocab = int(self.g.get("llama.vocab_size", 0))
        self.head_dim = self.n_embd // max(1, self.n_heads)
        self._n_group = max(1, self.n_heads // max(1, self.n_kv))
        # Some models (MiniCPM5-2B) have untied input/output embeddings.
        self.out_name = "output.weight" if "output.weight" in self.g.tensors else "token_embd.weight"
        _v, _e = self.g.tensors["token_embd.weight"]["shape"]
        # Cache the fp32 embedding table only when it is small; large vocab models
        # dequantize rows on demand to avoid a multi-GB allocation.
        self.tok_emb = None
        if not lazy:
            self.tok_emb = (
                self.g.dequant("token_embd.weight").astype(np.float32)
                if _v * _e <= 64_000_000 else None
            )
        self.output_norm = self.g.dequant("output_norm.weight").astype(np.float32)
        self.engine = Engine(self.g)
        self.layers = []
        self.cache_k: list[np.ndarray | None] = [None] * self.block_count
        self.cache_v: list[np.ndarray | None] = [None] * self.block_count
        self.cache_len = 0
        self._kv_cap = 0
        self._rope_cos: np.ndarray | None = None
        self._rope_sin: np.ndarray | None = None
        if lazy:
            # The native C engine reads weights straight from the mmap; it only
            # needs metadata. Skip the multi-GB fp32 materialization entirely.
            return
        for i in range(self.block_count):
            pre = f"blk.{i}."
            L = {}
            for kind, key in (
                ("attn_norm", "attn_norm.weight"),
                ("ffn_norm", "ffn_norm.weight"),
                ("q", "attn_q.weight"),
                ("k", "attn_k.weight"),
                ("v", "attn_v.weight"),
                ("attn_out", "attn_output.weight"),
                ("gate", "ffn_gate.weight"),
                ("up", "ffn_up.weight"),
                ("down", "ffn_down.weight"),
            ):
                try:
                    L[key] = self.g.dequant(pre + key).astype(np.float32)
                except Exception as e:  # noqa: BLE001
                    raise MissingTensor(f"{pre}{key}: {e}") from e
            for kind, key in (
                ("q", "attn_q.bias"),
                ("k", "attn_k.bias"),
                ("v", "attn_v.bias"),
                ("attn_out", "attn_output.bias"),
                ("gate", "ffn_gate.bias"),
                ("up", "ffn_up.bias"),
                ("down", "ffn_down.bias"),
            ):
                info = self.g.tensors.get(pre + key)
                L[key] = self.bias(info) if info is not None else None
            self.layers.append(L)

    def bias(self, info):
        if info is None:
            return None
        a = self.g.raw(info["name"])
        return np.frombuffer(a, dtype="<f4").astype(np.float32).reshape(info["shape"]).copy()

    def reset_cache(self):
        self.cache_k = [None] * self.block_count
        self.cache_v = [None] * self.block_count
        self.cache_len = 0
        self._kv_cap = 0

    def _rope_apply(self, x: np.ndarray, pos0: int) -> np.ndarray:
        """Rotate x (T, H, head_dim) at absolute positions pos0..pos0+T-1."""
        if self.n_rot <= 0 or self.n_rot != x.shape[-1]:
            return x
        T = x.shape[0]
        need = pos0 + T
        if self._rope_cos is None or self._rope_cos.shape[0] < need:
            size = max(need, 256)
            half = self.n_rot // 2
            j = np.arange(half, dtype=np.float64)
            ang = np.arange(size, dtype=np.float64)[:, None] * (
                float(self.freq_base) ** (-2.0 * j / self.n_rot)
            )
            self._rope_cos = np.cos(ang).astype(np.float32)
            self._rope_sin = np.sin(ang).astype(np.float32)
        cos = self._rope_cos[pos0:need][:, None, :]
        sin = self._rope_sin[pos0:need][:, None, :]
        out = x.copy()
        e = out[:, :, 0 : self.n_rot : 2].copy()
        o = out[:, :, 1 : self.n_rot : 2].copy()
        out[:, :, 0 : self.n_rot : 2] = e * cos - o * sin
        out[:, :, 1 : self.n_rot : 2] = e * sin + o * cos
        return out

    # -- forward ------------------------------------------------------------
    def forward(self, ids: list[int], use_cache: bool = False, pos0: int | None = None) -> np.ndarray:
        """ids: list of token ids -> logits for last position, shape (n_vocab,).

        If use_cache=True, ids are treated as new tokens appended at pos0 (default cache_len),
        K/V are appended to cache, and cache_len advances.
        """
        if not use_cache:
            self.reset_cache()
            pos0 = 0
        else:
            if pos0 is None:
                pos0 = self.cache_len
        T = len(ids)
        if self.tok_emb is not None:
            x = self.tok_emb[ids].astype(np.float32)  # (T, n_embd)
        else:
            x = np.stack([self.g.dequant_row("token_embd.weight", int(t)) for t in ids])
        for i in range(self.block_count):
            L = self.layers[i]
            h = rms_norm(x, L["attn_norm.weight"], self.eps)
            if T == 1:
                q, k, v = self.engine.gemv_batch(
                    h[0],
                    (f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight",
                     f"blk.{i}.attn_v.weight"),
                )
                q, k, v = q[None], k[None], v[None]
            else:
                q = self.engine.matmul(h, f"blk.{i}.attn_q.weight").astype(np.float32)
                k = self.engine.matmul(h, f"blk.{i}.attn_k.weight").astype(np.float32)
                v = self.engine.matmul(h, f"blk.{i}.attn_v.weight").astype(np.float32)
            if L["attn_q.bias"] is not None:
                q = q + L["attn_q.bias"].astype(np.float32)
            if L["attn_k.bias"] is not None:
                k = k + L["attn_k.bias"].astype(np.float32)
            if L["attn_v.bias"] is not None:
                v = v + L["attn_v.bias"].astype(np.float32)
            o = self._attn(q, k, v, i, pos0=pos0, use_cache=use_cache)
            if L["attn_output.bias"] is not None:
                o = o + L["attn_output.bias"].astype(np.float32)
            o = self.engine.matmul(o, f"blk.{i}.attn_output.weight").astype(np.float32)
            x = x + o
            h = rms_norm(x, L["ffn_norm.weight"], self.eps)
            if T == 1:
                gate, up = self.engine.gemv_batch(
                    h[0], (f"blk.{i}.ffn_gate.weight", f"blk.{i}.ffn_up.weight")
                )
                gate, up = gate[None], up[None]
            else:
                gate = self.engine.matmul(h, f"blk.{i}.ffn_gate.weight").astype(np.float32)
                up = self.engine.matmul(h, f"blk.{i}.ffn_up.weight").astype(np.float32)
            hidden = silu(gate) * up
            down = self.engine.matmul(hidden, f"blk.{i}.ffn_down.weight").astype(np.float32)
            if L["ffn_down.bias"] is not None:
                down = down + L["ffn_down.bias"].astype(np.float32)
            x = x + down
        if use_cache:
            self.cache_len = pos0 + T
        h = rms_norm(x[-1], self.output_norm, self.eps)
        return self.engine.gemv(h, self.out_name)

    def _attn(self, q, k, v, layer: int, pos0: int = 0, use_cache: bool = False):
        T = q.shape[0]
        n_heads = self.n_heads
        hd = self.head_dim
        n_kv = self.n_kv
        kv_dim = n_kv * hd
        g = self._n_group
        scale = 1.0 / np.sqrt(hd)

        # RoPE on the whole (T, heads, hd) tensor at once.
        q3 = self._rope_apply(q.reshape(T, n_heads, hd), pos0)
        k3 = self._rope_apply(k[:, :kv_dim].reshape(T, n_kv, hd), pos0)

        if use_cache:
            need = pos0 + T
            if self._kv_cap < need:
                cap = max(need, 256)
                while cap < need:
                    cap *= 2
                for i in range(self.block_count):
                    ck = np.zeros((cap, kv_dim), dtype=np.float32)
                    cv = np.zeros((cap, kv_dim), dtype=np.float32)
                    if self.cache_k[i] is not None:
                        ck[: self.cache_k[i].shape[0]] = self.cache_k[i]
                        cv[: self.cache_v[i].shape[0]] = self.cache_v[i]
                    self.cache_k[i] = ck
                    self.cache_v[i] = cv
                self._kv_cap = cap
            self.cache_k[layer][pos0:need] = k3.reshape(T, kv_dim)
            self.cache_v[layer][pos0:need] = v[:, :kv_dim]
            k_all = self.cache_k[layer][:need]
            v_all = self.cache_v[layer][:need]
        else:
            k_all = k3.reshape(T, kv_dim)
            v_all = v[:, :kv_dim]

        L = k_all.shape[0]
        # GQA: one KV head serves `g` query heads; keep the group axis to avoid copies.
        k4 = k_all.reshape(L, n_kv, hd)
        v4 = v_all.reshape(L, n_kv, hd)
        q4 = q3.reshape(T, n_kv, g, hd)
        # scores[t, kv, l, g]
        scores = np.einsum("lkd,tkgd->tklg", k4, q4) * scale
        if T > 1 or pos0 > 0:
            allow = np.arange(L)[None, :] <= (pos0 + np.arange(T))[:, None]  # (T, L)
            scores = np.where(allow[:, None, :, None], scores, -np.inf)
        m = scores.max(axis=2, keepdims=True)
        w = np.exp(scores - m)
        w /= w.sum(axis=2, keepdims=True)
        out = np.einsum("tklg,lkd->tkgd", w, v4).reshape(T, self.n_embd)
        return out
