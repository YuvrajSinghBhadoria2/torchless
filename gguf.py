"""Minimal GGUF v2/v3 reader. numpy only. No ggml, no torch.

Supports F32 / F16 / BF16 and Q8_0 tensors (everything MiniCPM5-2B-GGUF and
SmolLM2-GGUF need for the decode hot path). Anything else raises, loudly,
rather than silently producing wrong numbers.
"""

from __future__ import annotations

import os
import struct

import numpy as np

# --------------------------------------------------------------------------
# ggml type table: name -> (elements per block, bytes per block)
# --------------------------------------------------------------------------
GGML_TYPES: dict[int, tuple[str, int, int, int]] = {
    0: ("F32", 1, 4, 0),
    1: ("F16", 1, 2, 0),
    2: ("Q4_0", 32, 18, 0),
    3: ("Q4_1", 32, 20, 0),
    6: ("Q5_0", 32, 22, 0),
    7: ("Q5_1", 32, 24, 0),
    8: ("Q8_0", 32, 34, 0),
    9: ("Q8_1", 32, 36, 0),
    10: ("Q2_K", 256, 84, 0),
    11: ("Q3_K", 256, 110, 0),
    12: ("Q4_K", 256, 144, 0),
    13: ("Q5_K", 256, 176, 0),
    14: ("Q6_K", 256, 210, 0),
    15: ("Q8_K", 256, 292, 0),
    24: ("I8", 1, 1, 0),
    25: ("I16", 1, 2, 0),
    26: ("I32", 1, 4, 0),
    27: ("I64", 1, 8, 0),
    28: ("F64", 1, 8, 0),
    30: ("BF16", 1, 2, 0),
}

# GGUF metadata value types
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16 = 0, 1, 2, 3
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL = 4, 5, 6, 7
_T_STRING, _T_ARRAY, _T_UINT64, _T_INT64 = 8, 9, 10, 11
_T_FLOAT64 = 12

_SCALAR = {
    _T_UINT8: ("<B", 1),
    _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2),
    _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4),
    _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4),
    _T_BOOL: ("<?", 1),
    _T_UINT64: ("<Q", 8),
    _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}

_Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
assert _Q8_0_BLOCK.itemsize == 34

# Q4_0: one fp16 scale per 32 values, 16 packed bytes. Byte i holds value i
# (low nibble) and value i+16 (high nibble); each value is (nibble - 8) * d.
_Q4_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
assert _Q4_0_BLOCK.itemsize == 18


def _q4_0_values(qs: np.ndarray) -> np.ndarray:
    """(..., 16) packed nibbles -> (..., 32) signed int8 in [-8, 7]."""
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    return np.concatenate([lo, hi], axis=-1)


class GGUFError(RuntimeError):
    pass


class GGUF:
    """Read-only GGUF file. Tensors are memory-mapped, never fully loaded."""

    def __init__(self, path: str):
        self.path = path
        self.file_size = os.path.getsize(path)
        self.metadata: dict[str, object] = {}
        self.tensors: dict[str, dict] = {}
        self._f = open(path, "rb")
        self._read_header()
        self._mm: np.memmap | None = None

    # -- parsing -----------------------------------------------------------
    def _read(self, n: int) -> bytes:
        b = self._f.read(n)
        if len(b) != n:
            raise GGUFError(f"truncated file: wanted {n} bytes, got {len(b)}")
        return b

    def _u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def _string(self) -> str:
        n = self._u64()
        return self._read(n).decode("utf-8", errors="surrogateescape")

    def _value(self, vtype: int):
        if vtype in _SCALAR:
            fmt, size = _SCALAR[vtype]
            return struct.unpack(fmt, self._read(size))[0]
        if vtype == _T_STRING:
            return self._string()
        if vtype == _T_ARRAY:
            itype = self._u32()
            n = self._u64()
            if itype in _SCALAR:
                fmt, size = _SCALAR[itype]
                raw = self._read(size * n)
                return list(struct.unpack(f"<{n}{fmt[1:]}", raw))
            if itype == _T_STRING:
                return [self._string() for _ in range(n)]
            raise GGUFError(f"unsupported array element type {itype}")
        raise GGUFError(f"unsupported metadata value type {vtype}")

    def _read_header(self) -> None:
        magic = self._read(4)
        if magic != b"GGUF":
            raise GGUFError(f"not a GGUF file (magic={magic!r})")
        self.version = self._u32()
        if self.version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {self.version}")
        n_tensors = self._u64()
        n_kv = self._u64()

        for _ in range(n_kv):
            key = self._string()
            vtype = self._u32()
            self.metadata[key] = self._value(vtype)

        for _ in range(n_tensors):
            name = self._string()
            n_dims = self._u32()
            dims = [self._u64() for _ in range(n_dims)]
            dtype = self._u32()
            offset = self._u64()
            if dtype not in GGML_TYPES:
                raise GGUFError(f"tensor {name!r}: unknown ggml type {dtype}")
            tname, blck, tsize, _ = GGML_TYPES[dtype]
            n_elem = int(np.prod(dims)) if dims else 0
            if n_elem % blck:
                raise GGUFError(f"tensor {name!r}: {n_elem} not divisible by block {blck}")
            nbytes = (n_elem // blck) * tsize
            # GGUF dims are ne[0] fastest -> numpy shape is reversed
            self.tensors[name] = {
                "type": tname,
                "dims": dims,
                "shape": tuple(reversed(dims)),
                "offset": offset,
                "nbytes": nbytes,
            }

        align = int(self.metadata.get("general.alignment", 32))
        pos = self._f.tell()
        self.data_start = (pos + align - 1) // align * align

    # -- access ------------------------------------------------------------
    def _memmap(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def raw(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        start = self.data_start + info["offset"]
        end = start + info["nbytes"]
        if end > self.file_size:
            raise GGUFError(f"{name}: data runs past EOF ({end} > {self.file_size})")
        return self._memmap()[start:end]

    def q8_blocks(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Q8_0 2-D tensor -> (d float16 [rows, nblk], q int8 [rows, nblk*32])."""
        info = self.tensors[name]
        if info["type"] != "Q8_0":
            raise GGUFError(f"{name} is {info['type']}, not Q8_0")
        if len(info["shape"]) != 2:
            raise GGUFError(f"{name} is not 2-D: {info['shape']}")
        rows, cols = info["shape"]
        if cols % 32:
            raise GGUFError(f"{name}: cols={cols} not a multiple of 32")
        nblk = cols // 32
        buf = self.raw(name).view(_Q8_0_BLOCK)          # (rows*nblk,) structured
        buf = buf.reshape(rows, nblk)
        d = np.ascontiguousarray(buf["d"])              # copy out of mmap
        q = np.ascontiguousarray(buf["qs"]).reshape(rows, cols)
        return d, q

    def dequant_row(self, name: str, row: int) -> np.ndarray:
        """Dequantize a single row of a 2-D Q8_0/Q4_0 tensor (no full copy)."""
        info = self.tensors[name]
        t = info["type"]
        rows, cols = info["shape"]
        if not 0 <= row < rows:
            raise GGUFError(f"{name}: row {row} out of range ({rows})")
        nblk = cols // 32
        if t == "Q8_0":
            start = row * nblk * 34
            buf = self.raw(name)[start:start + nblk * 34].view(_Q8_0_BLOCK)
            return (buf["d"].astype(np.float32)[:, None]
                    * buf["qs"].astype(np.float32)).reshape(cols)
        if t == "Q4_0":
            start = row * nblk * 18
            buf = self.raw(name)[start:start + nblk * 18].view(_Q4_0_BLOCK)
            vals = _q4_0_values(buf["qs"]).astype(np.float32)
            return (buf["d"].astype(np.float32)[:, None] * vals).reshape(cols)
        raise GGUFError(f"{name} is {t}, not Q8_0/Q4_0")

    def dequant(self, name: str) -> np.ndarray:
        """Dequantize a whole tensor to float32."""
        info = self.tensors[name]
        shape = info["shape"]
        t = info["type"]
        if t == "F32":
            out = np.frombuffer(self.raw(name), dtype="<f4").astype(np.float32)
        elif t == "F16":
            out = np.frombuffer(self.raw(name), dtype="<f2").astype(np.float32)
        elif t == "BF16":
            u = np.frombuffer(self.raw(name), dtype="<u2").astype(np.uint32) << 16
            out = u.view(np.float32)
        elif t == "Q8_0":
            rows, cols = shape
            nblk = cols // 32
            buf = self.raw(name).view(_Q8_0_BLOCK).reshape(rows, nblk)
            out = (buf["d"].astype(np.float32)[:, :, None]
                   * buf["qs"].astype(np.float32)).reshape(rows, cols)
            return out
        elif t == "Q4_0":
            rows, cols = shape
            nblk = cols // 32
            buf = self.raw(name).view(_Q4_0_BLOCK).reshape(rows, nblk)
            vals = _q4_0_values(buf["qs"]).astype(np.float32)
            out = (buf["d"].astype(np.float32)[:, :, None] * vals).reshape(rows, cols)
            return out
        else:
            raise GGUFError(f"{name}: dequant for {t} not implemented")
        return out.reshape(shape).copy()

    # -- metadata helpers --------------------------------------------------
    def get(self, key: str, default=None):
        return self.metadata.get(key, default)

    def arch(self) -> str:
        return str(self.metadata.get("general.architecture", "llama"))

    def close(self) -> None:
        self._mm = None
        self._f.close()

    def __repr__(self) -> str:
        return (f"<GGUF {os.path.basename(self.path)} v{self.version} "
                f"tensors={len(self.tensors)} kv={len(self.metadata)} "
                f"path={self.arch()}>")
