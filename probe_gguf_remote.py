"""Probe a remote GGUF's tensor types via HTTP Range (no full download).

Usage: python3 probe_gguf_remote.py <url> [bytes]
"""
import json
import struct
import sys
import urllib.request

GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
              10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",30:"BF16"}
_SCALAR = {0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),5:("<i",4),
           6:("<f",4),7:("<?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}


class R:
    def __init__(self, b): self.b, self.o = b, 0
    def take(self, n):
        if self.o + n > len(self.b): raise EOFError
        v = self.b[self.o:self.o+n]; self.o += n; return v
    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def s(self):
        n = self.u64(); return self.take(n).decode("utf-8", "surrogateescape")
    def val(self, t):
        if t in _SCALAR:
            f, sz = _SCALAR[t]; return struct.unpack(f, self.take(sz))[0]
        if t == 8: return self.s()
        if t == 9:
            it = self.u32(); n = self.u64()
            if it in _SCALAR:
                f, sz = _SCALAR[it]; self.take(sz*n); return None
            if it == 8:
                for _ in range(n): self.s()
                return None
            raise ValueError(it)
        raise ValueError(t)


def probe(url, nbytes=8_000_000):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes-1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        status = r.status
        data = r.read()
    if status != 206 and len(data) > nbytes:
        return {"error": f"no range support (status {status}, {len(data)} bytes)"}
    r = R(data)
    magic = r.take(4)
    if magic != b"GGUF": return {"error": f"bad magic {magic!r}"}
    ver = r.u32(); nt = r.u64(); nkv = r.u64()
    for _ in range(nkv):
        r.s(); t = r.u32(); r.val(t)
    counts = {}
    emb = out = None
    for _ in range(nt):
        name = r.s(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
        dt = r.u32(); off = r.u64()
        ty = GGML_TYPES.get(dt, f"type{dt}")
        counts[ty] = counts.get(ty, 0) + 1
        if name == "token_embd.weight": emb = ty
        if name == "output.weight": out = ty
    return {"version": ver, "n_tensors": nt, "types": counts,
            "token_embd": emb, "output": out, "header_bytes_read": r.o}


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1]), indent=2))
